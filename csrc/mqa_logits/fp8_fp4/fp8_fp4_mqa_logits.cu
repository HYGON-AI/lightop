// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "fp8_fp4_mqa_logits.h"
#include <ATen/MemoryOverlap.h>

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>

#include "utils.h"

namespace lightop::fp4_mqa {
namespace {

using detail::bf16_t;
using detail::floatx4;
using detail::uint32x4_t;
namespace wrap = detail::even_wrap;

// Reuse the lane's row offset across heads; only the scalar head offset changes.
// Invalid lanes retain the OOB sentinel even as the head advances.
__device__ __forceinline__ void issue_w_head_soffset(
    float& dst, const uint32x4_t& rsrc, int row_offset, int head) {
    const int head_offset = head * static_cast<int>(sizeof(float));
    asm volatile("buffer_load_dword %0, %1, %2, %3 offen"
                 : "=&v"(dst)
                 : "v"(row_offset), "s"(rsrc), "s"(head_offset)
                 : "memory");
}

struct Tile32x128 {
    static constexpr int M = 32;
    static constexpr int N = 128;
    static constexpr int KHalfN = 64;
    static constexpr int K = 128;
    static constexpr int PanelK = 64;
    static constexpr int Waves = 4;
    static constexpr int NTilesPerWave = 2;
    static constexpr int MTilesPerWave = 2;
    static constexpr int QSplits = 16;      // Upper bound on Q shards per K tile.
    // Use the fewest Q shards (a power of two) that still launch this many
    // CTAs per CU: each extra shard decodes the K tile again. This balances
    // K reuse for long sequences against parallel work for short sequences.
    static constexpr int TargetCtasPerCU = 48;
};

static_assert(wrap::is_supported_v<bf16_t, Tile32x128::M, Tile32x128::K,
                                   Tile32x128::PanelK, Tile32x128::Waves>);

// K-only LDS layout. A 16B slot holds 8 BF16 values. Rotating the three
// K-slot bits puts the two 16B chunks loaded by adjacent lanes in distinct
// bank quartets; the row-slot parity supplies the other bit needed by the
// MMAC B-read lane groups. All operations are integer coordinate transforms:
// no lane shuffle or data permutation is required.
__device__ __forceinline__ int k_lds_elem_index(int row, int col, int panel) {
    const int row_block = row >> 5;
    const int within = row & 31;
    const int wrap_id = within & 3;
    const int row_slot = within >> 2;
    const int k_slot = col >> 3;
    const int rotated_k = ((k_slot & 3) << 1) | (k_slot >> 2);
    const int bank_slot = (wrap_id << 1) ^ (row_slot & 1) ^ rotated_k ^
                          (panel << 2);
    return (row_block * 4 + wrap_id) * 512 +
           (row_slot * 8 + bank_slot) * 8 + (col & 7);
}

__device__ __forceinline__ uint16_t round_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

// Same E2M1/UE8M0 bit semantics as paged_mqa_logits_fp4::decode_fp4.
__device__ __forceinline__ uint16_t decode_fp4_bf16(unsigned code, unsigned scale) {
    const unsigned mag = code & 7u;
    const unsigned sign = (code & 8u) << 12;
    const unsigned base = mag >= 2 ? 0x3f00u + (mag << 6)
                                   : (mag == 1 ? 0x3f00u : 0u);
    const int exponent = static_cast<int>(base >> 7) + static_cast<int>(scale) - 127;
    if (scale < 255 && (mag == 0 || (exponent > 0 && exponent < 255)))
        return sign | (mag == 0 ? 0u : (static_cast<unsigned>(exponent) << 7)
                                      | (base & 0x7fu));
    const float factor = scale == 255 ? INFINITY
                                      : ldexpf(1.0f, static_cast<int>(scale) - 127);
    return round_bf16(__uint_as_float((sign | base) << 16) * factor);
}

// One 16-byte packed load covers exactly one 32-value MXFP4 scale group.
// Each output is 8 adjacent BF16 values, so it can be written as one LDS b128.
__device__ __forceinline__ void decode_group32(
    const uint32x4_t& packed, unsigned scale, uint32x4_t (&out)[4]) {
#if defined(__gfx936__) || defined(__gfx938__)
    // Every nonzero E2M1 magnitude stays normal BF16 for scales [2,252].
    // Build the scaled magnitude table once per group; leave magnitude zero
    // zero and restore signs after lookup, including the sign of negative zero.
    if (scale >= 2 && scale <= 252) {
        const int delta = (static_cast<int>(scale) - 127) * 128;
        const uint32_t delta_pair = static_cast<uint32_t>(delta) * 0x10001u;
        const uint32_t p0 = 0x3f000000u + (static_cast<uint32_t>(delta) << 16);
        const uint32_t p1 = 0x3fc03f80u + delta_pair;
        const uint32_t p2 = 0x40404000u + delta_pair;
        const uint32_t p3 = 0x40c04080u + delta_pair;
        // v_perm selectors 0..3 address src1 bytes, 4..7 address src0 bytes.
        // Each byte plane is an eight-entry table in two VGPRs.
        const uint32_t lo0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
        const uint32_t lo1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
        const uint32_t hi0 = __builtin_amdgcn_perm(p1, p0, 0x07050301u);
        const uint32_t hi1 = __builtin_amdgcn_perm(p3, p2, 0x07050301u);
#pragma unroll
        for (int group8 = 0; group8 < 4; ++group8) {
            const uint32_t w = packed[group8];
            // Mask off signs: selectors 8..15 are special v_perm modes.
            const uint32_t sel_even = w & 0x07070707u;
            const uint32_t sel_odd = (w >> 4) & 0x07070707u;
            const uint32_t even_lo = __builtin_amdgcn_perm(lo1, lo0, sel_even);
            const uint32_t odd_lo = __builtin_amdgcn_perm(lo1, lo0, sel_odd);
            const uint32_t even_hi = __builtin_amdgcn_perm(hi1, hi0, sel_even)
                                     | ((w << 4) & 0x80808080u);
            const uint32_t odd_hi = __builtin_amdgcn_perm(hi1, hi0, sel_odd)
                                    | (w & 0x80808080u);
            const uint32_t lo01 = __builtin_amdgcn_perm(odd_lo, even_lo, 0x05010400u);
            const uint32_t lo23 = __builtin_amdgcn_perm(odd_lo, even_lo, 0x07030602u);
            const uint32_t hi01 = __builtin_amdgcn_perm(odd_hi, even_hi, 0x05010400u);
            const uint32_t hi23 = __builtin_amdgcn_perm(odd_hi, even_hi, 0x07030602u);
            out[group8] = {
                __builtin_amdgcn_perm(hi01, lo01, 0x05010400u),
                __builtin_amdgcn_perm(hi01, lo01, 0x07030602u),
                __builtin_amdgcn_perm(hi23, lo23, 0x05010400u),
                __builtin_amdgcn_perm(hi23, lo23, 0x07030602u),
            };
        }
        return;
    }
#endif
    // Preserve the original subnormal, overflow and UE8M0=255/NaN behavior.
#pragma unroll
    for (int group8 = 0; group8 < 4; ++group8) {
        uint32x4_t decoded = {0, 0, 0, 0};
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int byte_index = group8 * 4 + pair;
            const unsigned byte = (packed[byte_index / 4] >> ((byte_index % 4) * 8)) & 255u;
            const unsigned lo = decode_fp4_bf16(byte & 15u, scale);
            const unsigned hi = decode_fp4_bf16(byte >> 4, scale);
            decoded[pair] = lo | (hi << 16);
        }
        out[group8] = decoded;
    }
}

// Four neighboring lanes load the four 16B chunks of one K row. Every group
// of eight lanes therefore loads two adjacent 64B rows, i.e. a full 128B
// aligned interval across one buffer_load_dwordx4 instruction's lanes.
// This is an address-layout property; cache/DRAM transactions are hardware
// dependent. Each 64-row half of the N tile
// stores both decoded 64-D panels in 16 KiB LDS. B fragments are copied to
// VGPRs before the next half overwrites LDS.
template <bool NTail>
__device__ __forceinline__ void stage_k_half_tile(
    bf16_t (&k_lds)[2][Tile32x128::KHalfN * Tile32x128::PanelK],
    const int32_t* k_scale,
    int tile_n, int num_k_tokens, const uint32x4_t& k_rsrc) {
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int chunk = lane & 3;
    const int local_n = wave * 16 + (lane >> 2);
    const int abs_n = tile_n + local_n;
    const bool valid = !NTail || abs_n < num_k_tokens;
    const int packed_offset = valid ? abs_n * 64 + chunk * 16 : -1;
    uint32x4_t raw;
    detail::buffer_load_dwordx4_vgpr(raw, k_rsrc, packed_offset);
    const uint32_t sf = valid ? static_cast<uint32_t>(k_scale[abs_n]) : 0x7f7f7f7fu;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    const int panel = chunk >> 1;
    const unsigned scale = (sf >> (chunk * 8)) & 255u;
    uint32x4_t decoded[4];
    decode_group32(raw, scale, decoded);
#pragma unroll
    for (int group8 = 0; group8 < 4; ++group8) {
        const int local_k = (chunk & 1) * 32 + group8 * 8;
        const int lds_index = k_lds_elem_index(local_n, local_k, panel);
        *reinterpret_cast<uint32x4_t*>(k_lds[panel] + lds_index) = decoded[group8];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

using uint32x2_t = uint32_t __attribute__((ext_vector_type(2)));

// C and D are distinct operands. Passing a loop-invariant zero C to each
// head's first MMAC lets the zero VGPR quartet be initialized before the H
// loop, while every later MMAC consumes the previous D. The BF16 even-wrap
// operand layout uses the unmodified instruction on both gfx936 and gfx938.
__device__ __forceinline__ floatx4 mmac_bf16_inline(
    const uint32_t a01[2], const uint32_t b01[2], floatx4 c) {
#if defined(__gfx936__) || defined(__gfx938__)
    const uint32x2_t a = {a01[0], a01[1]};
    const uint32x2_t b = {b01[0], b01[1]};
    floatx4 d;
    asm volatile("v_mmac_f32_16x16x16_bf16 %0, %1, %2, %3"
                 : "=&v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
#else
    // Lightop also builds code objects for other architectures. The host
    // dispatch rejects those devices before launching this kernel.
    return c;
#endif
}

// Preserve the original K32 fragment order. Changing the channels in each
// MMAC changes intermediate FP32 overflow, even when all Q/K values are finite.
__device__ __forceinline__ uint32x4_t ds_read_q_step(
    bf16_t q_stage[][Tile32x128::M * Tile32x128::PanelK], int mu, int t) {
    const int lane = threadIdx.x % 64;
    const int index = wrap::lds_elem_index_from_mk<bf16_t, Tile32x128::M, Tile32x128::K,
                                                   Tile32x128::PanelK, Tile32x128::Waves>(
        mu * 16 + lane % 16, (t & 1) * 32 + (lane / 16) * 8);
    return *reinterpret_cast<const uint32x4_t*>(q_stage[t >> 1] + index);
}

// Keep four independent M16xN16 accumulators in flight. For each step pair,
// issue the first BF16 MMAC for every dot before its dependent second MMAC.
// Independent dots cover MMAC latency while retaining the even-wrap Q stage. `after_first_frag` runs once the first
// fragment's MMACs are issued, so independent VALU work (the previous head's
// epilogue) is not stuck behind this head's MMAC results.
template <typename AfterFirstFrag>
__device__ __forceinline__ void bf16_mmac_head_interleaved(
    bf16_t q_lds[][Tile32x128::M * Tile32x128::PanelK],
    const uint32x4_t* b_reg, floatx4 (&dot)[2][2],
    floatx4 zero_c, const uint32x4_t (&first_a)[2], AfterFirstFrag&& after_first_frag) {
    uint32x4_t a_reg[2][2];
    a_reg[0][0] = first_a[0];
    a_reg[0][1] = first_a[1];
#pragma unroll
    for (int frag = 1; frag < 4; ++frag) {
        const int stage = frag & 1;
#pragma unroll
        for (int mu = 0; mu < 2; ++mu) a_reg[stage][mu] = ds_read_q_step(q_lds, mu, frag);
        const int previous = stage ^ 1;
        const int previous_frag = frag - 1;
        asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int nu = 0; nu < 2; ++nu) {
                const uint32x4_t bv = b_reg[previous_frag * 2 + nu];
                const uint32_t b01[2] = {bv[2 * half], bv[2 * half + 1]};
#pragma unroll
                for (int mu = 0; mu < 2; ++mu) {
                    const uint32x4_t av = a_reg[previous][mu];
                    const uint32_t a01[2] = {av[2 * half], av[2 * half + 1]};
                    if (previous_frag == 0 && half == 0)
                        dot[mu][nu] = mmac_bf16_inline(a01, b01, zero_c);
                    else
                        dot[mu][nu] = mmac_bf16_inline(a01, b01, dot[mu][nu]);
                }
            }
        }
        asm volatile("s_setprio 0" ::: "memory");
        if (frag == 1) after_first_frag();
    }

    asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int nu = 0; nu < 2; ++nu) {
            const uint32x4_t bv = b_reg[3 * 2 + nu];
            const uint32_t b01[2] = {bv[2 * half], bv[2 * half + 1]};
#pragma unroll
            for (int mu = 0; mu < 2; ++mu) {
                const uint32x4_t av = a_reg[1][mu];
                const uint32_t a01[2] = {av[2 * half], av[2 * half + 1]};
                dot[mu][nu] = mmac_bf16_inline(a01, b01, dot[mu][nu]);
            }
        }
    }
    asm volatile("s_setprio 0" ::: "memory");
}

// Paired epilogue: expose eight independent activation instructions before
// consuming either packet in the weighted sum. The two FP32 lanes share W.
__device__ __forceinline__ void accum_relu_paired(
    floatx4 (&sum)[2][2], const floatx4 (&dot)[2][2], float w0, float w1) {
    const float weights[2] = {w0, w1};
#pragma unroll
    for (int mu = 0; mu < 2; ++mu) {
        const detail::floatx2 weight = {weights[mu], weights[mu]};
#pragma unroll
        for (int nu = 0; nu < 2; nu += 2) {
            floatx4 activated0, activated1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                activated0[j] = detail::relu0_f32(dot[mu][nu][j]);
                activated1[j] = detail::relu0_f32(dot[mu][nu + 1][j]);
            }
            floatx4 s0 = sum[mu][nu];
            floatx4 s1 = sum[mu][nu + 1];
            s0.xy = activated0.xy * weight + s0.xy;
            s0.zw = activated0.zw * weight + s0.zw;
            s1.xy = activated1.xy * weight + s1.xy;
            s1.zw = activated1.zw * weight + s1.zw;
            sum[mu][nu] = s0;
            sum[mu][nu + 1] = s1;
        }
    }
}

// One head of the Q tile via DirectToLDS, in the same even-wrap layout as
// detail::issue_q_head, with every head-independent part computed once: the
// buffer resource, per-lane row/column offsets and the wave-uniform M0 LDS
// targets. Lane L fills the natural 16B chunk L%8 of its panel row.
// The head offset goes into soffset; rows past the M tail keep
// voffset -1, which stays out of bounds for every head, as in
// issue_w_head_soffset.
struct QHeadIssuer {
    using Traits = wrap::Traits<bf16_t, Tile32x128::M, Tile32x128::K,
                                Tile32x128::PanelK, Tile32x128::Waves>;
    static_assert(Traits::kAccessCnt == 1, "one DirectToLDS access per wave and panel");
    static constexpr int Panels = Tile32x128::K / Tile32x128::PanelK;
    uint32x4_t rsrc;
    int voff[Panels];
    int m0[2][Panels];  // [stage][panel]

    template <bool RowGuard>
    __device__ __forceinline__ void init(
        const bf16_t* q_tile, int stride_q, int valid_rows,
        bf16_t (&q_lds)[2][Panels][Tile32x128::M * Tile32x128::PanelK]) {
        // With one access per wave, the issue index is the wave index.
        const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const int lane = threadIdx.x % 64;
        const int wrap_id = wave % Traits::kNumWraps;
        const int row = (wave / Traits::kNumWraps) * Traits::kMBlock + wrap_id + (lane / 8) * 4;
        rsrc = detail::make_buffer_rsrc(q_tile);
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            const int col = (lane % 8) * Traits::kElemsPerAccess +
                            panel * Tile32x128::PanelK;
            voff[panel] = RowGuard && row >= valid_rows
                              ? -1 : (row * stride_q + col) * Traits::kElemBytes;
#pragma unroll
            for (int stage = 0; stage < 2; ++stage)
                m0[stage][panel] = __builtin_amdgcn_readfirstlane(
                    static_cast<int>(reinterpret_cast<uintptr_t>(q_lds[stage][panel])) +
                    wave * Traits::kElemsPerWarpAccess * Traits::kElemBytes +
                    ((wrap_id * 2) << 16));
        }
    }

    __device__ __forceinline__ void issue(int stage, int head) const {
        const int head_offset = head * Tile32x128::K * Traits::kElemBytes;
#pragma unroll
        for (int panel = 0; panel < Panels; ++panel)
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %2, %3 offen offset:0 lds"
                :: "v"(voff[panel]), "s"(m0[stage][panel]), "s"(rsrc), "s"(head_offset)
                : "memory");
    }
};

template <bool MTail, bool NTail>
__global__ __launch_bounds__(256, 1) void bf16_fp4_persistent128_q16_kernel(
    const bf16_t* __restrict__ q, const uint8_t* __restrict__ k_payload,
    const int32_t* __restrict__ k_scale, const float* __restrict__ weights,
    const int32_t* __restrict__ ks, const int32_t* __restrict__ ke,
    float* __restrict__ out, int num_q_tokens, int num_k_tokens,
    int num_heads, int out_width, int q_splits) {
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr int BM = Tile32x128::M;
    constexpr int BN = Tile32x128::N;
    constexpr int BK = Tile32x128::K;
    constexpr int WK = Tile32x128::PanelK;
    constexpr int Waves = Tile32x128::Waves;
    constexpr int MTiles = Tile32x128::MTilesPerWave;
    constexpr int NTiles = Tile32x128::NTilesPerWave;

    // K staging ends before Q staging starts: both K halves are already in
    // b_reg, and the final K-read wait/barrier protects this LDS handoff.
    // Overlay the 16 KiB K panels with the 16 KiB double-buffered Q stages.
    // The two Q stages remain disjoint for next-head DirectToLDS prefetch.
    union alignas(1024) SharedLds {
        bf16_t k[2][Tile32x128::KHalfN * WK];
        bf16_t q[2][2][BM * WK];
    };
    static_assert(sizeof(SharedLds) == 2 * Tile32x128::KHalfN * WK * sizeof(bf16_t));
    __shared__ SharedLds shared_lds;
    auto& k_lds = shared_lds.k;
    auto& q_lds = shared_lds.q;
    const int k_tiles = (num_k_tokens + BN - 1) / BN;
    const int tile_n = (blockIdx.x % k_tiles) * BN;
    const int q_shard = blockIdx.x / k_tiles;
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int n_block = wave * 16;

    uint32x4_t b_reg[(BK / 32) * NTiles];
    const uint32x4_t k_rsrc = detail::make_buffer_rsrc(k_payload);
    const detail::PackC4Plan pack_plan = detail::precompute_pack_c_contig4(lane);

    // Retain all decoded K fragments in VGPRs across the assigned Q tiles.
    bool k_ready = false;
    // Each wave checks the same 32 row predicates, so skip/load decisions
    // agree across the CTA. Keep EXEC complete whenever a WG barrier runs.
    for (int tile_m = q_shard * BM; tile_m < num_q_tokens; tile_m += q_splits * BM) {
        // Every wave votes on the same 32 Q rows before staging this K tile.
        const int probe_row = tile_m + (lane & 31);
        const bool overlap = probe_row < num_q_tokens &&
            tile_n < ke[probe_row] && tile_n + BN > ks[probe_row];
        if (__ballot(overlap) == 0) continue;

        // Do not decode K for CTAs whose assigned Q tiles are all masked.
        if (!k_ready) {
#pragma unroll
            for (int half = 0; half < BN / Tile32x128::KHalfN; ++half) {
                stage_k_half_tile<NTail>(k_lds, k_scale,
                                         tile_n + half * Tile32x128::KHalfN,
                                         num_k_tokens, k_rsrc);
                // Match ds_read_q_step and the legacy K32 partial sums.
#pragma unroll
                for (int t = 0; t < BK / 32; ++t) {
                    const int panel = t >> 1;
#pragma unroll
                    for (int nu = 0; nu < NTiles / 2; ++nu) {
                        const int row = n_block + nu * 16 + (lane & 15);
                        const int col = (t & 1) * 32 + (lane >> 4) * 8;
                        const int lds_index = k_lds_elem_index(row, col, panel);
                        b_reg[t * NTiles + half * (NTiles / 2) + nu] =
                            *reinterpret_cast<const uint32x4_t*>(k_lds[panel] + lds_index);
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            }

            k_ready = true;
        }
        const int w_addr0 = (lane & 15) * 4;
        const int w_addr1 = ((lane & 15) + 16) * 4;
        floatx4 zero_c = {0.f, 0.f, 0.f, 0.f};
        // Keep one physical zero quartet live across all heads.
        asm volatile("" : "+v"(zero_c));

        const int valid_m = MTail ? min(BM, num_q_tokens - tile_m) : BM;

        floatx4 c_out[MTiles][NTiles];
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu)
                c_out[mu][nu] = {0.f, 0.f, 0.f, 0.f};

        const uint32x4_t w_rsrc = detail::make_buffer_rsrc(
            weights + static_cast<size_t>(tile_m) * num_heads);
        const int w_row_offset = detail::weight_voff_lane<BM, MTail>(
            lane, num_heads, 0, valid_m);
        // Prime head 0 before the loop. After each head's weight is unpacked,
        // issue the next head's Q and W before the current head's MMAC. The LDS
        // stages are disjoint; wait for current Q reads and pending VMEM writes
        // before the barrier that makes the next stage visible to every wave.
        QHeadIssuer q_issuer;
        q_issuer.init<MTail>(q + static_cast<size_t>(tile_m) * num_heads * BK,
                             num_heads * BK, valid_m, q_lds);
        q_issuer.issue(0, 0);
        float w_raw;
        issue_w_head_soffset(w_raw, w_rsrc, w_row_offset, 0);
        detail::wait_vmcnt0_dep(w_raw);
        asm volatile("s_barrier" ::: "memory");

        // Each head's epilogue is deferred into the next head's MMACs. The
        // first deferred epilogue adds relu(0)*0 = +0 to the +0-initialized
        // sums, which leaves them bitwise unchanged; heads still accumulate in
        // ascending order. Reuse one deferred accumulator set to limit
        // register liveness; actual allocation depends on the compiler.
        floatx4 c_prev[MTiles][NTiles];
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu)
                c_prev[mu][nu] = {0.f, 0.f, 0.f, 0.f};
        float w_prev0 = 0.f, w_prev1 = 0.f;

        // Q remains BF16 throughout the head loop and MMAC schedule.
        auto compute_head = [&](auto prefetch_tag, int head, int stage) {
            constexpr bool prefetch = decltype(prefetch_tag)::value;
            float w0, w1;
            // Independent gathers for the two M16 rows.
            w0 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr0, __float_as_int(w_raw)));
            w1 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr1, __float_as_int(w_raw)));
            // Issue current-head DS reads before preparing the next head.
            uint32x4_t first_a[2];
#pragma unroll
            for (int mu = 0; mu < 2; ++mu)
                first_a[mu] = ds_read_q_step(q_lds[stage], mu, 0);
            __builtin_amdgcn_sched_barrier(0);
            float next_w_raw;
            if constexpr (prefetch) {
                q_issuer.issue(stage ^ 1, head + 1);
                issue_w_head_soffset(next_w_raw, w_rsrc, w_row_offset, head + 1);
            }
            floatx4 c_head[MTiles][NTiles];
            bf16_mmac_head_interleaved(q_lds[stage], b_reg, c_head, zero_c, first_a,
                                       [&] { accum_relu_paired(c_out, c_prev, w_prev0, w_prev1); });
#pragma unroll
            for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
                for (int nu = 0; nu < NTiles; ++nu)
                    c_prev[mu][nu] = c_head[mu][nu];
            w_prev0 = w0;
            w_prev1 = w1;
            if constexpr (prefetch) {
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                detail::wait_vmcnt0_dep(next_w_raw);
                asm volatile("s_barrier" ::: "memory");
                w_raw = next_w_raw;
            }
        };
        int head = 0;
        for (; head + 2 < num_heads; head += 2) {
            compute_head(std::true_type{}, head, 0);
            compute_head(std::true_type{}, head + 1, 1);
        }
        if (head + 1 < num_heads)
            compute_head(std::true_type{}, head, 0);
        compute_head(std::false_type{}, num_heads - 1, (num_heads - 1) & 1);
        accum_relu_paired(c_out, c_prev, w_prev0, w_prev1);

        // The output has local columns, but K staging used absolute K tiles so
        // all 32 Q rows may safely share one K panel even when their ks differ.
        // The fill pass initializes every column that this kernel leaves unwritten.
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu) {
            const int row = tile_m + mu * 16 + (lane % 16);
            if (row >= num_q_tokens) continue;
            const int start = ks[row];
            const int end = ke[row];
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu) {
                const floatx4 scores = detail::pack_c_contig4(c_out[mu][nu], pack_plan);
                const int abs_col = tile_n + (nu / (NTiles / 2)) * Tile32x128::KHalfN +
                                    n_block + (nu % (NTiles / 2)) * 16 + (lane / 16) * 4;
                const int local_col = abs_col - start;
                if (abs_col >= start && abs_col + 3 < end && local_col + 3 < out_width &&
                    (local_col & 3) == 0) {
                    *reinterpret_cast<floatx4*>(out + static_cast<size_t>(row) * out_width +
                                                 local_col) = scores;
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = abs_col + j;
                        const int local = col - start;
                        if (col >= start && col < end && local >= 0 && local < out_width)
                            out[static_cast<size_t>(row) * out_width + local] = scores[j];
                    }
                }
            }
        }
        // The next Q tile can overwrite stage 0, regardless of
        // the last head's parity. Finish every wave's Q/epilogue DS reads.
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
#else
    // Even-wrap dwordx4 direct-to-LDS is also architecture-specific.
    // The host rejects unsupported devices; do not emit those instructions
    // into Lightop's gfx928 (or older) code objects.
    __builtin_trap();
#endif
}

// The dense kernel writes row r's local column j exactly when the absolute
// key ks[r]+j lies in [max(ks[r],0), min(ke[r], written_end)), where
// written_end is the end of the last K tile. Fill every other column with
// -inf so the output does not need a full -inf initialization.
__device__ __forceinline__ void fill_unwritten_logits_row(
    float* __restrict__ out, const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke, int out_width, int64_t written_end) {
    const int row = blockIdx.x;
    const int64_t start = ks[row];
    const int64_t end = ke[row] < written_end ? ke[row] : written_end;
    const int64_t head = -start;
    const int head_end = static_cast<int>(head < 0 ? 0 : head > out_width ? out_width : head);
    const int64_t tail = end - start;
    const int tail_begin = static_cast<int>(
        tail < head_end ? head_end : tail > out_width ? out_width : tail);
    float* dst = out + static_cast<int64_t>(row) * out_width;
    for (int64_t col = threadIdx.x; col < head_end; col += blockDim.x) dst[col] = -INFINITY;
    // out_width is 4-aligned, so every row starts 16-byte aligned.
    const int64_t aligned = (static_cast<int64_t>(tail_begin) + 3) & ~3LL;
    for (int64_t col = static_cast<int64_t>(tail_begin) + threadIdx.x; col < aligned && col < out_width; col += blockDim.x)
        dst[col] = -INFINITY;
    for (int64_t col = aligned + threadIdx.x * 4; col < out_width; col += blockDim.x * 4)
        *reinterpret_cast<floatx4*>(dst + col) = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
}

__global__ __launch_bounds__(256) void fill_unwritten_logits_kernel(
    float* __restrict__ out, const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke, int out_width, int64_t written_end) {
    fill_unwritten_logits_row(out, ks, ke, out_width, written_end);
}

template <bool MTail, bool NTail>
void launch(const bf16_t* q, const uint8_t* k_payload, const int32_t* k_scale,
            const float* weights, const int32_t* ks, const int32_t* ke,
            float* out,
            int t, int l, int h, int width, int num_cus, hipStream_t stream) {
    const int q_tiles = (t + Tile32x128::M - 1) / Tile32x128::M;
    const int64_t k_tiles = (l + Tile32x128::N - 1) / Tile32x128::N;
    int q_splits = 1;
    while (q_splits < Tile32x128::QSplits &&
           k_tiles * q_splits < static_cast<int64_t>(Tile32x128::TargetCtasPerCU) * num_cus)
        q_splits *= 2;
    q_splits = std::min(q_splits, q_tiles);
    const dim3 grid(static_cast<uint32_t>(k_tiles * q_splits));
    bf16_fp4_persistent128_q16_kernel<MTail, NTail><<<grid, 256, 0, stream>>>(
        q, k_payload, k_scale, weights, ks, ke, out, t, l, h, width, q_splits);
}

// Keep sampled candidate emission separate from the dense logits schedule.
namespace sampled_emit {

// Keep four independent M16xN16 accumulators in flight. For each K32
// fragment, issue the first BF16 MMAC for every dot before its dependent
// second MMAC. This follows m64.cu's independent-dot latency coverage while
// retaining the even-wrap Q stage.
template <int NTiles>
__device__ __forceinline__ void bf16_mmac_head_interleaved(
    bf16_t q_lds[][Tile32x128::M * Tile32x128::PanelK],
    const uint32x4_t* b_reg, floatx4 (&dot)[2][NTiles], int wave,
    floatx4 zero_c, const uint32x4_t (&first_a)[2]) {
    uint32x4_t a_reg[2][2];
    a_reg[0][0] = first_a[0];
    a_reg[0][1] = first_a[1];
#pragma unroll
    for (int frag = 1; frag < 4; ++frag) {
        const int stage = frag & 1;
        const int panel = frag >> 1;
        const int k_base = (frag & 1) * 32;
#pragma unroll
        for (int mu = 0; mu < 2; ++mu) {
            a_reg[stage][mu] =
                detail::even_wrap::ds_read_mmac_tile<
                    bf16_t, Tile32x128::M, Tile32x128::K,
                    Tile32x128::PanelK, Tile32x128::Waves>(
                    q_lds[panel], wave, mu * 16, k_base);
        }
        const int previous = stage ^ 1;
        const int previous_frag = frag - 1;
        asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu) {
                const uint32x4_t bv = b_reg[previous_frag * NTiles + nu];
                const uint32_t b01[2] = {bv[2 * half], bv[2 * half + 1]};
#pragma unroll
                for (int mu = 0; mu < 2; ++mu) {
                    const uint32x4_t av = a_reg[previous][mu];
                    const uint32_t a01[2] = {av[2 * half], av[2 * half + 1]};
                    if (previous_frag == 0 && half == 0)
                        dot[mu][nu] = mmac_bf16_inline(a01, b01, zero_c);
                    else
                        dot[mu][nu] = mmac_bf16_inline(a01, b01, dot[mu][nu]);
                }
            }
        }
        asm volatile("s_setprio 0" ::: "memory");
    }

    asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int nu = 0; nu < NTiles; ++nu) {
            const uint32x4_t bv = b_reg[3 * NTiles + nu];
            const uint32_t b01[2] = {bv[2 * half], bv[2 * half + 1]};
#pragma unroll
            for (int mu = 0; mu < 2; ++mu) {
                const uint32x4_t av = a_reg[1][mu];
                const uint32_t a01[2] = {av[2 * half], av[2 * half + 1]};
                dot[mu][nu] = mmac_bf16_inline(a01, b01, dot[mu][nu]);
            }
        }
    }
    asm volatile("s_setprio 0" ::: "memory");
}

// m64.cu's paired epilogue: expose eight independent max instructions before
// consuming either packet in the weighted sum. The two FP32 lanes share W.
template <int NTiles>
__device__ __forceinline__ void accum_relu_paired(
    floatx4 (&sum)[2][NTiles], const floatx4 (&dot)[2][NTiles], float w0, float w1) {
    const float weights[2] = {w0, w1};
#pragma unroll
    for (int mu = 0; mu < 2; ++mu) {
        const detail::floatx2 weight = {weights[mu], weights[mu]};
#pragma unroll
        for (int nu = 0; nu < NTiles; nu += 2) {
            floatx4 activated0, activated1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                activated0[j] = detail::relu0_f32(dot[mu][nu][j]);
                activated1[j] = detail::relu0_f32(dot[mu][nu + 1][j]);
            }
            floatx4 s0 = sum[mu][nu];
            floatx4 s1 = sum[mu][nu + 1];
            s0.xy = activated0.xy * weight + s0.xy;
            s0.zw = activated0.zw * weight + s0.zw;
            s1.xy = activated1.xy * weight + s1.xy;
            s1.zw = activated1.zw * weight + s1.zw;
            sum[mu][nu] = s0;
            sum[mu][nu + 1] = s1;
        }
    }
}

struct CandidateOutput {
    const float* threshold;
    int* counts;
    uint64_t* packed;
};

template <bool MTail, bool NTail, typename Output>
__global__ __launch_bounds__(256, 1) void bf16_fp4_persistent128_q16_kernel(
    const bf16_t* __restrict__ q, const uint8_t* __restrict__ k_payload,
    const int32_t* __restrict__ k_scale, const float* __restrict__ weights,
    const int32_t* __restrict__ ks, const int32_t* __restrict__ ke,
    Output destination, int num_q_tokens, int num_k_tokens,
    int num_heads, int out_width, int q_splits) {
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr int BM = Tile32x128::M;
    constexpr int NTiles = std::is_same_v<Output, CandidateOutput> ? 4 : Tile32x128::NTilesPerWave;
    constexpr int BN = NTiles * Tile32x128::KHalfN;
    constexpr int BK = Tile32x128::K;
    constexpr int WK = Tile32x128::PanelK;
    constexpr int Waves = Tile32x128::Waves;
    constexpr int MTiles = Tile32x128::MTilesPerWave;

    // K staging ends before Q staging starts: both K halves are already in
    // b_reg, and the final K-read wait/barrier protects this LDS handoff.
    // Overlay the 16 KiB K panels with the 16 KiB double-buffered Q stages.
    // The two Q stages remain disjoint for next-head DirectToLDS prefetch.
    union alignas(1024) SharedLds {
        bf16_t k[2][Tile32x128::KHalfN * WK];
        bf16_t q[2][2][BM * WK];
    };
    static_assert(sizeof(SharedLds) == 2 * Tile32x128::KHalfN * WK * sizeof(bf16_t));
    __shared__ SharedLds shared_lds;
    auto& k_lds = shared_lds.k;
    auto& q_lds = shared_lds.q;
    const int k_tiles = (num_k_tokens + BN - 1) / BN;
    const int tile_n = (blockIdx.x % k_tiles) * BN;
    const int q_shard = blockIdx.x / k_tiles;
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int n_block = wave * 16;

    uint32x4_t b_reg[(BK / 32) * NTiles];
    const uint32x4_t k_rsrc = detail::make_buffer_rsrc(k_payload);

    // Retain all decoded K fragments in VGPRs across the assigned Q tiles.
    bool k_ready = false;
    // Each wave checks the same 32 row predicates, so skip/load decisions
    // agree across the CTA. Keep EXEC complete whenever a WG barrier runs.
    for (int tile_m = q_shard * BM; tile_m < num_q_tokens; tile_m += q_splits * BM) {
        // Every wave votes on the same 32 Q rows before staging this K tile.
        const int probe_row = tile_m + (lane & 31);
        const bool overlap = probe_row < num_q_tokens &&
            tile_n < ke[probe_row] && tile_n + BN > ks[probe_row];
        if (__ballot(overlap) == 0) continue;

        // Do not decode K for CTAs whose assigned Q tiles are all masked.
        if (!k_ready) {
#pragma unroll
            for (int half = 0; half < BN / Tile32x128::KHalfN; ++half) {
                stage_k_half_tile<NTail>(k_lds, k_scale,
                                         tile_n + half * Tile32x128::KHalfN,
                                         num_k_tokens, k_rsrc);
#pragma unroll
                for (int panel = 0; panel < BK / WK; ++panel) {
#pragma unroll
                    for (int ku = 0; ku < WK / 32; ++ku) {
                        const int frag = panel * (WK / 32) + ku;
                        const int row = n_block + (lane & 15);
                        const int col = ku * 32 + (lane >> 4) * 8;
                        const int lds_index = k_lds_elem_index(row, col, panel);
                        b_reg[frag * NTiles + half] =
                            *reinterpret_cast<const uint32x4_t*>(k_lds[panel] + lds_index);
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            }

            k_ready = true;
        }
        const int w_addr0 = (lane & 15) * 4;
        const int w_addr1 = ((lane & 15) + 16) * 4;
        floatx4 zero_c = {0.f, 0.f, 0.f, 0.f};
        // Keep one physical zero quartet live across all heads.
        asm volatile("" : "+v"(zero_c));

        const int valid_m = MTail ? min(BM, num_q_tokens - tile_m) : BM;

        floatx4 c_out[MTiles][NTiles];
#pragma unroll
        for (int mu = 0; mu < MTiles; ++mu)
#pragma unroll
            for (int nu = 0; nu < NTiles; ++nu)
                c_out[mu][nu] = {0.f, 0.f, 0.f, 0.f};

        const uint32x4_t w_rsrc = detail::make_buffer_rsrc(
            weights + static_cast<size_t>(tile_m) * num_heads);
        const int w_row_offset = detail::weight_voff_lane<BM, MTail>(
            lane, num_heads, 0, valid_m);
        // Prime head 0 before the loop. After each head's weight is unpacked,
        // issue the next head's Q and W before the current head's MMAC. The LDS
        // stages are disjoint; wait for current Q reads and pending VMEM writes
        // before the barrier that makes the next stage visible to every wave.
        bf16_t* q_tile = const_cast<bf16_t*>(
            q + static_cast<size_t>(tile_m) * num_heads * BK);
        detail::issue_q_head<bf16_t, BM, BK, WK, Waves, MTail>(
            q_lds[0], q_tile, num_heads * BK, 0, valid_m);
        float w_raw;
        issue_w_head_soffset(w_raw, w_rsrc, w_row_offset, 0);
        detail::wait_vmcnt0_dep(w_raw);
        asm volatile("s_barrier" ::: "memory");

        // Q remains BF16 throughout the head loop and MMAC schedule.
        auto compute_head = [&](auto prefetch_tag, int head, int stage) {
            constexpr bool prefetch = decltype(prefetch_tag)::value;
            float w0, w1;
            // Independent gathers for the two M16 rows.
            w0 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr0, __float_as_int(w_raw)));
            w1 = __int_as_float(__builtin_amdgcn_ds_bpermute(
                w_addr1, __float_as_int(w_raw)));
            // Issue current-head DS reads before preparing the next head.
            uint32x4_t first_a[2];
#pragma unroll
            for (int mu = 0; mu < 2; ++mu)
                first_a[mu] = detail::even_wrap::ds_read_mmac_tile<
                    bf16_t, BM, BK, WK, Waves>(
                    q_lds[stage][0], wave, mu * 16, 0);
            __builtin_amdgcn_sched_barrier(0);
            float next_w_raw;
            if constexpr (prefetch) {
                detail::issue_q_head<bf16_t, BM, BK, WK, Waves, MTail>(
                    q_lds[stage ^ 1], q_tile, num_heads * BK, head + 1,
                    valid_m);
                issue_w_head_soffset(next_w_raw, w_rsrc, w_row_offset, head + 1);
            }
            floatx4 c_head[MTiles][NTiles];
            bf16_mmac_head_interleaved(q_lds[stage], b_reg, c_head, wave, zero_c, first_a);
            accum_relu_paired(c_out, c_head, w0, w1);
            if constexpr (prefetch) {
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                detail::wait_vmcnt0_dep(next_w_raw);
                asm volatile("s_barrier" ::: "memory");
                w_raw = next_w_raw;
            }
        };
        int head = 0;
        for (; head + 2 < num_heads; head += 2) {
            compute_head(std::true_type{}, head, 0);
            compute_head(std::true_type{}, head + 1, 1);
        }
        if (head + 1 < num_heads)
            compute_head(std::true_type{}, head, 0);
        compute_head(std::false_type{}, num_heads - 1, (num_heads - 1) & 1);

        // The output has local columns, but K staging used absolute K tiles so
        // all 32 Q rows may safely share one K panel even when their ks differ.
        // The host initializes invalid columns to -inf; only valid values are stored.
        auto store_tile = [&](auto full_tag) {
            constexpr bool full = decltype(full_tag)::value;
#pragma unroll
            for (int mu = 0; mu < MTiles; ++mu) {
                const int row = tile_m + mu * 16 + (lane % 16);
                if (!full && row >= num_q_tokens) continue;
                const int start = ks[row];
                const int end = ke[row];
#pragma unroll
                for (int nu = 0; nu < NTiles; ++nu) {
                    if constexpr (std::is_same_v<Output, CandidateOutput>) {
                        const floatx4 scores = c_out[mu][nu];
                        const int abs_col = tile_n + nu * Tile32x128::KHalfN + n_block + (lane / 16);
                        const int local_col = abs_col - start;
                        bool keep[4];
                        int kept = 0;
                        for (int j = 0; j < 4; ++j) {
                            const bool valid =
                                full || (abs_col + 4 * j >= start && abs_col + 4 * j < end && local_col + 4 * j < out_width);
                            const float value = scores[j];
                            if (valid && !isfinite(value))
                                atomicOr(destination.counts + row, 1 << 29);
                            keep[j] = valid && value >= destination.threshold[row];
                            kept += static_cast<int>(keep[j]);
                        }
                        if (kept) {
                            int slot = atomicAdd(destination.counts + row, kept);
                            for (int j = 0; j < 4; ++j) {
                                if (!keep[j])
                                    continue;
                                if (slot < 2048) {
                                    const uint32_t bits = __float_as_uint(scores[j]);
                                    const uint32_t key =
                                        bits & 0x80000000u ? ~bits : bits | 0x80000000u;
                                    destination.packed[static_cast<size_t>(row) * 2048 + slot] =
                                        (static_cast<uint64_t>(key) << 32) |
                                        ~static_cast<uint32_t>(abs_col + 4 * j);
                                }
                                ++slot;
                            }
                        }
                    } else {
                        const floatx4 scores = detail::pack_c_contig4(c_out[mu][nu], lane);
                        const int abs_col = tile_n + nu * Tile32x128::KHalfN + n_block + (lane / 16) * 4;
                        const int local_col = abs_col - start;
                        if (abs_col >= start && abs_col + 3 < end && local_col + 3 < out_width &&
                            (local_col & 3) == 0) {
                            *reinterpret_cast<floatx4*>(destination + static_cast<size_t>(row) * out_width +
                                                         local_col) = scores;
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int col = abs_col + j;
                                const int local = col - start;
                                if (col >= start && col < end && local >= 0 && local < out_width)
                                    destination[static_cast<size_t>(row) * out_width + local] = scores[j];
                            }
                        }
                    }
                }
            }
        };
        if constexpr (std::is_same_v<Output, CandidateOutput>) {
            const bool visible = probe_row < num_q_tokens && tile_n >= ks[probe_row] &&
                tile_n + BN <= ke[probe_row] && tile_n + BN - ks[probe_row] <= out_width;
            if (__ballot(visible) == ~0ull)
                store_tile(std::true_type{});
            else
                store_tile(std::false_type{});
        } else {
            store_tile(std::false_type{});
        }
        // The next Q tile can overwrite stage 0, regardless of
        // the last head's parity. Finish every wave's Q/epilogue DS reads.
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
#else
    // Even-wrap dwordx4 direct-to-LDS is also architecture-specific.
    // The host rejects unsupported devices; do not emit those instructions
    // into Lightop's gfx928 (or older) code objects.
    __builtin_trap();
#endif
}

template <bool MTail, bool NTail, typename Output>
void launch(const bf16_t* q, const uint8_t* k_payload, const int32_t* k_scale,
            const float* weights, const int32_t* ks, const int32_t* ke,
            Output out,
            int t, int l, int h, int width, hipStream_t stream) {
    const int q_tiles = (t + Tile32x128::M - 1) / Tile32x128::M;
    const int q_splits = std::min(Tile32x128::QSplits, q_tiles);
    constexpr int tile_n = std::is_same_v<Output, CandidateOutput> ? 256 : Tile32x128::N;
    const dim3 grid(((l + tile_n - 1) / tile_n) * q_splits);
    bf16_fp4_persistent128_q16_kernel<MTail, NTail><<<grid, 256, 0, stream>>>(
        q, k_payload, k_scale, weights, ks, ke, out, t, l, h, width, q_splits);
}

__global__ void finalize_sampled_top512(const uint64_t *packed, const int *counts, int *ids,
                                      bool* retry_mask, const int* starts, const int* ends,
                                      int k_rows, int width) {
    using Sort = hipcub::BlockRadixSort<uint64_t, 256, 8>;
    __shared__ typename Sort::TempStorage storage;
    const int row = blockIdx.x;
    const int count = counts[row];
    const bool rejected = count < 512 || count > 2048;
    if (retry_mask) {
        const int start = starts[row], end = ends[row];
        const int64_t length = static_cast<int64_t>(end) - start;
        const bool take_all = rejected && start >= 0 && end <= k_rows &&
                              length >= 0 && length <= 512 && length <= width;
        if (threadIdx.x == 0) retry_mask[row] = rejected && !take_all;
        if (take_all) {
            for (int col = threadIdx.x; col < 512; col += blockDim.x)
                ids[row * 512 + col] = col < length ? start + col : -1;
            return;
        }
    }
    if (rejected) {
        ids[row * 512 + threadIdx.x] = -1;
        ids[row * 512 + 256 + threadIdx.x] = -1;
        return;
    }
    uint64_t keys[8];
    for (int i = 0; i < 8; ++i) {
        int col = i * 256 + threadIdx.x;
        keys[i] = col < count ? packed[static_cast<size_t>(row) * 2048 + col] : 0;
    }
    Sort(storage).SortDescendingBlockedToStriped(keys);
    ids[row * 512 + threadIdx.x] = static_cast<int>(~static_cast<uint32_t>(keys[0]));
    ids[row * 512 + 256 + threadIdx.x] = static_cast<int>(~static_cast<uint32_t>(keys[1]));
}

}  // namespace sampled_emit

using bf16x4 = short __attribute__((ext_vector_type(4)));

// Same normal-scale exponent adjustment as paged_mqa_logits_fp4::decode_fp4x4.
// Keep the existing decoder for subnormal, overflow and UE8M0=255 behavior.
__device__ __forceinline__ bf16x4 decode_candidate_fp4x4(unsigned packed, unsigned scale) {
    bf16x4 result;
    if (scale >= 2 && scale <= 252) {
        const int delta = (static_cast<int>(scale) - 127) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned code = (packed >> (j * 4)) & 15u;
            const unsigned mag = code & 7u;
            const unsigned sign = (code & 8u) << 12;
            const int base = mag >= 2 ? 0x3f00 + (mag << 6) : 0x3f00;
            result[j] = sign | (mag == 0 ? 0 : base + delta);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            result[j] = decode_fp4_bf16((packed >> (j * 4)) & 15u, scale);
    }
    return result;
}

// Use the paged FP4 logits wave mapping: one Q row per CTA, sixteen
// candidate keys against sixteen heads per MMAC, with two head tiles.
// Unlike the paged API, K payload/scales are the original dense tensors and
// the FP32 head weights retain their original precision.
__global__ __launch_bounds__(256, 1) void bf16_fp4_candidate_kernel(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_payload,
    const int32_t* __restrict__ k_scale, const float* __restrict__ weights,
    const int32_t* __restrict__ ks, const int32_t* __restrict__ ke,
    const int32_t* __restrict__ candidate_blocks, float* __restrict__ out,
    int num_k_tokens, int num_candidate_blocks, int out_width,
    int64_t candidate_row_stride) {
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr int HeadTiles = 2;
    constexpr int Tile = 16;
    constexpr int TilesPerWave = 4;
    constexpr int TokensPerCTA = 4 * Tile * TilesPerWave;
    const int b = blockIdx.y;
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int row = lane % 16;
    const int group = lane / 16;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * TokensPerCTA +
                          wave * Tile * TilesPerWave;
    const int64_t candidate_count = static_cast<int64_t>(num_candidate_blocks) * 8;
    if (start >= candidate_count) return;

    bf16x4 qr[HeadTiles][8];
    float head_weights[32];
#pragma unroll
    for (int head = 0; head < 32; ++head)
        head_weights[head] = weights[static_cast<int64_t>(b) * 32 + head];
#pragma unroll
    for (int h = 0; h < HeadTiles; ++h) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const auto* src = q + static_cast<int64_t>(b) * 32 * 128 +
                              (h * 16 + row) * 128 + (k / 2) * 32 +
                              group * 8 + (k % 2) * 4;
            // Preserve the dense API's four-byte alignment contract.
            qr[h][k] = {static_cast<short>(src[0]), static_cast<short>(src[1]),
                        static_cast<short>(src[2]), static_cast<short>(src[3])};
        }
    }

#pragma unroll
    for (int tile = 0; tile < TilesPerWave; ++tile) {
        const int64_t pos = start + tile * Tile + row;
        const int32_t bid = pos < candidate_count
            ? candidate_blocks[static_cast<int64_t>(b) * candidate_row_stride + pos / 8]
            : -1;
        // Check the ID before multiplication, and form absolute K addresses
        // in int64 so padded or malformed IDs never cause a payload read.
        const bool block_valid = bid >= 0 &&
                                 static_cast<int64_t>(bid) < (out_width + 7LL) / 8;
        const int64_t local = block_valid ? static_cast<int64_t>(bid) * 8 + (pos & 7) : -1;
        const int64_t abs = static_cast<int64_t>(ks[b]) + local;
        const bool valid = block_valid && local < out_width && abs >= 0 &&
                           abs < ke[b] && abs < num_k_tokens;
        if (__ballot(valid) == 0) continue;

        uint16_t packed[8];
        const uint32_t sf = valid ? static_cast<uint32_t>(k_scale[abs]) : 0x7f7f7f7fu;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            packed[k] = valid ? *reinterpret_cast<const uint16_t*>(
                k_payload + abs * 64 + (k / 2) * 16 +
                group * 4 + (k % 2) * 2) : 0;

        floatx4 acc[HeadTiles] = {};
        // Match the dense K32 fragment's two MMAC halves, including the
        // partial-sum order when extreme scales overflow FP32.
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned scale = (sf >> ((k / 2) * 8)) & 255u;
            const bf16x4 kr = decode_candidate_fp4x4(packed[k], scale);
#pragma unroll
            for (int h = 0; h < HeadTiles; ++h) {
#if defined(__gfx938__)
                acc[h] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
                    kr, qr[h][k], acc[h], false, false);
#else
                acc[h] = __builtin_amdgcn_mmac_f32_16x16x16bf16(kr, qr[h][k], acc[h]);
#endif
            }
        }

        // Match the dense head loop's ascending FP32 weighted accumulation,
        // rather than the paged kernel's tree reduction. All lanes execute
        // the shuffles; each group computes the same score for its key row.
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < HeadTiles; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int head_group = 0; head_group < 4; ++head_group) {
                    const int source_lane = row + head_group * 16;
                    const float dot = __shfl(acc[h][j], source_lane, 64);
                    const float weight = head_weights[h * 16 + j * 4 + head_group];
                    sum = fmaf(detail::relu0_f32(dot), weight, sum);
                }
            }
        }
        if (lane < 16 && valid)
            out[static_cast<int64_t>(b) * out_width + local] = sum;
    }
#else
    __builtin_trap();
#endif
}

}  // namespace

torch::Tensor fp8_fp4_mqa_logits(
    const std::tuple<torch::Tensor, std::optional<torch::Tensor>>& q,
    const std::tuple<torch::Tensor, torch::Tensor>& kv,
    const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
    const torch::Tensor& cu_seq_len_k_end, bool clean_logits,
    int64_t max_seqlen_k,
    const std::optional<std::vector<torch::Tensor>>& candidate_blocks,
    const std::optional<std::vector<int64_t>>& candidate_query_lens) {
    const auto& q_data = std::get<0>(q);
    const auto& q_scale = std::get<1>(q);
    const auto& k_data = std::get<0>(kv);
    const auto& k_scale = std::get<1>(kv);
    const auto& ks = cu_seq_len_k_start;
    const auto& ke = cu_seq_len_k_end;

    TORCH_CHECK(q_data.scalar_type() == at::kBFloat16 && !q_scale.has_value(),
                "fp8_fp4_mqa_logits: only (BF16 Q, None) is implemented; FP4 Q and FP8 Q are unsupported");
    TORCH_CHECK(q_data.is_cuda() && q_data.dim() == 3 && q_data.size(2) == 128 &&
                q_data.is_contiguous(), "q must be contiguous BF16 [T,H,128] on HIP");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q_data.data_ptr()) % 4 == 0,
                "q data pointer must be 4-byte aligned for buffer_load_dwordx4");
    const int64_t t = q_data.size(0), h = q_data.size(1);
    TORCH_CHECK(h > 0 && h <= INT_MAX / 256,
                "head count must be positive and fit BF16 Q buffer offset limits");
    TORCH_CHECK(k_data.is_cuda() && k_data.device() == q_data.device() &&
                k_data.scalar_type() == at::kChar && k_data.dim() == 2 &&
                k_data.size(1) == 64 && k_data.is_contiguous(),
                "K must be contiguous packed E2M1 FP4 int8 [L,64]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(k_data.data_ptr()) % 4 == 0,
                "K data pointer must be 4-byte aligned for buffer_load_dwordx4");
    const int64_t l = k_data.size(0);
    TORCH_CHECK(k_scale.is_cuda() && k_scale.device() == q_data.device() &&
                k_scale.scalar_type() == at::kInt && k_scale.dim() == 1 &&
                k_scale.size(0) == l && k_scale.is_contiguous(),
                "K scale must be packed UE8M0 int32 [L]");
    TORCH_CHECK(weights.is_cuda() && weights.device() == q_data.device() &&
                weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                weights.size(0) == t && weights.size(1) == h &&
                weights.is_contiguous(), "weights must be contiguous FP32 [T,H]");
    TORCH_CHECK(ks.is_cuda() && ke.is_cuda() && ks.device() == q_data.device() &&
                ke.device() == q_data.device() && ks.scalar_type() == at::kInt &&
                ke.scalar_type() == at::kInt && ks.dim() == 1 && ke.dim() == 1 &&
                ks.size(0) == t && ke.size(0) == t && ks.is_contiguous() &&
                ke.is_contiguous(), "ks/ke must be contiguous int32 [T]");
    TORCH_CHECK(!clean_logits, "clean_logits=True is unsupported for compressed logits");
    TORCH_CHECK(max_seqlen_k > 0 && max_seqlen_k % 4 == 0 &&
                max_seqlen_k <= INT_MAX, "max_seqlen_k must be positive, 4-aligned and int32-sized");
    TORCH_CHECK(l <= INT_MAX / 64 && t <= INT_MAX / (h * 256),
                "shape exceeds buffer offset limits");
    TORCH_CHECK(candidate_blocks.has_value() == candidate_query_lens.has_value(),
                "candidate_blocks and candidate_query_lens must be supplied together");
    if (candidate_blocks.has_value()) {
        TORCH_CHECK(h == 32, "candidate blocks require H=32");
        TORCH_CHECK(candidate_blocks->size() == candidate_query_lens->size(),
                    "candidate block tensors and query lengths must have the same count");
        int64_t query_offset = 0;
        for (size_t i = 0; i < candidate_blocks->size(); ++i) {
            const auto& blocks = (*candidate_blocks)[i];
            const int64_t rows = (*candidate_query_lens)[i];
            TORCH_CHECK(rows >= 0 && rows <= 65535 && rows <= t - query_offset,
                        "candidate query lengths must be nonnegative, fit grid.y and sum to T");
            TORCH_CHECK(blocks.is_cuda() && blocks.device() == q_data.device() &&
                        blocks.scalar_type() == at::kInt && blocks.dim() == 2 &&
                        blocks.size(0) == rows && blocks.stride(1) == 1 &&
                        blocks.stride(0) >= blocks.size(1) && blocks.size(1) <= INT_MAX / 8,
                        "candidate blocks must be row-padded int32 [query_len,blocks] on Q's device with last stride 1");
            query_offset += rows;
        }
        TORCH_CHECK(query_offset == t, "candidate query lengths must sum to T");
    }

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q_data.device());
    hipDeviceProp_t properties{};
    int device = 0;
    TORCH_CHECK(hipGetDevice(&device) == hipSuccess &&
                hipGetDeviceProperties(&properties, device) == hipSuccess,
                "cannot query HIP device");
    const std::string arch(properties.gcnArchName);
    TORCH_CHECK(arch.rfind("gfx936", 0) == 0 || arch.rfind("gfx938", 0) == 0,
                "fp8_fp4_mqa_logits requires gfx936 or gfx938, got ", arch);

    // Dense compute and the partial fill jointly write every output element.
    // Candidate and empty-K requests retain their full -inf initialization.
    const bool dense_writes_all = !candidate_blocks.has_value() && t > 0 && l > 0;
    auto out = dense_writes_all
        ? torch::empty({t, max_seqlen_k}, q_data.options().dtype(at::kFloat))
        : torch::full({t, max_seqlen_k}, -INFINITY, q_data.options().dtype(at::kFloat));
    if (t == 0 || l == 0) return out;
    const auto stream = at::hip::getCurrentHIPStream();
    const auto* q_ptr = reinterpret_cast<const bf16_t*>(q_data.data_ptr());
    const auto* k_ptr = reinterpret_cast<const uint8_t*>(k_data.data_ptr());
    const auto* sf_ptr = k_scale.data_ptr<int32_t>();
    const auto* w_ptr = weights.data_ptr<float>();
    const auto* ks_ptr = ks.data_ptr<int32_t>();
    const auto* ke_ptr = ke.data_ptr<int32_t>();
    auto* out_ptr = out.data_ptr<float>();

    if (candidate_blocks.has_value()) {
        int64_t query_offset = 0;
        for (size_t i = 0; i < candidate_blocks->size(); ++i) {
            const auto& blocks = (*candidate_blocks)[i];
            const int64_t rows = (*candidate_query_lens)[i];
            const int64_t count = blocks.size(1);
            if (rows > 0 && count > 0) {
                const dim3 grid((count * 8 + 255) / 256, rows);
                bf16_fp4_candidate_kernel<<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(q_ptr) + query_offset * 32 * 128,
                    k_ptr, sf_ptr, w_ptr + query_offset * 32,
                    ks_ptr + query_offset, ke_ptr + query_offset,
                    blocks.data_ptr<int32_t>(), out_ptr + query_offset * max_seqlen_k,
                    l, count, max_seqlen_k, blocks.stride(0));
                TORCH_CHECK(hipGetLastError() == hipSuccess,
                            "BF16/FP4 candidate MQA kernel launch failed");
            }
            query_offset += rows;
        }
        return out;
    }

    const int64_t written_end = ((l + Tile32x128::N - 1) / Tile32x128::N) * Tile32x128::N;
    fill_unwritten_logits_kernel<<<t, 256, 0, stream>>>(
        out_ptr, ks_ptr, ke_ptr, max_seqlen_k, written_end);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "MQA logits -inf fill launch failed");
    const bool mtail = t % Tile32x128::M != 0;
    const bool ntail = l % Tile32x128::N != 0;
    if (mtail && ntail)
        launch<true, true>(q_ptr, k_ptr, sf_ptr, w_ptr, ks_ptr, ke_ptr,
                           out_ptr, t, l, h, max_seqlen_k, properties.multiProcessorCount, stream);
    else if (mtail)
        launch<true, false>(q_ptr, k_ptr, sf_ptr, w_ptr, ks_ptr, ke_ptr,
                            out_ptr, t, l, h, max_seqlen_k, properties.multiProcessorCount, stream);
    else if (ntail)
        launch<false, true>(q_ptr, k_ptr, sf_ptr, w_ptr, ks_ptr, ke_ptr,
                            out_ptr, t, l, h, max_seqlen_k, properties.multiProcessorCount, stream);
    else
        launch<false, false>(q_ptr, k_ptr, sf_ptr, w_ptr, ks_ptr, ke_ptr,
                             out_ptr, t, l, h, max_seqlen_k, properties.multiProcessorCount, stream);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "BF16/FP4 MQA kernel launch failed");
    return out;
}

std::tuple<at::Tensor, at::Tensor> fp4_mqa_emit_top512(const at::Tensor &q, const at::Tensor &k,
                                                       const at::Tensor &s, const at::Tensor &w,
                                                       const at::Tensor &ks, const at::Tensor &ke,
                                                       const at::Tensor &threshold, int64_t width,
                                                       const std::optional<at::Tensor>& retry_mask) {
    const int64_t t = q.size(0), l = k.size(0);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 &&
                q.size(1) == 32 && q.size(2) == 128);
    TORCH_CHECK(k.scalar_type() == at::kChar && k.dim() == 2 && k.size(1) == 64 && l > 0 &&
                l <= 2097152);
    TORCH_CHECK(s.scalar_type() == at::kInt && s.numel() == l);
    TORCH_CHECK(w.scalar_type() == at::kFloat && w.dim() == 2 && w.size(0) == t && w.size(1) == 32);
    TORCH_CHECK(ks.scalar_type() == at::kInt && ke.scalar_type() == at::kInt &&
                threshold.scalar_type() == at::kFloat);
    TORCH_CHECK(ks.numel() == t && ke.numel() == t && threshold.numel() == t && t > 0 &&
                t <= 8192 && width > 0 && width % 4 == 0 && width <= l + 3);
    for (const auto &tensor : {q, k, s, w, ks, ke, threshold}) {
        TORCH_CHECK(tensor.device() == q.device() && tensor.is_contiguous(),
                    "sampled MQA requires contiguous tensors on the query device");
    }
    TORCH_CHECK(s.dim() == 1 && ks.dim() == 1 && ke.dim() == 1 && threshold.dim() == 1);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 4 == 0 &&
                reinterpret_cast<uintptr_t>(k.data_ptr()) % 4 == 0);
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());
    hipDeviceProp_t properties{};
    int device = 0;
    TORCH_CHECK(hipGetDevice(&device) == hipSuccess &&
                hipGetDeviceProperties(&properties, device) == hipSuccess);
    const std::string arch(properties.gcnArchName);
    TORCH_CHECK(arch.rfind("gfx936", 0) == 0 || arch.rfind("gfx938", 0) == 0);
    if (retry_mask.has_value()) {
        const auto& mask = *retry_mask;
        TORCH_CHECK(mask.device() == q.device() && mask.scalar_type() == at::kBool &&
                    mask.dim() == 1 && mask.numel() == t && mask.is_contiguous(),
                    "retry_mask must be a contiguous bool vector on the query device");
        for (const auto& input : {q, k, s, w, ks, ke, threshold})
            at::assert_no_overlap(mask, input);
    }
    auto counts = at::zeros({t}, ks.options());
    auto packed = at::empty({t, 2048}, ks.options().dtype(at::kLong));
    auto ids = at::empty({t, 512}, ks.options());
    auto stream = at::hip::getCurrentHIPStream();
    auto run = [&](auto m, auto n) {
        sampled_emit::launch<decltype(m)::value, decltype(n)::value>(
            reinterpret_cast<const bf16_t *>(q.data_ptr()),
            reinterpret_cast<const uint8_t *>(k.data_ptr()), s.data_ptr<int>(), w.data_ptr<float>(),
            ks.data_ptr<int>(), ke.data_ptr<int>(),
            sampled_emit::CandidateOutput{threshold.data_ptr<float>(), counts.data_ptr<int>(),
                            reinterpret_cast<uint64_t *>(packed.data_ptr())},
            t, l, 32, width, stream);
    };
    if (t % 32 && l % 256)
        run(std::true_type{}, std::true_type{});
    else if (t % 32)
        run(std::true_type{}, std::false_type{});
    else if (l % 256)
        run(std::false_type{}, std::true_type{});
    else
        run(std::false_type{}, std::false_type{});
    TORCH_CHECK(hipGetLastError() == hipSuccess);
    sampled_emit::finalize_sampled_top512<<<t, 256, 0, stream>>>(
        reinterpret_cast<const uint64_t *>(packed.data_ptr()), counts.data_ptr<int>(),
        ids.data_ptr<int>(), retry_mask ? retry_mask->data_ptr<bool>() : nullptr,
        ks.data_ptr<int>(), ke.data_ptr<int>(), l, width);
    TORCH_CHECK(hipGetLastError() == hipSuccess);
    return {ids, counts};
}

}  // namespace lightop::fp4_mqa
