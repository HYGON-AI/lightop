// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Paged MXFP4 MQA logits for the DSV4.1 low-ratio indexer, DeepGEMM's
// fp8_fp4_paged_mqa_logits contract on HCU:
//
//   logits[b, t] = sum_h w[b, h] * relu(sum_c q[b, h, c] * k[slot(b, t), c])
//   slot(b, t)   = block_table[b, t / TB] * TB + t % TB
//
// q is E2M1 [B, H, 64 bytes] with per-32 UE8M0 scales packed in an int32 per
// head, k is the fused index-K pool page [64 x 64 payload bytes][64 x 4 scale
// bytes] with an arbitrary page stride. TB = 64 walks the dense block table of
// the index pool; TB = 8 walks a candidate block table (pool slot / 8 per
// entry), which makes the same kernel DeepGEMM's sparse variant.
//
// Numerics: every per-32 block scale is folded into its operand exactly, all
// 128 products of a head enter one FP32 accumulator, and relu, the head weight
// and the head reduction stay in FP32 (DeepGEMM's block-scaled MMA contract).
//
// gfx946 uses scaled compact FP4 MMAC. Each K64 instruction consumes two
// independently scaled K32 groups. Extreme exponents use the BF16 path
// to preserve the operator's legacy decode and subnormal handling.
//
// gfx938 has no FP4 MMAC. E2M1 codes are m * 2^e with e in [-1, 2]; shifting
// the E4M3 exponent field by a per-block delta in [-6, 5] encodes a block's
// value times 2^(scale - pivot) exactly. With one pivot per query row and one
// per KV token, the residual 2^(pq + pk - 254) is common to every term of that
// (row, token) pair and is applied once to the finished logit -- exact, and
// independent of accumulation order. Rows or tiles whose scales span more than
// 11 steps take an exact BF16 MMAC path instead (BF16 holds any E2M1 * 2^s).
//
// BF16 decode on gfx928/936/938 is table driven: per tile, the eight E2M1 magnitudes times
// the lane's block scale become two v_perm byte tables, and each payload byte
// (two codes) costs four v_perm and one or3. Scales outside [2, 252], or a tile
// whose products would leave the FP32 normal range (BF16 MMAC flushes or coarsely
// rounds subnormal results), take an exact per-element path, scaling K up by a
// power of two that is undone on the logit; a quantizer never emits those.
//
// Work split: one CTA = 4 waves = one 256-position split (DeepGEMM's split_kv),
// one wave = 4 tiles of 16 positions. Each lane owns one position and one
// 32-channel scale group, so a tile is a single 16-byte load per lane (the
// whole 1 KB of payload, coalesced) plus one 4-byte scale word; Q, its scales
// and the head weights stay in registers across the CTA's splits. Channels are
// permuted identically in Q and K so each lane's MMAC fragments come from its
// own scale group. Persistent CTAs follow LightOp's schedule metadata; without
// one, a (splits, rows) grid is launched. Positions at or past a row's context
// length are not written (clean_logits = false).
//
// Row pairing (verify): with rows_per_request = n > 1, rows [b n, b n + n) are
// one request's draft tokens, sharing physical pages over their common visible
// prefix. Each row only needs its own visible page-table entries filled. The kernel then walks ROUTES of up to two rows of one request,
// ceil(n / 2) per request, and scores both rows of a route in one KV pass: a
// tile is loaded and decoded once and multiplied into both rows' accumulators.
// The schedule, if any, is planned on the route lengths (the longer row's);
// each row still stops writing at its own length. Pairing needs H <= 32 (two
// rows' Q in VGPRs) and is skipped below kPagedMqaLogitsFp4PairMinRequests.
#include "../multidie_launch.cuh"
#include "hcu_fp4.h"
#include "hcu_mmac.h"
#include "paged_mqa_logits_fp4.h"
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace lightop::deep_gemm {
namespace {
using bf16x4 = short __attribute__((ext_vector_type(4)));
using floatx4 = float __attribute__((ext_vector_type(4)));
using intx2 = int __attribute__((ext_vector_type(2)));
using uintx4 = unsigned __attribute__((ext_vector_type(4)));

constexpr int kSplitKV = 256;
constexpr int kWaves = 4;
constexpr int kTile = 16;
constexpr int kTilesPerWave = kSplitKV / kWaves / kTile;
constexpr int kPageSlots = 64;
constexpr int kPayloadBytes = 64;
constexpr int kFp4PlannerThreads = 256;

#if defined(__gfx946__)
constexpr int kScaleRowsPerWave = 16;  // One 256-byte scale buffer slot.
constexpr int kScaleColumns = 16;

__device__ __forceinline__ floatx4 stage_fp4_scales(
    unsigned* lds, unsigned scale_word, int wave, int lane, floatx4 acc) {
    const unsigned addr = static_cast<unsigned>(reinterpret_cast<uintptr_t>(lds + lane));
    const int scale_row = __builtin_amdgcn_readfirstlane(wave * kScaleRowsPerWave);
    int mmac_m0;
    __builtin_amdgcn_sched_barrier(0);
    // Build the MMAC's M0 selector while the LDS write and DS2BUF are in
    // flight. Preserve both completion waits and both M0 settling delays.
    asm volatile(
        "ds_write_b32 %[addr], %[scales]\n\t"
        "s_lshl_b32 %[mmac_m0], %[row], 16\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_mov_b32 m0, 0\n\t"
        "s_nop 1\n\t"
        "ds_scale_copy_ds2buf %[addr], %[row] op_ctrl0:2\n\t"
        "s_or_b32 %[mmac_m0], %[mmac_m0], %[row]\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_mov_b32 m0, %[mmac_m0]\n\t"
        "s_nop 1"
        : "+v"(acc), [mmac_m0] "=&s"(mmac_m0)
        : [addr] "v"(addr), [scales] "v"(scale_word), [row] "s"(scale_row)
        : "memory", "m0", "scc");
    __builtin_amdgcn_sched_barrier(0);
    // Carry a compiler dependency on the scale upload through Src2. The asm
    // leaves its bits intact, and the builtin reads M0 and the hidden buffer.
    return acc;
}

template <int KRow, int QRow>
__device__ __forceinline__ floatx4 native_tile_dot(intx2 k0, intx2 k1, const intx2 (&q)[2], floatx4 initial) {
    auto dot = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(k0, q[0], initial, false, false, KRow, QRow);
    dot = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(k1, q[1], dot, false, false, KRow + 2, QRow + 2);
    asm volatile("s_nop 3" : "+v"(dot) :: "memory");
    __builtin_amdgcn_sched_barrier(0);
    return dot;
}
#endif

// Maximum persistent CTA counts by device. The planner can leave empty CTA
// ranges for short walks; [ctas + 1, 2] still stores consecutive route/split
// boundaries, including the exclusive sentinel.
struct Fp4DeviceInfo {
    int physical_cus;
    int logical_sms;
    bool reuse_dense_rows;
    bool balance_paired_tiles;
};

Fp4DeviceInfo get_fp4_device_info() {
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    Fp4DeviceInfo info{};
    const std::string arch(prop->gcnArchName);
    const int cus = prop->multiProcessorCount;
    info.physical_cus = cus;
    if (arch.rfind("gfx936", 0) == 0 && cus == 80) {
        // Long gfx936 walks benefit from eight CTAs per CU; the planner
        // retains four for short walks and small unpaired batches.
        info.logical_sms = 640;
        info.reuse_dense_rows = true;
    } else if (arch.rfind("gfx938", 0) == 0 && cus == 64) {
        info.logical_sms = 256;
        info.reuse_dense_rows = true;
    } else if (arch.rfind("gfx938", 0) == 0 && cus == 72) {
        info.logical_sms = 144;
    } else if (arch.rfind("gfx946", 0) == 0 && cus > 0) {
        info.logical_sms = 2 * cus;
        info.balance_paired_tiles = true;
    } else if ((arch.rfind("gfx928", 0) == 0 || arch.rfind("gfx92a", 0) == 0) && cus == 120) {
        info.logical_sms = 240;
    } else {
        TORCH_CHECK(false, "unsupported device config: ", arch,
                    ", CU=", cus);
    }
    return info;
}

struct Fp4RouteLengths {
    int longest;
    int shortest;

    __device__ int split_count() const {
        return (static_cast<int64_t>(longest) + kSplitKV - 1) / kSplitKV;
    }

    __device__ uint64_t tile_work(int splits) const {
        const int64_t cap = static_cast<int64_t>(splits) * (kSplitKV / kTile);
        const int64_t long_tiles = (static_cast<int64_t>(longest) + kTile - 1) / kTile;
        const int64_t short_tiles = (static_cast<int64_t>(shortest) + kTile - 1) / kTile;
        // K is shared. Count one load per KV tile and one score per live row.
        return 2 * min(cap, long_tiles) + min(cap, short_tiles);
    }
};

__device__ __forceinline__ Fp4RouteLengths fp4_route_lengths(
    const int* context_lens, int route, int batch, int rows_per_request,
    bool pair) {
    int first = route;
    int count = 1;
    if (pair) {
        const int per_request = (rows_per_request + 1) / 2;
        const int pair_idx = route % per_request;
        first = (route / per_request) * rows_per_request + 2 * pair_idx;
        count = min(2, rows_per_request - 2 * pair_idx);
    }
    const int first_len = max(context_lens[first], 0);
    const int second_len = count == 2 && first + 1 < batch ? max(context_lens[first + 1], 0) : 0;
    return {max(first_len, second_len), min(first_len, second_len)};
}

__host__ __device__ constexpr bool balance_row_schedule(int ctas, bool pair, int rows, int routes) {
    return ctas == 256 && !pair && rows > 1 && routes <= 64;
}

// One-block FP4 planner.  The legacy planner uses a serial prefix scan and a
// compile-time aligned-batch dispatch table.  This kernel keeps the prefix in
// LDS, performs a work-efficient scan, and binary-searches the scan for each
// persistent CTA start.  The route-length calculation is fused here so paired
// verification does not launch reshape/pad/amax helper kernels on the host.
template<bool Weighted>
__global__ void fp4_paged_logits_metadata(
    const int* context_lens, int batch, int routes, int rows_per_request,
    bool pair, int num_sms, int* schedule_metadata) {
    using Cost = std::conditional_t<Weighted, uint64_t, uint32_t>;
    extern __shared__ uint64_t prefix_storage[];
    auto* prefix = reinterpret_cast<Cost*>(prefix_storage);
    const bool balance = !Weighted && balance_row_schedule(num_sms, pair, rows_per_request, routes);
    const auto route_work = [&](int route) -> Cost {
        const auto lengths = fp4_route_lengths(context_lens, route, batch, rows_per_request, pair);
        const int splits = lengths.split_count();
        if constexpr (Weighted) return lengths.tile_work(splits);
        return splits;
    };
    const int tid = static_cast<int>(threadIdx.x);
    int scan_size = 1;
    while (scan_size < routes) scan_size <<= 1;

    // One wave owns at most 64 route lengths. Its shuffle scan avoids
    // the up/down sweep's repeated CTA barriers for small verification batches.
    if (routes == 1) {
        if (tid == 0) prefix[0] = 0;
        __syncthreads();
    } else if (routes <= 64) {
        if (tid < 64) {
            const Cost value = tid < routes ? route_work(tid) : 0;
            Cost inclusive = value;
#pragma unroll
            for (int offset = 1; offset < 64; offset <<= 1) {
                const Cost previous = __shfl_up(inclusive, offset, 64);
                if (tid >= offset) inclusive += previous;
            }
            const Cost exclusive = inclusive - value;
            if (balance) {
                // A route with more than twice the average work can leave the
                // 192-CTA row-reuse schedule imbalanced. Use the full grid then.
                const uint32_t total = __shfl(inclusive, 63, 64);
                const bool heavy = uint64_t(value) * routes > uint64_t(total) * 2;
                const bool any_heavy = __ballot(heavy) != 0;
                if (tid == 0) prefix[scan_size] = any_heavy;
            }
            if (tid < scan_size) prefix[tid] = exclusive;
        }
        __syncthreads();
    } else {
        for (int i = tid; i < scan_size; i += blockDim.x) {
            prefix[i] = i < routes ? route_work(i) : 0;
        }
        __syncthreads();

        for (int offset = 1; offset < scan_size; offset <<= 1) {
            for (int i = (tid + 1) * (offset << 1) - 1;
                 i < scan_size; i += blockDim.x * (offset << 1))
                prefix[i] += prefix[i - offset];
            __syncthreads();
        }

        if (tid == 0)
            prefix[scan_size - 1] = 0;
        __syncthreads();

        for (int offset = scan_size >> 1; offset > 0; offset >>= 1) {
            for (int i = (tid + 1) * (offset << 1) - 1;
                 i < scan_size; i += blockDim.x * (offset << 1)) {
                const Cost left = prefix[i - offset];
                prefix[i - offset] = prefix[i];
                prefix[i] += left;
            }
            __syncthreads();
        }

    }

    // Read the exclusive prefix at the last real route, then include that
    // route.  This works with or without zero padding to a power of two.
    const Cost total_work = prefix[routes - 1] + route_work(routes - 1);
    // Four CTAs per CU help general long walks on the 64-CU gfx938.
    // Balanced row-reuse walks amortize query preparation over three CTAs per CU.
    // Keep two CTAs per CU for fewer than four splits per CTA, where extra Q loads
    // cost more than the additional parallelism. Unused CTAs get empty ranges.
    const int active_sms = Weighted ? num_sms :
        num_sms == 640 && total_work < 8192 ? 320 :
        num_sms == 256 && total_work < 1024 ? 128 :
        (balance && prefix[scan_size] == 0 ? 192 : num_sms);
    const Cost q = total_work / active_sms;
    const Cost r = total_work % active_sms;
    for (int sm_idx = tid; sm_idx <= num_sms; sm_idx += blockDim.x) {
        const Cost active_idx = min(sm_idx, active_sms);
        const Cost target = active_idx * q + min(active_idx, r);
        int lo = 0, hi = routes;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const Cost end = mid + 1 < routes ? prefix[mid + 1] : total_work;
            if (end <= target)
                lo = mid + 1;
            else
                hi = mid;
        }
        // The final entry is the exclusive sentinel.  When target == total,
        // binary search returns lo == routes; its split offset must be zero,
        // rather than the size of the last route.
        const Cost previous = lo == routes ? total_work : prefix[lo];
        int split = 0;
        if constexpr (Weighted) {
            if (lo < routes) {
                const auto lengths = fp4_route_lengths(context_lens, lo, batch, rows_per_request, pair);
                const int splits = lengths.split_count();
                const Cost within_route = target - previous;
                int lower = 0, upper = splits;
                while (lower + 1 < upper) {
                    const int mid = (lower + upper) >> 1;
                    if (lengths.tile_work(mid) <= within_route)
                        lower = mid;
                    else
                        upper = mid;
                }
                // Snap to the nearest split boundary. Every CTA still sees
                // the same consecutive [route, split] metadata format.
                split = within_route - lengths.tile_work(lower) <=
                        lengths.tile_work(upper) - within_route ? lower : upper;
                if (split == splits) {
                    ++lo;
                    split = 0;
                }
            }
        } else {
            split = static_cast<int>(target - previous);
        }
        schedule_metadata[sm_idx * 2] = lo;
        schedule_metadata[sm_idx * 2 + 1] = split;
    }
}

__device__ __forceinline__ uint16_t to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float from_bf16(uint16_t x) {
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
}
__device__ __forceinline__ float pow2(int e) {  // 2^(e - 127), e in [1, 254]
    return __uint_as_float(static_cast<unsigned>(e) << 23);
}

// Out of the operator's domain, scale 0xFF (NaN in MX) and products past the BF16
// range decode to zero, so no MMAC ever sees inf or NaN and every arch agrees.
__device__ __forceinline__ uint16_t decode_fp4(unsigned code, unsigned scale) {
    const unsigned mag = code & 7u;
    const unsigned sign = (code & 8u) << 12;
    if (mag == 0) return sign;
    if (scale == 255) return 0;
    const unsigned base = mag >= 2 ? 0x3f00u + (mag << 6) : 0x3f00u;
    const int exponent = static_cast<int>(base >> 7) + static_cast<int>(scale) - 127;
    if (exponent >= 255) return 0;
    if (exponent > 0) return sign | (exponent << 7) | (base & 0x7fu);
    // Build the BF16 subnormal in integers: E8M0 scales 0/1 keep the exact
    // round-to-nearest-even bits even where the FP32 path flushes subnormals.
    const unsigned mant = 0x80u | (base & 0x7fu);
    const int shift = static_cast<int>(base >> 7) + static_cast<int>(scale) - 128;
    unsigned frac;
    if (shift >= 0) {
        frac = mant << shift;
    } else {
        const int rshift = -shift;
        const unsigned q = mant >> rshift;
        const unsigned rem = mant & ((1u << rshift) - 1u);
        const unsigned halfway = 1u << (rshift - 1);
        frac = q + (rem > halfway || (rem == halfway && (q & 1u)));
    }
    return sign | (frac & 0x7fu);
}

// Out of line: scales outside [2, 252] never come from a quantizer, and inlining
// this per element would quadruple the kernel's code.
__device__ __attribute__((noinline)) bf16x4 decode_fp4x4_edge(unsigned packed, unsigned scale) {
    bf16x4 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) result[j] = decode_fp4((packed >> (j * 4)) & 15u, scale);
    return result;
}

// Four E2M1 codes (low nibble first) times 2^(scale - 127) as exact BF16.
__device__ __forceinline__ bf16x4 decode_fp4x4(unsigned packed, unsigned scale) {
    bf16x4 result;
    if (scale >= 2 && scale <= 252) {
#if defined(LIGHTOP_GFX946_FP4_CVT)
        result = __builtin_bit_cast(bf16x4, uint2{fp4_pair_to_bf16<0>(packed, scale),
                                                fp4_pair_to_bf16<1>(packed, scale)});
#else
        const int delta = (static_cast<int>(scale) - 127) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned code = (packed >> (j * 4)) & 15u;
            const unsigned mag = code & 7u;
            const unsigned sign = (code & 8u) << 12;
            const int base = mag >= 2 ? 0x3f00 + (mag << 6) : 0x3f00;
            result[j] = sign | (mag == 0 ? 0 : base + delta);
        }
#endif
    } else {
        result = decode_fp4x4_edge(packed, scale);
    }
    return result;
}

#if !defined(LIGHTOP_GFX946_FP4_CVT)
// BF16 of each E2M1 magnitude m times 2^(scale - 127), scale in [2, 252], as
// v_perm tables: byte m of lo/hi is the low/high byte of entry m, entry 0 zero.
struct Bf16Lut {
    unsigned lo0, lo1, hi0, hi1;
};
__device__ __forceinline__ Bf16Lut bf16_lut(int scale) {
    // Every entry stays in (0, 0x8000), so one 32-bit add updates both halves.
    const int d = (scale - 127) * 128;
    const unsigned p0 = 0x3f000000u + (static_cast<unsigned>(d) << 16);  // m = 0, 1
    const unsigned dd = static_cast<unsigned>(d) * 0x10001u;
    const unsigned p1 = 0x3fc03f80u + dd, p2 = 0x40404000u + dd, p3 = 0x40c04080u + dd;
    return {__builtin_amdgcn_perm(p1, p0, 0x06040200u), __builtin_amdgcn_perm(p3, p2, 0x06040200u),
            __builtin_amdgcn_perm(p1, p0, 0x07050301u), __builtin_amdgcn_perm(p3, p2, 0x07050301u)};
}

// The 16 bytes of `packed` (32 E2M1 codes, low nibble first) as eight bf16x4,
// bit for bit what decode_fp4x4 gives for the table's scale. Output dword i
// holds the two codes of input byte i: v_perm selects their magnitudes into
// a table index, and the signs land on bits 15 and 31.
__device__ __forceinline__ void decode_fp4x32(const uintx4& packed, const Bf16Lut& lut, bf16x4 (&out)[8]) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const unsigned x = packed[w];
        const unsigned lm = x & 0x07070707u, hm = (x >> 4) & 0x07070707u;
        const unsigned ls = (x << 4) & 0x80808080u, hs = x & 0x80808080u;
        unsigned d[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // [lm_i, 0, hm_i, 0]; index 0 reads the zero entry of either table.
            const unsigned sel = __builtin_amdgcn_perm(hm, lm, 0x0c040c00u + i * 0x00010001u);
            const unsigned lo = __builtin_amdgcn_perm(lut.lo1, lut.lo0, sel);
            const unsigned hi = __builtin_amdgcn_perm(lut.hi1, lut.hi0, sel << 8);
            const unsigned sign = __builtin_amdgcn_perm(hs, ls, 0x040c000cu + i * 0x01000100u);
            d[i] = lo | hi | sign;
        }
        out[2 * w] = __builtin_bit_cast(bf16x4, uint2{d[0], d[1]});
        out[2 * w + 1] = __builtin_bit_cast(bf16x4, uint2{d[2], d[3]});
    }
}

#endif

#if defined(__gfx938__)
// Eight E2M1 codes (low nibble first) times 2^-delta as exact E4M3, delta in
// [-6, 5]: at 5 the smallest byte is 0x08 (the minimum normal), at -6 the
// largest is 0x7c (below the 0x7f NaN). Byte 0 of `lo` stays zero so code 0
// decodes to zero for any delta.
__device__ __forceinline__ intx2 fp4_to_fp8(unsigned packed, int delta) {
    const unsigned hi = 0x4c484440u - static_cast<unsigned>(delta) * 0x08080808u;
    const unsigned lo = 0x3c383000u - static_cast<unsigned>(delta) * 0x08080800u;
    const unsigned even = __builtin_amdgcn_perm(hi, lo, packed & 0x07070707u)
                        | ((packed & 0x08080808u) << 4);
    const unsigned odd = __builtin_amdgcn_perm(hi, lo, (packed >> 4) & 0x07070707u)
                       | (packed & 0x80808080u);
    return {static_cast<int>(__builtin_amdgcn_perm(odd, even, 0x05010400u)),
            static_cast<int>(__builtin_amdgcn_perm(odd, even, 0x07030602u))};
}

#endif

__device__ __forceinline__ floatx4 mmac_bf16(bf16x4 a, bf16x4 b, floatx4 c) {
#if defined(__gfx928__) || defined(__gfx936__) || defined(__gfx938__) || \
    defined(__gfx92a__) || defined(__gfx946__)
    return HCU_MMAC_F32_BF16(a, b, c);
#else
    // Runtime dispatch rejects other architectures before launching. Trap
    // instead of returning `c`, which would silently drop the product.
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ int wave_max(int x) {
#pragma unroll
    for (int d = 1; d < 64; d *= 2) x = max(x, __shfl_xor(x, d, 64));
    return x;
}
__device__ __forceinline__ int wave_min(int x) {
#pragma unroll
    for (int d = 1; d < 64; d *= 2) x = min(x, __shfl_xor(x, d, 64));
    return x;
}

// One query row in MMAC fragments. Lane (row = head within a tile of 16,
// group = scale group g) holds channels [32 g, 32 g + 32) of its head; FP8
// step k uses channels 32 g + 8 k .. + 8, BF16 step k channels 32 g + 4 k .. + 4.
// acc[h][j] of an MMAC holds head h * 16 + j * 4 + group of the lane's position.
template<int H, bool SharedBf = false>
struct RowQ {
    static constexpr int HT = H / 16;
    // Used only by SharedBf: one decoded query is shared by the CTA waves.
    bf16x4* bf_cache;
    bf16x4 bf[SharedBf ? 1 : HT][SharedBf ? 1 : 8];
    float w[HT][4];
    // The row's smallest and largest Q scale, which bound the BF16 subnormal shift.
    int smin, smax;
#if defined(__gfx946__)
    intx2 fp4[SharedBf ? 1 : HT][2];
    unsigned fp4_scales[SharedBf ? 1 : HT];
#endif
#if defined(__gfx938__)
    // FP8 fragments exist only where the FP8 MMAC does; elsewhere they would
    // cost the fragments' VGPRs for nothing.
    intx2 f8[HT][4];
    int pq;
    bool fp8_ok;
#endif

    __device__ __forceinline__ void load(const uint8_t* __restrict__ q_fp4, const int* __restrict__ q_sf,
                                         const float* __restrict__ weights, int64_t w_stride, int r,
                                         int row, int group) {
        uintx4 qb[HT];
        int sq[HT];
#pragma unroll
        for (int h = 0; h < HT; ++h) {
            const int head = h * 16 + row;
            qb[h] = *reinterpret_cast<const uintx4*>(
                q_fp4 + (static_cast<int64_t>(r) * H + head) * kPayloadBytes + group * 16);
            const unsigned scales = static_cast<unsigned>(q_sf[static_cast<int64_t>(r) * H + head]);
            sq[h] = (scales >> (group * 8)) & 255u;
#if defined(__gfx946__)
            if constexpr (!SharedBf) fp4_scales[h] = scales;
#endif
#pragma unroll
            for (int j = 0; j < 4; ++j) w[h][j] = weights[r * w_stride + h * 16 + j * 4 + group];
        }
        if constexpr (!SharedBf) {
#pragma unroll
            for (int h = 0; h < HT; ++h) {
#pragma unroll
                for (int k = 0; k < 8; ++k) bf[h][k] = decode_fp4x4((qb[h][k / 2] >> ((k & 1) * 16)) & 0xffffu, sq[h]);
            }
        }
        smax = 0;
        smin = 255;
#pragma unroll
        for (int h = 0; h < HT; ++h) {
            smax = max(smax, sq[h]);
            smin = min(smin, sq[h]);
        }
        smax = wave_max(smax);
        smin = wave_min(smin);
#if defined(__gfx946__)
        if constexpr (!SharedBf) {
            if (smin >= 2 && smax <= 252) {
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    const int64_t head = static_cast<int64_t>(r) * H + h * 16 + row;
                    const auto* src = reinterpret_cast<const intx2*>(
                        q_fp4 + head * kPayloadBytes + group * 8);
                    // Each lane provides 16 consecutive FP4 values in each K64 half.
                    fp4[h][0] = src[0];
                    fp4[h][1] = src[4];
                }
            }
        }
#endif
#if defined(__gfx938__)
        pq = min(smax, smin + 5);
        fp8_ok = smax - smin <= 11;
#pragma unroll
        for (int h = 0; h < HT; ++h) {
#pragma unroll
            for (int k = 0; k < 4; ++k) f8[h][k] = fp4_to_fp8(qb[h][k], pq - sq[h]);
        }
#endif
        // Shared BF16 Q is independent of the architecture's FP8 support.
        // All CTA waves participate in the barrier, including inactive tails.
        if constexpr (SharedBf) {
            if (threadIdx.x < 64) {
#pragma unroll
                for (int h = 0; h < HT; ++h) {
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        bf_cache[(h * 8 + k) * 64 + threadIdx.x] = decode_fp4x4(
                            (qb[h][k / 2] >> ((k & 1) * 16)) & 0xffffu, sq[h]);
                }
            }
            __syncthreads();
        }
    }
};

template<int HT>
__device__ __forceinline__ float head_sum(const floatx4* acc, const float (*w)[4]) {
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int h = 0; h < HT; ++h) {
        s0 = fmaf(fmaxf(acc[h][0], 0.0f), w[h][0], s0);
        s1 = fmaf(fmaxf(acc[h][1], 0.0f), w[h][1], s1);
        s0 = fmaf(fmaxf(acc[h][2], 0.0f), w[h][2], s0);
        s1 = fmaf(fmaxf(acc[h][3], 0.0f), w[h][3], s1);
    }
    float s = s0 + s1;
    s += __shfl_xor(s, 16, 64);
    s += __shfl_xor(s, 32, 64);
    return s;
}

struct Args {
    const uint8_t* q_fp4;
    const int* q_sf;
    const uint8_t* kv;
    const float* weights;
    const int* context_lens;
    const int* block_table;
    const int* schedule;
    float* out;
    int64_t kv_page_stride;
    int64_t w_stride;
    int64_t bt_stride;
    int64_t out_stride;
    int routes;
    int rows_per_request;
    int table_blocks;
    int max_context_len;
};

// Scores split `split` of the Rows consecutive rows from `first`, which share the
// block-table row of `first`, for this wave's 64 positions. Each tile is loaded
// and decoded once for all of them; row i stops writing at visible[i].
template<int H, int TB, int Rows, bool SharedBf = false, bool Prefetch = false>
__device__ __forceinline__ void score_split(const Args& a, const RowQ<H, SharedBf>* q, int first, int split,
                                            const int* visible, int wave, int row, int group,
                                            int* prefetched_page = nullptr, bool prefetch_next = false) {
    constexpr int HT = H / 16;
    const int base = split * kSplitKV + wave * (kTile * kTilesPerWave);
    int reach = visible[0];
    if constexpr (Rows == 2) reach = max(reach, visible[1]);
    if (base >= reach) return;
    // The shorter verify row may not have the longer row's tail page filled.
    // Shared valid prefixes allow both rows to use the longer row's page table.
    const int table_row = first + ((Rows == 2 && visible[1] > visible[0]) ? 1 : 0);
    const int* bt = a.block_table + table_row * a.bt_stride;
    int dense_page = 0;
    if constexpr (TB == 64) {
        if (row == 0 && group == 0) {
            if constexpr (Prefetch) {
                dense_page = *prefetched_page;
                *prefetched_page = -1;
                if (dense_page < 0) dense_page = bt[base / kPageSlots];
            } else {
                dense_page = bt[base / kPageSlots];
            }
        }
        dense_page = __shfl(dense_page, 0, 64);
    }

    // Issue every load of the wave's four tiles before any math, the scales
    // first: the shift test below waits on them, but not on the payloads.
    uintx4 kb[kTilesPerWave];
    unsigned sw[kTilesPerWave];
    const uint8_t* payload[kTilesPerWave];
#pragma unroll
    for (int tile = 0; tile < kTilesPerWave; ++tile) {
        const int t = base + tile * kTile + row;
        sw[tile] = 0x7f7f7f7fu;
        payload[tile] = nullptr;
        if (t < reach) {
            const int64_t slot = TB == 64
                ? static_cast<int64_t>(dense_page) * 64 + t % 64
                : static_cast<int64_t>(bt[t / TB]) * TB + t % TB;
            const uint8_t* page = a.kv + (slot / kPageSlots) * a.kv_page_stride;
            const int off = static_cast<int>(slot % kPageSlots);
            payload[tile] = page + off * kPayloadBytes;
            sw[tile] = *reinterpret_cast<const unsigned*>(page + kPageSlots * kPayloadBytes + off * 4);
        }
    }
#if defined(__gfx946__)
    if constexpr (!SharedBf) {
        const int qmin = min(q[0].smin, q[Rows - 1].smin);
        const int qmax = max(q[0].smax, q[Rows - 1].smax);
        if (qmin >= 2 && qmax <= 252) {
            const int min_k_scale = max(2, 130 - qmin);
            const int max_k_scale = min(252, 368 - qmax);
            bool fallback = false;
#pragma unroll
            for (int tile = 0; tile < kTilesPerWave; ++tile) {
                const unsigned scales = sw[tile];
                const int s0 = scales & 255u, s1 = (scales >> 8) & 255u;
                const int s2 = (scales >> 16) & 255u, s3 = scales >> 24;
                const int kmin = min(min(s0, s1), min(s2, s3));
                const int kmax = max(max(s0, s1), max(s2, s3));
                fallback |= payload[tile] && (kmin < min_k_scale || kmax > max_k_scale);
            }
            if (__ballot(fallback) == 0) {
                // Each wave owns its LDS scratch and corresponding scale buffer
                // slot. Empty KV lanes still take part in every copy and MMAC.
                __shared__ unsigned scale_lds[kWaves][kScaleColumns * 4];
                const int lane = group * kScaleColumns + row;
#pragma unroll
                for (int tile = 0; tile < kTilesPerWave; tile += 2) {
                    const int start = base + tile * kTile;
                    if (start >= reach) break;
                    intx2 k0[2]{}, k1[2]{};
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        if (payload[tile + t]) {
                            const auto* src = reinterpret_cast<const intx2*>(payload[tile + t] + group * 8);
                            k0[t] = src[0];
                            k1[t] = src[4];
                        }
                    }
#pragma unroll
                    for (int i = 0; i < Rows; ++i) {
                        if (start >= visible[i]) continue;
                        floatx4 acc[2][HT]{};
#pragma unroll
                        for (int h = 0; h < HT; h += 2) {
                            // Each 16-lane group supplies four scale rows in one upload.
                            const unsigned word = group == 0 ? sw[tile] :
                                                  group == 1 ? q[i].fp4_scales[h] :
                                                  group == 2 ? sw[tile + 1] :
                                                  HT > 1 ? q[i].fp4_scales[h + 1] : 0x7f7f7f7fu;
                            auto initial = stage_fp4_scales(scale_lds[wave], word, wave, lane, acc[0][h]);
                            acc[0][h] = native_tile_dot<0, 4>(k0[0], k1[0], q[i].fp4[h], initial);
                            if constexpr (HT > 1)
                                acc[0][h + 1] = native_tile_dot<0, 12>(k0[0], k1[0], q[i].fp4[h + 1], {});
                            if (start + kTile < visible[i]) {
                                acc[1][h] = native_tile_dot<8, 4>(k0[1], k1[1], q[i].fp4[h], {});
                                if constexpr (HT > 1)
                                    acc[1][h + 1] = native_tile_dot<8, 12>(k0[1], k1[1], q[i].fp4[h + 1], {});
                            }
                        }
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            const int token = start + t * kTile + row;
                            if (start + t * kTile >= visible[i]) continue;
                            const float logit = head_sum<HT>(acc[t], q[i].w);
                            if (group == 0 && token < visible[i])
                                a.out[(first + i) * a.out_stride + token] = logit;
                        }
                    }
                    if constexpr (Prefetch) {
                        if (tile + 2 == kTilesPerWave && prefetch_next && kSplitKV < reach - base &&
                            row == 0 && group == 0)
                            *prefetched_page = bt[(base + kSplitKV) / kPageSlots];
                    }
                }
                return;
            }
        }
        if constexpr (Rows == 2) {
            // Each row needs its own scale eligibility and BF16 exponent shift
            // when the joint native check fails. Keep the shared path above
            // for waves where both rows can use scaled FP4.
            score_split<H, TB, 1>(a, q, first, split, visible, wave, row, group);
            score_split<H, TB, 1>(a, q + 1, first + 1, split, visible + 1, wave, row, group);
            return;
        }
    }
#endif
#pragma unroll
    for (int tile = 0; tile < kTilesPerWave; ++tile) {
        kb[tile] = uintx4{0, 0, 0, 0};
        if (payload[tile]) {
            kb[tile] = *reinterpret_cast<const uintx4*>(payload[tile] + group * 16);
        }
    }
#if defined(__gfx938__)
    if constexpr (SharedBf && H == 32 && TB == 64) {
        // A common K exponent gives pk == sk and an exact zero-offset FP8 conversion.
        // The data payload may have any E2M1 values. Fallback handles mixed scales.
        const unsigned common = __shfl(sw[0] & 255u, 0, 64);
        const unsigned expected = common * 0x01010101u;
        unsigned different = 0;
        #pragma unroll
        for (int tile = 0; tile < kTilesPerWave; ++tile) different |= sw[tile] ^ expected;
        const int min_pivot = min(q[0].pq, q[Rows - 1].pq);
        const int max_pivot = max(q[0].pq, q[Rows - 1].pq);
        const bool q_eligible = q[0].fp8_ok && q[Rows - 1].fp8_ok;
        const auto exponent_fits = [&](int pk) {
            return min_pivot + pk - 127 >= 1 && max_pivot + pk - 127 <= 254;
        };
        if (q_eligible && exponent_fits(common)
            && __ballot(different != 0) == 0) {
            #pragma unroll
            for (int tile = 0; tile < kTilesPerWave; ++tile) {
                const int start = base + tile * kTile, t = start + row;
                if (start >= reach) break;
                intx2 k8[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) k8[k] = fp4_to_fp8(kb[tile][k], 0);
                #pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    if (start >= visible[i]) continue;
                    floatx4 acc[HT] = {};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        #pragma unroll
                        for (int h = 0; h < HT; ++h)
                            acc[h] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                                k8[k], q[i].f8[h][k], acc[h], false, false);
                    }
                    const float logit = head_sum<HT>(acc, q[i].w) * pow2(q[i].pq + static_cast<int>(common) - 127);
                    if (group == 0 && t < visible[i]) a.out[(first+i)*a.out_stride+t] = logit;
                }
            }
            return;
        }
        // One ineligible token is enough to rule out the full-wave shortcut.
        // Test lane zero's first token before reducing four tiles of scales.
        const unsigned first_scales = __shfl(sw[0], 0, 64);
        const int f0 = first_scales & 255u, f1 = (first_scales >> 8) & 255u;
        const int f2 = (first_scales >> 16) & 255u, f3 = first_scales >> 24;
        const int first_span = max(max(f0, f1), max(f2, f3)) - min(min(f0, f1), min(f2, f3));
        const bool eligible = q_eligible && first_span <= 11;
        bool invalid = false;
        if (eligible) {
            #pragma unroll
            for (int tile = 0; tile < kTilesPerWave; ++tile) {
                const unsigned scales = sw[tile];
                const int s0 = scales & 255u, s1 = (scales >> 8) & 255u;
                const int s2 = (scales >> 16) & 255u, s3 = scales >> 24;
                const int lo = min(min(s0, s1), min(s2, s3));
                const int hi = max(max(s0, s1), max(s2, s3));
                const int pk = min(hi, lo + 5);
                invalid |= hi - lo > 11 || !exponent_fits(pk);
            }
        }
        if (eligible && __ballot(invalid) == 0) {
            #pragma unroll
            for (int tile = 0; tile < kTilesPerWave; ++tile) {
                const int start = base + tile * kTile, t = start + row;
                if (start >= reach) break;
                intx2 k8[4];
                const unsigned scales = sw[tile];
                const int s0 = scales & 255u, s1 = (scales >> 8) & 255u;
                const int s2 = (scales >> 16) & 255u, s3 = scales >> 24;
                const int lo = min(min(s0, s1), min(s2, s3));
                const int hi = max(max(s0, s1), max(s2, s3));
                const int pk = min(hi, lo + 5);
                const int sk = (sw[tile] >> (group * 8)) & 255u;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    k8[k] = fp4_to_fp8(kb[tile][k], pk - sk);
                #pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    if (start >= visible[i]) continue;
                    floatx4 acc[HT] = {};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        #pragma unroll
                        for (int h = 0; h < HT; ++h)
                            acc[h] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                                k8[k], q[i].f8[h][k], acc[h], false, false);
                    }
                    const float logit = head_sum<HT>(acc, q[i].w) * pow2(q[i].pq + pk - 127);
                    if (group == 0 && t < visible[i]) a.out[(first+i)*a.out_stride+t] = logit;
                }
            }
            return;
        }
    }
#endif
    // Subnormal BF16 MMAC results are flushed on gfx936 and rounded to a fixed
    // 2^-149 step on gfx938. A nonzero product is a multiple of 2^(sq + sk - 256),
    // so decoding K 2^shift larger with sq_min + k_min + shift >= 130 keeps every
    // partial sum normal; the logit is scaled back after head_sum, where relu and
    // the weights commute with the power of two. shift is capped so K stays
    // decodable and the accumulator cannot overflow.
    int qmin = q[0].smin, qmax = q[0].smax;
    if constexpr (Rows == 2) {
        qmin = min(qmin, q[1].smin);
        qmax = max(qmax, q[1].smax);
    }
    // Scales a quantizer emits need no shift and sit in [2, 252], where the
    // table decode is exact. One wave-uniform test per split -- some K scale
    // byte below max(130 - qmin, 2) or above 252, by the exact SWAR byte compare
    // (bound <= 128) -- picks between two copies of the tile loop.
    const int need = 130 - qmin;
    const unsigned bound = static_cast<unsigned>(max(need, 2));
    unsigned edge = 0;
#pragma unroll
    for (int tile = 0; tile < kTilesPerWave; ++tile) {
        const unsigned x = sw[tile];
        edge |= ((x - 0x01010101u * bound) & ~x) | ((~x - 0x03030303u) & x);
    }
    const bool exact = need > 128 || __ballot((edge & 0x80808080u) != 0) != 0;

    auto score_tiles = [&](auto exact_path) {
    constexpr bool Shift = decltype(exact_path)::value;
#pragma unroll
    for (int tile = 0; tile < kTilesPerWave; ++tile) {
        const int start = base + tile * kTile;
        // Wave-uniform: the tail of a row's last split skips its empty tiles.
        if (start >= reach) break;
        const int t = start + row;
        const int sk = (sw[tile] >> (group * 8)) & 255u;
        int shift = 0;
        if constexpr (Shift) {
            const int s0 = sw[tile] & 255u, s1 = (sw[tile] >> 8) & 255u;
            const int s2 = (sw[tile] >> 16) & 255u, s3 = sw[tile] >> 24;
            const int kmax = max(max(s0, s1), max(s2, s3));
            const int kmin = min(min(s0, s1), min(s2, s3));
            // Keep K operands normal as well as their products: gfx936 MMAC
            // flushes BF16 subnormal inputs even when Q makes the product normal.
            shift = max(0, min(max(need, 2) - kmin, min(252 - kmax, 368 - qmax - kmax)));
        }
        bool need_bf16 = true;
#if defined(__gfx938__)
        const int s0 = sw[tile] & 255u, s1 = (sw[tile] >> 8) & 255u;
        const int s2 = (sw[tile] >> 16) & 255u, s3 = sw[tile] >> 24;
        const int kmax = max(max(s0, s1), max(s2, s3));
        const int kmin = min(min(s0, s1), min(s2, s3));
        const int pk = min(kmax, kmin + 5);
        int e[Rows];
        bool fp8[Rows], need_fp8 = false;
        need_bf16 = false;
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            e[i] = q[i].pq + pk - 127;
            // Only the row's own positions vote, so pairing never changes a row's path.
            const bool ok = t >= visible[i] || (kmax - kmin <= 11 && e[i] >= 1 && e[i] <= 254);
            fp8[i] = q[i].fp8_ok && __ballot(!ok) == 0;
            // Wave-uniform: decode the tile once into each format a live row needs.
            if (start < visible[i]) {
                need_fp8 |= fp8[i];
                need_bf16 |= !fp8[i];
            }
        }
        intx2 k8[4];
        if (need_fp8) {
#pragma unroll
            for (int k = 0; k < 4; ++k) k8[k] = fp4_to_fp8(kb[tile][k], pk - sk);
        }
#endif
        bf16x4 kbf[8];
        if (need_bf16) {
            if constexpr (Shift) {
#pragma unroll
                for (int k = 0; k < 8; ++k) kbf[k] = decode_fp4x4((kb[tile][k / 2] >> ((k & 1) * 16)) & 0xffffu, sk + shift);
            } else {
#if defined(LIGHTOP_GFX946_FP4_CVT)
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const unsigned packed = kb[tile][w];
                    kbf[2 * w] = __builtin_bit_cast(bf16x4, uint2{fp4_pair_to_bf16<0>(packed, sk),
                                                               fp4_pair_to_bf16<1>(packed, sk)});
                    kbf[2 * w + 1] = __builtin_bit_cast(bf16x4, uint2{fp4_pair_to_bf16<2>(packed, sk),
                                                                   fp4_pair_to_bf16<3>(packed, sk)});
                }
#else
                decode_fp4x32(kb[tile], bf16_lut(sk), kbf);
#endif
            }
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            if (start >= visible[i]) continue;
            floatx4 acc[HT];
#pragma unroll
            for (int h = 0; h < HT; ++h) acc[h] = floatx4{0.0f, 0.0f, 0.0f, 0.0f};
            float logit;
#if defined(__gfx938__)
            if (fp8[i]) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int h = 0; h < HT; ++h)
                        acc[h] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(k8[k], q[i].f8[h][k], acc[h], false, false);
                }
                // relu and the weights commute with the positive power of two.
                logit = head_sum<HT>(acc, q[i].w) * pow2(e[i]);
            } else
#endif
            {
                if constexpr (SharedBf) {
                    bf16x4 qbf[HT][8];
#pragma unroll
                    for (int h = 0; h < HT; ++h) {
#pragma unroll
                        for (int k = 0; k < 8; ++k)
                            qbf[h][k] = q[i].bf_cache[(h * 8 + k) * 64 + threadIdx.x % 64];
                    }
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
#pragma unroll
                        for (int h = 0; h < HT; ++h) acc[h] = mmac_bf16(kbf[k], qbf[h][k], acc[h]);
                    }
                } else
                {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
#pragma unroll
                        for (int h = 0; h < HT; ++h) acc[h] = mmac_bf16(kbf[k], q[i].bf[h][k], acc[h]);
                    }
                }
                logit = head_sum<HT>(acc, q[i].w);
                if constexpr (Shift) logit = ldexpf(logit, -shift);
            }
            if (group == 0 && t < visible[i]) a.out[(first + i) * a.out_stride + t] = logit;
        }
    }
    };
    if (exact) {
        score_tiles(std::true_type{});
    } else {
        score_tiles(std::false_type{});
    }
}

#include "request_pipeline.h"

// First row of route `r`, and its row count: one row per route unpaired, else
// up to two rows of one request, ceil(n / 2) routes per request of n rows.
template<bool Pair>
__device__ __forceinline__ int route_rows(const Args& a, int r, int& count) {
    if constexpr (!Pair) {
        count = 1;
        return r;
    } else {
        const int n = a.rows_per_request, per = (n + 1) / 2, j = r % per;
        count = min(2, n - 2 * j);
        return (r / per) * n + 2 * j;
    }
}

template<int TB>
__device__ __forceinline__ int visible_len(const Args& a, int row) {
    return min(min(a.context_lens[row], a.max_context_len), a.table_blocks * TB);
}

// Q rows a CTA keeps in VGPRs; two H = 64 rows would halve occupancy.
template<int H, bool Pair>
constexpr int kQRows = Pair ? 2 : 1;

// Scores splits [begin, stop) of route (first, count). `loaded` is the first row
// held in q, so Q is reloaded only when the route changes.
template<int H, int TB, bool Pair, bool SharedBf = false, bool Prefetch = false>
__device__ __forceinline__ void score_route(const Args& a, RowQ<H, SharedBf> (&q)[kQRows<H, Pair>], int& loaded,
                                            int first, int count, int begin, int stop,
                                            const int (&visible)[2], int wave, int row, int group) {
    static_assert(!Pair || H <= 32, "paired rows need H <= 32");
    if (loaded != first) {
        q[0].load(a.q_fp4, a.q_sf, a.weights, a.w_stride, first, row, group);
        if constexpr (Pair) {
            if (count == 2) q[1].load(a.q_fp4, a.q_sf, a.weights, a.w_stride, first + 1, row, group);
        }
        loaded = first;
    }
    int prefetched_page = -1;
    for (int split = begin; split < stop; ++split) {
        if constexpr (Pair) {
            if (count == 2) {
                score_split<H, TB, 2, false, Prefetch>(
                    a, q, first, split, visible, wave, row, group, &prefetched_page, split + 1 < stop);
                continue;
            }
        }
        score_split<H, TB, 1>(a, q, first, split, visible, wave, row, group);
    }
}

template<int H, int TB, bool Pair>
__attribute__((amdgpu_flat_work_group_size(256, 256)))
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(kWaves)))
#endif
__global__ void fp4_paged_logits_persistent(const Args a) {
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int row = lane % 16, group = lane / 16;
    int r = a.schedule[blockIdx.x * 2], split = a.schedule[blockIdx.x * 2 + 1];
    const int end_r = a.schedule[blockIdx.x * 2 + 2], end_split = a.schedule[blockIdx.x * 2 + 3];
    RowQ<H> q[kQRows<H, Pair>];
    int loaded = -1;
    for (; r < a.routes && r <= end_r; ++r, split = 0) {
        int count;
        const int first = route_rows<Pair>(a, r, count);
        const int visible[2] = {visible_len<TB>(a, first), count == 2 ? visible_len<TB>(a, first + 1) : 0};
        // This CTA owns splits [split, stop) of the route.
        const int splits = (max(visible[0], visible[1]) + kSplitKV - 1) / kSplitKV;
        const int stop = r == end_r ? min(end_split, splits) : splits;
        if (split < stop) {
#if defined(__gfx946__)
            constexpr bool prefetch = Pair && TB == kPageSlots;
#else
            constexpr bool prefetch = false;
#endif
            score_route<H, TB, Pair, false, prefetch>(a, q, loaded, first, count, split, stop, visible, wave, row, group);
        }
    }
}

template<int H, int TB, bool Pair>
__attribute__((amdgpu_flat_work_group_size(256, 256)))
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(kWaves)))
#endif
__global__ void fp4_paged_logits_grid(const Args a) {
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int row = lane % 16, group = lane / 16;
    const int split = blockIdx.x;
    int count;
    const int first = route_rows<Pair>(a, blockIdx.y, count);
    const int visible[2] = {visible_len<TB>(a, first), count == 2 ? visible_len<TB>(a, first + 1) : 0};
    if (split * kSplitKV >= max(visible[0], visible[1])) return;
    RowQ<H> q[kQRows<H, Pair>];
    int loaded = -1;
    score_route<H, TB, Pair>(a, q, loaded, first, count, split, split + 1, visible, wave, row, group);
}

// Keep both public schedule layouts. Paired routes own whole KV splits;
// row routes divide their common splits by parity within each request.
template<int H, bool PairedRoutes>
__attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void fp4_paged_logits_row_reuse(const Args a) {
    __shared__ bf16x4 cached_bf[2][(H / 16) * 8 * 64];
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int row = lane % 16, group = lane / 16;
    int r = a.schedule[blockIdx.x * 2], begin = a.schedule[blockIdx.x * 2 + 1];
    const int end_r = a.schedule[blockIdx.x * 2 + 2], end_split = a.schedule[blockIdx.x * 2 + 3];
    for (; r < a.routes && r <= end_r; ++r, begin = 0) {
        int count;
        const int owner = route_rows<PairedRoutes>(a, r, count);
        int first = owner, slot = 0;
        if constexpr (!PairedRoutes) {
            // Row parity resets at every request, including after odd-sized groups.
            const int offset = owner % a.rows_per_request;
            slot = offset & 1;
            first -= slot;
            count = min(2, a.rows_per_request - (offset - slot));
        }
        const int visible[2] = {visible_len<64>(a, first),
                                count == 2 ? visible_len<64>(a, first + 1) : 0};
        const int longest = max(visible[0], visible[1]);
        const int length = PairedRoutes ? longest : visible[slot];
        const int owned_splits = (length + kSplitKV - 1) / kSplitKV;
        const int stop = r == end_r ? min(end_split, owned_splits) : owned_splits;
        if (begin >= stop) continue;
        __syncthreads(); // All waves have finished reading the previous query cache.
        if (count == 1 || (!PairedRoutes && longest <= 16 * kSplitKV)) {
            RowQ<H, true> q[1];
            q[0].bf_cache = cached_bf[0];
            int loaded = -1;
            const int single[2] = {visible[slot], 0};
            score_route<H, 64, false>(a, q, loaded, owner, 1, begin, stop, single, wave, row, group);
        } else {
            const int other_splits = (visible[1 - slot] + kSplitKV - 1) / kSplitKV;
            RowQ<H, true> q[2];
            q[0].bf_cache = cached_bf[0];
            q[1].bf_cache = cached_bf[1];
            q[0].load(a.q_fp4, a.q_sf, a.weights, a.w_stride, first, row, group);
            q[1].load(a.q_fp4, a.q_sf, a.weights, a.w_stride, first + 1, row, group);
            for (int split = begin; split < stop; ++split) {
                if (PairedRoutes || (split & 1) == slot || split >= other_splits)
                    score_split<H, 64, 2>(a, q, first, split, visible, wave, row, group);
            }
        }
    }
}

}  // namespace

Fp4RequestPlan get_paged_mqa_logits_fp4_request_metadata(
    const torch::Tensor& context_lens, int64_t max_context_len, int64_t table_blocks,
    int64_t split_tokens, bool weighted, int64_t ctas_per_cu) {
    TORCH_CHECK(context_lens.is_cuda() && context_lens.dim() == 1 &&
                context_lens.is_contiguous() && context_lens.scalar_type() == at::kInt,
                "FP4 request planner requires contiguous int32 context_lens[B] on GPU");
    const int64_t batch = context_lens.numel();
    TORCH_CHECK(batch >= 8 * request_pipeline::Rows && batch <= request_pipeline::MaxRequests * request_pipeline::Rows &&
                batch % request_pipeline::Rows == 0, "FP4 request planner requires 8 to 32 six-row requests");
    TORCH_CHECK(max_context_len >= 0 && max_context_len <= INT_MAX - kSplitKV &&
                table_blocks >= 0 && table_blocks <= INT_MAX / 64, "invalid FP4 request planner extent");
    TORCH_CHECK(split_tokens == 256 || split_tokens == 512, "FP4 request split must be 256 or 512");
    TORCH_CHECK(ctas_per_cu == 1 || ctas_per_cu == 2, "FP4 request planner supports 1 or 2 CTAs per CU");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(context_lens.device());
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(std::string(prop->gcnArchName).rfind("gfx946", 0) == 0, "FP4 request planner requires gfx946");
    const int ctas = ctas_per_cu * prop->multiProcessorCount;
    TORCH_CHECK(ctas > 0 && ctas < 256, "unsupported request-major CTA count");
    const int requests = batch / request_pipeline::Rows;
    const int cap = std::min(max_context_len, table_blocks * 64);
    auto boundaries = torch::empty({ctas + 1, 2}, context_lens.options());
    request_pipeline::make_plan<<<1, 256, 0, at::hip::getCurrentHIPStream()>>>(
        context_lens.data_ptr<int>(), requests, cap, split_tokens, ctas, weighted,
        reinterpret_cast<int2*>(boundaries.data_ptr<int>()));
    TORCH_CHECK(hipGetLastError() == hipSuccess, "FP4 request-major planner launch failed");
    return {boundaries, requests, cap, static_cast<int>(split_tokens)};
}

static torch::Tensor paged_mqa_logits_fp4_impl(
    const torch::Tensor& q, const torch::Tensor& q_sf, const torch::Tensor& kv_cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& block_table,
    const std::optional<torch::Tensor>& schedule_meta, int64_t max_context_len,
    int64_t table_block_size, std::optional<torch::Tensor> output, int64_t rows_per_request,
    const Fp4RequestPlan* request_plan) {
    TORCH_CHECK(q.is_cuda(), "paged_mqa_logits_fp4: q must be a CUDA/HIP tensor");
    TORCH_CHECK((q.dim() == 4 && q.size(1) == 1) || q.dim() == 3,
                "paged_mqa_logits_fp4: q must be [B,1,H,64] or [B,H,64] packed E2M1");
    TORCH_CHECK(q.scalar_type() == at::kChar || q.scalar_type() == at::kByte,
                "paged_mqa_logits_fp4: q must be int8/uint8 packed E2M1");
    TORCH_CHECK(q.is_contiguous() && q.size(-1) == 64, "paged_mqa_logits_fp4: q must be contiguous with 64 bytes per head");
    const int64_t batch = q.size(0), heads = q.size(-2);
    TORCH_CHECK(heads == 16 || heads == 32 || heads == 64, "paged_mqa_logits_fp4: heads must be 16, 32 or 64, got ", heads);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0, "paged_mqa_logits_fp4: q must be 16-byte aligned");
    TORCH_CHECK(q_sf.device() == q.device() && q_sf.scalar_type() == at::kInt && q_sf.is_contiguous() &&
                q_sf.numel() == batch * heads, "paged_mqa_logits_fp4: q_sf must be contiguous int32 [B,1,H]");
    TORCH_CHECK(kv_cache.device() == q.device() && kv_cache.scalar_type() == at::kByte,
                "paged_mqa_logits_fp4: kv_cache must be uint8 on q device");
    if (kv_cache.dim() == 4) {
        TORCH_CHECK(kv_cache.size(1) == kPageSlots && kv_cache.size(2) == 1 && kv_cache.size(3) == 68 &&
                    kv_cache.stride(1) == 68 && kv_cache.stride(3) == 1,
                    "paged_mqa_logits_fp4: kv_cache must be [pages,64,1,68] with packed pages");
    } else {
        TORCH_CHECK(kv_cache.dim() == 2 && kv_cache.size(1) == kPageSlots * 68 && kv_cache.stride(1) == 1,
                    "paged_mqa_logits_fp4: kv_cache must be [pages,64,1,68] or [pages,4352]");
    }
    const int64_t kv_page_stride = kv_cache.stride(0);
    TORCH_CHECK(kv_page_stride % 16 == 0 && reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 16 == 0,
                "paged_mqa_logits_fp4: kv_cache pages must be 16-byte aligned");
    TORCH_CHECK(weights.device() == q.device() && weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                weights.size(0) == batch && weights.size(1) == heads && weights.stride(1) == 1,
                "paged_mqa_logits_fp4: weights must be FP32 [B,H] with contiguous heads");
    TORCH_CHECK(context_lens.device() == q.device() && context_lens.scalar_type() == at::kInt &&
                context_lens.is_contiguous() && context_lens.numel() == batch,
                "paged_mqa_logits_fp4: context_lens must be contiguous int32 [B]");
    TORCH_CHECK(block_table.device() == q.device() && block_table.scalar_type() == at::kInt &&
                block_table.dim() == 2 && block_table.size(0) == batch && block_table.stride(1) == 1,
                "paged_mqa_logits_fp4: block_table must be int32 [B,blocks] with contiguous blocks");
    TORCH_CHECK(table_block_size == 8 || table_block_size == 64,
                "paged_mqa_logits_fp4: table_block_size must be 8 or 64");
    TORCH_CHECK(max_context_len >= 0 && max_context_len <= INT_MAX - kSplitKV,
                "paged_mqa_logits_fp4: invalid max_context_len");
    TORCH_CHECK(rows_per_request >= 1 && batch % rows_per_request == 0,
                "paged_mqa_logits_fp4: rows_per_request must divide batch, got ", rows_per_request);
    // Sparse (block 8) tables differ per row, so only the dense path pairs rows.
    TORCH_CHECK(rows_per_request == 1 || (table_block_size == 64 && heads <= 32),
                "paged_mqa_logits_fp4: rows_per_request > 1 needs table_block_size 64 and H <= 32");
    TORCH_CHECK(batch <= 65535, "paged_mqa_logits_fp4: batch exceeds launch limits");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());

    torch::Tensor out;
    if (output.has_value()) {
        out = *output;
        TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kFloat && out.dim() == 2 &&
                    out.size(0) == batch && out.size(1) >= max_context_len && out.stride(1) == 1,
                    "paged_mqa_logits_fp4: out must be FP32 [B,>=max_context_len] with contiguous columns");
    } else {
        // DeepGEMM aligns the row stride to the split and to 1 KB.
        const int64_t aligned = (max_context_len + kSplitKV - 1) / kSplitKV * kSplitKV;
        out = torch::empty({batch, aligned}, q.options().dtype(at::kFloat)).slice(1, 0, max_context_len);
    }
    if (batch == 0 || max_context_len == 0) return out;

    Args a;
    a.q_fp4 = reinterpret_cast<const uint8_t*>(q.data_ptr());
    a.q_sf = q_sf.data_ptr<int>();
    a.kv = kv_cache.data_ptr<uint8_t>();
    a.weights = weights.data_ptr<float>();
    a.context_lens = context_lens.data_ptr<int>();
    a.block_table = block_table.data_ptr<int>();
    a.schedule = nullptr;
    a.out = out.data_ptr<float>();
    a.kv_page_stride = kv_page_stride;
    a.w_stride = weights.stride(0);
    a.bt_stride = block_table.stride(0);
    a.out_stride = out.stride(0);
    const bool pair = rows_per_request > 1 && batch / rows_per_request >= kPagedMqaLogitsFp4PairMinRequests;
    const int64_t routes = pair ? batch / rows_per_request * ((rows_per_request + 1) / 2) : batch;
    a.routes = static_cast<int>(routes);
    a.rows_per_request = static_cast<int>(rows_per_request);
    a.table_blocks = static_cast<int>(block_table.size(1));
    a.max_context_len = static_cast<int>(max_context_len);

    auto stream = at::hip::getCurrentHIPStream();
    // Tensor metadata uses paired routes. Only an explicit request plan or
    // the opt-in planner below provides request/split boundaries.
    const char* mode = std::getenv("LIGHTOP_GFX946_FP4_PIPELINE");
    const bool wave_geometry = !schedule_meta.has_value() && rows_per_request == 6 &&
        heads == 32 && table_block_size == 64 && batch / 6 >= 8 && batch / 6 <= 32;
    const bool auto_wave = wave_geometry && batch == 192 && max_context_len >= 65536;
    if (request_plan || (wave_geometry && ((mode && *mode) || auto_wave) &&
        std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName).rfind("gfx946", 0) == 0)) {
        const int cap = static_cast<int>(std::min<int64_t>(max_context_len, block_table.size(1) * 64));
        const int requests = static_cast<int>(batch / 6);
        std::optional<Fp4RequestPlan> generated;
        if (request_plan) {
            TORCH_CHECK(rows_per_request == 6 && heads == 32 && table_block_size == 64 &&
                        request_plan->requests == requests && request_plan->cap == cap &&
                        request_plan->boundaries.device() == q.device(),
                        "FP4 request plan does not match device, batch, H32/TB64 geometry or clipped width");
        } else {
            const std::string name(mode && *mode ? mode : "256");
            TORCH_CHECK(name == "256" || name == "512" || name == "weighted256" || name == "weighted512",
                        "invalid LIGHTOP_GFX946_FP4_PIPELINE mode");
            const int split = (name == "512" || name == "weighted512") ? 512 : 256;
            generated = get_paged_mqa_logits_fp4_request_metadata(
                context_lens.view({batch}), max_context_len, block_table.size(1), split,
                name.rfind("weighted", 0) == 0, 1);
            request_plan = &*generated;
        }
        if (!cap) return out;
        const int ctas = request_plan->boundaries.size(0) - 1;
        const int tokens = request_plan->split_tokens;
        const auto* boundaries = reinterpret_cast<const int2*>(request_plan->boundaries.data_ptr<int>());
        const int pages = static_cast<int>((static_cast<int64_t>(cap) + 63) / 64);
        auto flags = torch::empty({requests, pages}, kv_cache.options());
        if (cap >= 4096) {
            constexpr int parts = 8;
            request_pipeline::wave_pages<<<ctas * parts, 256, 0, stream>>>(
                a, boundaries, tokens, cap, flags.data_ptr<uint8_t>(), pages, parts);
            TORCH_CHECK(hipGetLastError() == hipSuccess, "FP4 wave-local scorer launch failed");
            request_pipeline::exceptional_groups<<<dim3((pages + 63) / 64, requests), 256, 0, stream>>>(
                a, flags.data_ptr<uint8_t>(), pages, cap);
        } else {
            request_pipeline::score_pages<<<ctas, 768, 0, stream>>>(a, boundaries, tokens, cap, flags.data_ptr<uint8_t>(), pages);
            TORCH_CHECK(hipGetLastError() == hipSuccess, "FP4 double-buffer kernel launch failed");
            request_pipeline::exceptional_pages<<<dim3((pages + 3) / 4, batch), 256, 0, stream>>>(
                a, flags.data_ptr<uint8_t>(), pages, cap);
        }
        TORCH_CHECK(hipGetLastError() == hipSuccess, "FP4 exceptional-page kernel launch failed");
        return out;
    }
    dim3 grid;
    bool persistent = false;
    if (schedule_meta.has_value()) {
        const auto& s = *schedule_meta;
        TORCH_CHECK(s.device() == q.device() && s.scalar_type() == at::kInt && s.dim() == 2 && s.size(1) == 2 &&
                    s.size(0) >= 2 && s.is_contiguous(),
                    "paged_mqa_logits_fp4: schedule_meta must be contiguous int32 [ctas+1,2]");
        a.schedule = s.data_ptr<int>();
        grid = dim3(static_cast<unsigned>(s.size(0) - 1));
        persistent = true;
    } else {
        grid = dim3(static_cast<unsigned>((max_context_len + kSplitKV - 1) / kSplitKV), static_cast<unsigned>(routes));
    }
#define FP4_LAUNCH(H, TB, Pair) do {                                                        \
    if (persistent) { lightop::multidie::launch<>(fp4_paged_logits_persistent<H, TB, Pair>, grid, 256, 0, stream, a); }\
    else { lightop::multidie::launch<>(fp4_paged_logits_grid<H, TB, Pair>, grid, 256, 0, stream, a); }\
} while (0)
#define FP4_DISPATCH_TB(H) do {                                                         \
    if (table_block_size == 64) { FP4_LAUNCH(H, 64, false); } else { FP4_LAUNCH(H, 8, false); } \
} while (0)
    // Cached scoring uses the live visible lengths inside the kernel. The
    // host only screens out launches whose entire output is short.
    const bool cached_dense = persistent && table_block_size == 64 &&
        heads <= 32 &&
        // Draft suffixes alone do not amortize the unpaired query-cache setup.
        max_context_len > 16 * kSplitKV + (pair ? 0 : rows_per_request - 1) &&
        get_fp4_device_info().reuse_dense_rows;
    switch (heads) {
        case 16:
            if (cached_dense) {
                if (pair) {
                    lightop::multidie::launch<>(fp4_paged_logits_row_reuse<16, true>, grid, 256, 0, stream, a);
                } else {
                    lightop::multidie::launch<>(fp4_paged_logits_row_reuse<16, false>, grid, 256, 0, stream, a);
                }
            } else if (pair) { FP4_LAUNCH(16, 64, true); } else { FP4_DISPATCH_TB(16); }
            break;
        case 32:
            if (cached_dense) {
                if (pair) {
                    lightop::multidie::launch<>(fp4_paged_logits_row_reuse<32, true>, grid, 256, 0, stream, a);
                } else {
                    lightop::multidie::launch<>(fp4_paged_logits_row_reuse<32, false>, grid, 256, 0, stream, a);
                }
            } else if (pair) { FP4_LAUNCH(32, 64, true); } else { FP4_DISPATCH_TB(32); }
            break;
        case 64: FP4_DISPATCH_TB(64); break;
    }
#undef FP4_DISPATCH_TB
#undef FP4_LAUNCH
    TORCH_CHECK(hipGetLastError() == hipSuccess, "paged_mqa_logits_fp4: launch failed");
    return out;
}

torch::Tensor paged_mqa_logits_fp4(
    const torch::Tensor& q, const torch::Tensor& q_sf, const torch::Tensor& kv_cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& block_table,
    const std::optional<torch::Tensor>& schedule_meta, int64_t max_context_len,
    int64_t table_block_size, std::optional<torch::Tensor> output, int64_t rows_per_request) {
    return paged_mqa_logits_fp4_impl(q, q_sf, kv_cache, weights, context_lens, block_table, schedule_meta,
                                     max_context_len, table_block_size, output, rows_per_request, nullptr);
}

torch::Tensor paged_mqa_logits_fp4_with_request_plan(
    const torch::Tensor& q, const torch::Tensor& q_sf, const torch::Tensor& kv_cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& block_table,
    const Fp4RequestPlan& plan, int64_t max_context_len,
    int64_t table_block_size, std::optional<torch::Tensor> output, int64_t rows_per_request) {
    return paged_mqa_logits_fp4_impl(q, q_sf, kv_cache, weights, context_lens, block_table, std::nullopt,
                                     max_context_len, table_block_size, output, rows_per_request, &plan);
}

torch::Tensor get_paged_mqa_logits_fp4_metadata(
    const torch::Tensor& context_lens, int64_t block_kv, int64_t num_sms,
    int64_t rows_per_request) {
    TORCH_CHECK(context_lens.is_cuda() && context_lens.dim() == 1 &&
                    context_lens.scalar_type() == at::kInt &&
                    context_lens.is_contiguous(),
                "get_paged_mqa_logits_fp4_metadata: context_lens must be a "
                "contiguous CUDA/HIP int32 vector");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(context_lens.device());
    TORCH_CHECK(block_kv == 64,
                "get_paged_mqa_logits_fp4_metadata: block_kv must be 64");
    TORCH_CHECK(num_sms > 0 && num_sms <= INT_MAX,
                "get_paged_mqa_logits_fp4_metadata: invalid num_sms");
    TORCH_CHECK(rows_per_request >= 1 && rows_per_request <= INT_MAX,
                "get_paged_mqa_logits_fp4_metadata: invalid rows_per_request");

    const int64_t batch64 = context_lens.numel();
    TORCH_CHECK(batch64 > 0 && batch64 <= INT_MAX,
                "get_paged_mqa_logits_fp4_metadata: invalid batch size");
    TORCH_CHECK(batch64 % rows_per_request == 0,
                "get_paged_mqa_logits_fp4_metadata: rows_per_request must "
                "divide batch");
    const bool pair = rows_per_request > 1 &&
        batch64 / rows_per_request >= kPagedMqaLogitsFp4PairMinRequests;
    const int64_t routes64 = pair
        ? batch64 / rows_per_request * ((rows_per_request + 1) / 2)
        : batch64;
    TORCH_CHECK(routes64 <= kPagedMqaLogitsFp4MaxScheduleRows,
                "get_paged_mqa_logits_fp4_metadata: route rows exceed the "
                "LDS planner limit");
    const int batch = static_cast<int>(batch64);
    const int routes = static_cast<int>(routes64);
    int scan_size = 1;
    while (scan_size < routes) scan_size <<= 1;

    const auto& device_info = get_fp4_device_info();
    TORCH_CHECK(num_sms == device_info.physical_cus,
                "get_paged_mqa_logits_fp4_metadata: num_sms must match the "
                "physical CU count (", device_info.physical_cus, ")");
    // gfx936 keeps four CTAs per CU for small/unpaired verification batches.
    // Eligible larger batches reserve eight; the device planner selects four
    // for fewer than 8192 live splits. Keep the measured gfx938 policy.
    const int max_ctas = device_info.logical_sms == 640 &&
        ((!pair && rows_per_request > 1) || routes < 16) ? 320 :
        device_info.logical_sms == 256 && (routes < 32 || pair)
        ? 128 : device_info.logical_sms;
    auto schedule = torch::empty({max_ctas + 1, 2}, context_lens.options());
    auto stream = at::hip::getCurrentHIPStream();
    if (device_info.balance_paired_tiles && pair && routes <= 64) {
        // The one-wave planner can use a 64-bit cost without increasing the
        // LDS limit for larger batches.
        fp4_paged_logits_metadata<true><<<1, kFp4PlannerThreads, scan_size * sizeof(uint64_t), stream>>>(
            context_lens.data_ptr<int>(), batch, routes, static_cast<int>(rows_per_request),
            pair, max_ctas, schedule.data_ptr<int>());
    } else {
        // One extra word for the small gfx938 row-reuse planner.
        const int words = scan_size + balance_row_schedule(max_ctas, pair, rows_per_request, routes);
        fp4_paged_logits_metadata<false><<<1, kFp4PlannerThreads, words * sizeof(uint32_t), stream>>>(
            context_lens.data_ptr<int>(), batch, routes, static_cast<int>(rows_per_request),
            pair, max_ctas, schedule.data_ptr<int>());
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess,
                "get_paged_mqa_logits_fp4_metadata: launch failed");
    return schedule;
}

}  // namespace lightop::deep_gemm
