// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/k2/bv64.cuh
// Original SHA256: 7efea4cedc2516e8efe6dda384d52fb63ca0afd5ec22f1300835c40d96ded742
#pragma once

// Production BV64 recurrence: VGPR-resident state with one workspace staging
// set and two 16 KiB LDS stages. BF16/FP16 compute supports matching 16-bit,
// mixed 16-bit, and FP32 state. The gfx936 normal-C and gfx938 LIT policies
// share this pipeline and its two-chunk workspace prefetch distance.
#include "common.cuh"
#include "../numeric_conversion.cuh"
#include <type_traits>

namespace lightop::glm_xt_kda_detail {
namespace k2 {
namespace bv64_detail {

// ---- LDS panels, producers, and fragment layout -----------------------------
namespace panels {

template <typename C>
struct ChunkInputs {
    uint32_t beta_raw_bits;
    uint32_t v_raw_bits[4];
    Packed16x4<C> inv_b, mqk_b;
};

// Make the long sequence's head/split blocks contiguous in dispatch order.
// Fixed batches use x-fastest block order.
struct BlockCoord { int seq, split, head; };
template <bool IsVarlen, int Splits>
__device__ __forceinline__ BlockCoord decode_block(int H) {
    if constexpr (IsVarlen) {
        const int linear = static_cast<int>(blockIdx.x) +
            static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x);
        const int per_seq = H * Splits;
        const int seq = linear / per_seq;
        const int rem = linear - seq * per_seq;
        return {seq, rem % Splits, rem / Splits};
    } else {
        const int x = static_cast<int>(blockIdx.x);
        return {x / Splits, x % Splits, static_cast<int>(blockIdx.y)};
    }
}


// Source-row permutation of the gfx936 normal-C layout: the projection's C
// columns then are tokens 4a + e (see Gfx936NormalC).
__device__ __forceinline__ int tau16(int row) {
    return ((row & 3) << 2) | (row >> 2);
}

template <bool Tau>
__device__ __forceinline__ int small_panel_source_bytes(int lane) {
    if constexpr (Tau) return (tau16(lane / 4) * kChunk + (lane % 4) * 4) * 2;
    else return lane * 8;
}

__device__ __forceinline__ auto make_output_buffer(void* base) {
    return __builtin_amdgcn_make_buffer_rsrc(base, 0, 0x80000000u, 0x00020000u);
}
using OutputBuffer = decltype(make_output_buffer(nullptr));

// Large aligned panels precede the small arrays so two complete stages fit
// exactly in 32 KiB. The beta panel occupies trailing padding.
template <typename C>
struct SharedStorageFull {
    using Elem = C;
    alignas(1024) C k_decayed[kTileElems];
    alignas(1024) C q_decayed[kTileElems];
    alignas(1024) C k_restored[kTileElems];
    alignas(1024) C v[kChunk * kBV64];
    alignas(128) float g_total_exp[kDim];
    alignas(128) C inv[kChunk * kChunk];
    alignas(128) C mqk[kChunk * kChunk];
    // DirectToLDS ushort loads zero-extend into one dword per physical lane.
    // One producer wave writes this panel; every wave reads the same tokens.
    alignas(128) uint32_t beta[kWave];
};
static_assert(sizeof(SharedStorageFull<bf16_t>) == 16 * 1024);
static_assert(sizeof(SharedStorageFull<fp16_t>) == 16 * 1024);
static_assert(offsetof(SharedStorageFull<bf16_t>, beta) == 15872);

// The V panel (16 tokens x 64 values, values contiguous) uses the MajorN64
// even-wrap layout of its two producer waves, so each wave reads its 16x16
// operand with one ds_read_m32x16 (load_chunk_inputs).
template <typename C>
using VPanel = memory::mn_major::Config<memory::mn_major::MajorN64, C, kBV64, kChunk, kChunk, 2>;

// Waves 0/1 issue one b128 each; tokens past the chunk get offset -1.
template <bool FullChunks, typename C>
__device__ __forceinline__ void issue_v_panel_async(
    C* lds_v, const C* v_ptr, int global_t0, int actual_len, int head_idx, int H,
    int d_v_block_base) {
    using Geo = typename VPanel<C>::Geo;
    VPanel<C>::check();
    static_assert(VPanel<C>::kAccessCount == 1);
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    int row, t;
    Geo::gmem_row_col(wave, lane, 0, row, t);
    const auto srd = memory::arch::make_raw_buffer_srd(
        v_ptr + static_cast<size_t>(global_t0) * H * kDim + head_idx * kDim);
    const int offset = FullChunks || t < actual_len ?
        (t * H * kDim + d_v_block_base + row) * static_cast<int>(sizeof(C)) : -1;
    // Same encoded even-wrap LDS target as issue_panel_impl.
    const int lds_offset = __builtin_amdgcn_readfirstlane(
        wave * memory::mn_major::kIssueElements * static_cast<int>(sizeof(C)) +
        (Geo::wrap_amount(wave & 1) << 16));
    auto* target = reinterpret_cast<int*>(reinterpret_cast<char*>(lds_v) + lds_offset);
    memory::arch::buffer_load_b128_to_lds_async(offset, target, srd);
}

template <bool Restored, bool Tau, typename C>
__device__ __forceinline__ void issue_cached_matrix_async(
    C* lds_base, memory::arch::int32x4_t srd, int base_offset) {
    using Config = std::conditional_t<Restored,
        memory::mn_major::Config<memory::mn_major::MajorN128, C, 128, 16, 16, 4>,
        memory::kmajor::Config<memory::kmajor::WideK, C, 16, 128, 128, 4>>;
    Config::check();
    static_assert(Config::kAccessCount == 1);
    using Geo = typename Config::Geo;
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    int row, column, wrap;
    Geo::gmem_row_col(wave, lane, 0, row, column);
    if constexpr (Restored) {
        wrap = Geo::wrap_amount(wave & 1);
    } else {
        int wrap_id, m_block_id;
        Geo::issue_coords(wave, wrap_id, m_block_id);
        wrap = Geo::wrap_amount(wrap_id);
        // Permute only the source row. The LDS target and consumer geometry
        // retain their bank distribution and b128 alignment.
        if constexpr (Tau) row = tau16(row);
    }
    const int offset = base_offset + (Restored ? column * kDim + row : row * kDim + column) *
        static_cast<int>(sizeof(C));
    // Use the geometry's encoded even-wrap LDS target.
    const int lds_offset = __builtin_amdgcn_readfirstlane(wave * 1024 + (wrap << 16));
    auto* target = reinterpret_cast<int*>(reinterpret_cast<char*>(lds_base) + lds_offset);
    memory::arch::buffer_load_b128_to_lds_async(offset, target, srd);
}

// KD/QD source permutation changes only logical rows, not LDS geometry.
template <bool Tau, typename C>
__device__ __forceinline__ void issue_project_panels_async(
    SharedStorageFull<C>& smem, const ConstWorkspaceView<kDim, kChunk, C>& workspace, int record) {
    issue_cached_matrix_async<false, Tau>(smem.k_decayed,
        memory::arch::make_raw_buffer_srd(workspace.k_decayed(record)), 0);
    issue_cached_matrix_async<false, Tau>(smem.q_decayed,
        memory::arch::make_raw_buffer_srd(workspace.q_decayed(record)), 0);
}

// KR/G: gfx936 stores G in normal-C fragment order; gfx938 uses natural order.
template <bool SwizzleG, typename C>
__device__ __forceinline__ void issue_update_panels_async(
    SharedStorageFull<C>& smem, const ConstWorkspaceView<kDim, kChunk, C>& workspace, int record) {
    memory::mn_major::prefetch_panel_async<
        memory::mn_major::MajorN128, C, 128, 16, 16, 4>(
            smem.k_restored, const_cast<C*>(workspace.k_restored(record)), 128, 0);
    const int tid = static_cast<int>(threadIdx.x);
    const auto srd = memory::arch::make_raw_buffer_srd(
        workspace.g_total_exp(record));
    if (tid < kDim) {
        const int key = SwizzleG ? (tid / 16) * 16 + (tid % 16) / 4 + 4 * (tid % 4) : tid;
        __builtin_amdgcn_raw_buffer_load_async_lds(srd,
            (__attribute__((address_space(3))) int*)(smem.g_total_exp + tid),
            sizeof(float), key * sizeof(float), 0, 0, 0);
    }
}

template <typename C>
__device__ __forceinline__ Packed16x4<C> pack_tau_a(const floatx4& values) {
    return {
        pack_compute_pair<C>(values[0], values[1]),
        pack_compute_pair<C>(values[2], values[3])};
}

// V (waves 0/1), INV + beta (wave 2) and Mqk (wave 3): 5/5/5/4 VMEM issues per
// wave together with the KD/QD/KR panels, one DirectToLDS batch.
template <bool FullChunks, bool Tau, typename C>
__device__ __forceinline__ void issue_aux_panels_async(
    SharedStorageFull<C>& smem, const C* v_ptr, const C* beta_ptr,
    const ConstWorkspaceView<kDim, kChunk, C>& workspace, int record,
    int global_t0, int actual_len, int head_idx, int H, int d_v_block_base) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    if (wave < 2) {
        issue_v_panel_async<FullChunks>(smem.v, v_ptr, global_t0, actual_len, head_idx, H,
            d_v_block_base);
    }
    if (wave == 2) {
        const auto inv_srd = memory::arch::make_raw_buffer_srd(workspace.inv(record));
        __builtin_amdgcn_raw_buffer_load_async_lds(inv_srd,
            (__attribute__((address_space(3))) int*)smem.inv, 8,
            small_panel_source_bytes<Tau>(lane), 0, 0, 0);
        const C* beta_base = beta_ptr + static_cast<size_t>(global_t0) * H + head_idx;
        const auto beta_srd = memory::arch::make_raw_buffer_srd(beta_base);
        const int beta_offset = lane < actual_len ? lane * H * sizeof(C) : -1;
        __builtin_amdgcn_raw_buffer_load_async_lds(beta_srd,
            (__attribute__((address_space(3))) int*)smem.beta, 2, beta_offset, 0, 0, 0);
    }
    if (wave == 3) {
        const auto mqk_srd = memory::arch::make_raw_buffer_srd(workspace.mqk(record));
        __builtin_amdgcn_raw_buffer_load_async_lds(mqk_srd,
            (__attribute__((address_space(3))) int*)smem.mqk, 8,
            small_panel_source_bytes<Tau>(lane), 0, 0, 0);
    }
}

// Beta, V (in token order 4a + e), INV and Mqk operands of one chunk from LDS.
template <bool Tau, typename C>
__device__ __forceinline__ ChunkInputs<C> load_chunk_inputs(SharedStorageFull<C>& smem) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int d_v = wave * 16 + (lane & 15);
    ChunkInputs<C> loads;
    loads.beta_raw_bits = smem.beta[lane];
    if constexpr (Tau || arch::kUseMmacLit) {
        // Tokens 4a + e of value column 16 wave + n are elements 0..3 of the
        // m32x16 read at m_base = 16 wave. Elements 4..7 are unused (for
        // wave 3 they wrap to other slots of the same panel).
        const auto v8 = memory::mn_major::ds_read_m32x16_tile<
            memory::mn_major::MajorN64, C, kBV64, kChunk, kChunk, 2>(smem.v, wave * 16, 0);
#pragma unroll
        for (int elem = 0; elem < 4; ++elem) {
            loads.v_raw_bits[elem] = static_cast<uint16_t>(v8[elem]);
        }
    } else {
#pragma unroll
        for (int elem = 0; elem < 4; ++elem) {
            const int t = arch::main_cd_column(lane, elem);
            loads.v_raw_bits[elem] = element_bits(smem.v[VPanel<C>::Geo::element_index(d_v, t)]);
        }
    }
    const int matrix_offset = (lane & 15) * kChunk + (lane >> 4) * 4;
    const auto inv = *reinterpret_cast<const uint32x2_t*>(smem.inv + matrix_offset);
    const auto mqk = *reinterpret_cast<const uint32x2_t*>(smem.mqk + matrix_offset);
    loads.inv_b = {inv[0], inv[1]};
    loads.mqk_b = {mqk[0], mqk[1]};
    return loads;
}

template <typename C>
__device__ __forceinline__ floatx4 unpack_c(Packed16x4<C> c) {
    return {
        element_to_float(element_from_bits<C>(static_cast<uint16_t>(c.lo))),
        element_to_float(element_from_bits<C>(static_cast<uint16_t>(c.lo >> 16))),
        element_to_float(element_from_bits<C>(static_cast<uint16_t>(c.hi))),
        element_to_float(element_from_bits<C>(static_cast<uint16_t>(c.hi >> 16)))};
}

template <typename C>
__device__ __forceinline__ Packed16x4<C> pack_c(const floatx4& c) {
    return {
        pack_compute_pair<C>(c[0], c[1]),
        pack_compute_pair<C>(c[2], c[3])};
}

// gfx936 normal-C state fragments -> projection A operands. Each K32 slab
// uses h0 for K32 + 8*(lane/16) + [0..3] and h1 for the following four keys.
// This grouping fixes the projection's reduction order; a natural C->A
// conversion of two K16 blocks would group the keys differently.
template <typename C>
__device__ __forceinline__ void state_c_to_project_a(
    Packed16x4<C> c0, Packed16x4<C> c1, const c_repack::PackCtx& ctx,
    uint32_t low_selector, uint32_t high_selector,
    Packed16x4<C>& h0, Packed16x4<C>& h1) {
    uint32_t r0 = c0.lo, r1 = c0.hi, r2 = c1.lo, r3 = c1.hi;
    c_repack::pack_xor_permute4(ctx.a, r0, r1, r2, r3);
    r1 = c_repack::pack_xor16(r1, ctx.off16);
    r2 = c_repack::pack_bpermute(r2, ctx.off32, 32);
    r3 = c_repack::pack_bpermute(r3, ctx.off48, 48);
    // Fold the post-route XOR bit0 exchange into byte-perm selectors.
    // XOR bit1 only swaps the two packed output words of each A tile.
    const uint32_t lo01 = c_repack::pack_byte_perm(r1, r0, low_selector);
    const uint32_t lo23 = c_repack::pack_byte_perm(r3, r2, low_selector);
    const uint32_t hi01 = c_repack::pack_byte_perm(r1, r0, high_selector);
    const uint32_t hi23 = c_repack::pack_byte_perm(r3, r2, high_selector);
    const bool bit1 = (ctx.a & 2) != 0;
    h0 = {bit1 ? lo23 : lo01, bit1 ? lo01 : lo23};
    h1 = {bit1 ? hi23 : hi01, bit1 ? hi01 : hi23};
}

struct UpdateOperands {
    memory::mn_major::shortx8_t kr;
    floatx4 g0, g1;
};

// KR fragment pair and the SwizzleG G values (normal-C fragment order) of the
// state fragments 2*KPair and 2*KPair+1.
template <int KPair, typename Storage>
__device__ __forceinline__ UpdateOperands load_update_operands(Storage& smem) {
    const int lane_group = (static_cast<int>(threadIdx.x) % kWave) >> 4;
    using C = typename Storage::Elem;
    UpdateOperands operands;
    operands.kr = memory::mn_major::ds_read_m32x16_tile<
        memory::mn_major::MajorN128, C, 128, 16, 16, 4>(
        smem.k_restored, KPair * 32, 0);
    // Both addresses are 16-byte aligned. Each lane gets its normal-C
    // G fragment in one wide read, without an extra cross-lane route.
    const float* base = smem.g_total_exp + KPair * 32 + lane_group * 4;
    operands.g0 = *reinterpret_cast<const floatx4*>(base);
    operands.g1 = *reinterpret_cast<const floatx4*>(base + 16);
    return operands;
}

}  // namespace panels

// ---- Architecture and state policies, recurrence operators ------------------

// gfx936: normal-C MMAC layout. C fragments of the projection come out in
// column order (lane group a, element e -> column a + 4e), so KD/QD/INV/Mqk
// source rows are read in tau16 order (the C columns then are tokens 4a + e)
// and the state fragments are routed lane-to-lane into A operands.
struct Gfx936NormalC {
    static constexpr bool kGfx938 = false;
    static constexpr bool kTau16 = true;
    static constexpr bool kPiState = false;
    static constexpr CDLayout kCD = CDLayout::Normal;
};

// gfx938: every MMAC uses the LIT output layout (lane group a, element e ->
// column 4a + e, the physical A-operand layout), so tokens come out in natural
// order and no source row permutation is needed. The state columns are kept in
// "pi" order: fragment 2m of a K32 slab holds columns 32m + 8a + [0..3] and
// fragment 2m+1 columns 32m + 8a + [4..7] for lane group a. Those are exactly
// the projection MMAC's A operands (h0, h1), so neither the
// projection nor the state IO needs a cross-lane step. The update MMAC writes
// fragments in that order because KR is written to LDS with its 8-byte column
// quads rearranged (see store_staging); G is then read as 8 contiguous floats.
struct Gfx938Lit {
    static constexpr bool kGfx938 = true;
    static constexpr bool kTau16 = false;
    static constexpr bool kPiState = true;
    static constexpr CDLayout kCD = CDLayout::Interleaved4;
};

using panels::pack_c;
using panels::unpack_c;

// ---- State registers -------------------------------------------------------

// Named members and compile-time access prevent a dynamically indexed private
// array.
template <typename T>
struct Frag8 {
    T k0, k1, k2, k3, k4, k5, k6, k7;

    template <int KBlock>
    __device__ __forceinline__ T& get() {
        static_assert(KBlock >= 0 && KBlock < 8);
        if constexpr (KBlock == 0) return k0;
        else if constexpr (KBlock == 1) return k1;
        else if constexpr (KBlock == 2) return k2;
        else if constexpr (KBlock == 3) return k3;
        else if constexpr (KBlock == 4) return k4;
        else if constexpr (KBlock == 5) return k5;
        else if constexpr (KBlock == 6) return k6;
        else return k7;
    }

    template <int KBlock>
    __device__ __forceinline__ const T& get() const {
        static_assert(KBlock >= 0 && KBlock < 8);
        if constexpr (KBlock == 0) return k0;
        else if constexpr (KBlock == 1) return k1;
        else if constexpr (KBlock == 2) return k2;
        else if constexpr (KBlock == 3) return k3;
        else if constexpr (KBlock == 4) return k4;
        else if constexpr (KBlock == 5) return k5;
        else if constexpr (KBlock == 6) return k6;
        else return k7;
    }
};

// 4x4 word transpose over the lane groups {l, l+16, l+32, l+48} that share one
// state row: afterwards, lane group a holds word a of every source group k in
// slot k. It is its own inverse.
template <typename T>
__device__ __forceinline__ void transpose4(const c_repack::PackCtx& ctx, T (&w)[4]) {
    T out[4];
    c_repack::pack_interleaved4(ctx, w, out);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = out[i];
}

__device__ __forceinline__ int state_row(int d_v_block_base) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    return d_v_block_base + wave * 16 + (lane & 15);
}

__device__ __forceinline__ int lane_group() {
    return (static_cast<int>(threadIdx.x) % kWave) >> 4;
}

// ---- Matching compute/state ------------------------------------------------------------
//
// Global IO is four 128-bit accesses per lane: round q covers columns
// 32q..32q+31, and lane group g owns the 8 contiguous columns 32q + 8g.. .
//  * pi layout (gfx938): fragment 2q takes the first four columns and fragment
//    2q+1 the last four. No cross-lane work.
//  * gfx936 normal-C: the columns are regrouped into the words (g', g'+4) that
//    normal-C fragments hold, the four words are transposed across the lane
//    groups, and the result is the fragment pair (2q, 2q+1).
template <typename ArchT, typename C>
struct QuantizedState {
    using Arch = ArchT;
    using Elem = C;
    using ComputeElem = C;
    static constexpr bool kFp32 = false;

    struct Regs {
        Frag8<Packed16x4<C>> mirror;  // the quantized state itself
    };
    struct Raw {
        uint32x4_t v[4];
    };

    template <int K>
    __device__ __forceinline__ static floatx4 value(const Regs& r) {
        return unpack_c(r.mirror.template get<K>());
    }
    template <int K>
    __device__ __forceinline__ static void commit(Regs& r, const floatx4& next) {
        r.mirror.template get<K>() = pack_c<C>(next);
    }
    template <int K>
    __device__ __forceinline__ static const Packed16x4<C>& mirror(const Regs& r) {
        return r.mirror.template get<K>();
    }

    template <int K = 0>
    __device__ __forceinline__ static void zero(Regs& r) {
        r.mirror.template get<K>() = Packed16x4<C>{0u, 0u};
        if constexpr (K + 1 < 8) zero<K + 1>(r);
    }

    __device__ __forceinline__ static Raw zero_raw() {
        Raw raw;
#pragma unroll
        for (int q = 0; q < 4; ++q) raw.v[q] = uint32x4_t{0u, 0u, 0u, 0u};
        return raw;
    }

    // row: this lane's state row (element 0).
    __device__ __forceinline__ static Raw issue_load(const Elem* row) {
        const int g = lane_group();
        Raw raw;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            raw.v[q] = *reinterpret_cast<const uint32x4_t*>(row + 32 * q + 8 * g);
        }
        return raw;
    }

    // Raw -> memory, unchanged (initial state copied to an intermediate slot).
    __device__ __forceinline__ static void store_raw(Elem* row, const Raw& raw) {
        const int g = lane_group();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            *reinterpret_cast<uint32x4_t*>(row + 32 * q + 8 * g) = raw.v[q];
        }
    }

    template <int Q = 0>
    __device__ __forceinline__ static void finish_load(
        Regs& r, const Raw& raw, const c_repack::PackCtx& ctx) {
        const uint32x4_t w = raw.v[Q];
        if constexpr (Arch::kPiState) {
            (void)ctx;
            r.mirror.template get<2 * Q>() = {w[0], w[1]};
            r.mirror.template get<2 * Q + 1>() = {w[2], w[3]};
        } else {
            // W[g'] = (column g', column g'+4) of this lane group's 8 columns.
            uint32_t t[4] = {
                c_repack::pack_byte_perm(w[2], w[0], 0x05040100),
                c_repack::pack_byte_perm(w[2], w[0], 0x07060302),
                c_repack::pack_byte_perm(w[3], w[1], 0x05040100),
                c_repack::pack_byte_perm(w[3], w[1], 0x07060302)};
            transpose4(ctx, t);
            r.mirror.template get<2 * Q>() = {t[0], t[1]};
            r.mirror.template get<2 * Q + 1>() = {t[2], t[3]};
        }
        if constexpr (Q + 1 < 4) finish_load<Q + 1>(r, raw, ctx);
    }

    template <int Q = 0>
    __device__ __forceinline__ static void store(
        const Regs& r, Elem* row, const c_repack::PackCtx& ctx) {
        const Packed16x4<C> a = r.mirror.template get<2 * Q>();
        const Packed16x4<C> b = r.mirror.template get<2 * Q + 1>();
        uint32x4_t out;
        if constexpr (Arch::kPiState) {
            (void)ctx;
            out = {a.lo, a.hi, b.lo, b.hi};
        } else {
            uint32_t t[4] = {a.lo, a.hi, b.lo, b.hi};
            transpose4(ctx, t);  // t[k] = W[k] of this lane group
            out = {
                c_repack::pack_byte_perm(t[1], t[0], 0x05040100),
                c_repack::pack_byte_perm(t[3], t[2], 0x05040100),
                c_repack::pack_byte_perm(t[1], t[0], 0x07060302),
                c_repack::pack_byte_perm(t[3], t[2], 0x07060302)};
        }
        __builtin_nontemporal_store(out, reinterpret_cast<uint32x4_t*>(row + 32 * Q + 8 * lane_group()));
        if constexpr (Q + 1 < 4) store<Q + 1>(r, row, ctx);
    }
};

// ---- FP32 accumulator (FP32 or mixed-type state) ------------------------------------------------------------
//
// Eight accesses per lane: 128-bit for FP32 IO, 64-bit for 16-bit IO.
//  * pi layout (gfx938): fragment K reads the 4 floats at 32(K/2) + 8g + 4(K%2).
//  * gfx936 normal-C: block kb, lane group g holds the 4 contiguous columns
//    16kb + 4g.., and one word transpose yields the fragment (column
//    16kb + a + 4e at slot e).
template <typename ArchT, typename C, typename S>
struct AccumulatorState {
    using Arch = ArchT;
    using Elem = S;
    using ComputeElem = C;
    using Io = std::conditional_t<std::is_same_v<S, float>, floatx4, uint32x2_t>;
    static constexpr bool kFp32 = true;

    struct Regs {
        Frag8<floatx4> value;          // FP32 accumulator
        Frag8<Packed16x4<C>> mirror;    // compute-type copy used by projection
    };
    struct Raw {
        Io v[8];
    };

    __device__ __forceinline__ static int offset(int k) {
        const int g = lane_group();
        return Arch::kPiState ? 32 * (k >> 1) + 8 * g + 4 * (k & 1) : 16 * k + 4 * g;
    }

    template <int K>
    __device__ __forceinline__ static floatx4 value(const Regs& r) {
        return r.value.template get<K>();
    }
    template <int K>
    __device__ __forceinline__ static void commit(Regs& r, const floatx4& next) {
        r.value.template get<K>() = next;
        r.mirror.template get<K>() = pack_c<C>(next);
    }
    template <int K>
    __device__ __forceinline__ static const Packed16x4<C>& mirror(const Regs& r) {
        return r.mirror.template get<K>();
    }

    template <int K = 0>
    __device__ __forceinline__ static void zero(Regs& r) {
        r.value.template get<K>() = zero4();
        r.mirror.template get<K>() = Packed16x4<C>{0u, 0u};
        if constexpr (K + 1 < 8) zero<K + 1>(r);
    }

    __device__ __forceinline__ static Raw zero_raw() {
        Raw raw;
#pragma unroll
        for (int k = 0; k < 8; ++k) raw.v[k] = Io{};
        return raw;
    }

    __device__ __forceinline__ static Raw issue_load(const Elem* row) {
        Raw raw;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            raw.v[k] = *reinterpret_cast<const Io*>(row + offset(k));
        }
        return raw;
    }

    __device__ __forceinline__ static void store_raw(Elem* row, const Raw& raw) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            *reinterpret_cast<Io*>(row + offset(k)) = raw.v[k];
        }
    }

    template <int K = 0>
    __device__ __forceinline__ static void finish_load(
        Regs& r, const Raw& raw, const c_repack::PackCtx& ctx) {
        floatx4 loaded;
        if constexpr (std::is_same_v<S, float>) {
            loaded = raw.v[K];
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                loaded[e] = element_to_float(element_from_bits<S>(
                    static_cast<uint16_t>(raw.v[K][e / 2] >> ((e & 1) * 16))));
            }
        }
        floatx4 value;
        if constexpr (Arch::kPiState) {
            (void)ctx;
            value = loaded;
        } else {
            float t[4] = {loaded[0], loaded[1], loaded[2], loaded[3]};
            transpose4(ctx, t);
            value = floatx4{t[0], t[1], t[2], t[3]};
        }
        r.value.template get<K>() = value;
        r.mirror.template get<K>() = pack_c<C>(value);
        if constexpr (K + 1 < 8) finish_load<K + 1>(r, raw, ctx);
    }

    // Fragment K in memory order: the four key columns at offset(K).
    template <int K>
    __device__ __forceinline__ static floatx4 memory_order(
        const Regs& r, const c_repack::PackCtx& ctx) {
        const floatx4 v = r.value.template get<K>();
        if constexpr (Arch::kPiState) {
            (void)ctx;
            return v;
        } else {
            float t[4] = {v[0], v[1], v[2], v[3]};
            transpose4(ctx, t);
            return floatx4{t[0], t[1], t[2], t[3]};
        }
    }

    // FP16 stochastic writeback: one Philox block per fragment pair (8
    // values). row_subsequence carries this lane's row; the pair's first key
    // column completes the group. Rounds: Philox rounds (10 or 7).
    template <int Rounds, typename RngKey, int Q = 0>
    __device__ __forceinline__ static void store_sr(
        const Regs& r, Elem* row, const c_repack::PackCtx& ctx,
        const RngKey& key, uint64_t row_subsequence) {
        static_assert(std::is_same_v<S, fp16_t>);
        const floatx4 a = memory_order<2 * Q>(r, ctx);
        const floatx4 b = memory_order<2 * Q + 1>(r, ctx);
        const float x[8] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        const sr::Block block = sr::philox<Rounds>(key, row_subsequence | offset(2 * Q));
        uint32_t packed[4];
        numeric::StochasticArrayConverter<fp16_t, float, 8>::convert(x, block.w, packed);
        __builtin_nontemporal_store(uint32x2_t{packed[0], packed[1]},
            reinterpret_cast<uint32x2_t*>(row + offset(2 * Q)));
        __builtin_nontemporal_store(uint32x2_t{packed[2], packed[3]},
            reinterpret_cast<uint32x2_t*>(row + offset(2 * Q + 1)));
        if constexpr (Q + 1 < 4) store_sr<Rounds, RngKey, Q + 1>(r, row, ctx, key, row_subsequence);
    }

    template <int K = 0>
    __device__ __forceinline__ static void store(
        const Regs& r, Elem* row, const c_repack::PackCtx& ctx) {
        const floatx4 out = memory_order<K>(r, ctx);
        if constexpr (std::is_same_v<S, float>) {
            __builtin_nontemporal_store(out, reinterpret_cast<floatx4*>(row + offset(K)));
        } else {
            const uint32x2_t packed = {pack_compute_pair<S>(out[0], out[1]),
                                       pack_compute_pair<S>(out[2], out[3])};
            __builtin_nontemporal_store(packed, reinterpret_cast<uint32x2_t*>(row + offset(K)));
        }
        if constexpr (K + 1 < 8) store<K + 1>(r, row, ctx);
    }
};

// ---- Projection and update (generic over State) ----------------------------

template <typename State, int KPair = 0, typename Storage>
__device__ __forceinline__ void project_state(
    Storage& smem, const typename State::Regs& state,
    const c_repack::PackCtx& ctx, uint32_t low_selector, uint32_t high_selector,
    floatx4& pk, floatx4& pq) {
    using Arch = typename State::Arch;
    using C = typename State::ComputeElem;
    constexpr int k_global = KPair * 32;
    const auto kv = memory::kmajor::ds_read_mmac_tile<
        memory::kmajor::WideK, C, 16, 128, 128, 4>(smem.k_decayed, 0, k_global);
    const auto qv = memory::kmajor::ds_read_mmac_tile<
        memory::kmajor::WideK, C, 16, 128, 128, 4>(smem.q_decayed, 0, k_global);
    Packed16x4<C> h0, h1;
    if constexpr (Arch::kPiState) {
        // The fragments already are the A operands of the two K16 halves.
        (void)ctx; (void)low_selector; (void)high_selector;
        h0 = State::template mirror<KPair * 2>(state);
        h1 = State::template mirror<KPair * 2 + 1>(state);
    } else {
        panels::state_c_to_project_a(
            State::template mirror<KPair * 2>(state),
            State::template mirror<KPair * 2 + 1>(state),
            ctx, low_selector, high_selector, h0, h1);
    }
    const Packed16x4<C> k0 = {kv[0], kv[1]}, k1 = {kv[2], kv[3]};
    const Packed16x4<C> q0 = {qv[0], qv[1]}, q1 = {qv[2], qv[3]};
    mmac_f32_16x16x16<Arch::kCD, Transpose::No>(h0, k0, pk);
    mmac_f32_16x16x16<Arch::kCD, Transpose::No>(h0, q0, pq);
    mmac_f32_16x16x16<Arch::kCD, Transpose::No>(h1, k1, pk);
    mmac_f32_16x16x16<Arch::kCD, Transpose::No>(h1, q1, pq);
    if constexpr (KPair + 1 < 4) {
        project_state<State, KPair + 1>(smem, state, ctx,
            low_selector, high_selector, pk, pq);
    }
}

// KR fragment pair and the G values of the fragments 2*KPair and 2*KPair+1.
template <typename Arch, int KPair, typename Storage>
__device__ __forceinline__ panels::UpdateOperands load_update_operands(Storage& smem) {
    using C = typename Storage::Elem;
    if constexpr (!Arch::kPiState) {
        return panels::load_update_operands<KPair>(smem);
    } else {
        panels::UpdateOperands operands;
        operands.kr = memory::mn_major::ds_read_m32x16_tile<
            memory::mn_major::MajorN128, C, 128, 16, 16, 4>(
            smem.k_restored, KPair * 32, 0);
        // pi layout: lane group a owns columns 32 KPair + 8a + [0..7].
        const float* base = smem.g_total_exp + KPair * 32 + lane_group() * 8;
        operands.g0 = *reinterpret_cast<const floatx4*>(base);
        operands.g1 = *reinterpret_cast<const floatx4*>(base + 4);
        return operands;
    }
}

template <typename State, int KBlock>
__device__ __forceinline__ void update_tile(
    typename State::Regs& state, const floatx4& delta, const floatx4& g) {
    floatx4 old = State::template value<KBlock>(state);
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        old[elem] = fmaf(old[elem], g[elem], delta[elem]);
    }
    // The compute mirror is re-rounded at every chunk boundary, before the next
    // projection; FP32 state keeps the unrounded value as well.
    State::template commit<KBlock>(state, old);
}

template <typename State, int KPair, typename C>
__device__ __forceinline__ void apply_update_operands(
    typename State::Regs& state, Packed16x4<C> u_a,
    const panels::UpdateOperands& operands) {
    using Arch = typename State::Arch;
    const short* rs = reinterpret_cast<const short*>(&operands.kr);
    const Packed16x4<C> b0 = common_detail::pack_short4<C>(rs);
    const Packed16x4<C> b1 = common_detail::pack_short4<C>(rs + 4);
    floatx4 delta0 = zero4(), delta1 = zero4();
    mmac_f32_16x16x16<Arch::kCD, Transpose::No>(u_a, b0, delta0);
    mmac_f32_16x16x16<Arch::kCD, Transpose::No>(u_a, b1, delta1);
    update_tile<State, KPair * 2>(state, delta0, operands.g0);
    update_tile<State, KPair * 2 + 1>(state, delta1, operands.g1);
}

template <typename State, int KPair = 0, typename Storage, typename C>
__device__ __forceinline__ void update_state_pipelined(
    Storage& smem, typename State::Regs& state, Packed16x4<C> u_a,
    const panels::UpdateOperands& current) {
    if constexpr (KPair + 1 < 4) {
        // One KPair lookahead: request the next KR/G while this pair's MMACs
        // and packs cover the LDS latency.
        const auto next = load_update_operands<typename State::Arch, KPair + 1>(smem);
        apply_update_operands<State, KPair>(state, u_a, current);
        update_state_pipelined<State, KPair + 1>(smem, state, u_a, next);
    } else {
        apply_update_operands<State, KPair>(state, u_a, current);
    }
}

// (v - pk) * beta in token order 4a + e, packed as an A operand.
template <typename Arch, typename C>
__device__ __forceinline__ Packed16x4<C> build_residual_a(
    const panels::ChunkInputs<C>& loads, int actual_len, const floatx4& pk) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    C beta_source = element_from_bits<C>(0);
    if (lane < actual_len) {
        beta_source = float_to_element<C>(sigmoid_exp2(element_to_float(
            element_from_bits<C>(static_cast<uint16_t>(loads.beta_raw_bits)))));
    }
    C beta_a[4];
    common_detail::broadcast_beta_active(beta_source, beta_a);
    floatx4 scaled;
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const C v = element_from_bits<C>(static_cast<uint16_t>(loads.v_raw_bits[elem]));
        // Preserve the subtraction, multiplication and compute-type boundary.
        // FP16 fast-math contraction can affect rounding; the FP16 oracle
        // tests check the numerical tolerance.
        scaled[elem] = (element_to_float(v) - pk[elem]) * element_to_float(beta_a[elem]);
    }
    return panels::pack_tau_a<C>(scaled);
}

template <typename Arch, typename C>
__device__ __forceinline__ Packed16x4<C> compute_u(Packed16x4<C> inv_b, Packed16x4<C> residual_a) {
    floatx4 u_c = zero4();
    mmac_f32_16x16x16<Arch::kCD, Transpose::No>(residual_a, inv_b, u_c);
    return panels::pack_tau_a<C>(u_c);
}

// ---- Workspace VGPR staging ---------------------------------------------
//
// Each wave stages exactly the workspace bytes it would otherwise write by
// DirectToLDS: KD/QD/KR (one b128 each), plus G (waves 0/1), INV (wave 2) or
// Mqk (wave 3) as one dwordx2. Every wave issues the same four loads with no
// branch, so the compiler sees one VMEM count on every path and keeps exact
// partial vmcnt waits.
template <typename C>
using KdGeo = typename memory::kmajor::Config<memory::kmajor::WideK, C, 16, 128, 128, 4>::Geo;
template <typename C>
using KrGeo = typename memory::mn_major::Config<memory::mn_major::MajorN128, C, 128, 16, 16, 4>::Geo;

struct Staging {
    memory::arch::uint32x4_t kd, qd, kr;
    uint32x2_t small;  // G in .x (waves 0/1) | INV (wave 2) | Mqk (wave 3)
};

template <typename Arch, typename C>
__device__ __forceinline__ void load_staging(
    Staging& s, const ConstWorkspaceView<kDim, kChunk, C>& ws, int record) {
    using memory::arch::uint32x4_t;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid / kWave;
    const int lane = tid % kWave;
    int row, col;
    KdGeo<C>::gmem_row_col(wave, lane, 0, row, col);
    // tau16 permutes only the source row, as in issue_cached_matrix_async.
    const int kq = (Arch::kTau16 ? panels::tau16(row) : row) * kDim + col;
    s.kd = *reinterpret_cast<const uint32x4_t*>(ws.k_decayed(record) + kq);
    s.qd = *reinterpret_cast<const uint32x4_t*>(ws.q_decayed(record) + kq);
    KrGeo<C>::gmem_row_col(wave, lane, 0, row, col);
    s.kr = *reinterpret_cast<const uint32x4_t*>(ws.k_restored(record, col, row));
    // G is one float per lane; the dwordx2 also reads the following float,
    // which stays inside the workspace because the gate section is followed by
    // INV. gfx936 keeps the SwizzleG producer order (column a + 4e of the
    // normal-C fragments); the pi layout reads G in natural column order.
    const int key = Arch::kPiState ? tid : (tid / 16) * 16 + (tid % 16) / 4 + 4 * (tid % 4);
    const char* g_addr = reinterpret_cast<const char*>(
        ws.g_total_exp(record, key & (kDim - 1)));
    const char* pair_addr = reinterpret_cast<const char*>(ws.small_matrix(record, wave != 2)) +
        panels::small_panel_source_bytes<Arch::kTau16>(lane);
    typedef uint32x2_t uint32x2_a4 __attribute__((aligned(4)));  // G is dword aligned
    s.small = *reinterpret_cast<const uint32x2_a4*>(wave < 2 ? g_addr : pair_addr);
}

// Writes each lane's staged bytes where the DirectToLDS producer would have
// put them, computed from the consumer geometry.
template <typename Arch, typename C>
__device__ __forceinline__ void store_staging(
    panels::SharedStorageFull<C>& smem, const Staging& s) {
    using memory::arch::uint32x4_t;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid / kWave;
    const int lane = tid % kWave;
    int row, col;
    KdGeo<C>::gmem_row_col(wave, lane, 0, row, col);
    const int kd_elem = KdGeo<C>::element_index(row, col);
    *reinterpret_cast<uint32x4_t*>(smem.k_decayed + kd_elem) = s.kd;
    *reinterpret_cast<uint32x4_t*>(smem.q_decayed + kd_elem) = s.qd;
    KrGeo<C>::gmem_row_col(wave, lane, 0, row, col);
    if constexpr (!Arch::kPiState) {
        *reinterpret_cast<uint32x4_t*>(smem.k_restored + KrGeo<C>::element_index(row, col)) = s.kr;
    } else {
        // row = first state column of this lane's 8-column chunk, col = token.
        // Rearrange the two 8-byte column quads so that, per K32 slab with
        // quads Q0..Q7, the four chunks hold (Q0,Q2) (Q4,Q6) (Q1,Q3) (Q5,Q7):
        // the update MMAC's tile 0 columns 4a+e then are state columns 8a+e and
        // tile 1 columns 8a+4+e, which is the pi layout of the state fragments.
        const int chunk = row >> 3;
        const int slab = chunk & ~3;
        const int j = chunk & 3;
        const int half = (j & 1) * 4;  // elements
        C* even = smem.k_restored + KrGeo<C>::element_index((slab + (j >> 1)) * 8, col) + half;
        C* odd = smem.k_restored + KrGeo<C>::element_index((slab + 2 + (j >> 1)) * 8, col) + half;
        *reinterpret_cast<uint32x2_t*>(even) = uint32x2_t{s.kr[0], s.kr[1]};
        *reinterpret_cast<uint32x2_t*>(odd) = uint32x2_t{s.kr[2], s.kr[3]};
    }
    if (wave < 2) {
        reinterpret_cast<uint32_t*>(smem.g_total_exp)[tid] = s.small[0];
    } else {
        reinterpret_cast<uint32x2_t*>(wave == 2 ? smem.inv : smem.mqk)[lane] = s.small;
    }
}

// V (waves 0/1) and beta (wave 2) DirectToLDS.
template <bool FullChunks, typename C>
__device__ __forceinline__ void issue_v_beta_async(
    panels::SharedStorageFull<C>& smem, const C* v_ptr,
    const C* beta_ptr, int global_t0, int actual_len, int head_idx, int H,
    int d_v_block_base) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    if (wave < 2) {
        panels::issue_v_panel_async<FullChunks>(smem.v, v_ptr, global_t0, actual_len,
            head_idx, H, d_v_block_base);
    }
    if (wave == 2) {
        const auto srd = memory::arch::make_raw_buffer_srd(
            beta_ptr + static_cast<size_t>(global_t0) * H + head_idx);
        const int offset = lane < actual_len ? lane * H * static_cast<int>(sizeof(C)) : -1;
        __builtin_amdgcn_raw_buffer_load_async_lds(srd,
            (__attribute__((address_space(3))) int*)smem.beta, 2, offset, 0, 0, 0);
    }
}

// out = pq + u * Mqk, rounded to the compute type C.
// With BufferOutput the four b16 stores are issued unconditionally; tokens
// past the chunk get offset -1, which the buffer range check drops. A fixed
// store count on every path keeps the staged vmcnt waits exact on tail and
// varlen chunks as well.
template <typename Arch, bool FullChunks, bool BufferOutput, typename C>
__device__ __forceinline__ void store_output(
    Packed16x4<C> mqk_b, C* out_ptr, int global_t0, int chunk,
    int actual_len, int head_idx, int H, int d_v_block_base,
    panels::OutputBuffer output_srd, const floatx4& pq, Packed16x4<C> u_a) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int d_v_local = wave * 16 + (lane & 15);
    floatx4 corr = zero4();
    mmac_f32_16x16x16<Arch::kCD, Transpose::No>(u_a, mqk_b, corr);
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const int t = (lane >> 4) * 4 + elem;  // token order 4a + e
        const uint16_t bits = element_bits(float_to_element<C>(pq[elem] + corr[elem]));
        if constexpr (BufferOutput) {
            const int offset = FullChunks || t < actual_len ?
                ((chunk * kChunk + t) * H * kDim + d_v_local) * static_cast<int>(sizeof(C)) : -1;
            __builtin_amdgcn_raw_buffer_store_b16(
                static_cast<short>(bits), output_srd, offset, 0, 0);
        } else if (FullChunks || t < actual_len) {
            out_ptr[static_cast<size_t>(global_t0 + t) * H * kDim +
                    head_idx * kDim + d_v_block_base + d_v_local] = element_from_bits<C>(bits);
        }
    }
}

__device__ __forceinline__ size_t state_offset(int64_t slot, int head, int H) {
    return (static_cast<size_t>(slot) * H + head) * kDim * kDim;
}


// Chunk driver for bv64_body, expanded in place (it uses `process`, `t_tiles` and
// `HasIntermediateState` from there). process(chunk, segment, last) runs
// one chunk; chunk c runs
// segment c % kPeriod, so the LDS stage parity and the intermediate
// dump (segment 3, the chunk that completes a 64-token block) are
// compile-time per call, and only the last chunk (the only one that can be
// partial) pays for the tail masks. In-place macro expansion avoids an extra
// lambda layer that can change the compiler's VMEM wait placement.
#define FLASH_KDA_BV64_RUN_CHUNKS()                                                 \
        constexpr int kPeriod = HasIntermediateState ? 4 : 2;                            \
        using S0 = std::integral_constant<int, 0>;                                       \
        using S1 = std::integral_constant<int, 1>;                                       \
        using S2 = std::integral_constant<int, 2>;                                       \
        using S3 = std::integral_constant<int, 3>;                                       \
        using Body = std::false_type;                                                    \
        using Last = std::true_type;                                                     \
        /* Runs the final `remaining` (1..kPeriod) chunks, starting at chunk 2 */        \
        /* modulo kPeriod, with the last one flagged Last. */                            \
        const auto tail = [&](int chunk, int remaining) __attribute__((always_inline)) { \
            if constexpr (kPeriod == 2) {                                                \
                /* segments 0, 1 */                                                      \
                if (remaining == 2) {                                                    \
                    process(chunk, S0{}, Body{});                                        \
                    process(chunk + 1, S1{}, Last{});                                    \
                } else {                                                                 \
                    process(chunk, S0{}, Last{});                                        \
                }                                                                        \
            } else {                                                                     \
                /* segments 2, 3, 0, 1 */                                                \
                if (remaining == 4) {                                                    \
                    process(chunk, S2{}, Body{});                                        \
                    process(chunk + 1, S3{}, Body{});                                    \
                    process(chunk + 2, S0{}, Body{});                                    \
                    process(chunk + 3, S1{}, Last{});                                    \
                } else if (remaining == 3) {                                             \
                    process(chunk, S2{}, Body{});                                        \
                    process(chunk + 1, S3{}, Body{});                                    \
                    process(chunk + 2, S0{}, Last{});                                    \
                } else if (remaining == 2) {                                             \
                    process(chunk, S2{}, Body{});                                        \
                    process(chunk + 1, S3{}, Last{});                                    \
                } else {                                                                 \
                    process(chunk, S2{}, Last{});                                        \
                }                                                                        \
            }                                                                            \
        };                                                                               \
        /* Peel chunks 0/1 so the loop is entered only from a steady-state */            \
        /* chunk; otherwise the prologue's shorter VMEM history merges into the */       \
        /* loop header and the compiler tightens every staged wait. The last */          \
        /* chunk is peeled after the loop. */                                            \
        if (t_tiles >= 3) {                                                              \
            process(0, S0{}, Body{});                                                    \
            process(1, S1{}, Body{});                                                    \
            int chunk = 2;                                                               \
            if constexpr (kPeriod == 2) {                                                \
                for (; chunk + 2 < t_tiles; chunk += 2) {                                \
                    process(chunk, S0{}, Body{});                                        \
                    process(chunk + 1, S1{}, Body{});                                    \
                }                                                                        \
            } else {                                                                     \
                for (; chunk + 4 < t_tiles; chunk += 4) {                                \
                    process(chunk, S2{}, Body{});                                        \
                    process(chunk + 1, S3{}, Body{});                                    \
                    process(chunk + 2, S0{}, Body{});                                    \
                    process(chunk + 3, S1{}, Body{});                                    \
                }                                                                        \
            }                                                                            \
            tail(chunk, t_tiles - chunk);                                                \
        } else if (t_tiles == 2) {                                                       \
            process(0, S0{}, Body{});                                                    \
            process(1, S1{}, Last{});                                                    \
        } else if (t_tiles == 1) {                                                       \
            process(0, S0{}, Last{});                                                    \
        }                                                                                \
        do {} while (0)

}  // namespace bv64_detail

// ---- Feature specialization and kernel --------------------------------------

// DirectFinal_: only the last CP segment writes the raw sequence's final
// state, using CpSegArgs. Entrance type and rounding are independent policies.
template <bool HasStateIn_, bool HasStateOut_, bool IsVarlen_,
          bool HasIntermediate_, bool FullChunks_, bool BufferOutput_,
          bool DirectFinal_ = false>
struct Bv64Features {
    static constexpr bool HasStateIn = HasStateIn_;
    static constexpr bool HasStateOut = HasStateOut_;
    static constexpr bool IsVarlen = IsVarlen_;
    static constexpr bool HasIntermediate = HasIntermediate_;
    static constexpr bool FullChunks = FullChunks_;
    static constexpr bool BufferOutput = BufferOutput_;
    static constexpr bool DirectFinal = DirectFinal_;
};

template <class Arch, typename C, class State, class Feat, Rounding R,
          typename EntranceT>
__device__ __forceinline__
void bv64_body(
    const C* v_ptr, const C* beta_ptr,
    const void* initial_state_ptr, void* final_state_ptr, C* out_ptr,
    void* workspace_ptr, int workspace_record_stride, int T_total, int H, int N,
    const int64_t* cu_seqlens_ptr, const int32_t* state_indices_ptr,
    void* intermediate_states_ptr, const SrRngArgs& rng, const CpSegArgs& cp) {
    constexpr bool HasStateIn = Feat::HasStateIn;
    constexpr bool HasStateOut = Feat::HasStateOut;
    constexpr bool IsVarlen = Feat::IsVarlen;
    constexpr bool HasIntermediateState = Feat::HasIntermediate;
    constexpr bool FullChunks = Feat::FullChunks;
    constexpr bool BufferOutput = Feat::BufferOutput;
    constexpr bool DirectFinal = Feat::DirectFinal;
    constexpr bool MixedEntrance = !std::is_same_v<EntranceT, typename State::Elem>;
    static_assert(!FullChunks || !IsVarlen, "full chunks require fixed-length sequences");
    static_assert(!DirectFinal || (HasStateIn && IsVarlen),
                  "direct CP writeback requires varlen segments with entrance states");
    static_assert(!MixedEntrance || (DirectFinal && State::kFp32 && std::is_same_v<EntranceT, float>),
                  "mixed CP state I/O requires FP32 entrances and an FP32 accumulator");
    static_assert(std::is_same_v<Arch, bv64_detail::Gfx936NormalC> || std::is_same_v<Arch, bv64_detail::Gfx938Lit>,
                  "unsupported architecture policy");
    static_assert(std::is_same_v<typename State::Arch, Arch>, "state and kernel architecture differ");
    static_assert(std::is_same_v<C, bf16_t> || std::is_same_v<C, fp16_t>);
    // SR applies only to FP16 state writeback. Output follows the compute
    // type and retains its ordinary conversion.
    constexpr bool kTau = Arch::kTau16, kSwizzleG = !Arch::kPiState;
    using Elem = typename State::Elem;
    using Storage = bv64_detail::panels::SharedStorageFull<C>;
    constexpr int kStages = 2;
    static_assert(sizeof(Storage) == 16 * 1024, "one stage is 16 KiB of LDS");

    const auto block_coord = bv64_detail::panels::decode_block<IsVarlen, kBV64Splits>(H);
    const int seq_idx = block_coord.seq;
    const int d_v_block_base = block_coord.split * kBV64;
    const int head_idx = block_coord.head;
    if (seq_idx >= N || head_idx >= H) return;

    int bos = 0, eos = 0, tile_base = 0;
    int64_t dump_base = 0;
    if constexpr (IsVarlen) {
        bos = static_cast<int>(cu_seqlens_ptr[seq_idx]);
        eos = static_cast<int>(cu_seqlens_ptr[seq_idx + 1]);
        for (int s = 0; s < seq_idx; ++s) {
            const int len = static_cast<int>(cu_seqlens_ptr[s + 1] - cu_seqlens_ptr[s]);
            tile_base += (len + kChunk - 1) / kChunk;
            if constexpr (HasIntermediateState) dump_base += (len + 63) / 64;
        }
    } else {
        const int T_seq = T_total / N;
        bos = seq_idx * T_seq;
        eos = bos + T_seq;
        tile_base = seq_idx * ((T_seq + kChunk - 1) / kChunk);
        if constexpr (HasIntermediateState) {
            dump_base = static_cast<int64_t>(seq_idx) * ((T_seq + 63) / 64);
        }
    }
    const int seq_len = eos - bos;
    const int t_tiles = (seq_len + kChunk - 1) / kChunk;
    int state_idx = seq_idx;
    if constexpr (HasStateIn) {
        if (state_indices_ptr != nullptr) state_idx = static_cast<int>(state_indices_ptr[seq_idx]);
    }
    // CP entrance: the raw sequence of this segment, and whether it opens or
    // closes that sequence (the first segment's snapshot and the final state
    // are the only outputs a segment shares with its neighbours).
    int cp_raw = seq_idx;
    bool cp_first = true, cp_last = true;
    if constexpr (DirectFinal) {
        cp_raw = cp.raw_seq[seq_idx];
        cp_first = seq_idx == 0 || cp.raw_seq[seq_idx - 1] != cp_raw;
        cp_last = seq_idx + 1 == N || cp.raw_seq[seq_idx + 1] != cp_raw;
    } else {
        (void)cp;
    }

    const auto ctx = c_repack::make_pack_ctx(static_cast<int>(threadIdx.x) % kWave);
    const int state_row_elem = bv64_detail::state_row(d_v_block_base) * kDim;
    // This lane's state row in the initial, final and intermediate buffers.
    const auto state_row_ptr = [&](auto* base, int64_t slot) __attribute__((always_inline)) {
        return base + bv64_detail::state_offset(slot, head_idx, H) + state_row_elem;
    };

    // SR random identity (RNG layout v1): state groups are (boundary token
    // or sequence, head, value row, key column). Pool slots never enter the
    // identity; snapshot and final domains retain their original values.
    // Amortize the gfx936 key schedule across repeated snapshot writes.
    // Final-only kernels retain the on-demand schedule: keeping RoundKeys
    // live through the recurrence can cost more than it saves at the end.
    constexpr bool kPrecomputeSr = is_stochastic(R) && HasIntermediateState && !Arch::kPiState;
    using RngKey = std::conditional_t<kPrecomputeSr,
        sr::RoundKeys<philox_rounds(R)>, sr::Key>;
    RngKey rng_key{};
    if constexpr (is_stochastic(R)) {
        const auto key = sr::unpack(rng);
        if constexpr (kPrecomputeSr) {
            rng_key = sr::make_round_keys<philox_rounds(R)>(key);
        } else {
            rng_key = key;
        }
    } else {
        (void)rng;
    }

    // Initial state: the 128-bit loads are issued first; the register
    // transposes run after the first chunk's loads are in flight. CP may
    // load FP32 entrances while writing lower-precision final/snapshot states.
    using LoadState = std::conditional_t<MixedEntrance,
        bv64_detail::AccumulatorState<Arch, C, EntranceT>, State>;
    using LoadElem = typename LoadState::Elem;
    typename LoadState::Raw raw = LoadState::zero_raw();
    if constexpr (HasStateIn) {
        raw = LoadState::issue_load(state_row_ptr(static_cast<const LoadElem*>(initial_state_ptr), state_idx));
    }
    typename State::Regs state;
    if constexpr (!HasStateIn) State::zero(state);

    __shared__ Storage stages[kStages];
    const auto workspace = make_workspace_view<kDim, kChunk, C>(
        static_cast<const void*>(workspace_ptr), H, workspace_record_stride);
    const uint32_t low_selector = (ctx.a & 1) ? 0x01000504 : 0x05040100;
    const uint32_t high_selector = (ctx.a & 1) ? 0x03020706 : 0x07060302;
    const int record_base = workspace.record_index(head_idx, tile_base);
    const auto output_srd = bv64_detail::panels::make_output_buffer(BufferOutput ?
        out_ptr + static_cast<size_t>(bos) * H * kDim + head_idx * kDim + d_v_block_base : nullptr);

    const auto chunk_len = [&](int chunk) __attribute__((always_inline)) {
        return FullChunks ? kChunk : min(kChunk, seq_len - chunk * kChunk);
    };
    // Project panels, update panels, then V/INV/Mqk/beta, one DirectToLDS batch.
    const auto issue = [&](Storage& smem, int chunk) __attribute__((always_inline)) {
        const int record = record_base + chunk;
        bv64_detail::panels::issue_project_panels_async<kTau>(smem, workspace, record);
        bv64_detail::panels::issue_update_panels_async<kSwizzleG>(smem, workspace, record);
        bv64_detail::panels::issue_aux_panels_async<FullChunks, kTau>(
            smem, v_ptr, beta_ptr, workspace, record, bos + chunk * kChunk,
            chunk_len(chunk), head_idx, H, d_v_block_base);
    };

    // id: boundary token (snapshots) or sequence index (final state).
    const auto store_state = [&](Elem* row, sr::Domain domain, int64_t id) __attribute__((always_inline)) {
        if constexpr (is_stochastic(R)) {
            static_assert(std::is_same_v<Elem, fp16_t>,
                          "stochastic state writeback requires FP16 state");
            const uint64_t group = ((static_cast<uint64_t>(id) * H + head_idx) * kDim +
                bv64_detail::state_row(d_v_block_base)) * kDim;
            State::template store_sr<philox_rounds(R)>(state, row, ctx, rng_key,
                sr::subsequence(domain, group));
        } else {
            (void)domain; (void)id;
            State::store(state, row, ctx);
        }
    };

    // State at the entrance of the next 64-token block, written after the
    // update of the chunk that completes the current one.
    const auto dump_state = [&](int completed) __attribute__((always_inline)) {
        store_state(state_row_ptr(static_cast<Elem*>(intermediate_states_ptr),
            dump_base + completed / 4), sr::kSnapshot, bos + completed * kChunk);
    };

    // Runs after the first chunk's loads are issued, so the state loads'
    // latency is hidden behind them.
    const auto finish_initial_state = [&]() __attribute__((always_inline)) {
        if constexpr (MixedEntrance) {
            typename LoadState::Regs loaded;
            LoadState::finish_load(loaded, raw, ctx);
            state.value = loaded.value;
            state.mirror = loaded.mirror;
            if constexpr (HasIntermediateState) {
                // A segment that continues a raw sequence enters at a 64-token
                // boundary, so its slot 0 is a snapshot like any other: the
                // writeback rounding of the FP32 entrance, identified by the
                // boundary token. The first segment's slot 0 is the caller's
                // state, copied bit for bit by the wrapper before this launch.
                if (t_tiles > 0 && !cp_first) {
                    store_state(state_row_ptr(
                        static_cast<Elem*>(intermediate_states_ptr), dump_base),
                        sr::kSnapshot, bos);
                }
            }
        } else {
            if constexpr (HasIntermediateState) {
                // Slot 0 holds the initial state, a bitwise copy of what was loaded.
                if (t_tiles > 0) {
                    State::store_raw(state_row_ptr(
                        static_cast<Elem*>(intermediate_states_ptr), dump_base), raw);
                }
            }
            if constexpr (HasStateIn) State::finish_load(state, raw, ctx);
        }
    };

    // Residual, u, output, update and the (optional) intermediate dump of one
    // chunk. full_tag drops the output tail masks for chunks known to be
    // full; dump_tag selects the
    // chunks that end a 64-token block.
    const auto compute_rest = [&](Storage& smem, int chunk, int actual_len,
                                  const bv64_detail::panels::ChunkInputs<C>& loads,
                                  const floatx4& pk, const floatx4& pq,
                                  auto full_tag, auto dump_tag) __attribute__((always_inline)) {
        constexpr bool Full = decltype(full_tag)::value;
        constexpr bool Dump = decltype(dump_tag)::value;
        const int global_t0 = bos + chunk * kChunk;
        const auto residual = bv64_detail::build_residual_a<Arch>(loads, actual_len, pk);
        const auto u = bv64_detail::compute_u<Arch>(loads.inv_b, residual);
        bv64_detail::store_output<Arch, Full, BufferOutput>(
            loads.mqk_b, out_ptr, global_t0, chunk, actual_len, head_idx, H,
            d_v_block_base, output_srd, pq, u);
        const auto first_update = bv64_detail::load_update_operands<Arch, 0>(smem);
        bv64_detail::update_state_pipelined<State, 0>(smem, state, u, first_update);
        if constexpr (HasIntermediateState && Dump) dump_state(chunk + 1);
    };

    {
        using bv64_detail::Staging;
        Staging staged;
        // Indices are clamped to the last chunk instead of guarded, so every
        // path issues the same VMEM sequence; surplus loads are never consumed.
        const auto stage_load = [&](Staging& s, int chunk) __attribute__((always_inline)) {
            bv64_detail::load_staging<Arch>(s, workspace, record_base + min(chunk, t_tiles - 1));
        };
        if (t_tiles > 0) {
            if constexpr (Arch::kPiState) {
                // KR is rearranged on its way into LDS, so chunk 0 is staged
                // through VGPRs too; only V and beta use DirectToLDS.
                Staging first;
                stage_load(first, 0);
                bv64_detail::issue_v_beta_async<FullChunks>(stages[0], v_ptr, beta_ptr, bos,
                    chunk_len(0), head_idx, H, d_v_block_base);
                async_mark();
                stage_load(staged, 1);
                bv64_detail::store_staging<Arch>(stages[0], first);
            } else {
                issue(stages[0], 0);
                async_mark();
                stage_load(staged, 1);
            }
        }
        finish_initial_state();
        if (t_tiles > 0) {
            wait_async_mark<0>();
            block_barrier();
        }
        // Only the last chunk of a sequence can be partial. Every other chunk
        // runs with actual_len = kChunk as a constant, so its residual, beta
        // and output masks fold away; the last chunk alone pays for them.
        // The VMEM sequence is the same in both variants (clamped staging,
        // unconditional V/beta issue and buffer stores), so the partial vmcnt
        // waits stay exact.
        // With intermediate states the schedule repeats every 4 chunks; chunk
        // c runs segment c % 4, and segment 3 (the chunk that completes a
        // 64-token block) ends with the dump, so each segment has one fixed
        // VMEM sequence.
        const auto process = [&](int chunk, auto segment_tag, auto last_tag) __attribute__((always_inline)) {
            constexpr int segment = decltype(segment_tag)::value;
            constexpr int p = segment & 1;
            constexpr bool kLast = decltype(last_tag)::value;
            constexpr bool kFull = FullChunks || !kLast;
            constexpr bool kDump = HasIntermediateState && !kLast && segment == 3;
            auto& smem = stages[p];
            auto& next = stages[1 - p];
            const int actual_len = kFull ? kChunk : chunk_len(chunk);
            const auto loads = bv64_detail::panels::load_chunk_inputs<kTau>(smem);
            // Stage 1-p was retired by the previous barrier. On the last chunk
            // these writes land in a stage nothing reads again.
            const int next_chunk = kLast ? chunk : chunk + 1;
            bv64_detail::issue_v_beta_async<FullChunks>(next, v_ptr, beta_ptr,
                bos + next_chunk * kChunk, chunk_len(next_chunk), head_idx, H, d_v_block_base);
            async_mark();
            floatx4 pk = zero4(), pq = zero4();
            bv64_detail::project_state<State>(smem, state, ctx, low_selector, high_selector, pk, pq);
            bv64_detail::store_staging<Arch>(next, staged);
            stage_load(staged, chunk + 2);
            compute_rest(smem, chunk, actual_len, loads, pk, pq,
                         std::bool_constant<kFull>{}, std::bool_constant<kDump>{});
            if constexpr (!kLast) {
                wait_async_mark<0>();
                block_barrier();
            }
        };
        FLASH_KDA_BV64_RUN_CHUNKS();
        // The last chunk's surplus V/beta DirectToLDS must land before the
        // workgroup releases its LDS.
        wait_async_mark<0>();
    }
    if constexpr (HasStateOut) {
        if constexpr (DirectFinal) {
            // Only the segment that closes a raw sequence writes its final
            // state, to the caller's buffer and under the raw sequence's identity.
            if (cp_last) {
                const int slot = cp.final_slots != nullptr ? cp.final_slots[cp_raw] : cp_raw;
                store_state(state_row_ptr(static_cast<Elem*>(final_state_ptr), slot),
                    sr::kFinal, cp_raw);
            }
        } else {
            store_state(state_row_ptr(static_cast<Elem*>(final_state_ptr), state_idx),
                sr::kFinal, seq_idx);
        }
    }
}

// The architecture policy is selected in each device pass. Host launch code
// instantiates the same typed kernel for both code objects.
// Output uses C; R applies only to FP16 state writeback.
template <typename C, typename S, class Feat, Rounding R = Rounding::RNE,
          typename EntranceT = S>
__global__ __launch_bounds__(kThreads)
void _flash_kda_fwd_recurrence_bv64(
    const C* v_ptr, const C* beta_ptr,
    const void* initial_state_ptr, void* final_state_ptr, C* out_ptr,
    void* workspace_ptr, int workspace_record_stride, int T_total, int H, int N,
    const int64_t* cu_seqlens_ptr, const int32_t* state_indices_ptr,
    void* intermediate_states_ptr, SrRngArgs rng, CpSegArgs cp) {
#if defined(__gfx938__)
    using Arch = bv64_detail::Gfx938Lit;
#else
    using Arch = bv64_detail::Gfx936NormalC;
#endif
    using State = std::conditional_t<kUseFP32Accumulator<C, S>,
        bv64_detail::AccumulatorState<Arch, C, S>, bv64_detail::QuantizedState<Arch, C>>;
    bv64_body<Arch, C, State, Feat, R, EntranceT>(
        v_ptr, beta_ptr, initial_state_ptr, final_state_ptr, out_ptr,
        workspace_ptr, workspace_record_stride, T_total, H, N, cu_seqlens_ptr,
        state_indices_ptr, intermediate_states_ptr, rng, cp);
}

#undef FLASH_KDA_BV64_RUN_CHUNKS

}  // namespace k2
}  // namespace gfx936
