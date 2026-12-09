// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/k2/common.cuh
// Original SHA256: a46d62fa2a41f81e9d7fdf01315cf5c82d4008c4fbb136c4d1e9362912e45626
#pragma once

#include "../memory/fragment_repack_ab.cuh"
#include "../memory/kmajor_io.cuh"
#include "../memory/mn_major_io.cuh"
#include "../utils.cuh"

namespace lightop::glm_xt_kda_detail {
namespace k2 {

namespace c_repack = memory::fragment;
namespace c_repack_a_b = memory::fragment_ab;

template <int D, int Chunk = 16>
struct K2Traits : FwdTraits<D, Chunk> {
    static constexpr int kStatePanelColumns = 64;
    static constexpr int kStatePanelElements =
        D * kStatePanelColumns;
};

using Traits = K2Traits<128>;
inline constexpr int kChunk = Traits::kChunk;
inline constexpr int kDim = Traits::kDim;
inline constexpr int kThreads = Traits::kThreads;
inline constexpr int kWave = kWaveSize;
inline constexpr int kStatePanelCols = Traits::kStatePanelColumns;
inline constexpr int kStatePanelElems = Traits::kStatePanelElements;
inline constexpr int kTileElems = Traits::kTileElements;
inline constexpr int kBV64 = 64;
inline constexpr int kBV64Splits = kDim / kBV64;
inline constexpr int kBV64StatePanelElems = kBV64 * kStatePanelCols;
inline constexpr int kBV32 = 32;
inline constexpr int kBV32Splits = kDim / kBV32;
inline constexpr int kBV32StatePanelElems = kBV32 * kStatePanelCols;
inline constexpr int kBV16 = 16;
inline constexpr int kBV16Splits = kDim / kBV16;
inline constexpr int kBV16StatePanelElems = kBV16 * kDim;
inline constexpr int kProjectFragmentElems = kThreads * 4;

namespace common_detail {

template <typename DTypeCompute = bf16_t, CDLayout InputLayout>
__device__ __forceinline__ Packed16x4<DTypeCompute> c_to_a_compute(
    const floatx4& c, const c_repack::PackCtx& pack_ctx) {
    if constexpr (InputLayout == CDLayout::Interleaved4) {
        // LIT C/D is already A-compatible. Conversion preserves the physical
        // element positions, so no cross-lane route is required.
        (void)pack_ctx;
        return {
            pack_compute_pair<DTypeCompute>(c[0], c[1]),
            pack_compute_pair<DTypeCompute>(c[2], c[3])};
    } else {
        static_assert(InputLayout == CDLayout::Normal);
        c_repack::CFragF32 c_frag;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            c_frag.v[i] = c[i];
        }
        const c_repack::Packed2i words =
            pack_c_to_compute_words<DTypeCompute>(
                pack_ctx, c_frag);
        return {
            static_cast<uint32_t>(words.x),
            static_cast<uint32_t>(words.y)};
    }
}

template <CDLayout InputLayout>
__device__ __forceinline__ c_repack::CFragF32 c_to_a_f32(
    const c_repack::CFragF32& c,
    const c_repack::PackCtx& pack_ctx) {
    if constexpr (InputLayout == CDLayout::Interleaved4) {
        (void)pack_ctx;
        return c;
    } else {
        static_assert(InputLayout == CDLayout::Normal);
        return c_repack_a_b::c_to_a_f32(pack_ctx, c);
    }
}

template <CDLayout InputLayout>
__device__ __forceinline__ c_repack::Packed2i
pack_words_to_a(
    const c_repack::PackCtx& pack_ctx,
    uint32_t pair01, uint32_t pair23) {
    if constexpr (InputLayout == CDLayout::Interleaved4) {
        (void)pack_ctx;
        return {
            static_cast<int>(pair01),
            static_cast<int>(pair23)};
    } else {
        static_assert(InputLayout == CDLayout::Normal);
        return c_repack::pack_pair_words_c_to_a(
            pack_ctx, pair01, pair23);
    }
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t
make_buffer_rsrc(const void* pointer) {
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(pointer), 0, 0xFFFFFFFEu, 0x00020000u);
}

__device__ __forceinline__ uint32_t buffer_load_ushort(
    const void* base_pointer, int byte_offset) {
    const short output = __builtin_hcu_raw_buffer_load_b16(
        make_buffer_rsrc(base_pointer), byte_offset, 0, 0);
    return static_cast<uint32_t>(static_cast<uint16_t>(output));
}

__device__ __forceinline__ uint32x2_t buffer_load_dwordx2(
    const void* base_pointer, int byte_offset) {
    return __builtin_hcu_raw_buffer_load_b64(
        make_buffer_rsrc(base_pointer), byte_offset, 0, 0);
}


template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ uint32_t issue_beta_raw_load(
    const DTypeCompute* beta_ptr, int global_t0, int actual_len,
    int head_idx, int H) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const DTypeCompute* beta_chunk =
        beta_ptr + static_cast<size_t>(global_t0) * H + head_idx;
    const int byte_offset =
        lane < actual_len
            ? lane * H * static_cast<int>(sizeof(DTypeCompute))
            : -1;
    return buffer_load_ushort(beta_chunk, byte_offset);
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ uint32_t issue_v_raw_load(
    const DTypeCompute* v_ptr, int global_t0, int actual_len,
    int head_idx, int H, int d_v, int t) {
    const DTypeCompute* v_chunk =
        v_ptr + static_cast<size_t>(global_t0) * H * kDim +
        head_idx * kDim;
    const int byte_offset =
        t < actual_len
            ? (t * H * kDim + d_v) * static_cast<int>(sizeof(DTypeCompute))
            : -1;
    return buffer_load_ushort(v_chunk, byte_offset);
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ Packed16x4<DTypeCompute> issue_lm_b_raw_load(
    const DTypeCompute* matrix) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int row = lane & 15;
    const int k0 = (lane >> 4) * 4;
    const int byte_offset =
        (row * kChunk + k0) * static_cast<int>(sizeof(DTypeCompute));
    const uint32x2_t raw = buffer_load_dwordx2(matrix, byte_offset);
    return {raw[0], raw[1]};
}


template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void broadcast_beta_active(
    DTypeCompute beta_source, DTypeCompute beta_a[4]) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int source_base = (lane >> 4) * 4;
    const uint32_t source_bits =
        static_cast<uint32_t>(element_bits(beta_source));
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const uint32_t bits = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(
                (source_base + elem) << 2,
                static_cast<int>(source_bits)));
        beta_a[elem] =
            element_from_bits<DTypeCompute>(static_cast<uint16_t>(bits));
    }
}

// C-fragment beta: elem i holds beta[t] for t = (lane/16) + 4*i.
template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void broadcast_beta_c(
    DTypeCompute beta_source, DTypeCompute beta_c[4]) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int source_base = lane >> 4;
    const uint32_t source_bits =
        static_cast<uint32_t>(element_bits(beta_source));
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const uint32_t bits = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(
                (source_base + elem * 4) << 2,
                static_cast<int>(source_bits)));
        beta_c[elem] =
            element_from_bits<DTypeCompute>(static_cast<uint16_t>(bits));
    }
}

template <typename DTypeCompute = bf16_t, CDLayout OutputLayout>
__device__ __forceinline__ void broadcast_beta(
    DTypeCompute beta_source, DTypeCompute beta[4]) {
    if constexpr (OutputLayout == CDLayout::Interleaved4) {
        broadcast_beta_active<DTypeCompute>(beta_source, beta);
    } else {
        static_assert(OutputLayout == CDLayout::Normal);
        broadcast_beta_c<DTypeCompute>(beta_source, beta);
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ Packed16x4<DTypeCompute> pack_short4(
    const short* ptr) {
    Packed16x4<DTypeCompute> out;
    __builtin_memcpy(&out.lo, ptr, sizeof(uint32_t));
    __builtin_memcpy(&out.hi, ptr + 2, sizeof(uint32_t));
    return out;
}


__device__ __forceinline__ uint64_t pack_float2_bits(float lo, float hi) {
    uint32_t lo_bits;
    uint32_t hi_bits;
    __builtin_memcpy(&lo_bits, &lo, sizeof(lo_bits));
    __builtin_memcpy(&hi_bits, &hi, sizeof(hi_bits));
    return static_cast<uint64_t>(lo_bits) |
           (static_cast<uint64_t>(hi_bits) << 32);
}

__device__ __forceinline__ void unpack_float2_bits(
    uint64_t bits, float& lo, float& hi) {
    const uint32_t lo_bits = static_cast<uint32_t>(bits);
    const uint32_t hi_bits = static_cast<uint32_t>(bits >> 32);
    __builtin_memcpy(&lo, &lo_bits, sizeof(lo));
    __builtin_memcpy(&hi, &hi_bits, sizeof(hi));
}

__device__ __forceinline__ uint64_t pack_delta_pair_xor16(
    uint64_t bits, const c_repack::PackCtx& ctx) {
    uint32_t lo = static_cast<uint32_t>(bits);
    uint32_t hi = static_cast<uint32_t>(bits >> 32);
    lo = c_repack::pack_xor16(lo, ctx.off16);
    hi = c_repack::pack_xor16(hi, ctx.off16);
    return static_cast<uint64_t>(lo) |
           (static_cast<uint64_t>(hi) << 32);
}

// The generic uint64_t __shfl_xor lowering computes and bounds-checks a
// source lane before splitting the payload into two ds_bpermute_b32 ops.
// Our XOR source offsets are already known to be valid for a full wave64, so
// route the two 32-bit halves directly and avoid that index setup.
__device__ __forceinline__ uint64_t pack_delta_pair_bpermute(
    uint64_t bits, int byte_offset) {
    uint32_t lo = static_cast<uint32_t>(bits);
    uint32_t hi = static_cast<uint32_t>(bits >> 32);
    lo = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(
        byte_offset, static_cast<int32_t>(lo)));
    hi = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(
        byte_offset, static_cast<int32_t>(hi)));
    return static_cast<uint64_t>(lo) |
           (static_cast<uint64_t>(hi) << 32);
}

// Native C pair:
//   c0: d_k = cmd + lane/16 + elem*4
//   c1: d_k = cmd + 16 + lane/16 + elem*4
// Target Classic b128 lane:
//   d_k = cmd + (lane/16)*8 + i, i=0..7
//
// Pack two FP32 values in one 64-bit payload.  The same butterfly as C->A
// then needs exactly three wave shuffles (xor 16/32/48) to gather four source
// lane groups; unpacking the four payloads yields eight consecutive values.
struct DeltaPairShuffle {
    uint64_t keep;
    uint64_t r16;
    uint64_t r32;
    uint64_t r48;
};

__device__ __forceinline__ DeltaPairShuffle issue_delta_pair_shuffle(
    const floatx4& c0, const floatx4& c1,
    const c_repack::PackCtx& ctx) {
    const uint64_t p0 = pack_float2_bits(c0[0], c0[1]);
    const uint64_t p1 = pack_float2_bits(c0[2], c0[3]);
    const uint64_t p2 = pack_float2_bits(c1[0], c1[1]);
    const uint64_t p3 = pack_float2_bits(c1[2], c1[3]);
    const int q = ctx.a;

    DeltaPairShuffle shuffle;
    uint64_t r0 = p0;
    uint64_t r1 = p1;
    uint64_t r2 = p2;
    uint64_t r3 = p3;
    c_repack::pack_xor_permute4(q, r0, r1, r2, r3);
    shuffle.keep = r0;
    shuffle.r16 = pack_delta_pair_xor16(r1, ctx);
    shuffle.r32 = pack_delta_pair_bpermute(r2, ctx.off32);
    shuffle.r48 = pack_delta_pair_bpermute(r3, ctx.off48);
    return shuffle;
}

__device__ __forceinline__ void consume_delta_pair_shuffle(
    const DeltaPairShuffle& shuffle, const c_repack::PackCtx& ctx,
    float delta8[8]) {
    const int q = ctx.a;
    uint64_t pair0 = shuffle.keep;
    uint64_t pair1 = shuffle.r16;
    uint64_t pair2 = shuffle.r32;
    uint64_t pair3 = shuffle.r48;
    c_repack::pack_xor_permute4(q, pair0, pair1, pair2, pair3);
    unpack_float2_bits(pair0, delta8[0], delta8[4]);
    unpack_float2_bits(pair1, delta8[1], delta8[5]);
    unpack_float2_bits(pair2, delta8[2], delta8[6]);
    unpack_float2_bits(pair3, delta8[3], delta8[7]);
}


template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void store_state_dwordx4(
    DTypeCompute* state_ptr, const uint32x4_t& old_words,
    const float delta8[8], const floatx4& g_lo, const floatx4& g_hi) {
    uint32x4_t new_words;
#pragma unroll
    for (int word = 0; word < 4; ++word) {
        const uint32_t old_word = old_words[word];
        const DTypeCompute old0 =
            element_from_bits<DTypeCompute>(static_cast<uint16_t>(old_word));
        const DTypeCompute old1 =
            element_from_bits<DTypeCompute>(static_cast<uint16_t>(old_word >> 16));
        const int i0 = word * 2;
        const int i1 = i0 + 1;
        const float scale0 = word < 2 ? g_lo[i0] : g_hi[i0 - 4];
        const float scale1 = word < 2 ? g_lo[i1] : g_hi[i1 - 4];
        new_words[word] =
            pack_compute_pair<DTypeCompute>(
                fmaf(element_to_float(old0), scale0, delta8[i0]),
                fmaf(element_to_float(old1), scale1, delta8[i1]));
    }
    *reinterpret_cast<uint32x4_t*>(state_ptr) = new_words;
}

template <typename Layout, int Rows, int PanelCols>
constexpr bool fp32_store_pair_layout_supported() {
    constexpr int kElementsPerStore = 4;
    constexpr int kStoresPerRow = kDim / kElementsPerStore;
    constexpr int kRowsPerStoreGroup = kThreads / kStoresPerRow;
    constexpr int kRowsPerMBlock = Layout::m_block;
    constexpr int kRowPairOffset = kRowsPerMBlock / 2;
    constexpr int kPairGroups = Rows / (2 * kRowsPerStoreGroup);
    using Geometry = memory::kmajor::Geometry<Layout, bf16_t>;

    if (kDim % kElementsPerStore != 0 ||
        kDim % PanelCols != 0 ||
        kRowsPerStoreGroup != 8 ||
        Rows % (2 * kRowsPerStoreGroup) != 0 ||
        kRowPairOffset < kRowsPerStoreGroup) {
        return false;
    }
    for (int pair_group = 0; pair_group < kPairGroups; ++pair_group) {
        const int row_group_base =
            (pair_group / 2) * kRowsPerMBlock +
            (pair_group % 2) * kRowsPerStoreGroup;
        for (int row = 0; row < kRowsPerStoreGroup; ++row) {
            for (int k_local = 0; k_local < PanelCols;
                 k_local += kElementsPerStore) {
                const int lds_idx0 = Geometry::element_index(
                    row_group_base + row, k_local);
                const int lds_idx1 = Geometry::element_index(
                    row_group_base + row + kRowPairOffset, k_local);
                const int delta = lds_idx1 - lds_idx0;
                if (delta != 256 && delta != -256) {
                    return false;
                }
            }
        }
    }
    return true;
}

template <typename DTypeCompute = bf16_t, typename Layout, int Rows, int PanelCols>
__device__ __forceinline__ void store_fp32_state_coalesced(
    const DTypeCompute* panel0, const DTypeCompute* panel1, float* dst,
    int d_v_block_base) {
    constexpr int kElementsPerStore = 4;
    constexpr int kStoresPerRow = kDim / kElementsPerStore;
    constexpr int kRowsPerStoreGroup = kThreads / kStoresPerRow;
    constexpr int kRowsPerMBlock = Layout::m_block;
    constexpr int kRowPairOffset = kRowsPerMBlock / 2;
    constexpr int kPairGroups = Rows / (2 * kRowsPerStoreGroup);
    constexpr int kLdsPairOffsetElements = 256;
    constexpr int kLdsPairOffsetU64s =
        kLdsPairOffsetElements * sizeof(DTypeCompute) / sizeof(uint64_t);
    static_assert(kDim % kElementsPerStore == 0);
    static_assert(kDim % PanelCols == 0);
    static_assert(kRowsPerStoreGroup == 8);
    static_assert(Rows % (2 * kRowsPerStoreGroup) == 0);
    static_assert(kRowPairOffset >= kRowsPerStoreGroup);
    static_assert(kLdsPairOffsetU64s == 64);
    static_assert(
        memory::kmajor::is_supported_v<
            Layout, DTypeCompute, Rows, 128, PanelCols, 4>,
        "gfx936 K2 FP32 coalesced store layout is unsupported");
    static_assert(
        fp32_store_pair_layout_supported<Layout, Rows, PanelCols>(),
        "gfx936 K2 FP32 store requires row-pair LDS spacing of 512 B");

    // Each wave writes two complete rows per float4 VMEM instruction.  Pair
    // BF16x4 fragments across the halves of a K-major M block so AICC can
    // combine their 512-byte-spaced LDS reads into ds_read2st64_b64.
    const int tid = static_cast<int>(threadIdx.x);
    const int row_in_group = tid / kStoresPerRow;
    const int column_store = tid % kStoresPerRow;
    const int d_k = column_store * kElementsPerStore;
    const int panel = d_k / PanelCols;
    const int k_local = d_k % PanelCols;
    const DTypeCompute* src_panel;
    if constexpr (PanelCols == kDim) {
        src_panel = panel0;
    } else {
        static_assert(kDim / PanelCols == 2);
        src_panel = panel == 0 ? panel0 : panel1;
    }

    for (int pair_group = 0; pair_group < kPairGroups; ++pair_group) {
        const int row_group_base =
            (pair_group / 2) * kRowsPerMBlock +
            (pair_group % 2) * kRowsPerStoreGroup;
        const int d_v_local0 = row_group_base + row_in_group;
        const int d_v_local1 = d_v_local0 + kRowPairOffset;
        const int lds_idx0 = memory::kmajor::element_index<
            Layout, DTypeCompute, Rows, 128, PanelCols, 4>(
                d_v_local0, k_local);
        const int lds_idx1 = memory::kmajor::element_index<
            Layout, DTypeCompute, Rows, 128, PanelCols, 4>(
                d_v_local1, k_local);
        const bool lds_reversed = lds_idx1 < lds_idx0;
        const int lds_pair_idx = lds_reversed ? lds_idx1 : lds_idx0;
        const uint64_t* lds_src =
            reinterpret_cast<const uint64_t*>(src_panel + lds_pair_idx);
        const uint64_t raw_low = lds_src[0];
        const uint64_t raw_high = lds_src[kLdsPairOffsetU64s];
        wait_lds();
        const uint64_t raw0 = lds_reversed ? raw_high : raw_low;
        const uint64_t raw1 = lds_reversed ? raw_low : raw_high;

        const floatx4 values0 = {
            element_to_float(element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(raw0))),
            element_to_float(element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(raw0 >> 16))),
            element_to_float(element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(raw0 >> 32))),
            element_to_float(element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(raw0 >> 48)))};
        const floatx4 values1 = {
            element_to_float(element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(raw1))),
            element_to_float(element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(raw1 >> 16))),
            element_to_float(element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(raw1 >> 32))),
            element_to_float(element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(raw1 >> 48)))};

        const size_t dst_idx0 = static_cast<size_t>(
            d_v_block_base + d_v_local0) * kDim + d_k;
        const size_t dst_idx1 = static_cast<size_t>(
            d_v_block_base + d_v_local1) * kDim + d_k;
        *reinterpret_cast<floatx4*>(dst + dst_idx0) = values0;
        *reinterpret_cast<floatx4*>(dst + dst_idx1) = values1;
    }
}

template <typename DTypeCompute = bf16_t, typename Layout, int Rows, int PanelCols>
__device__ __forceinline__ void store_compute_state_coalesced_b64_pairs(
    const DTypeCompute* panel0, const DTypeCompute* panel1, DTypeCompute* dst,
    int d_v_block_base) {
    constexpr int kElementsPerStore = 4;
    constexpr int kStoresPerRow = kDim / kElementsPerStore;
    constexpr int kRowsPerStoreGroup = kThreads / kStoresPerRow;
    constexpr int kRowsPerMBlock = Layout::m_block;
    constexpr int kRowPairOffset = kRowsPerMBlock / 2;
    constexpr int kPairGroups = Rows / (2 * kRowsPerStoreGroup);
    constexpr int kLdsPairOffsetElements = 256;
    constexpr int kLdsPairOffsetU64s =
        kLdsPairOffsetElements * sizeof(DTypeCompute) / sizeof(uint64_t);
    static_assert(kDim % kElementsPerStore == 0);
    static_assert(kDim % PanelCols == 0);
    static_assert(kRowsPerStoreGroup == 8);
    static_assert(Rows % (2 * kRowsPerStoreGroup) == 0);
    static_assert(kRowPairOffset >= kRowsPerStoreGroup);
    static_assert(kLdsPairOffsetU64s == 64);
    static_assert(
        memory::kmajor::is_supported_v<
            Layout, DTypeCompute, Rows, 128, PanelCols, 4>,
        "gfx936 K2 BF16 coalesced store layout is unsupported");

    // Pair BF16x4 fragments from the two halves of a K-major M block.  Their
    // LDS addresses are 512 B apart, which AICC lowers to ds_read2st64_b64.
    // Each b64 GMEM store covers consecutive addresses across a wave (two
    // complete 128-column rows), avoiding the LDS bank pressure of assigning
    // four consecutive output rows to one ds_read_b128 instruction.
    const int tid = static_cast<int>(threadIdx.x);
    const int row_in_group = tid / kStoresPerRow;
    const int column_store = tid % kStoresPerRow;
    const int d_k = column_store * kElementsPerStore;
    const int panel = d_k / PanelCols;
    const int k_local = d_k % PanelCols;
    const DTypeCompute* src_panel;
    if constexpr (PanelCols == kDim) {
        src_panel = panel0;
    } else {
        static_assert(kDim / PanelCols == 2);
        src_panel = panel == 0 ? panel0 : panel1;
    }

#pragma unroll 4
    for (int pair_group = 0; pair_group < kPairGroups; ++pair_group) {
        const int row_group_base =
            (pair_group / 2) * kRowsPerMBlock +
            (pair_group % 2) * kRowsPerStoreGroup;
        const int d_v_local0 = row_group_base + row_in_group;
        const int d_v_local1 = d_v_local0 + kRowPairOffset;
        const int lds_idx0 = memory::kmajor::element_index<
            Layout, DTypeCompute, Rows, 128, PanelCols, 4>(
                d_v_local0, k_local);
        const int lds_idx1 = memory::kmajor::element_index<
            Layout, DTypeCompute, Rows, 128, PanelCols, 4>(
                d_v_local1, k_local);
        const bool lds_reversed = lds_idx1 < lds_idx0;
        const int lds_pair_idx = lds_reversed ? lds_idx1 : lds_idx0;
        const uint64_t* lds_src =
            reinterpret_cast<const uint64_t*>(src_panel + lds_pair_idx);
        const uint64_t raw_low = lds_src[0];
        const uint64_t raw_high = lds_src[kLdsPairOffsetU64s];
        wait_lds();
        const uint64_t raw0 = lds_reversed ? raw_high : raw_low;
        const uint64_t raw1 = lds_reversed ? raw_low : raw_high;
        const size_t dst_idx0 = static_cast<size_t>(
            d_v_block_base + d_v_local0) * kDim + d_k;
        const size_t dst_idx1 = static_cast<size_t>(
            d_v_block_base + d_v_local1) * kDim + d_k;
        *reinterpret_cast<uint64_t*>(dst + dst_idx0) = raw0;
        *reinterpret_cast<uint64_t*>(dst + dst_idx1) = raw1;
    }
}

template <typename DTypeCompute = bf16_t, typename Layout, int Rows, int PanelCols>
__device__ __forceinline__ void store_compute_state_coalesced_dwordx4(
    const DTypeCompute* panel0, const DTypeCompute* panel1, DTypeCompute* dst,
    int d_v_block_base) {
    constexpr int kElementsPerStore = 8;
    constexpr int kStoresPerRow = kDim / kElementsPerStore;
    constexpr int kTotalStores = Rows * kStoresPerRow;
    static_assert(kDim % kElementsPerStore == 0);
    static_assert(kDim % PanelCols == 0);
    static_assert(
        memory::kmajor::is_supported_v<
            Layout, DTypeCompute, Rows, 128, PanelCols, 4>,
        "gfx936 K2 BF16 coalesced dwordx4 layout is unsupported");

    // Consecutive lanes own consecutive BF16x8 chunks, so each wave writes
    // four complete 128-column rows with b128 LDS loads and dwordx4 GMEM
    // stores.  BV64 benefits from the lower VMEM instruction count despite
    // the higher LDS bank pressure of this mapping.
    const int tid = static_cast<int>(threadIdx.x);
    for (int chunk = tid; chunk < kTotalStores; chunk += kThreads) {
        const int d_v_local = chunk / kStoresPerRow;
        const int store_in_row = chunk % kStoresPerRow;
        const int d_k = store_in_row * kElementsPerStore;
        const int panel = d_k / PanelCols;
        const int k_local = d_k % PanelCols;
        const DTypeCompute* src_panel;
        if constexpr (PanelCols == kDim) {
            src_panel = panel0;
        } else {
            static_assert(kDim / PanelCols == 2);
            src_panel = panel == 0 ? panel0 : panel1;
        }
        const int lds_idx = memory::kmajor::element_index<
            Layout, DTypeCompute, Rows, 128, PanelCols, 4>(
                d_v_local, k_local);
        const uint32x4_t words = *reinterpret_cast<const uint32x4_t*>(
            src_panel + lds_idx);
        wait_lds();
        const size_t dst_idx = static_cast<size_t>(
            d_v_block_base + d_v_local) * kDim + d_k;
        *reinterpret_cast<uint32x4_t*>(dst + dst_idx) = words;
    }
}


}  // namespace common_detail

}  // namespace k2
}  // namespace gfx936
