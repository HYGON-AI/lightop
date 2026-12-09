// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/memory/kmajor_io.cuh
// Original SHA256: 761fac5f07cea9d30fe077b71ae6b6931f84fe240a705ec08a65347af0fc563c
// SPDX-License-Identifier: MIT
// Copyright (c) FlashKDA contributors.
//
// DirectToLDS even-wrap model for Classic and WideK panels.
//
// Contract:
//   - 16-bit elements and wave64
//   - block size is Warps * 64
//   - lds_base is 1024-byte aligned
//   - prefetch_panel waits vmcnt; the caller provides the block barrier
//   - prefetch_panel_async only issues async DirectToLDS loads; the caller
//     owns asyncmark/wait_asyncmark and the block barrier
//   - ds_read_mmac_tile requires m_base % 16 == 0 and k_base % 32 == 0
#pragma once

#include "arch_io.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace lightop::glm_xt_kda_detail {
namespace memory {
namespace kmajor {

inline constexpr int kWaveSize = 64;
inline constexpr int kNumWraps = 4;
inline constexpr int kAccessBytes = 16;
inline constexpr int kMmacTileM = 16;
inline constexpr int kMmacTileK = 32;
inline constexpr int kIssueBytes = kWaveSize * kAccessBytes;

using uint32x4_t = arch::uint32x4_t;
using int32x4_t = arch::int32x4_t;

struct Classic {
    static constexpr int k_lanes = 8;
    static constexpr int m_rows = 8;
    static constexpr int m_block = kNumWraps * m_rows;
    static constexpr int wk_bytes = 128;
};

struct WideK {
    static constexpr int k_lanes = 16;
    static constexpr int m_rows = 4;
    static constexpr int m_block = kNumWraps * m_rows;
    static constexpr int wk_bytes = 256;
};

template <typename Layout, typename Element>
struct Geometry {
    static constexpr int kElementBytes = static_cast<int>(sizeof(Element));
    static constexpr int kElementsPerAccess = kAccessBytes / kElementBytes;
    static constexpr int kElementsPerIssue =
        kWaveSize * kElementsPerAccess;
    static constexpr int kLanes = Layout::k_lanes;
    static constexpr int kMBlock = Layout::m_block;

    static_assert(kElementBytes == 2, "kmajor: Element must be 16-bit");
    static_assert(kElementsPerAccess == 8,
                  "kmajor: eight elements per dwordx4 are required");
    static_assert(kWaveSize % kLanes == 0, "kmajor: invalid lane split");
    static_assert(Layout::m_rows == kWaveSize / kLanes,
                  "kmajor: invalid row split");

    __host__ __device__ static constexpr void issue_coords(
        int issue, int& wrap_id, int& m_block_id) {
        wrap_id = issue % kNumWraps;
        m_block_id = issue / kNumWraps;
    }

    __host__ __device__ static constexpr int wrap_amount(int wrap_id) {
        return wrap_id * 2;
    }

    __host__ __device__ static constexpr void gmem_row_col(
        int issue, int lane, int k_column_base, int& row, int& column) {
        int wrap_id = 0;
        int m_block_id = 0;
        issue_coords(issue, wrap_id, m_block_id);
        row =
            m_block_id * kMBlock + wrap_id + (lane / kLanes) * kNumWraps;
        column =
            (lane % kLanes) * kElementsPerAccess + k_column_base;
    }

    __host__ __device__ static constexpr int logical_lane(int m, int k) {
        const int slot = (m % kMBlock) / kNumWraps;
        return slot * kLanes + (k / kElementsPerAccess);
    }

    __host__ __device__ static constexpr int physical_lane(int m, int k) {
        const int wrap = m % kNumWraps;
        return (logical_lane(m, k) + wrap_amount(wrap)) % kWaveSize;
    }

    __host__ __device__ static constexpr int issue_of_m(int m) {
        return (m / kMBlock) * kNumWraps + (m % kNumWraps);
    }

    __host__ __device__ static constexpr int element_index(int m, int k) {
        return issue_of_m(m) * kElementsPerIssue +
               physical_lane(m, k) * kElementsPerAccess +
               (k % kElementsPerAccess);
    }
};

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
struct Config {
    using Geo = Geometry<Layout, Element>;

    static constexpr int kElementBytes = Geo::kElementBytes;
    static constexpr int kWkBytes = WK * kElementBytes;
    static constexpr int kBkBytes = BK * kElementBytes;
    static constexpr int kMBlock = Layout::m_block;
    static constexpr int kAccessCount =
        Warps > 0
            ? (BM * WK * kElementBytes) /
                  (kAccessBytes * Warps * kWaveSize)
            : 0;
    static constexpr int kIndependentWrapIssues =
        (BM / kMBlock) * kNumWraps;
    static constexpr int kMBlocksPerAccess =
        (Warps + kNumWraps - 1) / kNumWraps;

    static constexpr bool kValidElement = kElementBytes == 2;
    static constexpr bool kValidLayoutWk =
        kWkBytes == Layout::wk_bytes;
    static constexpr bool kValidBk =
        BK % WK == 0 && kBkBytes >= kWkBytes;
    static constexpr bool kValidWarps = Warps >= 1;
    static constexpr bool kValidBm =
        BM >= kMBlock && BM % kMBlock == 0 &&
        BM / kMBlock >= kMBlocksPerAccess;
    static constexpr bool kValidAccess =
        kValidWarps && kAccessCount >= 1 &&
        (BM * WK * kElementBytes) %
                (kAccessBytes * Warps * kWaveSize) ==
            0 &&
        kAccessCount * Warps == kIndependentWrapIssues;
    static constexpr bool kSupported =
        kValidElement && kValidLayoutWk && kValidBk && kValidWarps &&
        kValidBm && kValidAccess;

    static constexpr void check() {
        static_assert(kValidElement, "kmajor: Element must be 16-bit");
        static_assert(
            kValidLayoutWk,
            "kmajor: WK bytes must match the selected layout");
        static_assert(kValidBk, "kmajor: BK must be a multiple of WK");
        static_assert(kValidWarps, "kmajor: at least one wave is required");
        static_assert(
            kValidBm,
            "kmajor: BM must be compatible with the layout and wave count");
        static_assert(
            kValidAccess,
            "kmajor: access count does not cover every wrap issue");
    }
};

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
inline constexpr bool is_supported_v =
    Config<Layout, Element, BM, BK, WK, Warps>::kSupported;

__device__ __forceinline__ void mmac_lane_mk(
    int m_base, int k_base, int lane, int& m, int& k) {
    m = m_base + lane % kMmacTileM;
    k = k_base + (lane / kMmacTileM) * 8;
}

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps,
    bool UseAsync>
__device__ __forceinline__ void issue_panel_impl(
    Element* lds_base, Element* gmem_source, int element_stride, int k_panel,
    int k_column_offset) {
    using C = Config<Layout, Element, BM, BK, WK, Warps>;
    C::check();
    using Geo = typename C::Geo;

    const int wave = static_cast<int>(threadIdx.x) / kWaveSize;
    const int lane = static_cast<int>(threadIdx.x) % kWaveSize;
    const int32x4_t srd = arch::make_raw_buffer_srd(gmem_source);
    const int k_column_base = k_column_offset + k_panel * WK;

    #pragma unroll
    for (int access_id = 0; access_id < C::kAccessCount; ++access_id) {
        const int issue = access_id * Warps + wave;
        int wrap_id = 0;
        int m_block_id = 0;
        Geo::issue_coords(issue, wrap_id, m_block_id);
        (void)m_block_id;

        int row = 0;
        int column = 0;
        Geo::gmem_row_col(
            issue, lane, k_column_base, row, column);
        const int byte_offset =
            (row * element_stride + column) * Geo::kElementBytes;

        const int lds_element = issue * Geo::kElementsPerIssue;
        const int lds_byte_offset = __builtin_amdgcn_readfirstlane(
            lds_element * Geo::kElementBytes +
            (Geo::wrap_amount(wrap_id) << 16));
        // Keep the target in the shared address space: aicc loses the LDS
        // address-space lowering if this pointer is round-tripped via integer.
        // The high 16 bits carry the hardware even-wrap offset.
        char* const lds_bytes = reinterpret_cast<char*>(lds_base);
        int* const lds_target =
            reinterpret_cast<int*>(lds_bytes + lds_byte_offset);
        if constexpr (UseAsync) {
            arch::buffer_load_b128_to_lds_async(
                byte_offset, lds_target, srd);
        } else {
            arch::buffer_load_b128_to_lds(
                byte_offset, lds_target, srd);
        }
    }
}

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
__device__ __forceinline__ void prefetch_panel_async(
    Element* lds_base, Element* gmem_source, int element_stride, int k_panel,
    int k_column_offset = 0) {
    issue_panel_impl<Layout, Element, BM, BK, WK, Warps, true>(
        lds_base, gmem_source, element_stride, k_panel, k_column_offset);
}

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
__device__ __forceinline__ void prefetch_panel(
    Element* lds_base, Element* gmem_source, int element_stride, int k_panel,
    int k_column_offset = 0) {
    issue_panel_impl<Layout, Element, BM, BK, WK, Warps, false>(
        lds_base, gmem_source, element_stride, k_panel, k_column_offset);
    arch::wait_vmcnt_zero();
}

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
__device__ __forceinline__ int element_index(int m, int k) {
    using C = Config<Layout, Element, BM, BK, WK, Warps>;
    C::check();
    return C::Geo::element_index(m, k);
}

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
__device__ __forceinline__ uint32x4_t ds_read_mmac_tile(
    Element* lds_base, int m_base, int k_base) {
    using C = Config<Layout, Element, BM, BK, WK, Warps>;
    C::check();
    const int lane = static_cast<int>(threadIdx.x) % kWaveSize;
    int m = 0;
    int k = 0;
    mmac_lane_mk(m_base, k_base, lane, m, k);
    return arch::ds_read_b128(
        lds_base + C::Geo::element_index(m, k));
}

}  // namespace kmajor
}  // namespace memory
}  // namespace gfx936
