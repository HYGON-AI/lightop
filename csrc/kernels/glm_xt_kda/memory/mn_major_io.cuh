// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/memory/mn_major_io.cuh
// Original SHA256: 67cd29ce365be98c03a783c231b59445f0dd993b2edd9c3efe3f296c2e9fdbd9
// SPDX-License-Identifier: MIT
// Copyright (c) FlashKDA contributors.
//
// M/N-major DirectToLDS even-wrap model with ds_read_m32x16.
//
// Global-memory contract:
//   A[k * stride_m + m]
//   B[k * stride_n + n]
//
// MajorM64/MajorN64 use BM/BN=64, WK=16 and one or two waves.
// MajorM128/MajorN128 use BM/BN=128, WK=16 and four waves.
#pragma once

#include "arch_io.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace lightop::glm_xt_kda_detail {
namespace memory {
namespace mn_major {

inline constexpr int kWaveSize = 64;
inline constexpr int kAccessBytes = 16;
inline constexpr int kElementsPerAccess16 = 8;
inline constexpr int kIssueElements =
    kWaveSize * kElementsPerAccess16;

using uint32x4_t = arch::uint32x4_t;
using int32x4_t = arch::int32x4_t;
using shortx8_t = arch::shortx8_t;

struct MajorM64 {
    static constexpr int row_tile = 64;
    static constexpr int row_lanes = 8;
    static constexpr int k_slots = kWaveSize / row_lanes;
    static constexpr int wk = 16;
    static constexpr int issues_per_panel = 2;
};

struct MajorM128 {
    static constexpr int row_tile = 128;
    static constexpr int row_lanes = 16;
    static constexpr int k_slots = kWaveSize / row_lanes;
    static constexpr int wk = 16;
    static constexpr int issues_per_panel = 4;
};

struct MajorN64 : MajorM64 {};
struct MajorN128 : MajorM128 {};

template <typename Layout>
inline constexpr bool is_major64_v =
    std::is_same_v<Layout, MajorM64> ||
    std::is_same_v<Layout, MajorN64>;

template <typename Layout>
inline constexpr bool is_major128_v =
    std::is_same_v<Layout, MajorM128> ||
    std::is_same_v<Layout, MajorN128>;

template <typename Layout>
inline constexpr bool is_major_v =
    is_major64_v<Layout> || is_major128_v<Layout>;

template <typename Layout, typename Element>
struct Geometry {
    static_assert(is_major_v<Layout>,
                  "mn_major: unsupported row-major layout");
    static constexpr int kElementBytes =
        static_cast<int>(sizeof(Element));
    static constexpr int kElementsPerAccess =
        kAccessBytes / kElementBytes;
    static constexpr int kRowLanes = Layout::row_lanes;
    static constexpr int kKSlots = Layout::k_slots;

    static_assert(kElementBytes == 2, "mn_major: 16-bit elements only");
    static_assert(kElementsPerAccess == 8,
                  "mn_major: eight elements per dwordx4 are required");
    static_assert(kRowLanes * kKSlots == kWaveSize,
                  "mn_major: invalid lane split");
    static_assert(Layout::row_tile == kRowLanes * kElementsPerAccess,
                  "mn_major: invalid row tile");

    __host__ __device__ static constexpr int wrap_flag_of_k(int k) {
        return k & 1;
    }

    __host__ __device__ static constexpr int wrap_amount(int flag) {
        return flag * 2;
    }

    __host__ __device__ static constexpr int issue_of_k(int k) {
        if constexpr (is_major64_v<Layout>) {
            return k & 1;
        } else {
            return (k / 8) * 2 + (k & 1);
        }
    }

    __host__ __device__ static constexpr int k_slot_of_k(int k) {
        if constexpr (is_major64_v<Layout>) {
            return k / 2;
        } else {
            return (k % 8) / 2;
        }
    }

    __host__ __device__ static constexpr int k_from_issue_slot(
        int issue, int k_slot) {
        const int flag = issue & 1;
        if constexpr (is_major64_v<Layout>) {
            return k_slot * 2 + flag;
        } else {
            const int group = issue / 2;
            return group * 8 + k_slot * 2 + flag;
        }
    }

    __host__ __device__ static constexpr int logical_lane(
        int row_slot, int k_slot, int wrap_flag) {
        return (
            k_slot * kRowLanes + row_slot + wrap_flag * 2) % kWaveSize;
    }

    __host__ __device__ static constexpr int physical_lane(int row, int k) {
        const int flag = wrap_flag_of_k(k);
        const int row_slot = row / kElementsPerAccess;
        const int k_slot = k_slot_of_k(k);
        return (
            k_slot * kRowLanes + row_slot + flag * 4) % kWaveSize;
    }

    __host__ __device__ static constexpr int element_index(int row, int k) {
        return issue_of_k(k) * kIssueElements +
               physical_lane(row, k) * kElementsPerAccess +
               row % kElementsPerAccess;
    }

    __host__ __device__ static constexpr void gmem_row_col(
        int issue, int lane, int k_column_base, int& row, int& column) {
        const int flag = issue & 1;
        const int temp = (lane - flag * 2 + kWaveSize) % kWaveSize;
        const int row_slot = temp % kRowLanes;
        const int k_slot = temp / kRowLanes;
        row = row_slot * kElementsPerAccess;
        column = k_column_base + k_from_issue_slot(issue, k_slot);
    }

    __host__ __device__ static constexpr void command_lane_mk(
        int lane, int& m, int& k) {
        m = (lane % 4) * kElementsPerAccess;
        k = lane / 4;
    }
};

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
struct Config {
    using Geo = Geometry<Layout, Element>;

    static constexpr int kElementBytes = Geo::kElementBytes;
    static constexpr int kAccessCount =
        Warps > 0
            ? (BM * WK) /
                  (kElementsPerAccess16 * Warps * kWaveSize)
            : 0;
    static constexpr int kIndependentIssues =
        Layout::issues_per_panel;

    static constexpr bool kValidElement = kElementBytes == 2;
    static constexpr bool kValidLayoutBm = BM == Layout::row_tile;
    static constexpr bool kValidWk = WK == Layout::wk && BK % WK == 0;
    static constexpr bool kValidWarps =
        Warps >= 1 &&
        (is_major128_v<Layout> ? Warps == 4
                               : (Warps == 1 || Warps == 2));
    static constexpr bool kValidAccess =
        kValidWarps && kAccessCount >= 1 &&
        kAccessCount * Warps == kIndependentIssues &&
        (BM * WK) % (kElementsPerAccess16 * Warps * kWaveSize) == 0;
    static constexpr bool kSupported =
        kValidElement && kValidLayoutBm && kValidWk && kValidWarps &&
        kValidAccess;

    static constexpr void check() {
        static_assert(kValidElement, "mn_major: 16-bit elements only");
        static_assert(
            kValidLayoutBm,
            "mn_major: BM/BN must match the selected layout");
        static_assert(kValidWk, "mn_major: WK must be 16 and divide BK");
        static_assert(
            kValidWarps,
            "mn_major: four waves for 128, one or two waves for 64");
        static_assert(
            kValidAccess,
            "mn_major: access count does not cover every issue");
    }
};

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
inline constexpr bool is_supported_v =
    Config<Layout, Element, BM, BK, WK, Warps>::kSupported;

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps,
    bool UseAsync>
__device__ __forceinline__ void issue_panel_impl(
    Element* lds_base, Element* gmem_source, int row_stride, int k_panel,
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
        const int wrap_amount = Geo::wrap_amount(issue & 1);

        int row = 0;
        int column = 0;
        Geo::gmem_row_col(
            issue, lane, k_column_base, row, column);
        const int byte_offset =
            (column * row_stride + row) * Geo::kElementBytes;

        const int lds_element = issue * kIssueElements;
        const int lds_byte_offset = __builtin_amdgcn_readfirstlane(
            lds_element * Geo::kElementBytes +
            (wrap_amount << 16));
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
    Element* lds_base, Element* gmem_source, int row_stride, int k_panel,
    int k_column_offset = 0) {
    issue_panel_impl<Layout, Element, BM, BK, WK, Warps, true>(
        lds_base, gmem_source, row_stride, k_panel, k_column_offset);
}

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
__device__ __forceinline__ void prefetch_panel(
    Element* lds_base, Element* gmem_source, int row_stride, int k_panel,
    int k_column_offset = 0) {
    issue_panel_impl<Layout, Element, BM, BK, WK, Warps, false>(
        lds_base, gmem_source, row_stride, k_panel, k_column_offset);
    arch::wait_vmcnt_zero();
}

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
__device__ __forceinline__ int element_index(int row, int k) {
    using C = Config<Layout, Element, BM, BK, WK, Warps>;
    C::check();
    return C::Geo::element_index(row, k);
}

template <
    typename Layout, typename Element, int BM, int BK, int WK, int Warps>
__device__ __forceinline__ shortx8_t ds_read_m32x16_tile(
    Element* lds_base, int m_base, int k_base) {
    using C = Config<Layout, Element, BM, BK, WK, Warps>;
    C::check();
    static_assert(sizeof(Element) == 2, "mn_major: 16-bit elements only");

    const int lane = static_cast<int>(threadIdx.x) % kWaveSize;
    int m = 0;
    int k = 0;
    C::Geo::command_lane_mk(lane, m, k);
    Element* address =
        lds_base + C::Geo::element_index(m_base + m, k_base + k);
    static_assert(std::is_same_v<Element, fp16_t> ||
                  std::is_same_v<Element, bf16_t>,
                  "mn_major: matrix reads require fp16_t or bf16_t");
    if constexpr (std::is_same_v<Element, fp16_t>) {
        return arch::ds_read_m32x16_f16(address);
    } else {
        return arch::ds_read_m32x16_bf16(address);
    }
}

}  // namespace mn_major
}  // namespace memory
}  // namespace gfx936
