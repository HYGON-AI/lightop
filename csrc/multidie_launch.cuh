// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace lightop::multidie {

enum class GroupPolicy { Adaptive, KeepX };

struct BlockGrouping {
    unsigned x;
    unsigned y;
};

inline constexpr unsigned kMaxMcmBlock = 0x7ff;

constexpr unsigned mcm_extent(unsigned extent) {
    if (extent == 0) return 1;
    return extent <= kMaxMcmBlock ? extent : kMaxMcmBlock;
}

constexpr BlockGrouping block_grouping(unsigned x, unsigned y, unsigned dies,
                                       GroupPolicy policy = GroupPolicy::Adaptive) {
    if (x == 0 || y == 0 || (dies != 1 && dies != 2 && dies != 4)) {
        return {0, 0};
    }
    if (policy == GroupPolicy::KeepX && x > kMaxMcmBlock) {
        return {0, 0};
    }
    if (policy == GroupPolicy::KeepX || y >= dies) {
        return {mcm_extent(x), mcm_extent(y / dies)};
    }
    const unsigned groups_x = (dies + y - 1) / y;
    return {mcm_extent(x / groups_x), 1};
}

}  // namespace lightop::multidie

#if defined(__HIPCC__) || defined(__CUDACC__)

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace lightop::multidie {

// Cached for the current device. Zero means that MultiDie is unavailable.
#if defined(__HIPCC__)
unsigned enabled_dies();
#else
inline unsigned enabled_dies() { return 0; }
#endif

namespace detail {

template <typename T>
struct KernelArgument {
    using type = T;
};

#if defined(__HIPCC__)
bool try_launch(const void* kernel, dim3 grid, dim3 block, std::size_t shared,
                hipStream_t stream, void** args, BlockGrouping grouping);
#endif

}  // namespace detail

// Explicit MCM grouping is in grid blocks, independent of threads per block.
// Pass a zero extent to retain the ordinary launch (no adaptive regrouping).
template <typename Stream, typename... Params>
inline void launch_grouped(BlockGrouping grouping, void (*kernel)(Params...),
                           dim3 grid, dim3 block, std::size_t shared, Stream stream,
                           typename detail::KernelArgument<Params>::type... args) {
#if defined(__HIPCC__)
    if (grouping.x && grouping.y) {
        void* params[] = {static_cast<void*>(&args)...};
        if (detail::try_launch(reinterpret_cast<const void*>(kernel),
                               grid, block, shared, stream, params, grouping)) {
            return;
        }
    }
#endif
    kernel<<<grid, block, shared, stream>>>(args...);
}

template <bool Enabled = true, GroupPolicy Policy = GroupPolicy::Adaptive,
          typename Stream, typename... Params>
inline void launch(void (*kernel)(Params...), dim3 grid, dim3 block,
                   std::size_t shared, Stream stream,
                   typename detail::KernelArgument<Params>::type... args) {
    BlockGrouping grouping{};
    if constexpr (Enabled) {
        if (grid.z == 1) grouping = block_grouping(grid.x, grid.y, enabled_dies(), Policy);
    }
    launch_grouped(grouping, kernel, grid, block, shared, stream, args...);
}

}  // namespace lightop::multidie

#endif
