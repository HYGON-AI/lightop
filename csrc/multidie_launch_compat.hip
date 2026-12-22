// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "multidie_launch.cuh"

namespace lightop::multidie {

unsigned enabled_dies() { return 0; }

bool detail::try_launch(const void*, dim3, dim3, std::size_t, hipStream_t, void**, BlockGrouping) {
    return false;
}

}  // namespace lightop::multidie
