// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace lightop::deep_gemm {

inline constexpr unsigned kVerifyPairs = 6 / 2;

// In the mixed grid each consecutive triplet covers the same request and
// logical page group, even when the length ballot changes the visit order.
// Assign complete triplets to each XCC and balance every grid row. Zero
// selects the regular launch (also for the transposed, non-mixed grid).
constexpr unsigned verify_block_width(unsigned batch, unsigned xccs, bool mix_requests) {
    if (!mix_requests || xccs != 2 || batch == 0 || batch % xccs != 0) return 0;
    const unsigned requests_per_xcc = batch / xccs;
    return kVerifyPairs * (requests_per_xcc % 2 == 0 ? 2 : 1);
}

}  // namespace lightop::deep_gemm
