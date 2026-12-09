// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once

#include <torch/extension.h>

namespace lightop::csa2 {

void store_token_index_int8(
    const torch::Tensor& values,
    torch::Tensor& data,
    torch::Tensor& scales,
    const torch::Tensor& slots,
    const torch::Tensor& valid);

torch::Tensor fused_candidate_logits_int8(
    const torch::Tensor& q_int8,
    const torch::Tensor& k_int8,
    const torch::Tensor& k_scales,
    const torch::Tensor& weights,
    const torch::Tensor& blocks,
    const torch::Tensor& requests,
    const torch::Tensor& table,
    int64_t ratio);

torch::Tensor gather_logical_ids(
    const torch::Tensor& blocks,
    const torch::Tensor& pos,
    int64_t ratio);

}  // namespace lightop::csa2
