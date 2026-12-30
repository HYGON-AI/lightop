// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <torch/all.h>

namespace at::native {
torch::Tensor mqa_logits_ext(
    const torch::Tensor& q, const torch::optional<torch::Tensor>& q_scale,
    const torch::Tensor& k, const torch::optional<torch::Tensor>& k_scale,
    const torch::Tensor& weights, const torch::Tensor& ks,
    const torch::Tensor& ke, int64_t max_seqlen_k, bool clean_logits = false);
}  // namespace at::native
