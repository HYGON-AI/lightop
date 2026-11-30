// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <optional>
#include <vector>

namespace lightop {
std::vector<at::Tensor> x3_decode_overlap_history(
    const at::Tensor& projected, const at::Tensor& gates, const at::Tensor& positions,
    const at::Tensor& slots, const at::Tensor& requests, const at::Tensor& prefix,
    const at::Tensor& valid, const at::Tensor& last, const at::Tensor& writes,
    const at::Tensor& table, const at::Tensor& state_v, const at::Tensor& state_g,
    const at::Tensor& page_v, const at::Tensor& page_g, int64_t page_size, int64_t padding);
std::vector<at::Tensor> x3_decode_index_state(
    const at::Tensor& projected, const at::Tensor& positions, const at::Tensor& requests,
    const at::Tensor& valid, const at::Tensor& slots, const at::Tensor& keys,
    const at::Tensor& state_pos, const at::Tensor& tails, int64_t padding, int64_t page_size);
std::vector<at::Tensor> compact_page_writes(
    const at::Tensor& positions, const at::Tensor& slots, const at::Tensor& requests,
    const at::Tensor& prefix, const at::Tensor& valid, const at::Tensor& last,
    const std::optional<at::Tensor>& writes, int64_t base, int64_t request_count,
    int64_t padding_request, int64_t page_size);
} // namespace lightop
