// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <torch/extension.h>

namespace lightop::fp4_mqa {

torch::Tensor dsv41_mqa_query_lens(
    const torch::Tensor& extend_start_loc,
    const torch::Tensor& extend_seq_lens,
    int64_t cp_size,
    int64_t cp_rank);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
dsv41_mqa_prefill_metadata(
    const torch::Tensor& seq_lens,
    const torch::Tensor& q_lens,
    const torch::Tensor& positions,
    const torch::Tensor& req_pool_indices,
    const torch::Tensor& req_to_token,
    int64_t ratio,
    int64_t num_k_slots,
    int64_t max_request_work);

std::tuple<torch::Tensor, torch::Tensor> dsv41_gather_index_k_fp4(
    const torch::Tensor& cache,
    const torch::Tensor& slots,
    int64_t page_size);

// Direct INT8 preparation. This does not apply model FP4 rounding.
// With cache/locations supplied, write K in-place; otherwise return Q, scales,
// and optional scale-adjusted head weights. The cache is page-planar, 132 B/row.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> dsv41_indexer_rope_int8(
    const torch::Tensor& input, const torch::Tensor& frequencies,
    const torch::Tensor& positions,
    const std::optional<torch::Tensor>& raw_weights = std::nullopt,
    double weight_scale = 1.0,
    const std::optional<torch::Tensor>& cache = std::nullopt,
    const std::optional<torch::Tensor>& locations = std::nullopt,
    int64_t page_size = 64, int64_t ratio = 1,
    const std::optional<torch::Tensor>& norm_weight = std::nullopt, double epsilon = 1e-6);

std::tuple<torch::Tensor, torch::Tensor> dsv41_gather_index_k_int8(
    const torch::Tensor& cache, const torch::Tensor& slots, int64_t page_size);

}  // namespace lightop::fp4_mqa
