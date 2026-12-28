// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>
#include <torch/extension.h>

namespace lightop {
namespace deep_gemm {

void spec_indexer_logits(const torch::Tensor& q,
                         const torch::Tensor& summary,
                         const torch::Tensor& block_table,
                         const torch::Tensor& weights,
                         const torch::Tensor& nscore,
                         const torch::Tensor& query_start_loc,
                         torch::Tensor& out,
                         double weight_scale);

torch::Tensor get_paged_mqa_logits_metadata(const torch::Tensor& context_lens, int block_kv, int num_sms);

// Native INT8 scoring over a physical block table, optionally selecting logical
// candidate blocks. K remains page-planar throughout; no gathered BF16 buffer.
torch::Tensor indexer_logits_paged_int8(
    const torch::Tensor& q, const torch::Tensor& cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, int64_t max_context_len,
    int64_t table_block_size = 64,
    const std::optional<torch::Tensor>& candidate_blocks = std::nullopt,
    int64_t candidate_block_size = 8, bool clean_logits = true,
    const std::optional<torch::Tensor>& cache_scales = std::nullopt,
    const std::optional<torch::Tensor>& request_indices = std::nullopt,
    const std::optional<torch::Tensor>& cand_lens = std::nullopt);

torch::Tensor paged_mqa_logits(const torch::Tensor& q,
                               const torch::Tensor& fused_kv_cache,
                               const torch::Tensor& weights,
                               const torch::Tensor& context_lens,
                               const torch::Tensor& block_table,
                               std::optional<torch::Tensor>& schedule_meta,
                               const int& max_context_len,
                               const bool& clean_logits,
                               const bool& is_prefill = false);

// Request-grouped gfx936 launch with native fallback for other valid layouts.
// Device/layout eligibility is checked once at this native API boundary.
torch::Tensor paged_mqa_logits_grouped_int8(
    const torch::Tensor& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, int64_t max_context_len,
    int64_t persistent_ctas, int64_t waves, int64_t tiles,
    int64_t rows_per_request);

// Optional suffix initialization fused into the grouped MQA launch.
torch::Tensor paged_mqa_logits_grouped_int8_fused_tail(
    const torch::Tensor& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, int64_t max_context_len,
    int64_t persistent_ctas, int64_t waves, int64_t tiles,
    int64_t rows_per_request);

}
}
