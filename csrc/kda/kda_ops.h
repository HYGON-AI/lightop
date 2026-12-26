// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <cstdint>
#include <tuple>

namespace lightop {
namespace kda {

std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
kda_causal_conv1d_varlen_fwd(
    const at::Tensor& x,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& conv_state,
    const at::Tensor& cu_seqlens,
    const c10::optional<at::Tensor>& cache_indices,
    const c10::optional<at::Tensor>& has_initial_state,
    int64_t max_seq_len = 0,
    bool silu = true,
    bool split_qkv = false,
    bool update_conv_state = true,
    bool skip_zero_slot = true,
    const c10::optional<at::Tensor>& track_conv_indices = c10::nullopt,
    const c10::optional<at::Tensor>& track_conv_slots = c10::nullopt);

int64_t kda_prefill_workspace_bytes_fwd(
    int64_t total_tokens,
    int64_t num_seqs,
    int64_t heads,
    int64_t mode = 0,
    int64_t cp_seg_chunks = 0);

std::tuple<at::Tensor, at::Tensor>
kda_prefill_build_plan_fwd(
    const at::Tensor& cu_seqlens_cpu,
    const c10::optional<at::Tensor>& state_ids_cpu,
    int64_t total_tokens,
    int64_t heads,
    const c10::optional<at::Tensor>& workspace = c10::nullopt,
    int64_t mode = 0,
    int64_t num_cus = 0,
    int64_t cp_seg_chunks = 0);

std::tuple<at::Tensor, c10::optional<at::Tensor>>
kda_prefill_fwd(
    const c10::optional<at::Tensor>& q,
    const c10::optional<at::Tensor>& k,
    const c10::optional<at::Tensor>& v,
    const c10::optional<at::Tensor>& mixed_qkv,
    const c10::optional<at::Tensor>& conv_weights,
    const c10::optional<at::Tensor>& conv_bias,
    const c10::optional<at::Tensor>& conv_state,
    const c10::optional<at::Tensor>& has_initial_conv_state,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const c10::optional<at::Tensor>& initial_state,
    const c10::optional<at::Tensor>& final_state,
    const c10::optional<at::Tensor>& track_state,
    const c10::optional<at::Tensor>& cu_seqlens,
    const c10::optional<at::Tensor>& state_ids,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& workspace,
    double q_scale = 0.0,
    double lower_bound = -5.0,
    double beta_scale = 1.0,
    bool safe_gate = true,
    bool beta_sigmoid = true,
    bool silu_conv = true,
    bool update_conv_state = true,
    bool skip_zero_slot = true,
    int64_t mode = 0,
    int64_t num_cus = 0,
    int64_t cp_seg_chunks = 0,
    const c10::optional<at::Tensor>& track_chunk_to_slot = c10::nullopt,
    const c10::optional<at::Tensor>& cu_seqlens_cpu = c10::nullopt,
    const c10::optional<at::Tensor>& state_ids_cpu = c10::nullopt,
    const c10::optional<at::Tensor>& plan_summary = c10::nullopt);

at::Tensor kda_decode_verify_fwd(
    const c10::optional<at::Tensor>& q,
    const c10::optional<at::Tensor>& k,
    const c10::optional<at::Tensor>& v,
    const c10::optional<at::Tensor>& mixed_qkv,
    const c10::optional<at::Tensor>& conv_weights,
    const c10::optional<at::Tensor>& conv_bias,
    const c10::optional<at::Tensor>& conv_state,
    const c10::optional<at::Tensor>& conv_scratch,
    const c10::optional<at::Tensor>& scratch_ids,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& state,
    const at::Tensor& cache_indices,
    const c10::optional<at::Tensor>& cursor,
    const c10::optional<at::Tensor>& update,
    const c10::optional<at::Tensor>& rawk,
    const c10::optional<at::Tensor>& decay,
    const c10::optional<at::Tensor>& inv_norm,
    const c10::optional<at::Tensor>& out,
    int64_t batch_size,
    int64_t steps,
    int64_t banks = 0,
    int64_t layer = 0,
    int64_t window = 0,
    double q_scale = 0.0,
    double lower_bound = -5.0,
    double beta_scale = 1.0,
    bool safe_gate = true,
    bool silu_conv = true,
    bool update_conv_state = true,
    bool skip_zero_slot = true,
    bool is_decode = false,
    int64_t forced_bv = 0,
    int64_t num_cus = 0,
    const c10::optional<at::Tensor>& track_dst_slots = c10::nullopt,
    int64_t flush_threshold = 1,
    bool compact_conv_scratch = false,
    bool use_wy_mmac = false);

std::tuple<at::Tensor, c10::optional<at::Tensor>>
kda_rms_norm_gated_fwd(
    const at::Tensor& x,
    const at::Tensor& gate,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& out = c10::nullopt,
    const c10::optional<at::Tensor>& out_scale = c10::nullopt,
    double eps = 1e-6,
    double scale_floor = 1e-6,
    bool quant_int8 = false,
    bool use_silu = false,
    bool round_away = false);

std::tuple<at::Tensor, at::Tensor>
kda_rms_norm_gated_mxfp8_fwd(
    const at::Tensor& x,
    const at::Tensor& gate,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& out = c10::nullopt,
    const c10::optional<at::Tensor>& out_scale = c10::nullopt,
    double eps = 1e-6,
    bool use_silu = false,
    bool scale_k_major = false);

}  // namespace kda
}  // namespace lightop
