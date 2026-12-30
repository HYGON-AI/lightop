// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include "kda_common.cuh"

namespace lightop {
namespace kda {

struct KdaPrefillArgs {
  const BF* mixed_qkv;
  const float* conv_weights;
  const float* conv_bias;
  BF* conv_state;
  const uint8_t* has_initial_conv_state;
  const BF* q;
  const BF* k;
  const BF* v;
  const BF* a;
  const BF* b;
  const float* A_log;
  const float* dt_bias;
  const float* initial_state;
  float* final_state;
  float* track_state;
  const int32_t* track_chunk_to_slot;
  const int64_t* cu_seqlens;
  const int32_t* state_ids;
  BF* out;
  int64_t qkv_stride_t;
  int64_t q_stride_t, k_stride_t, v_stride_t;
  int64_t a_stride_t, b_stride_t, out_stride_t;
  int64_t cs_stride_slot, cs_stride_win;
  int64_t init_state_slot_stride, final_state_slot_stride;
  int64_t total_tokens;
  int num_seqs;
  int heads;
  int num_state_slots;
  int num_conv_slots;
  float q_scale;
  float lower_bound;
  float beta_scale;
  bool safe_gate;
  bool beta_sigmoid;
  bool silu_conv;
  bool update_conv_state;
  bool skip_zero_slot;
};

struct KdaDecodeVerifyArgs {
  const float* log_a;
  const float* dt_bias;
  const BF* a;
  const BF* b;
  const BF* qkv;
  const BF* q_in;
  const BF* k_in;
  const BF* v_in;
  const float* conv_weights;
  const float* conv_bias;
  BF* conv_state;
  BF* conv_scratch;
  const int32_t* scratch_ids;
  const int32_t* cache_ids;
  float* state;
  const int32_t* cursor;
  float* update;
  BF* rawk;
  float* decay;
  float* inv_norm;
  BF* out;
  int64_t sa, sb, qkv_stride;
  int64_t q_stride_t, k_stride_t, v_stride_t;
  int64_t conv_slot, conv_win;
  int64_t scratch_slot, scratch_step, scratch_win;
  int64_t state_slot, update_slot;
  int64_t rawk_slot, decay_slot, inv_norm_slot;
  int64_t out_stride_t;
  int batch_size, steps, heads, slots, banks, layer, window, scratch_rows;
  float lower_bound, beta_scale, q_scale;
  bool update_conv_state, write_conv_scratch, skip_zero_slot, safe_gate, silu_conv;
  const int32_t* track_dst_slots;
  int flush_threshold;
  bool compact_conv_scratch;
  bool use_wy_mmac;
};

struct KdaHostPlanSummary {
  int total_chunks;
  int use_cp;
  int bv;
  int num_segs;
  int num_fsegs;
  int num_rsegs;
  int num_mseqs;
  int chosen_seg_c;
  int use_fused;
  int valid;
};

hipError_t launch_kda_conv_state_commit_varlen(
    const void* x, void* conv_state, const int64_t* cu_seqlens,
    const int32_t* cache_indices, const uint8_t* has_initial_state,
    int64_t x_stride_t, int64_t cs_stride_slot, int64_t cs_stride_win,
    int C_start, int C_end, int num_seqs, int num_slots, bool skip_zero_slot,
    hipStream_t stream,
    const int32_t* track_conv_indices = nullptr,
    const int32_t* track_conv_slots = nullptr,
    int num_track_conv = 0,
    bool track_conv_2d = false);

hipError_t launch_kda_conv_state_commit_fixed(
    const void* x, void* conv_state, const int32_t* cache_indices,
    int64_t x_stride_t, int64_t cs_stride_slot, int64_t cs_stride_win, int C,
    int batch_size, int steps, int num_slots, bool skip_zero_slot,
    hipStream_t stream);

hipError_t launch_kda_causal_conv1d_varlen(
    const void* x, const float* weight, const float* bias, void* conv_state,
    const int64_t* cu_seqlens, const int32_t* cache_indices,
    const uint8_t* has_initial_state, void* out_qkv, void* out_q, void* out_k,
    void* out_v, int64_t x_stride_t, int64_t out_stride_t,
    int64_t cs_stride_slot, int64_t cs_stride_win, int C, int num_seqs,
    int max_seq_len, int num_slots, bool silu, bool split_qkv,
    bool update_conv_state, bool skip_zero_slot, hipStream_t stream,
    const int32_t* track_conv_indices = nullptr,
    const int32_t* track_conv_slots = nullptr,
    int num_track_conv = 0,
    bool track_conv_2d = false);

size_t kda_prefill_workspace_bytes(int64_t total_tokens, int num_seqs, int heads,
                                   int mode, int cp_seg_chunks);

hipError_t build_kda_prefill_plan(
    const int64_t* cu_seqlens_cpu, const int32_t* state_ids_cpu,
    int64_t total_tokens, int num_seqs, int heads, int mode, int num_cus,
    int cp_seg_chunks, void* ext_workspace, size_t ext_workspace_bytes,
    KdaHostPlanSummary* out_summary, hipStream_t stream);

hipError_t launch_kda_prefill_planned(
    const KdaPrefillArgs& args, bool has_conv,
    const KdaHostPlanSummary& summary, int mode, int num_cus,
    int cp_seg_chunks, hipStream_t stream, void* ext_workspace,
    size_t ext_workspace_bytes);

hipError_t launch_kda_prefill_v4_946(
    const KdaPrefillArgs& args, const int64_t* cu_seqlens_cpu,
    void* ext_workspace, size_t ext_workspace_bytes, hipStream_t stream);

hipError_t launch_kda_prefill(const KdaPrefillArgs& args, bool has_conv,
                              const int64_t* cu_seqlens_cpu,
                              const int32_t* state_ids_cpu, int mode,
                              int num_cus, int cp_seg_chunks,
                              hipStream_t stream,
                              void* ext_workspace,
                              size_t ext_workspace_bytes);

hipError_t launch_kda_prefill(const KdaPrefillArgs& args, bool has_conv,
                              const int64_t* cu_seqlens_cpu,
                              const int32_t* state_ids_cpu, int mode,
                              int num_cus, int cp_seg_chunks,
                              hipStream_t stream);

hipError_t launch_kda_decode_verify(const KdaDecodeVerifyArgs& args,
                                    bool has_conv, bool has_replay,
                                    bool is_decode, int forced_bv,
                                    int num_cus, hipStream_t stream);

hipError_t launch_kda_rms_norm_gated(const void* x, const void* gate,
                                     const void* weight, void* out_bf16,
                                     void* out_q8, float* out_scale,
                                     int64_t num_tokens, int heads, float eps,
                                     float scale_floor, bool quant_int8,
                                     bool use_silu, bool per_head_weight,
                                     bool round_away, hipStream_t stream);

hipError_t launch_kda_rms_norm_gated_mxfp8(
    const void* x, const void* gate, const void* weight,
    void* out_fp8, void* out_scale_e8m0,
    int64_t num_tokens, int heads, float eps,
    bool use_silu, bool per_head_weight, bool scale_k_major,
    hipStream_t stream);

}  // namespace kda
}  // namespace lightop
