// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "kda_ops.h"
#include "kda_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <hip/hip_runtime.h>
#include <vector>

namespace lightop {
namespace kda {

namespace {

inline void check_hip(hipError_t err, const char* op_name) {
  TORCH_CHECK(err == hipSuccess, op_name, " failed with HIP error: ",
              hipGetErrorString(err));
}

inline void check_same_cuda(const at::Tensor& t, const c10::Device& dev, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev,
              name, " must be a CUDA tensor on the same device as inputs");
}

inline at::Tensor ensure_cu_seqlens_i64(const at::Tensor& cu, const c10::Device& dev) {
  check_same_cuda(cu, dev, "cu_seqlens");
  TORCH_CHECK(cu.dim() == 1 && cu.is_contiguous(),
              "cu_seqlens must be a contiguous 1D CUDA tensor");
  TORCH_CHECK(cu.size(0) >= 2, "cu_seqlens must have length >= 2");
  TORCH_CHECK(cu.scalar_type() == at::kLong || cu.scalar_type() == at::kInt,
              "cu_seqlens must be int32 or int64");
  return (cu.scalar_type() == at::kLong) ? cu : cu.to(at::kLong);
}

inline at::Tensor ensure_i32_cuda(const at::Tensor& t, const c10::Device& dev, const char* name) {
  check_same_cuda(t, dev, name);
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
              name, " must be int32 or int64");
  return (t.scalar_type() == at::kInt && t.is_contiguous()) ? t : t.to(at::kInt).contiguous();
}

inline at::Tensor ensure_i64_cpu_1d(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.device().is_cpu() && t.dim() == 1,
              name, " must be a 1D CPU tensor");
  TORCH_CHECK(t.scalar_type() == at::kLong || t.scalar_type() == at::kInt,
              name, " must be int32 or int64");
  return (t.scalar_type() == at::kLong && t.is_contiguous()) ? t : t.to(at::kLong).contiguous();
}

inline at::Tensor ensure_i32_cpu_1d(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.device().is_cpu() && t.dim() == 1,
              name, " must be a 1D CPU tensor");
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
              name, " must be int32 or int64");
  return (t.scalar_type() == at::kInt && t.is_contiguous()) ? t : t.to(at::kInt).contiguous();
}

inline bool is_inner_contiguous(const at::Tensor& t, int from_dim) {
  int64_t expected = 1;
  for (int d = t.dim() - 1; d >= from_dim; --d) {
    if (t.size(d) > 1 && t.stride(d) != expected) return false;
    expected *= t.size(d);
  }
  return true;
}

// 10 KdaHostPlanSummary fields + 5 geometry/mode validation fields
// ([10]=total_tokens, [11]=num_seqs, [12]=heads, [13]=mode, [14]=cp_seg_chunks)
constexpr int64_t kPlanSummaryFields = 15;

}  // namespace

std::tuple<at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
kda_causal_conv1d_varlen_fwd(
    const at::Tensor& x,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& conv_state,
    const at::Tensor& cu_seqlens,
    const c10::optional<at::Tensor>& cache_indices,
    const c10::optional<at::Tensor>& has_initial_state,
    int64_t max_seq_len,
    bool silu,
    bool split_qkv,
    bool update_conv_state,
    bool skip_zero_slot,
    const c10::optional<at::Tensor>& track_conv_indices,
    const c10::optional<at::Tensor>& track_conv_slots) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "x must be a 2D [T, C] bfloat16 CUDA tensor");
  TORCH_CHECK(x.stride(1) == 1, "x must be contiguous along the channel dim");
  const int64_t T = x.size(0);
  const int64_t C = x.size(1);
  TORCH_CHECK(C > 0 && (C % 4 == 0), "C must be positive and divisible by 4");

  const c10::Device dev = x.device();
  c10::cuda::CUDAGuard device_guard(dev);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  check_same_cuda(weight, dev, "weight");
  at::Tensor w_cont = weight.contiguous();
  TORCH_CHECK(w_cont.scalar_type() == at::kFloat &&
                  w_cont.dim() == 2 && w_cont.size(0) == C && w_cont.size(1) == 4,
              "weight must be [C, 4] float32 CUDA tensor");

  at::Tensor b_cont;
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    check_same_cuda(bias.value(), dev, "bias");
    b_cont = bias.value().contiguous();
    TORCH_CHECK(b_cont.scalar_type() == at::kFloat && b_cont.numel() == C,
                "bias must be [C] float32 CUDA tensor");
    bias_ptr = b_cont.data_ptr<float>();
  }

  at::Tensor cu64 = ensure_cu_seqlens_i64(cu_seqlens, dev);
  const int num_seqs = static_cast<int>(cu64.size(0) - 1);

  at::Tensor cid_cont;
  const int32_t* cid_ptr = nullptr;
  if (cache_indices.has_value()) {
    cid_cont = ensure_i32_cuda(cache_indices.value(), dev, "cache_indices");
    TORCH_CHECK(cid_cont.numel() >= num_seqs,
                "cache_indices must have >= num_seqs elements");
    cid_ptr = cid_cont.data_ptr<int32_t>();
  }

  at::Tensor hist_cont;
  const uint8_t* hist_ptr = nullptr;
  if (has_initial_state.has_value()) {
    check_same_cuda(has_initial_state.value(), dev, "has_initial_state");
    hist_cont = has_initial_state.value().contiguous();
    TORCH_CHECK((hist_cont.scalar_type() == at::kByte ||
                 hist_cont.scalar_type() == at::kBool) &&
                    hist_cont.numel() >= num_seqs,
                "has_initial_state must be uint8 or bool CUDA tensor with >= num_seqs elements");
    hist_ptr = reinterpret_cast<const uint8_t*>(hist_cont.data_ptr());
  }

  void* cs_ptr = nullptr;
  int64_t cs_stride_slot = 0, cs_stride_win = 0;
  int num_slots = 0;
  if (conv_state.has_value()) {
    const auto& cs = conv_state.value();
    check_same_cuda(cs, dev, "conv_state");
    TORCH_CHECK(cs.scalar_type() == at::kBFloat16 && cs.dim() == 3 &&
                    cs.size(0) > 0 && cs.size(1) >= 3 && cs.size(2) == C && cs.stride(2) == 1,
                "conv_state must be [num_slots>0, >=3, C] bfloat16 CUDA tensor contiguous along C");
    cs_ptr = cs.data_ptr();
    cs_stride_slot = cs.stride(0);
    cs_stride_win = cs.stride(1);
    num_slots = static_cast<int>(cs.size(0));
  }

  at::Tensor tidx_c, tslot_c;
  const int32_t* tidx_ptr = nullptr;
  const int32_t* tslot_ptr = nullptr;
  int num_track_conv = 0;
  bool track_conv_2d = false;
  if (track_conv_indices.has_value()) {
    TORCH_CHECK(track_conv_slots.has_value() && conv_state.has_value(),
                "track_conv_slots and conv_state are required when track_conv_indices is provided");
    tidx_c = ensure_i32_cuda(track_conv_indices.value(), dev, "track_conv_indices");
    tslot_c = ensure_i32_cuda(track_conv_slots.value(), dev, "track_conv_slots");
    TORCH_CHECK(tidx_c.dim() == 1 || (tidx_c.dim() == 2 && tidx_c.size(1) == 3),
                "track_conv_indices must be 1D [M] or 2D [M, 3]");
    track_conv_2d = (tidx_c.dim() == 2);
    num_track_conv = static_cast<int>(tidx_c.size(0));
    TORCH_CHECK(tslot_c.numel() >= num_track_conv,
                "track_conv_slots must have >= track_conv_indices.size(0) elements");
    if (num_track_conv > 0) {
      tidx_ptr = tidx_c.data_ptr<int32_t>();
      tslot_ptr = tslot_c.data_ptr<int32_t>();
    }
  }

  const int eff_max_seq = static_cast<int>(max_seq_len > 0 ? max_seq_len : T);
  if (split_qkv) {
    TORCH_CHECK(C % 3 == 0 && (C / 3) % 4 == 0,
                "split_qkv requires C divisible by 12");
    const int64_t c_part = C / 3;
    at::Tensor oq = at::empty({T, c_part}, x.options());
    at::Tensor ok = at::empty({T, c_part}, x.options());
    at::Tensor ov = at::empty({T, c_part}, x.options());
    if (T > 0 && num_seqs > 0) {
      check_hip(
          launch_kda_causal_conv1d_varlen(
              x.data_ptr(), w_cont.data_ptr<float>(), bias_ptr, cs_ptr,
              cu64.data_ptr<int64_t>(), cid_ptr, hist_ptr,
              nullptr, oq.data_ptr(), ok.data_ptr(), ov.data_ptr(),
              x.stride(0), c_part, cs_stride_slot, cs_stride_win,
              static_cast<int>(C), num_seqs, eff_max_seq, num_slots,
              silu, true, update_conv_state, skip_zero_slot, stream,
              tidx_ptr, tslot_ptr, num_track_conv, track_conv_2d),
          "kda_causal_conv1d_varlen_fwd");
    }
    return {oq, ok, ov};
  } else {
    at::Tensor out = at::empty({T, C}, x.options());
    if (T > 0 && num_seqs > 0) {
      check_hip(
          launch_kda_causal_conv1d_varlen(
              x.data_ptr(), w_cont.data_ptr<float>(), bias_ptr, cs_ptr,
              cu64.data_ptr<int64_t>(), cid_ptr, hist_ptr,
              out.data_ptr(), nullptr, nullptr, nullptr,
              x.stride(0), C, cs_stride_slot, cs_stride_win,
              static_cast<int>(C), num_seqs, eff_max_seq, num_slots,
              silu, false, update_conv_state, skip_zero_slot, stream,
              tidx_ptr, tslot_ptr, num_track_conv, track_conv_2d),
          "kda_causal_conv1d_varlen_fwd");
    }
    return {out, c10::nullopt, c10::nullopt};
  }
}

int64_t kda_prefill_workspace_bytes_fwd(
    int64_t total_tokens,
    int64_t num_seqs,
    int64_t heads,
    int64_t mode,
    int64_t cp_seg_chunks) {
  TORCH_CHECK(total_tokens >= 0 && num_seqs >= 0 && heads > 0,
              "total_tokens >= 0, num_seqs >= 0, and heads > 0 required");
  TORCH_CHECK(mode >= -1 && mode <= 5, "mode must be in [-1, 5]");
  TORCH_CHECK(cp_seg_chunks >= 0, "cp_seg_chunks must be >= 0");
  return static_cast<int64_t>(kda_prefill_workspace_bytes(
      total_tokens, static_cast<int>(num_seqs), static_cast<int>(heads),
      static_cast<int>(mode), static_cast<int>(cp_seg_chunks)));
}

std::tuple<at::Tensor, at::Tensor>
kda_prefill_build_plan_fwd(
    const at::Tensor& cu_seqlens_cpu,
    const c10::optional<at::Tensor>& state_ids_cpu,
    int64_t total_tokens,
    int64_t heads,
    const c10::optional<at::Tensor>& workspace,
    int64_t mode,
    int64_t num_cus,
    int64_t cp_seg_chunks) {
  TORCH_CHECK(total_tokens >= 0 && heads > 0, "total_tokens >= 0 and heads > 0 required");
  TORCH_CHECK(mode >= -1 && mode <= 5, "mode must be in [-1, 5]");
  TORCH_CHECK(cp_seg_chunks >= 0, "cp_seg_chunks must be >= 0");
  at::Tensor cu_cpu = ensure_i64_cpu_1d(cu_seqlens_cpu, "cu_seqlens_cpu");
  TORCH_CHECK(cu_cpu.size(0) >= 2, "cu_seqlens_cpu must have length >= 2");
  const int num_seqs = static_cast<int>(cu_cpu.size(0) - 1);

  at::Tensor sid_cpu;
  const int32_t* sid_ptr = nullptr;
  if (state_ids_cpu.has_value()) {
    sid_cpu = ensure_i32_cpu_1d(state_ids_cpu.value(), "state_ids_cpu");
    TORCH_CHECK(sid_cpu.numel() >= num_seqs,
                "state_ids_cpu must have >= num_seqs elements");
    sid_ptr = sid_cpu.data_ptr<int32_t>();
  }

  c10::Device ws_dev = workspace.has_value()
      ? workspace.value().device()
      : c10::Device(c10::kCUDA, at::cuda::current_device());
  TORCH_CHECK(ws_dev.is_cuda(), "workspace must be a CUDA tensor");
  c10::cuda::CUDAGuard device_guard(ws_dev);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const size_t ws_bytes = kda_prefill_workspace_bytes(
      total_tokens, num_seqs, static_cast<int>(heads),
      static_cast<int>(mode), static_cast<int>(cp_seg_chunks));
  at::Tensor ws_buf;
  if (workspace.has_value()) {
    const auto& ws_in = workspace.value();
    TORCH_CHECK(ws_in.is_cuda() && ws_in.is_contiguous(),
                "workspace must be a contiguous CUDA tensor");
    const size_t user_bytes = static_cast<size_t>(ws_in.numel()) * ws_in.element_size();
    TORCH_CHECK(user_bytes >= ws_bytes,
                "workspace too small: got ", user_bytes, " bytes, need >= ", ws_bytes);
    ws_buf = ws_in;
  } else {
    ws_buf = at::empty({static_cast<int64_t>(ws_bytes)},
                       at::TensorOptions().dtype(at::kByte).device(ws_dev));
  }

  KdaHostPlanSummary summary{};
  if (total_tokens > 0 && num_seqs > 0) {
    check_hip(
        build_kda_prefill_plan(
            cu_cpu.data_ptr<int64_t>(), sid_ptr,
            total_tokens, num_seqs, static_cast<int>(heads),
            static_cast<int>(mode), static_cast<int>(num_cus),
            static_cast<int>(cp_seg_chunks),
            ws_buf.data_ptr(), ws_bytes, &summary, stream),
        "kda_prefill_build_plan_fwd");
  }

  at::Tensor summary_t = at::empty({kPlanSummaryFields},
                                   at::TensorOptions().dtype(at::kInt).device(at::kCPU));
  int32_t* sp = summary_t.data_ptr<int32_t>();
  sp[0]  = summary.total_chunks;
  sp[1]  = summary.use_cp;
  sp[2]  = summary.bv;
  sp[3]  = summary.num_segs;
  sp[4]  = summary.num_fsegs;
  sp[5]  = summary.num_rsegs;
  sp[6]  = summary.num_mseqs;
  sp[7]  = summary.chosen_seg_c;
  sp[8]  = summary.use_fused;
  sp[9]  = summary.valid;
  sp[10] = static_cast<int32_t>(total_tokens);
  sp[11] = static_cast<int32_t>(num_seqs);
  sp[12] = static_cast<int32_t>(heads);
  sp[13] = static_cast<int32_t>(mode);
  sp[14] = static_cast<int32_t>(cp_seg_chunks);
  return {summary_t, ws_buf};
}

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
    double q_scale,
    double lower_bound,
    double beta_scale,
    bool safe_gate,
    bool beta_sigmoid,
    bool silu_conv,
    bool update_conv_state,
    bool skip_zero_slot,
    int64_t mode,
    int64_t num_cus,
    int64_t cp_seg_chunks,
    const c10::optional<at::Tensor>& track_chunk_to_slot,
    const c10::optional<at::Tensor>& cu_seqlens_cpu,
    const c10::optional<at::Tensor>& state_ids_cpu,
    const c10::optional<at::Tensor>& plan_summary) {
  TORCH_CHECK(a.is_cuda() && a.scalar_type() == at::kBFloat16 && a.dim() == 3,
              "a must be [T, H, 128] bfloat16 CUDA tensor");
  const int64_t T = a.size(0);
  const int heads = static_cast<int>(a.size(1));
  TORCH_CHECK(heads > 0, "heads must be positive");
  TORCH_CHECK(mode >= -1 && mode <= 5, "mode must be in [-1, 5]");
  TORCH_CHECK(cp_seg_chunks >= 0, "cp_seg_chunks must be >= 0");
  TORCH_CHECK(a.size(2) == kHeadDim && is_inner_contiguous(a, 1),
              "a must have head_dim=128 and contiguous [H, 128]");

  const c10::Device dev = a.device();
  c10::cuda::CUDAGuard device_guard(dev);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  check_same_cuda(b, dev, "b");
  TORCH_CHECK(b.scalar_type() == at::kBFloat16 && b.dim() == 2 &&
                  b.size(0) == T && b.size(1) == heads && b.stride(1) == 1,
              "b must be [T, H] bfloat16 CUDA tensor");

  check_same_cuda(A_log, dev, "A_log");
  check_same_cuda(dt_bias, dev, "dt_bias");
  at::Tensor A_log_c = A_log.contiguous();
  at::Tensor dt_bias_c = dt_bias.contiguous();
  TORCH_CHECK(A_log_c.scalar_type() == at::kFloat && A_log_c.numel() == heads,
              "A_log must be [H] float32 CUDA tensor");
  TORCH_CHECK(dt_bias_c.scalar_type() == at::kFloat &&
                  dt_bias_c.numel() == static_cast<int64_t>(heads) * kHeadDim,
              "dt_bias must be [H, 128] float32 CUDA tensor");

  const bool has_conv = mixed_qkv.has_value();
  KdaPrefillArgs args{};
  args.a = reinterpret_cast<const BF*>(a.data_ptr());
  args.b = reinterpret_cast<const BF*>(b.data_ptr());
  args.A_log = A_log_c.data_ptr<float>();
  args.dt_bias = dt_bias_c.data_ptr<float>();
  args.a_stride_t = a.stride(0);
  args.b_stride_t = b.stride(0);
  args.total_tokens = T;
  args.heads = heads;
  args.q_scale = (q_scale == 0.0) ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHeadDim)))
                                  : static_cast<float>(q_scale);
  args.lower_bound = static_cast<float>(lower_bound);
  args.beta_scale = static_cast<float>(beta_scale);
  args.safe_gate = safe_gate;
  args.beta_sigmoid = beta_sigmoid;
  args.silu_conv = silu_conv;
  args.update_conv_state = update_conv_state;
  args.skip_zero_slot = skip_zero_slot;

  at::Tensor cu64;
  at::Tensor cu_cpu;
  int num_seqs = 1;
  if (cu_seqlens.has_value()) {
    cu64 = ensure_cu_seqlens_i64(cu_seqlens.value(), dev);
    num_seqs = static_cast<int>(cu64.size(0) - 1);
    args.cu_seqlens = cu64.data_ptr<int64_t>();
  }
  if (cu_seqlens_cpu.has_value()) {
    cu_cpu = ensure_i64_cpu_1d(cu_seqlens_cpu.value(), "cu_seqlens_cpu");
    TORCH_CHECK(cu_cpu.size(0) >= 2, "cu_seqlens_cpu must have length >= 2");
    if (cu_seqlens.has_value()) {
      TORCH_CHECK(cu_cpu.size(0) == cu64.size(0),
                  "cu_seqlens_cpu length must match cu_seqlens");
    } else {
      num_seqs = static_cast<int>(cu_cpu.size(0) - 1);
    }
  }
  args.num_seqs = num_seqs;

  at::Tensor cw_c, cb_c, hist_c;
  if (has_conv) {
    const auto& qkv = mixed_qkv.value();
    check_same_cuda(qkv, dev, "mixed_qkv");
    const int64_t C = static_cast<int64_t>(3) * heads * kHeadDim;
    TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 &&
                    qkv.size(0) == T && qkv.size(1) == C && qkv.stride(1) == 1,
                "mixed_qkv must be [T, 3*H*128] bfloat16 CUDA tensor contiguous along C");
    TORCH_CHECK(conv_weights.has_value(), "conv_weights is required when mixed_qkv is provided");
    check_same_cuda(conv_weights.value(), dev, "conv_weights");
    cw_c = conv_weights.value().contiguous();
    TORCH_CHECK(cw_c.scalar_type() == at::kFloat &&
                    cw_c.dim() == 2 && cw_c.size(0) == C && cw_c.size(1) == 4,
                "conv_weights must be [3*H*128, 4] float32 CUDA tensor");
    args.mixed_qkv = reinterpret_cast<const BF*>(qkv.data_ptr());
    args.qkv_stride_t = qkv.stride(0);
    args.conv_weights = cw_c.data_ptr<float>();
    if (conv_bias.has_value()) {
      check_same_cuda(conv_bias.value(), dev, "conv_bias");
      cb_c = conv_bias.value().contiguous();
      TORCH_CHECK(cb_c.scalar_type() == at::kFloat && cb_c.numel() == C,
                  "conv_bias must be [3*H*128] float32 CUDA tensor");
      args.conv_bias = cb_c.data_ptr<float>();
    }
    if (conv_state.has_value()) {
      const auto& cs = conv_state.value();
      check_same_cuda(cs, dev, "conv_state");
      TORCH_CHECK(cs.scalar_type() == at::kBFloat16 && cs.dim() == 3 &&
                      cs.size(0) > 0 && cs.size(1) >= 3 && cs.size(2) == C && cs.stride(2) == 1,
                  "conv_state must be [num_slots>0, >=3, 3*H*128] bfloat16 CUDA tensor");
      args.conv_state = reinterpret_cast<BF*>(cs.data_ptr());
      args.cs_stride_slot = cs.stride(0);
      args.cs_stride_win = cs.stride(1);
      args.num_conv_slots = static_cast<int>(cs.size(0));
    }
    if (has_initial_conv_state.has_value()) {
      TORCH_CHECK(conv_state.has_value(),
                  "conv_state is required when has_initial_conv_state is provided");
      check_same_cuda(has_initial_conv_state.value(), dev, "has_initial_conv_state");
      hist_c = has_initial_conv_state.value().contiguous();
      TORCH_CHECK((hist_c.scalar_type() == at::kByte || hist_c.scalar_type() == at::kBool) &&
                      hist_c.numel() >= num_seqs,
                  "has_initial_conv_state must be uint8 or bool CUDA tensor with >= num_seqs elements");
      args.has_initial_conv_state = reinterpret_cast<const uint8_t*>(hist_c.data_ptr());
    }
  } else {
    TORCH_CHECK(q.has_value() && k.has_value() && v.has_value(),
                "Either (q, k, v) or mixed_qkv must be provided");
    const auto& qt = q.value();
    const auto& kt = k.value();
    const auto& vt = v.value();
    check_same_cuda(qt, dev, "q");
    check_same_cuda(kt, dev, "k");
    check_same_cuda(vt, dev, "v");
    TORCH_CHECK(qt.scalar_type() == at::kBFloat16 && qt.dim() == 3 &&
                    qt.size(0) == T && qt.size(1) == heads && qt.size(2) == kHeadDim &&
                    is_inner_contiguous(qt, 1),
                "q must be [T, H, 128] bfloat16 CUDA tensor");
    TORCH_CHECK(kt.scalar_type() == at::kBFloat16 && kt.dim() == 3 &&
                    kt.size(0) == T && kt.size(1) == heads && kt.size(2) == kHeadDim &&
                    is_inner_contiguous(kt, 1),
                "k must be [T, H, 128] bfloat16 CUDA tensor");
    TORCH_CHECK(vt.scalar_type() == at::kBFloat16 && vt.dim() == 3 &&
                    vt.size(0) == T && vt.size(1) == heads && vt.size(2) == kHeadDim &&
                    is_inner_contiguous(vt, 1),
                "v must be [T, H, 128] bfloat16 CUDA tensor");
    args.q = reinterpret_cast<const BF*>(qt.data_ptr());
    args.k = reinterpret_cast<const BF*>(kt.data_ptr());
    args.v = reinterpret_cast<const BF*>(vt.data_ptr());
    args.q_stride_t = qt.stride(0);
    args.k_stride_t = kt.stride(0);
    args.v_stride_t = vt.stride(0);
  }

  at::Tensor sid_c;
  if (state_ids.has_value()) {
    sid_c = ensure_i32_cuda(state_ids.value(), dev, "state_ids");
    TORCH_CHECK(sid_c.numel() >= num_seqs,
                "state_ids must have >= num_seqs elements");
    args.state_ids = sid_c.data_ptr<int32_t>();
  }

  at::Tensor sid_cpu;
  const int32_t* sid_cpu_ptr = nullptr;
  if (state_ids_cpu.has_value()) {
    sid_cpu = ensure_i32_cpu_1d(state_ids_cpu.value(), "state_ids_cpu");
    TORCH_CHECK(sid_cpu.numel() >= num_seqs,
                "state_ids_cpu must have >= num_seqs elements");
    sid_cpu_ptr = sid_cpu.data_ptr<int32_t>();
  }

  int num_state_slots = num_seqs;
  int64_t init_slots = -1;
  if (initial_state.has_value()) {
    const auto& s0 = initial_state.value();
    check_same_cuda(s0, dev, "initial_state");
    TORCH_CHECK(s0.scalar_type() == at::kFloat && s0.dim() == 4 &&
                    s0.size(1) == heads && s0.size(2) == kHeadDim && s0.size(3) == kHeadDim &&
                    is_inner_contiguous(s0, 1),
                "initial_state must be [slots, H, 128, 128] float32 CUDA tensor");
    args.initial_state = s0.data_ptr<float>();
    args.init_state_slot_stride = s0.stride(0);
    init_slots = s0.size(0);
    num_state_slots = static_cast<int>(init_slots);
  }

  c10::optional<at::Tensor> final_state_ret = final_state;
  if (final_state.has_value()) {
    const auto& sf = final_state.value();
    check_same_cuda(sf, dev, "final_state");
    TORCH_CHECK(sf.scalar_type() == at::kFloat && sf.dim() == 4 &&
                    sf.size(1) == heads && sf.size(2) == kHeadDim && sf.size(3) == kHeadDim &&
                    is_inner_contiguous(sf, 1),
                "final_state must be [slots, H, 128, 128] float32 CUDA tensor");
    if (init_slots >= 0) {
      TORCH_CHECK(sf.size(0) == init_slots,
                  "initial_state and final_state must have the same number of slots (",
                  init_slots, " vs ", sf.size(0), ")");
    }
    args.final_state = sf.data_ptr<float>();
    args.final_state_slot_stride = sf.stride(0);
    num_state_slots = static_cast<int>(sf.size(0));
  }
  args.num_state_slots = num_state_slots;

  if (track_state.has_value()) {
    const auto& ts = track_state.value();
    check_same_cuda(ts, dev, "track_state");
    TORCH_CHECK(ts.scalar_type() == at::kFloat && ts.dim() == 4 &&
                    ts.size(0) >= num_seqs && ts.size(1) == heads &&
                    ts.size(2) == kHeadDim && ts.size(3) == kHeadDim && ts.is_contiguous(),
                "track_state must be contiguous [>=num_seqs, H, 128, 128] float32 CUDA tensor");
    args.track_state = ts.data_ptr<float>();
  }

  at::Tensor tcs_c;
  if (track_chunk_to_slot.has_value()) {
    TORCH_CHECK(final_state.has_value(),
                "final_state is required when track_chunk_to_slot is provided");
    tcs_c = ensure_i32_cuda(track_chunk_to_slot.value(), dev, "track_chunk_to_slot");
    TORCH_CHECK(tcs_c.dim() == 1, "track_chunk_to_slot must be a 1D tensor");
    args.track_chunk_to_slot = tcs_c.data_ptr<int32_t>();
  }

  at::Tensor out_t;
  if (out.has_value()) {
    out_t = out.value();
    check_same_cuda(out_t, dev, "out");
    TORCH_CHECK(out_t.scalar_type() == at::kBFloat16 && out_t.dim() == 3 &&
                    out_t.size(0) == T && out_t.size(1) == heads && out_t.size(2) == kHeadDim &&
                    is_inner_contiguous(out_t, 1),
                "out must be [T, H, 128] bfloat16 CUDA tensor");
  } else {
    out_t = at::empty({T, heads, kHeadDim}, a.options());
  }
  args.out = reinterpret_cast<BF*>(out_t.data_ptr());
  args.out_stride_t = out_t.stride(0);

  if (T == 0 || num_seqs == 0) {
    return {out_t, final_state_ret};
  }

  const size_t ws_bytes = kda_prefill_workspace_bytes(
      T, num_seqs, heads, static_cast<int>(mode), static_cast<int>(cp_seg_chunks));
  at::Tensor ws_buf;
  if (workspace.has_value()) {
    const auto& ws_in = workspace.value();
    check_same_cuda(ws_in, dev, "workspace");
    TORCH_CHECK(ws_in.is_contiguous(), "workspace must be contiguous");
    const size_t user_bytes = static_cast<size_t>(ws_in.numel()) * ws_in.element_size();
    TORCH_CHECK(user_bytes >= ws_bytes,
                "workspace too small: got ", user_bytes, " bytes, need >= ", ws_bytes);
    ws_buf = ws_in;
  } else {
    TORCH_CHECK(!plan_summary.has_value(),
                "workspace from kda_prefill_build_plan must be passed alongside plan_summary");
    ws_buf = at::empty({static_cast<int64_t>(ws_bytes)}, a.options().dtype(at::kByte));
  }

  if (plan_summary.has_value()) {
    at::Tensor ps_c = ensure_i32_cpu_1d(plan_summary.value(), "plan_summary");
    TORCH_CHECK(ps_c.size(0) == kPlanSummaryFields,
                "plan_summary must be int32[", kPlanSummaryFields, "] produced by kda_prefill_build_plan");
    const int32_t* sp = ps_c.data_ptr<int32_t>();
    KdaHostPlanSummary summary{};
    summary.total_chunks = sp[0];
    summary.use_cp       = sp[1];
    summary.bv           = sp[2];
    summary.num_segs     = sp[3];
    summary.num_fsegs    = sp[4];
    summary.num_rsegs    = sp[5];
    summary.num_mseqs    = sp[6];
    summary.chosen_seg_c = sp[7];
    summary.use_fused    = sp[8];
    summary.valid        = sp[9];
    TORCH_CHECK(summary.valid == 1,
                "plan_summary is invalid (e.g., built for an empty batch)");
    TORCH_CHECK(summary.total_chunks > 0 && (summary.bv == 64 || summary.bv == 128) &&
                    summary.num_fsegs >= 0 && summary.num_rsegs >= 0 &&
                    summary.num_segs == summary.num_fsegs + summary.num_rsegs,
                "plan_summary contains invalid scheduling parameters");
    TORCH_CHECK(sp[10] == static_cast<int32_t>(T) &&
                    sp[11] == static_cast<int32_t>(num_seqs) &&
                    sp[12] == static_cast<int32_t>(heads) &&
                    sp[13] == static_cast<int32_t>(mode) &&
                    sp[14] == static_cast<int32_t>(cp_seg_chunks),
                "plan_summary geometry/mode mismatch with kda_prefill call");
    if (track_chunk_to_slot.has_value()) {
      TORCH_CHECK(tcs_c.numel() >= summary.total_chunks,
                  "track_chunk_to_slot length must be >= plan total_chunks (",
                  summary.total_chunks, ")");
    }
    TORCH_CHECK(!(summary.use_fused &&
                  (has_conv || args.track_chunk_to_slot != nullptr || args.track_state != nullptr)),
                "mode=5 fused prefill plan does not support has_conv or state tracking; rebuild plan with mode=0/1");
    check_hip(
        launch_kda_prefill_planned(
            args, has_conv, summary, static_cast<int>(mode),
            static_cast<int>(num_cus), static_cast<int>(cp_seg_chunks),
            stream, ws_buf.data_ptr(), ws_bytes),
        "kda_prefill_fwd");
  } else {
    const int64_t* cu_cpu_ptr = cu_seqlens_cpu.has_value() ? cu_cpu.data_ptr<int64_t>() : nullptr;
    check_hip(
        launch_kda_prefill(args, has_conv, cu_cpu_ptr, sid_cpu_ptr,
                           static_cast<int>(mode), static_cast<int>(num_cus),
                           static_cast<int>(cp_seg_chunks), stream,
                           ws_buf.data_ptr(), ws_bytes),
        "kda_prefill_fwd");
  }

  return {out_t, final_state_ret};
}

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
    int64_t banks,
    int64_t layer,
    int64_t window,
    double q_scale,
    double lower_bound,
    double beta_scale,
    bool safe_gate,
    bool silu_conv,
    bool update_conv_state,
    bool skip_zero_slot,
    bool is_decode,
    int64_t forced_bv,
    int64_t num_cus,
    const c10::optional<at::Tensor>& track_dst_slots,
    int64_t flush_threshold,
    bool compact_conv_scratch,
    bool use_wy_mmac) {
  const int64_t total_t = batch_size * steps;
  TORCH_CHECK(batch_size >= 0 && steps > 0 && steps <= 16,
              "batch_size must be >= 0 and steps must be in [1, 16]");
  TORCH_CHECK(banks >= 0, "banks must be >= 0");
  TORCH_CHECK(flush_threshold >= 1, "flush_threshold must be >= 1");
  TORCH_CHECK(forced_bv == 0 || forced_bv == 32 || forced_bv == 64 || forced_bv == 128,
              "bv must be 0 (auto), 32, 64, or 128");
  TORCH_CHECK(a.is_cuda() && a.scalar_type() == at::kBFloat16 && a.dim() == 3 &&
                  a.size(0) == total_t && a.size(2) == kHeadDim && is_inner_contiguous(a, 1),
              "a must be [B*S, H, 128] bfloat16 CUDA tensor");
  const int heads = static_cast<int>(a.size(1));
  TORCH_CHECK(heads > 0, "heads must be positive");

  const c10::Device dev = a.device();
  c10::cuda::CUDAGuard device_guard(dev);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  check_same_cuda(b, dev, "b");
  TORCH_CHECK(b.scalar_type() == at::kBFloat16 && b.dim() == 2 &&
                  b.size(0) == total_t && b.size(1) == heads && b.stride(1) == 1,
              "b must be [B*S, H] bfloat16 CUDA tensor");
  check_same_cuda(state, dev, "state");
  TORCH_CHECK(state.scalar_type() == at::kFloat && state.dim() == 4 &&
                  state.size(1) == heads && state.size(2) == kHeadDim && state.size(3) == kHeadDim &&
                  is_inner_contiguous(state, 1),
              "state must be [slots, H, 128, 128] float32 CUDA tensor");

  check_same_cuda(A_log, dev, "A_log");
  check_same_cuda(dt_bias, dev, "dt_bias");
  at::Tensor A_log_c = A_log.contiguous();
  at::Tensor dt_bias_c = dt_bias.contiguous();
  at::Tensor cid_c = ensure_i32_cuda(cache_indices, dev, "cache_indices");
  TORCH_CHECK(A_log_c.scalar_type() == at::kFloat && A_log_c.numel() == heads,
              "A_log must be [H] float32 CUDA tensor");
  TORCH_CHECK(dt_bias_c.scalar_type() == at::kFloat &&
                  dt_bias_c.numel() == static_cast<int64_t>(heads) * kHeadDim,
              "dt_bias must be [H, 128] float32 CUDA tensor");
  TORCH_CHECK(cid_c.numel() >= batch_size,
              "cache_indices must have >= batch_size elements");

  const bool has_conv = mixed_qkv.has_value();
  const bool has_replay = cursor.has_value();

  KdaDecodeVerifyArgs args{};
  args.log_a = A_log_c.data_ptr<float>();
  args.dt_bias = dt_bias_c.data_ptr<float>();
  args.a = reinterpret_cast<const BF*>(a.data_ptr());
  args.b = reinterpret_cast<const BF*>(b.data_ptr());
  args.state = state.data_ptr<float>();
  args.cache_ids = cid_c.data_ptr<int32_t>();
  args.sa = a.stride(0);
  args.sb = b.stride(0);
  args.state_slot = state.stride(0);
  args.batch_size = static_cast<int>(batch_size);
  args.steps = static_cast<int>(steps);
  args.heads = heads;
  args.slots = static_cast<int>(state.size(0));
  args.banks = static_cast<int>(banks);
  args.layer = static_cast<int>(layer);
  args.window = static_cast<int>(window);
  args.lower_bound = static_cast<float>(lower_bound);
  args.beta_scale = static_cast<float>(beta_scale);
  args.q_scale = (q_scale == 0.0) ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHeadDim)))
                                  : static_cast<float>(q_scale);
  args.update_conv_state = update_conv_state;
  args.skip_zero_slot = skip_zero_slot;
  args.safe_gate = safe_gate;
  args.silu_conv = silu_conv;
  args.flush_threshold = static_cast<int>(flush_threshold);
  args.compact_conv_scratch = compact_conv_scratch;
  args.use_wy_mmac = use_wy_mmac;

  at::Tensor cw_c, cb_c, scid_c, cur_c, tds_c;
  if (track_dst_slots.has_value()) {
    tds_c = ensure_i32_cuda(track_dst_slots.value(), dev, "track_dst_slots");
    TORCH_CHECK(tds_c.numel() >= batch_size,
                "track_dst_slots must have >= batch_size elements");
    args.track_dst_slots = tds_c.data_ptr<int32_t>();
  }

  if (has_conv) {
    const auto& qkv = mixed_qkv.value();
    check_same_cuda(qkv, dev, "mixed_qkv");
    const int64_t C = static_cast<int64_t>(3) * heads * kHeadDim;
    TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 &&
                    qkv.size(0) == total_t && qkv.size(1) == C && qkv.stride(1) == 1,
                "mixed_qkv must be [B*S, 3*H*128] bfloat16 CUDA tensor");
    TORCH_CHECK(conv_weights.has_value() && conv_state.has_value(),
                "conv_weights and conv_state are required when mixed_qkv is provided");
    check_same_cuda(conv_weights.value(), dev, "conv_weights");
    cw_c = conv_weights.value().contiguous();
    TORCH_CHECK(cw_c.scalar_type() == at::kFloat &&
                    cw_c.dim() == 2 && cw_c.size(0) == C && cw_c.size(1) == 4,
                "conv_weights must be [3*H*128, 4] float32 CUDA tensor");
    const auto& cs = conv_state.value();
    check_same_cuda(cs, dev, "conv_state");
    TORCH_CHECK(cs.scalar_type() == at::kBFloat16 && cs.dim() == 3 &&
                    cs.size(0) >= args.slots && cs.size(1) >= 3 && cs.size(2) == C && cs.stride(2) == 1,
                "conv_state must be [>=slots, >=3, 3*H*128] bfloat16 CUDA tensor");
    args.qkv = reinterpret_cast<const BF*>(qkv.data_ptr());
    args.qkv_stride = qkv.stride(0);
    args.conv_weights = cw_c.data_ptr<float>();
    args.conv_state = reinterpret_cast<BF*>(cs.data_ptr());
    args.conv_slot = cs.stride(0);
    args.conv_win = cs.stride(1);
    if (conv_bias.has_value()) {
      check_same_cuda(conv_bias.value(), dev, "conv_bias");
      cb_c = conv_bias.value().contiguous();
      TORCH_CHECK(cb_c.scalar_type() == at::kFloat && cb_c.numel() == C,
                  "conv_bias must be [3*H*128] float32 CUDA tensor");
      args.conv_bias = cb_c.data_ptr<float>();
    }
    if (conv_scratch.has_value()) {
      const auto& sc = conv_scratch.value();
      check_same_cuda(sc, dev, "conv_scratch");
      if (compact_conv_scratch) {
        TORCH_CHECK(sc.scalar_type() == at::kBFloat16 && sc.dim() == 3 &&
                        sc.size(1) >= steps + 2 && sc.size(2) == C && sc.stride(2) == 1,
                    "compact conv_scratch must be [rows, >=S+2, 3*H*128] bfloat16 CUDA tensor");
        args.conv_scratch = reinterpret_cast<BF*>(sc.data_ptr());
        args.scratch_slot = sc.stride(0);
        args.scratch_step = 0;
        args.scratch_win = sc.stride(1);
        args.scratch_rows = static_cast<int>(sc.size(0));
      } else {
        TORCH_CHECK(sc.scalar_type() == at::kBFloat16 && sc.dim() == 4 &&
                        sc.size(1) >= steps && sc.size(2) >= 3 && sc.size(3) == C && sc.stride(3) == 1,
                    "conv_scratch must be [rows, >=S, >=3, 3*H*128] bfloat16 CUDA tensor");
        args.conv_scratch = reinterpret_cast<BF*>(sc.data_ptr());
        args.scratch_slot = sc.stride(0);
        args.scratch_step = sc.stride(1);
        args.scratch_win = sc.stride(2);
        args.scratch_rows = static_cast<int>(sc.size(0));
      }
      args.write_conv_scratch = true;
      if (scratch_ids.has_value()) {
        scid_c = ensure_i32_cuda(scratch_ids.value(), dev, "scratch_ids");
        TORCH_CHECK(scid_c.numel() >= batch_size,
                    "scratch_ids must have >= batch_size elements");
        args.scratch_ids = scid_c.data_ptr<int32_t>();
      }
    }
  } else {
    TORCH_CHECK(q.has_value() && k.has_value() && v.has_value(),
                "Either (q, k, v) or mixed_qkv must be provided");
    const auto& qt = q.value();
    const auto& kt = k.value();
    const auto& vt = v.value();
    check_same_cuda(qt, dev, "q");
    check_same_cuda(kt, dev, "k");
    check_same_cuda(vt, dev, "v");
    TORCH_CHECK(qt.scalar_type() == at::kBFloat16 && qt.dim() == 3 &&
                    qt.size(0) == total_t && qt.size(1) == heads && qt.size(2) == kHeadDim &&
                    is_inner_contiguous(qt, 1),
                "q must be [B*S, H, 128] bfloat16 CUDA tensor");
    TORCH_CHECK(kt.scalar_type() == at::kBFloat16 && kt.dim() == 3 &&
                    kt.size(0) == total_t && kt.size(1) == heads && kt.size(2) == kHeadDim &&
                    is_inner_contiguous(kt, 1),
                "k must be [B*S, H, 128] bfloat16 CUDA tensor");
    TORCH_CHECK(vt.scalar_type() == at::kBFloat16 && vt.dim() == 3 &&
                    vt.size(0) == total_t && vt.size(1) == heads && vt.size(2) == kHeadDim &&
                    is_inner_contiguous(vt, 1),
                "v must be [B*S, H, 128] bfloat16 CUDA tensor");
    args.q_in = reinterpret_cast<const BF*>(qt.data_ptr());
    args.k_in = reinterpret_cast<const BF*>(kt.data_ptr());
    args.v_in = reinterpret_cast<const BF*>(vt.data_ptr());
    args.q_stride_t = qt.stride(0);
    args.k_stride_t = kt.stride(0);
    args.v_stride_t = vt.stride(0);
  }

  if (has_replay) {
    TORCH_CHECK(update.has_value() && rawk.has_value() && decay.has_value() && inv_norm.has_value(),
                "update, rawk, decay, and inv_norm are required when cursor is provided");
    cur_c = ensure_i32_cuda(cursor.value(), dev, "cursor");
    TORCH_CHECK(cur_c.numel() >= batch_size,
                "cursor must have >= batch_size elements");
    const auto& upd = update.value();
    const auto& rk = rawk.value();
    const auto& dec = decay.value();
    const auto& inv = inv_norm.value();
    check_same_cuda(upd, dev, "update");
    check_same_cuda(rk, dev, "rawk");
    check_same_cuda(dec, dev, "decay");
    check_same_cuda(inv, dev, "inv_norm");
    TORCH_CHECK(upd.scalar_type() == at::kFloat && upd.dim() == 4 &&
                    upd.size(0) >= args.slots && upd.size(1) == heads &&
                    upd.size(3) == kHeadDim && is_inner_contiguous(upd, 1),
                "update must be [>=slots, H, W, 128] float32 CUDA tensor");
    if (args.window <= 0) args.window = static_cast<int>(upd.size(2));
    TORCH_CHECK(args.window > 0 && upd.size(2) == args.window,
                "update.size(2) (", upd.size(2), ") must equal replay window (", args.window, ")");
    TORCH_CHECK(rk.scalar_type() == at::kBFloat16, "rawk must be bfloat16 CUDA tensor");
    TORCH_CHECK(dec.scalar_type() == at::kFloat, "decay must be float32 CUDA tensor");
    TORCH_CHECK(inv.scalar_type() == at::kFloat, "inv_norm must be float32 CUDA tensor");

    args.cursor = cur_c.data_ptr<int32_t>();
    args.update = upd.data_ptr<float>();
    args.update_slot = upd.stride(0);
    args.rawk = reinterpret_cast<BF*>(rk.data_ptr());
    args.decay = dec.data_ptr<float>();
    args.inv_norm = inv.data_ptr<float>();

    if (banks > 0) {
      if (rk.dim() == 5) {
        TORCH_CHECK(rk.size(0) >= banks && rk.size(1) >= args.slots &&
                        rk.size(2) == heads && rk.size(3) == args.window && rk.size(4) == kHeadDim &&
                        rk.stride(0) == static_cast<int64_t>(args.slots) * rk.stride(1) &&
                        is_inner_contiguous(rk, 2),
                    "5D banked rawk must be [>=banks, slots, H, W, 128] with stride(0) == slots * stride(1)");
        args.rawk_slot = rk.stride(1);
      } else {
        TORCH_CHECK(rk.dim() == 4 && rk.size(0) >= banks * args.slots &&
                        rk.size(1) == heads && rk.size(2) == args.window && rk.size(3) == kHeadDim &&
                        is_inner_contiguous(rk, 1),
                    "4D banked rawk must be [>=banks*slots, H, W, 128] contiguous in [H, W, 128]");
        args.rawk_slot = rk.stride(0);
      }
      if (dec.dim() == 5) {
        TORCH_CHECK(dec.size(0) >= banks && dec.size(1) >= args.slots &&
                        dec.size(2) == heads && dec.size(3) == args.window && dec.size(4) == kHeadDim &&
                        dec.stride(0) == static_cast<int64_t>(args.slots) * dec.stride(1) &&
                        is_inner_contiguous(dec, 2),
                    "5D banked decay must be [>=banks, slots, H, W, 128] with stride(0) == slots * stride(1)");
        args.decay_slot = dec.stride(1);
      } else {
        TORCH_CHECK(dec.dim() == 4 && dec.size(0) >= banks * args.slots &&
                        dec.size(1) == heads && dec.size(2) == args.window && dec.size(3) == kHeadDim &&
                        is_inner_contiguous(dec, 1),
                    "4D banked decay must be [>=banks*slots, H, W, 128] contiguous in [H, W, 128]");
        args.decay_slot = dec.stride(0);
      }
      if (inv.dim() == 4) {
        TORCH_CHECK(inv.size(0) >= banks && inv.size(1) >= args.slots &&
                        inv.size(2) == heads && inv.size(3) == args.window &&
                        inv.stride(0) == static_cast<int64_t>(args.slots) * inv.stride(1) &&
                        is_inner_contiguous(inv, 2),
                    "4D banked inv_norm must be [>=banks, slots, H, W] with stride(0) == slots * stride(1)");
        args.inv_norm_slot = inv.stride(1);
      } else {
        TORCH_CHECK(inv.dim() == 3 && inv.size(0) >= banks * args.slots &&
                        inv.size(1) == heads && inv.size(2) == args.window &&
                        is_inner_contiguous(inv, 1),
                    "3D banked inv_norm must be [>=banks*slots, H, W] contiguous in [H, W]");
        args.inv_norm_slot = inv.stride(0);
      }
    } else {
      TORCH_CHECK(rk.dim() == 5 && rk.size(0) >= args.slots && rk.size(1) == heads &&
                      rk.size(2) == 2 && rk.size(3) == args.window && rk.size(4) == kHeadDim &&
                      is_inner_contiguous(rk, 1),
                  "unbanked rawk must be [>=slots, H, 2, W, 128] contiguous in [H, 2, W, 128]");
      TORCH_CHECK(dec.dim() == 5 && dec.size(0) >= args.slots && dec.size(1) == heads &&
                      dec.size(2) == 2 && dec.size(3) == args.window && dec.size(4) == kHeadDim &&
                      is_inner_contiguous(dec, 1),
                  "unbanked decay must be [>=slots, H, 2, W, 128] contiguous in [H, 2, W, 128]");
      TORCH_CHECK(inv.dim() == 4 && inv.size(0) >= args.slots && inv.size(1) == heads &&
                      inv.size(2) == 2 && inv.size(3) == args.window &&
                      is_inner_contiguous(inv, 1),
                  "unbanked inv_norm must be [>=slots, H, 2, W] contiguous in [H, 2, W]");
      args.rawk_slot = rk.stride(0);
      args.decay_slot = dec.stride(0);
      args.inv_norm_slot = inv.stride(0);
    }
  }

  at::Tensor out_t;
  if (out.has_value()) {
    out_t = out.value();
    check_same_cuda(out_t, dev, "out");
    TORCH_CHECK(out_t.scalar_type() == at::kBFloat16 && out_t.dim() == 3 &&
                    out_t.size(0) == total_t && out_t.size(1) == heads && out_t.size(2) == kHeadDim &&
                    is_inner_contiguous(out_t, 1),
                "out must be [B*S, H, 128] bfloat16 CUDA tensor");
  } else {
    out_t = at::empty({total_t, heads, kHeadDim}, a.options());
  }
  args.out = reinterpret_cast<BF*>(out_t.data_ptr());
  args.out_stride_t = out_t.stride(0);

  if (batch_size > 0) {
    check_hip(
        launch_kda_decode_verify(args, has_conv, has_replay, is_decode,
                                 static_cast<int>(forced_bv),
                                 static_cast<int>(num_cus), stream),
        "kda_decode_verify_fwd");
  }
  return out_t;
}

std::tuple<at::Tensor, c10::optional<at::Tensor>>
kda_rms_norm_gated_fwd(
    const at::Tensor& x,
    const at::Tensor& gate,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& out_scale,
    double eps,
    double scale_floor,
    bool quant_int8,
    bool use_silu,
    bool round_away) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() >= 2,
              "x must be a bfloat16 CUDA tensor with shape [..., H, 128]");
  TORCH_CHECK(x.size(-1) == kHeadDim, "head_dim must be 128");
  const int heads = static_cast<int>(x.size(-2));
  TORCH_CHECK(heads > 0, "heads must be positive");
  const int64_t num_tokens = x.numel() / (static_cast<int64_t>(heads) * kHeadDim);

  const c10::Device dev = x.device();
  c10::cuda::CUDAGuard device_guard(dev);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  check_same_cuda(gate, dev, "gate");
  TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && gate.sizes() == x.sizes(),
              "gate must match x shape and dtype");
  check_same_cuda(weight, dev, "weight");

  at::Tensor x_c = x.contiguous();
  at::Tensor g_c = gate.contiguous();
  at::Tensor w_c = weight.contiguous();
  TORCH_CHECK(w_c.scalar_type() == at::kBFloat16,
              "weight must be a bfloat16 CUDA tensor");

  bool per_head_weight = false;
  if (w_c.numel() == kHeadDim) {
    per_head_weight = false;
  } else if (w_c.numel() == static_cast<int64_t>(heads) * kHeadDim) {
    per_head_weight = true;
  } else {
    TORCH_CHECK(false, "weight must have shape [128] or [H, 128]");
  }

  if (quant_int8) {
    at::Tensor oq = out.has_value()
        ? out.value()
        : at::empty(x.sizes(), x.options().dtype(at::kChar));
    check_same_cuda(oq, dev, "out");
    TORCH_CHECK(oq.scalar_type() == at::kChar &&
                    oq.sizes() == x.sizes() && oq.is_contiguous(),
                "out must be contiguous int8 tensor matching x shape");
    std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 2);
    if (scale_shape.empty()) scale_shape.push_back(1);
    at::Tensor os = out_scale.has_value()
        ? out_scale.value()
        : at::empty(scale_shape, x.options().dtype(at::kFloat));
    check_same_cuda(os, dev, "out_scale");
    TORCH_CHECK(os.scalar_type() == at::kFloat &&
                    os.numel() == num_tokens && os.is_contiguous(),
                "out_scale must be contiguous float32 tensor with num_tokens elements");
    if (num_tokens > 0) {
      check_hip(
          launch_kda_rms_norm_gated(
              x_c.data_ptr(), g_c.data_ptr(), w_c.data_ptr(),
              nullptr, oq.data_ptr(), os.data_ptr<float>(),
              num_tokens, heads, static_cast<float>(eps),
              static_cast<float>(scale_floor), true, use_silu,
              per_head_weight, round_away, stream),
          "kda_rms_norm_gated_fwd");
    }
    return {oq, os};
  } else {
    at::Tensor ob = out.has_value() ? out.value() : at::empty(x.sizes(), x.options());
    check_same_cuda(ob, dev, "out");
    TORCH_CHECK(ob.scalar_type() == at::kBFloat16 &&
                    ob.sizes() == x.sizes() && ob.is_contiguous(),
                "out must be contiguous bfloat16 tensor matching x shape");
    if (num_tokens > 0) {
      check_hip(
          launch_kda_rms_norm_gated(
              x_c.data_ptr(), g_c.data_ptr(), w_c.data_ptr(),
              ob.data_ptr(), nullptr, nullptr,
              num_tokens, heads, static_cast<float>(eps),
              static_cast<float>(scale_floor), false, use_silu,
              per_head_weight, round_away, stream),
          "kda_rms_norm_gated_fwd");
    }
    return {ob, c10::nullopt};
  }
}

std::tuple<at::Tensor, at::Tensor>
kda_rms_norm_gated_mxfp8_fwd(
    const at::Tensor& x,
    const at::Tensor& gate,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& out_scale,
    double eps,
    bool use_silu,
    bool scale_k_major) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() >= 2,
              "x must be a bfloat16 CUDA tensor with shape [..., H, 128]");
  TORCH_CHECK(x.size(-1) == kHeadDim, "head_dim must be 128");
  const int heads = static_cast<int>(x.size(-2));
  TORCH_CHECK(heads > 0, "heads must be positive");
  const int64_t num_tokens = x.numel() / (static_cast<int64_t>(heads) * kHeadDim);

  const c10::Device dev = x.device();
  c10::cuda::CUDAGuard device_guard(dev);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  check_same_cuda(gate, dev, "gate");
  TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && gate.sizes() == x.sizes(),
              "gate must match x shape and dtype");
  check_same_cuda(weight, dev, "weight");

  at::Tensor x_c = x.contiguous();
  at::Tensor g_c = gate.contiguous();
  at::Tensor w_c = weight.contiguous();
  TORCH_CHECK(w_c.scalar_type() == at::kBFloat16,
              "weight must be a bfloat16 CUDA tensor");

  bool per_head_weight = false;
  if (w_c.numel() == kHeadDim) {
    per_head_weight = false;
  } else if (w_c.numel() == static_cast<int64_t>(heads) * kHeadDim) {
    per_head_weight = true;
  } else {
    TORCH_CHECK(false, "weight must have shape [128] or [H, 128]");
  }

  at::Tensor of = out.has_value()
      ? out.value()
      : at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
  check_same_cuda(of, dev, "out");
  TORCH_CHECK((of.scalar_type() == at::kFloat8_e4m3fn || of.scalar_type() == at::kByte) &&
                  of.sizes() == x.sizes() && of.is_contiguous(),
              "out must be contiguous float8_e4m3fn or uint8 tensor matching x shape");

  std::vector<int64_t> scale_shape;
  if (scale_k_major) {
    scale_shape = {static_cast<int64_t>(heads), num_tokens, 4};
  } else {
    scale_shape.assign(x.sizes().begin(), x.sizes().end() - 2);
    scale_shape.push_back(static_cast<int64_t>(heads) * 4);
  }
  at::Tensor os = out_scale.has_value()
      ? out_scale.value()
      : at::empty(scale_shape, x.options().dtype(at::kByte));
  check_same_cuda(os, dev, "out_scale");
  TORCH_CHECK(os.scalar_type() == at::kByte &&
                  os.sizes() == at::IntArrayRef(scale_shape) && os.is_contiguous(),
              "out_scale must be contiguous uint8 tensor matching expected MXFP8 scale shape");

  if (num_tokens > 0) {
    check_hip(
        launch_kda_rms_norm_gated_mxfp8(
            x_c.data_ptr(), g_c.data_ptr(), w_c.data_ptr(),
            of.data_ptr(), os.data_ptr(),
            num_tokens, heads, static_cast<float>(eps),
            use_silu, per_head_weight, scale_k_major, stream),
        "kda_rms_norm_gated_mxfp8_fwd");
  }
  return {of, os};
}

}  // namespace kda
}  // namespace lightop
