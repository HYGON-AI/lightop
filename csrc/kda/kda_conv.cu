// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// 1-pass coalesced channel-last varlen Causal Conv1D (width 4) + SiLU
// and race-free conv_state commit helpers for KDA Prefill / Decode / Verify.

#include "kda_common.cuh"

namespace lightop {
namespace kda {

namespace {

// 1-pass coalesced channel-last varlen Causal Conv1D (width=4):
// 4 channels/thread (B4 = 8B) keeps VGPRs <= 56 -> Occupancy = 4 waves/SIMD (16 waves/CU)!
// When kSplitQKV=true, grid.x = 3 * blocks_per_part so each CTA maps strictly to Q, K, or V
// with zero cross-tensor divergence and zero inactive lanes for H in {12, 16, 24, 32, 48, 64, 96}.
template <bool kSilu, bool kHasBias, bool kSplitQKV, bool kHasConvState,
          bool kSkipZeroSlot>
__global__ __launch_bounds__(256) void kda_causal_conv1d_varlen_kernel(
    const BF* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ bias, BF* __restrict__ conv_state,
    const int64_t* __restrict__ cu_seqlens, const int32_t* __restrict__ cache_indices,
    const uint8_t* __restrict__ has_initial_state, BF* __restrict__ out_qkv,
    BF* __restrict__ out_q, BF* __restrict__ out_k, BF* __restrict__ out_v,
    int64_t x_stride_t, int64_t out_stride_t, int64_t cs_stride_slot,
    int64_t cs_stride_win, int C, int blocks_per_part, int num_seqs,
    int max_chunks_per_seq, int num_slots) {
  int c_base = 0;
  BF* split_base = nullptr;
  int split_c = 0;
  if constexpr (kSplitQKV) {
    const int C3 = C / 3;
    const int part = static_cast<int>(blockIdx.x) / blocks_per_part;
    const int local_bx = static_cast<int>(blockIdx.x) - part * blocks_per_part;
    const int local_c =
        (local_bx * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 4;
    if (local_c >= C3) return;
    c_base = part * C3 + local_c;
    split_base = (part == 0) ? out_q : ((part == 1) ? out_k : out_v);
    split_c = local_c;
  } else {
    c_base = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
              static_cast<int>(threadIdx.x)) * 4;
    if (c_base >= C) return;
  }

  const int seq_id = blockIdx.z;
  if (seq_id >= num_seqs) return;

  const int64_t bos = cu_seqlens[seq_id];
  const int64_t eos = cu_seqlens[seq_id + 1];
  const int64_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int chunk_id = blockIdx.y;
  const int64_t local_t0 = static_cast<int64_t>(chunk_id) * 64;
  if (local_t0 >= seq_len) return;
  const int chunk_len = static_cast<int>(
      (seq_len - local_t0 < 64) ? (seq_len - local_t0) : 64);

  int slot = -1;
  if constexpr (kHasConvState) {
    slot = cache_indices ? cache_indices[seq_id] : seq_id;
  }
  const bool valid_slot =
      kHasConvState && (kSkipZeroSlot ? (slot > 0) : (slot >= 0)) &&
      (slot < num_slots);
  const bool use_init =
      valid_slot && (has_initial_state == nullptr || has_initial_state[seq_id] != 0);

  F4 w0, w1, w2, w3;
  F4 bv = {0.f, 0.f, 0.f, 0.f};
  const F4 wf0 = *reinterpret_cast<const F4*>(weight + (c_base + 0) * 4);
  const F4 wf1 = *reinterpret_cast<const F4*>(weight + (c_base + 1) * 4);
  const F4 wf2 = *reinterpret_cast<const F4*>(weight + (c_base + 2) * 4);
  const F4 wf3 = *reinterpret_cast<const F4*>(weight + (c_base + 3) * 4);
  w0 = {wf0[0], wf1[0], wf2[0], wf3[0]};
  w1 = {wf0[1], wf1[1], wf2[1], wf3[1]};
  w2 = {wf0[2], wf1[2], wf2[2], wf3[2]};
  w3 = {wf0[3], wf1[3], wf2[3], wf3[3]};
  if constexpr (kHasBias) {
    bv = *reinterpret_cast<const F4*>(bias + c_base);
  }

  B4 h0 = {0, 0, 0, 0}, h1 = {0, 0, 0, 0}, h2 = {0, 0, 0, 0};
  if (chunk_id == 0) {
    if (use_init) {
      const BF* cs_base = conv_state + static_cast<int64_t>(slot) * cs_stride_slot + c_base;
      h0 = *reinterpret_cast<const B4*>(cs_base + 0 * cs_stride_win);
      h1 = *reinterpret_cast<const B4*>(cs_base + 1 * cs_stride_win);
      h2 = *reinterpret_cast<const B4*>(cs_base + 2 * cs_stride_win);
    }
  } else {
    const int64_t g0 = bos + local_t0;
    h0 = *reinterpret_cast<const B4*>(x + (g0 - 3) * x_stride_t + c_base);
    h1 = *reinterpret_cast<const B4*>(x + (g0 - 2) * x_stride_t + c_base);
    h2 = *reinterpret_cast<const B4*>(x + (g0 - 1) * x_stride_t + c_base);
  }

  F4 f0 = {bf_to_f32(h0[0]), bf_to_f32(h0[1]), bf_to_f32(h0[2]), bf_to_f32(h0[3])};
  F4 f1 = {bf_to_f32(h1[0]), bf_to_f32(h1[1]), bf_to_f32(h1[2]), bf_to_f32(h1[3])};
  F4 f2 = {bf_to_f32(h2[0]), bf_to_f32(h2[1]), bf_to_f32(h2[2]), bf_to_f32(h2[3])};

#pragma unroll 4
  for (int t = 0; t < chunk_len; ++t) {
    const int64_t gt = bos + local_t0 + t;
    const B4 cur = *reinterpret_cast<const B4*>(x + gt * x_stride_t + c_base);
    const F4 f3 = {bf_to_f32(cur[0]), bf_to_f32(cur[1]),
                   bf_to_f32(cur[2]), bf_to_f32(cur[3])};
    B4 out_b4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float acc = fmaf(f0[j], w0[j], fmaf(f1[j], w1[j], fmaf(f2[j], w2[j],
                  fmaf(f3[j], w3[j], bv[j]))));
      if constexpr (kSilu) acc = fast_silu(acc);
      out_b4[j] = f32_to_bf_rne(acc);
    }
    if constexpr (kSplitQKV) {
      *reinterpret_cast<B4*>(split_base + gt * out_stride_t + split_c) = out_b4;
    } else {
      *reinterpret_cast<B4*>(out_qkv + gt * out_stride_t + c_base) = out_b4;
    }
    f0 = f1; f1 = f2; f2 = f3;
  }
}

// gfx946 High-Occupancy Software-Pipelined Causal Conv1D:
//   - B8 (16B dwordx4) for all H >= 12 (part_c >= 1536, T >= 2048; 192t for H=12, 256t for H>=24)
//   - Adaptive chunk_t in {64, 32, 16, 8} + 1-cycle v_rcp_f32 SiLU
//   - Full-sector 128B nontemporal stores for write-only out_q/out_k/out_v (bypasses L2 write-allocate!)
//   - Race-free fused conv_state commit ONLY when kFuseCommit==true (guaranteed max_chunks == 1 && !has_track!)
template <typename VecT, int kElems, bool kSilu, bool kHasBias, bool kSplitQKV,
          bool kHasConvState, bool kSkipZeroSlot, bool kUseNTStore, bool kFuseCommit>
__global__ __launch_bounds__(256) void kda_causal_conv1d_varlen_946_kernel(
    const BF* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ bias, BF* __restrict__ conv_state,
    const int64_t* __restrict__ cu_seqlens, const int32_t* __restrict__ cache_indices,
    const uint8_t* __restrict__ has_initial_state, BF* __restrict__ out_qkv,
    BF* __restrict__ out_q, BF* __restrict__ out_k, BF* __restrict__ out_v,
    int64_t x_stride_t, int64_t out_stride_t, int64_t cs_stride_slot,
    int64_t cs_stride_win, int C, int blocks_per_part, int num_seqs,
    int chunk_t, int num_slots) {
  int c_base = 0;
  BF* split_base = nullptr;
  int split_c = 0;
  if constexpr (kSplitQKV) {
    const int C3 = C / 3;
    const int part = static_cast<int>(blockIdx.x) / blocks_per_part;
    const int local_bx = static_cast<int>(blockIdx.x) - part * blocks_per_part;
    const int local_c =
        (local_bx * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * kElems;
    if (local_c >= C3) return;
    c_base = part * C3 + local_c;
    split_base = (part == 0) ? out_q : ((part == 1) ? out_k : out_v);
    split_c = local_c;
  } else {
    c_base = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
              static_cast<int>(threadIdx.x)) * kElems;
    if (c_base >= C) return;
  }

  const int seq_id = static_cast<int>(blockIdx.z);
  if (seq_id >= num_seqs) return;

  const int64_t bos = cu_seqlens[seq_id];
  const int64_t eos = cu_seqlens[seq_id + 1];
  const int64_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int chunk_id = static_cast<int>(blockIdx.y);
  const int64_t local_t0 = static_cast<int64_t>(chunk_id) * chunk_t;
  if (local_t0 >= seq_len) return;
  const int chunk_len = static_cast<int>(
      (seq_len - local_t0 < chunk_t) ? (seq_len - local_t0) : chunk_t);

  int slot = -1;
  if constexpr (kHasConvState) {
    slot = cache_indices ? cache_indices[seq_id] : seq_id;
  }
  const bool valid_slot =
      kHasConvState && (kSkipZeroSlot ? (slot > 0) : (slot >= 0)) &&
      (slot < num_slots);
  const bool use_init =
      valid_slot && (has_initial_state == nullptr || has_initial_state[seq_id] != 0);

  float w0[kElems], w1[kElems], w2[kElems], w3[kElems], bv[kElems];
#pragma unroll
  for (int j = 0; j < kElems; ++j) {
    const F4 wf = *reinterpret_cast<const F4*>(weight + (c_base + j) * 4);
    w0[j] = wf[0]; w1[j] = wf[1]; w2[j] = wf[2]; w3[j] = wf[3];
    bv[j] = kHasBias ? bias[c_base + j] : 0.f;
  }

  VecT h0{}, h1{}, h2{};
  const int64_t g0 = bos + local_t0;
  if (chunk_id == 0) {
    if (use_init) {
      const BF* cs_base = conv_state + static_cast<int64_t>(slot) * cs_stride_slot + c_base;
      h0 = *reinterpret_cast<const VecT*>(cs_base + 0 * cs_stride_win);
      h1 = *reinterpret_cast<const VecT*>(cs_base + 1 * cs_stride_win);
      h2 = *reinterpret_cast<const VecT*>(cs_base + 2 * cs_stride_win);
    }
  } else {
    h0 = *reinterpret_cast<const VecT*>(x + (g0 - 3) * x_stride_t + c_base);
    h1 = *reinterpret_cast<const VecT*>(x + (g0 - 2) * x_stride_t + c_base);
    h2 = *reinterpret_cast<const VecT*>(x + (g0 - 1) * x_stride_t + c_base);
  }

  float f0[kElems], f1[kElems], f2[kElems];
#pragma unroll
  for (int j = 0; j < kElems; ++j) {
    f0[j] = bf_to_f32(h0[j]);
    f1[j] = bf_to_f32(h1[j]);
    f2[j] = bf_to_f32(h2[j]);
  }

  BF* dst_base = kSplitQKV ? (split_base + split_c) : (out_qkv + c_base);
  const BF* src_base = x + c_base;

  VecT cur = *reinterpret_cast<const VecT*>(src_base + g0 * x_stride_t);
#pragma unroll 4
  for (int t = 0; t < chunk_len; ++t) {
    const int64_t gt = g0 + t;
    const VecT nxt = (t + 1 < chunk_len)
                         ? *reinterpret_cast<const VecT*>(src_base + (gt + 1) * x_stride_t)
                         : cur;
    float y[kElems];
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
      const float cf = bf_to_f32(cur[j]);
      float acc = fmaf(f0[j], w0[j], fmaf(f1[j], w1[j], fmaf(f2[j], w2[j],
                  fmaf(cf, w3[j], bv[j]))));
      if constexpr (kSilu) {
        acc = acc * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-kLog2E * acc));
      }
      y[j] = acc;
      f0[j] = f1[j]; f1[j] = f2[j]; f2[j] = cf;
    }
    if constexpr (kElems == 8) {
      U4 out_u = {pk_bf16_u32(y[0], y[1]), pk_bf16_u32(y[2], y[3]),
                  pk_bf16_u32(y[4], y[5]), pk_bf16_u32(y[6], y[7])};
      U4* dst_u4 = reinterpret_cast<U4*>(dst_base + gt * out_stride_t);
      if constexpr (kUseNTStore) {
        __builtin_nontemporal_store(out_u, dst_u4);
      } else {
        *dst_u4 = out_u;
      }
    } else {
      U2 out_u = {pk_bf16_u32(y[0], y[1]), pk_bf16_u32(y[2], y[3])};
      U2* dst_u2 = reinterpret_cast<U2*>(dst_base + gt * out_stride_t);
      if constexpr (kUseNTStore) {
        __builtin_nontemporal_store(out_u, dst_u2);
      } else {
        *dst_u2 = out_u;
      }
    }
    cur = nxt;
  }

  // Race-free fused conv_state commit ONLY when caller guarantees max_chunks == 1 && !has_track!
  if constexpr (kFuseCommit && kHasConvState) {
    if (valid_slot) {
      BF* cs_base = conv_state + static_cast<int64_t>(slot) * cs_stride_slot + c_base;
      if constexpr (kElems == 8) {
        U4 c0 = {pk_bf16_u32(f0[0], f0[1]), pk_bf16_u32(f0[2], f0[3]),
                 pk_bf16_u32(f0[4], f0[5]), pk_bf16_u32(f0[6], f0[7])};
        U4 c1 = {pk_bf16_u32(f1[0], f1[1]), pk_bf16_u32(f1[2], f1[3]),
                 pk_bf16_u32(f1[4], f1[5]), pk_bf16_u32(f1[6], f1[7])};
        U4 c2 = {pk_bf16_u32(f2[0], f2[1]), pk_bf16_u32(f2[2], f2[3]),
                 pk_bf16_u32(f2[4], f2[5]), pk_bf16_u32(f2[6], f2[7])};
        *reinterpret_cast<U4*>(cs_base + 0 * cs_stride_win) = c0;
        *reinterpret_cast<U4*>(cs_base + 1 * cs_stride_win) = c1;
        *reinterpret_cast<U4*>(cs_base + 2 * cs_stride_win) = c2;
      } else {
        U2 c0 = {pk_bf16_u32(f0[0], f0[1]), pk_bf16_u32(f0[2], f0[3])};
        U2 c1 = {pk_bf16_u32(f1[0], f1[1]), pk_bf16_u32(f1[2], f1[3])};
        U2 c2 = {pk_bf16_u32(f2[0], f2[1]), pk_bf16_u32(f2[2], f2[3])};
        *reinterpret_cast<U2*>(cs_base + 0 * cs_stride_win) = c0;
        *reinterpret_cast<U2*>(cs_base + 1 * cs_stride_win) = c1;
        *reinterpret_cast<U2*>(cs_base + 2 * cs_stride_win) = c2;
      }
    }
  }
}

// Race-free conv_state commit kernel for varlen prefill (templated on VecT = B8 or B4).
// Also fuses optional prefix conv-window snapshot (rows num_seqs .. num_seqs + num_track - 1),
// supporting both 2D [num_track, 3] direct token indices and 1D [num_track] end-token positions.
template <typename VecT, int kElems, bool kSkipZeroSlot>
__global__ __launch_bounds__(256) void kda_conv_state_commit_varlen_kernel(
    const BF* __restrict__ x, BF* __restrict__ conv_state,
    const int64_t* __restrict__ cu_seqlens, const int32_t* __restrict__ cache_indices,
    const uint8_t* __restrict__ has_initial_state,
    const int32_t* __restrict__ track_conv_indices,
    const int32_t* __restrict__ track_conv_slots,
    int64_t x_stride_t, int64_t cs_stride_slot, int64_t cs_stride_win,
    int C_start, int C_end, int num_seqs, int commit_seqs, int num_track,
    int track_2d, int num_slots) {
  const int c = C_start + (blockIdx.x * 256 + threadIdx.x) * kElems;
  if (c >= C_end) return;
  const int row_y = static_cast<int>(blockIdx.y);
  if (row_y >= commit_seqs) {
    const int t_idx = row_y - commit_seqs;
    if (t_idx >= num_track || track_conv_indices == nullptr ||
        track_conv_slots == nullptr) {
      return;
    }
    const int tslot = track_conv_slots[t_idx];
    if ((kSkipZeroSlot ? (tslot <= 0) : (tslot < 0)) || tslot >= num_slots) return;
    BF* cs_dst = conv_state + static_cast<int64_t>(tslot) * cs_stride_slot + c;
    if (track_2d != 0) {
      const int64_t p0 = static_cast<int64_t>(track_conv_indices[t_idx * 3 + 0]);
      const int64_t p1 = static_cast<int64_t>(track_conv_indices[t_idx * 3 + 1]);
      const int64_t p2 = static_cast<int64_t>(track_conv_indices[t_idx * 3 + 2]);
      VecT zero_v{};
      *reinterpret_cast<VecT*>(cs_dst + 0 * cs_stride_win) =
          (p0 >= 0) ? *reinterpret_cast<const VecT*>(x + p0 * x_stride_t + c) : zero_v;
      *reinterpret_cast<VecT*>(cs_dst + 1 * cs_stride_win) =
          (p1 >= 0) ? *reinterpret_cast<const VecT*>(x + p1 * x_stride_t + c) : zero_v;
      *reinterpret_cast<VecT*>(cs_dst + 2 * cs_stride_win) =
          (p2 >= 0) ? *reinterpret_cast<const VecT*>(x + p2 * x_stride_t + c) : zero_v;
      return;
    }
    const int64_t pos = static_cast<int64_t>(track_conv_indices[t_idx]);
    if (pos < 0) return;
    int lo = 0, hi = num_seqs - 1, s_id = 0;
    while (lo <= hi) {
      int mid = (lo + hi) >> 1;
      if (cu_seqlens[mid + 1] <= pos) lo = mid + 1;
      else if (cu_seqlens[mid] > pos) hi = mid - 1;
      else { s_id = mid; break; }
    }
    const int64_t bos = cu_seqlens[s_id];
    const int64_t rel = pos - bos;
    VecT w0{}, w1{}, w2{};
    if (rel >= 2) {
      w0 = *reinterpret_cast<const VecT*>(x + (pos - 2) * x_stride_t + c);
      w1 = *reinterpret_cast<const VecT*>(x + (pos - 1) * x_stride_t + c);
      w2 = *reinterpret_cast<const VecT*>(x + (pos - 0) * x_stride_t + c);
    } else {
      const int src_slot = cache_indices ? cache_indices[s_id] : s_id;
      const bool valid_src =
          (kSkipZeroSlot ? (src_slot > 0) : (src_slot >= 0)) &&
          src_slot < num_slots &&
          (has_initial_state == nullptr || has_initial_state[s_id] != 0);
      const BF* cs_src = valid_src
                             ? (conv_state + static_cast<int64_t>(src_slot) * cs_stride_slot + c)
                             : nullptr;
      if (rel == 0) {
        if (cs_src) {
          w0 = *reinterpret_cast<const VecT*>(cs_src + 1 * cs_stride_win);
          w1 = *reinterpret_cast<const VecT*>(cs_src + 2 * cs_stride_win);
        }
        w2 = *reinterpret_cast<const VecT*>(x + pos * x_stride_t + c);
      } else {
        if (cs_src) w0 = *reinterpret_cast<const VecT*>(cs_src + 2 * cs_stride_win);
        w1 = *reinterpret_cast<const VecT*>(x + (pos - 1) * x_stride_t + c);
        w2 = *reinterpret_cast<const VecT*>(x + pos * x_stride_t + c);
      }
    }
    *reinterpret_cast<VecT*>(cs_dst + 0 * cs_stride_win) = w0;
    *reinterpret_cast<VecT*>(cs_dst + 1 * cs_stride_win) = w1;
    *reinterpret_cast<VecT*>(cs_dst + 2 * cs_stride_win) = w2;
    return;
  }

  const int seq_id = row_y;
  const int slot = cache_indices ? cache_indices[seq_id] : seq_id;
  if ((kSkipZeroSlot ? (slot <= 0) : (slot < 0)) || slot >= num_slots) return;

  const int64_t bos = cu_seqlens[seq_id];
  const int64_t eos = cu_seqlens[seq_id + 1];
  const int64_t len = eos - bos;
  if (len <= 0) return;

  BF* cs = conv_state + static_cast<int64_t>(slot) * cs_stride_slot + c;
  VecT w0{}, w1{}, w2{};
  if (len >= 3) {
    w0 = *reinterpret_cast<const VecT*>(x + (eos - 3) * x_stride_t + c);
    w1 = *reinterpret_cast<const VecT*>(x + (eos - 2) * x_stride_t + c);
    w2 = *reinterpret_cast<const VecT*>(x + (eos - 1) * x_stride_t + c);
  } else {
    const bool use_init =
        (has_initial_state == nullptr || has_initial_state[seq_id] != 0);
    VecT o1{}, o2{};
    if (use_init) {
      o1 = *reinterpret_cast<const VecT*>(cs + 1 * cs_stride_win);
      o2 = *reinterpret_cast<const VecT*>(cs + 2 * cs_stride_win);
    }
    if (len == 1) {
      w0 = o1;
      w1 = o2;
      w2 = *reinterpret_cast<const VecT*>(x + (eos - 1) * x_stride_t + c);
    } else {
      w0 = o2;
      w1 = *reinterpret_cast<const VecT*>(x + (eos - 2) * x_stride_t + c);
      w2 = *reinterpret_cast<const VecT*>(x + (eos - 1) * x_stride_t + c);
    }
  }
  *reinterpret_cast<VecT*>(cs + 0 * cs_stride_win) = w0;
  *reinterpret_cast<VecT*>(cs + 1 * cs_stride_win) = w1;
  *reinterpret_cast<VecT*>(cs + 2 * cs_stride_win) = w2;
  return;
}

template <typename VecT, int kElems, bool kSkipZeroSlot>
__global__ __launch_bounds__(256) void kda_conv_state_commit_fixed_kernel(
    const BF* __restrict__ x, BF* __restrict__ conv_state,
    const int32_t* __restrict__ cache_indices, int64_t x_stride_t,
    int64_t cs_stride_slot, int64_t cs_stride_win, int C_commit, int batch_size,
    int steps, int num_slots) {
  const int c = (blockIdx.x * 256 + threadIdx.x) * kElems;
  if (c >= C_commit) return;
  const int b = blockIdx.y;
  if (b >= batch_size) return;

  const int slot = cache_indices ? cache_indices[b] : b;
  if ((kSkipZeroSlot ? (slot <= 0) : (slot < 0)) || slot >= num_slots) return;

  BF* cs = conv_state + static_cast<int64_t>(slot) * cs_stride_slot + c;
  const int64_t eos = static_cast<int64_t>(b + 1) * steps;
  VecT w0, w1, w2;
  if (steps >= 3) {
    w0 = *reinterpret_cast<const VecT*>(x + (eos - 3) * x_stride_t + c);
    w1 = *reinterpret_cast<const VecT*>(x + (eos - 2) * x_stride_t + c);
    w2 = *reinterpret_cast<const VecT*>(x + (eos - 1) * x_stride_t + c);
  } else if (steps == 2) {
    w0 = *reinterpret_cast<const VecT*>(cs + 2 * cs_stride_win);
    w1 = *reinterpret_cast<const VecT*>(x + (eos - 2) * x_stride_t + c);
    w2 = *reinterpret_cast<const VecT*>(x + (eos - 1) * x_stride_t + c);
  } else {
    w0 = *reinterpret_cast<const VecT*>(cs + 1 * cs_stride_win);
    w1 = *reinterpret_cast<const VecT*>(cs + 2 * cs_stride_win);
    w2 = *reinterpret_cast<const VecT*>(x + (eos - 1) * x_stride_t + c);
  }
  *reinterpret_cast<VecT*>(cs + 0 * cs_stride_win) = w0;
  *reinterpret_cast<VecT*>(cs + 1 * cs_stride_win) = w1;
  *reinterpret_cast<VecT*>(cs + 2 * cs_stride_win) = w2;
}

}  // namespace

hipError_t launch_kda_conv_state_commit_varlen(
    const void* x, void* conv_state, const int64_t* cu_seqlens,
    const int32_t* cache_indices, const uint8_t* has_initial_state,
    int64_t x_stride_t, int64_t cs_stride_slot, int64_t cs_stride_win,
    int C_start, int C_end, int num_seqs, int num_slots, bool skip_zero_slot,
    hipStream_t stream,
    const int32_t* track_conv_indices,
    const int32_t* track_conv_slots,
    int num_track_conv,
    bool track_conv_2d) {
  const int n_track =
      (track_conv_indices != nullptr && track_conv_slots != nullptr && num_track_conv > 0)
          ? num_track_conv : 0;
  const int commit_seqs = (num_seqs >= 0) ? num_seqs : 0;
  const int real_num_seqs = (num_seqs >= 0) ? num_seqs : (-num_seqs);
  const int total_rows = commit_seqs + n_track;
  if (total_rows <= 0 || C_end <= C_start) return hipSuccess;
  const int span = C_end - C_start;
  const int t2d = track_conv_2d ? 1 : 0;
  const bool use_b8 = (C_start % 8 == 0) && (span % 8 == 0) &&
                      (x_stride_t % 8 == 0) && (cs_stride_slot % 8 == 0) &&
                      (cs_stride_win % 8 == 0);
  auto launch_grid = [&](int c_seqs, int n_trk) -> hipError_t {
    const int rows = c_seqs + n_trk;
    if (rows <= 0) return hipSuccess;
    if (use_b8) {
      int blocks_x = (span / 8 + 255) / 256;
      dim3 grid(blocks_x, rows, 1);
      if (skip_zero_slot) {
        kda_conv_state_commit_varlen_kernel<B8, 8, true><<<grid, 256, 0, stream>>>(
            static_cast<const BF*>(x), static_cast<BF*>(conv_state), cu_seqlens,
            cache_indices, has_initial_state, track_conv_indices, track_conv_slots,
            x_stride_t, cs_stride_slot, cs_stride_win, C_start, C_end,
            real_num_seqs, c_seqs, n_trk, t2d, num_slots);
      } else {
        kda_conv_state_commit_varlen_kernel<B8, 8, false><<<grid, 256, 0, stream>>>(
            static_cast<const BF*>(x), static_cast<BF*>(conv_state), cu_seqlens,
            cache_indices, has_initial_state, track_conv_indices, track_conv_slots,
            x_stride_t, cs_stride_slot, cs_stride_win, C_start, C_end,
            real_num_seqs, c_seqs, n_trk, t2d, num_slots);
      }
    } else {
      int blocks_x = (span / 4 + 255) / 256;
      dim3 grid(blocks_x, rows, 1);
      if (skip_zero_slot) {
        kda_conv_state_commit_varlen_kernel<B4, 4, true><<<grid, 256, 0, stream>>>(
            static_cast<const BF*>(x), static_cast<BF*>(conv_state), cu_seqlens,
            cache_indices, has_initial_state, track_conv_indices, track_conv_slots,
            x_stride_t, cs_stride_slot, cs_stride_win, C_start, C_end,
            real_num_seqs, c_seqs, n_trk, t2d, num_slots);
      } else {
        kda_conv_state_commit_varlen_kernel<B4, 4, false><<<grid, 256, 0, stream>>>(
            static_cast<const BF*>(x), static_cast<BF*>(conv_state), cu_seqlens,
            cache_indices, has_initial_state, track_conv_indices, track_conv_slots,
            x_stride_t, cs_stride_slot, cs_stride_win, C_start, C_end,
            real_num_seqs, c_seqs, n_trk, t2d, num_slots);
      }
    }
    return hipGetLastError();
  };
  if (commit_seqs > 0 && n_track > 0 && t2d == 0) {
    hipError_t err = launch_grid(0, n_track);
    if (err != hipSuccess) return err;
    return launch_grid(commit_seqs, 0);
  }
  return launch_grid(commit_seqs, n_track);
}

hipError_t launch_kda_conv_state_commit_fixed(
    const void* x, void* conv_state, const int32_t* cache_indices,
    int64_t x_stride_t, int64_t cs_stride_slot, int64_t cs_stride_win,
    int C_commit, int batch_size, int steps, int num_slots, bool skip_zero_slot,
    hipStream_t stream) {
  if (batch_size <= 0 || C_commit <= 0 || steps <= 0) return hipSuccess;
  const bool use_b8 = (C_commit % 8 == 0) && (x_stride_t % 8 == 0) &&
                      (cs_stride_slot % 8 == 0) && (cs_stride_win % 8 == 0);
  if (use_b8) {
    int blocks_x = (C_commit / 8 + 255) / 256;
    dim3 grid(blocks_x, batch_size, 1);
    if (skip_zero_slot) {
      kda_conv_state_commit_fixed_kernel<B8, 8, true><<<grid, 256, 0, stream>>>(
          static_cast<const BF*>(x), static_cast<BF*>(conv_state), cache_indices,
          x_stride_t, cs_stride_slot, cs_stride_win, C_commit, batch_size, steps,
          num_slots);
    } else {
      kda_conv_state_commit_fixed_kernel<B8, 8, false><<<grid, 256, 0, stream>>>(
          static_cast<const BF*>(x), static_cast<BF*>(conv_state), cache_indices,
          x_stride_t, cs_stride_slot, cs_stride_win, C_commit, batch_size, steps,
          num_slots);
    }
  } else {
    int blocks_x = (C_commit / 4 + 255) / 256;
    dim3 grid(blocks_x, batch_size, 1);
    if (skip_zero_slot) {
      kda_conv_state_commit_fixed_kernel<B4, 4, true><<<grid, 256, 0, stream>>>(
          static_cast<const BF*>(x), static_cast<BF*>(conv_state), cache_indices,
          x_stride_t, cs_stride_slot, cs_stride_win, C_commit, batch_size, steps,
          num_slots);
    } else {
      kda_conv_state_commit_fixed_kernel<B4, 4, false><<<grid, 256, 0, stream>>>(
          static_cast<const BF*>(x), static_cast<BF*>(conv_state), cache_indices,
          x_stride_t, cs_stride_slot, cs_stride_win, C_commit, batch_size, steps,
          num_slots);
    }
  }
  return hipGetLastError();
}

hipError_t launch_kda_causal_conv1d_varlen(
    const void* x, const float* weight, const float* bias, void* conv_state,
    const int64_t* cu_seqlens, const int32_t* cache_indices,
    const uint8_t* has_initial_state, void* out_qkv, void* out_q, void* out_k,
    void* out_v, int64_t x_stride_t, int64_t out_stride_t,
    int64_t cs_stride_slot, int64_t cs_stride_win, int C, int num_seqs,
    int max_seq_len, int num_slots, bool silu, bool split_qkv,
    bool update_conv_state, bool skip_zero_slot, hipStream_t stream,
    const int32_t* track_conv_indices, const int32_t* track_conv_slots,
    int num_track_conv, bool track_conv_2d) {
  if (num_seqs <= 0 || max_seq_len <= 0 || C <= 0) return hipSuccess;
  const bool has_bias = (bias != nullptr);
  const bool has_cs = (conv_state != nullptr);
  const bool has_track =
      has_cs && (track_conv_indices != nullptr) && (track_conv_slots != nullptr) &&
      (num_track_conv > 0);
  if (is_device_gfx946()) {
    const int part_c = split_qkv ? (C / 3) : C;
    const int64_t est_tokens = static_cast<int64_t>(max_seq_len) * num_seqs;
    // Enable B8 (16B dwordx4) for H >= 12 (part_c >= 1536) & est_tokens >= 2048 -> doubles coalescing & cuts syncs!
    const bool use_b8 = (part_c >= 1536) && (est_tokens >= 2048) && (part_c % 8 == 0) &&
                        (x_stride_t % 8 == 0) && (out_stride_t % 8 == 0) &&
                        (!has_cs || ((cs_stride_slot % 8 == 0) && (cs_stride_win % 8 == 0)));
    const int k_elems = use_b8 ? 8 : 4;
    const int n_vec = part_c / k_elems;
    int bs = 256;
    if (est_tokens <= 1024) {
      bs = (n_vec % 64 == 0) ? 64 : ((n_vec % 128 == 0) ? 128 : ((n_vec % 192 == 0) ? 192 : 256));
    } else if (n_vec % 256 == 0) {
      bs = 256;
    } else if (n_vec % 192 == 0) {
      bs = 192;
    } else if (n_vec % 128 == 0) {
      bs = 128;
    } else {
      bs = 256;
    }
    const int bpp = (n_vec + bs - 1) / bs;
    const int grid_x = split_qkv ? (3 * bpp) : bpp;

    int chunk_t = 64;
    if (grid_x * ((max_seq_len + 63) / 64) * num_seqs < 768) chunk_t = 32;
    if (grid_x * ((max_seq_len + 31) / 32) * num_seqs < 384) chunk_t = 16;
    if (grid_x * ((max_seq_len + 15) / 16) * num_seqs < 384) chunk_t = 8;
    const int max_chunks = (max_seq_len + chunk_t - 1) / chunk_t;
    // Fuse conv_state commit ONLY when max_chunks == 1 && !has_track (sole CTA owns entire seq, no 1D track race!)
    const bool fuse_commit = has_cs && update_conv_state && !has_track && (max_chunks == 1);
    // Use 128B full-sector nontemporal stores for large write-only outputs (> 16 MB -> avoids L2 write-allocate!)
    const bool aligned_out_128b =
        use_b8 && ((out_stride_t & 63) == 0) && ((part_c & 63) == 0) &&
        (split_qkv ? (((reinterpret_cast<uintptr_t>(out_q) & 127u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_k) & 127u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_v) & 127u) == 0u))
                   : ((reinterpret_cast<uintptr_t>(out_qkv) & 127u) == 0u));
    const bool use_nt_store = aligned_out_128b && (est_tokens * static_cast<int64_t>(C) * 2 >= 16ll * 1024 * 1024);
    dim3 grid(grid_x, max_chunks, num_seqs);

    auto launch_946 = [&](auto vec_tag, auto elems_c, auto b_silu, auto b_bias, auto b_split, auto b_cs, auto b_skip0, auto b_nt, auto b_fc) {
      using VT = decltype(vec_tag);
      constexpr int kE = decltype(elems_c)::value;
      const BF* xp = static_cast<const BF*>(x);
      BF* csp = static_cast<BF*>(conv_state);
      BF* oqkv = static_cast<BF*>(out_qkv);
      BF* oq = static_cast<BF*>(out_q);
      BF* ok = static_cast<BF*>(out_k);
      BF* ov = static_cast<BF*>(out_v);
#if defined(LIGHTOP_HAS_MULTIDIE)
      int bpp_m = bpp;
      if (static_cast<int64_t>(grid_x) * max_chunks * num_seqs <= 48) {
        hipLaunchMultiDieConfig cfg{};
        cfg.blockMode.mode = hipDispatchBlockMode;
        cfg.blockMode.dieMask = hipDie0;
        cfg.blockMode.numMcmBlockX = 1;
        cfg.blockMode.numMcmBlockY = 1;
        void* kargs[] = {&xp, &weight, &bias, &csp, &cu_seqlens, &cache_indices,
                         &has_initial_state, &oqkv, &oq, &ok, &ov, &x_stride_t,
                         &out_stride_t, &cs_stride_slot, &cs_stride_win, &C,
                         &bpp_m, &num_seqs, &chunk_t, &num_slots};
        (void)hipLaunchKernelMultiDie(
            (const void*)kda_causal_conv1d_varlen_946_kernel<
                VT, kE, decltype(b_silu)::value, decltype(b_bias)::value,
                decltype(b_split)::value, decltype(b_cs)::value,
                decltype(b_skip0)::value, decltype(b_nt)::value,
                decltype(b_fc)::value>,
            grid, dim3(bs, 1, 1), kargs, 0, stream, &cfg);
        return;
      }
#endif
      kda_causal_conv1d_varlen_946_kernel<
          VT, kE, decltype(b_silu)::value, decltype(b_bias)::value,
          decltype(b_split)::value, decltype(b_cs)::value,
          decltype(b_skip0)::value, decltype(b_nt)::value,
          decltype(b_fc)::value>
          <<<grid, bs, 0, stream>>>(
              xp, weight, bias, csp, cu_seqlens, cache_indices, has_initial_state,
              oqkv, oq, ok, ov, x_stride_t, out_stride_t, cs_stride_slot,
              cs_stride_win, C, bpp, num_seqs, chunk_t, num_slots);
    };
    auto d_fc = [&](auto vt, auto ec, auto b_silu, auto b_bias, auto b_split, auto b_cs, auto b_skip0, auto b_nt) {
      if (fuse_commit) launch_946(vt, ec, b_silu, b_bias, b_split, b_cs, b_skip0, b_nt, std::true_type{});
      else             launch_946(vt, ec, b_silu, b_bias, b_split, b_cs, b_skip0, b_nt, std::false_type{});
    };
    auto d_nt = [&](auto vt, auto ec, auto b_silu, auto b_bias, auto b_split, auto b_cs, auto b_skip0) {
      if (use_nt_store) d_fc(vt, ec, b_silu, b_bias, b_split, b_cs, b_skip0, std::true_type{});
      else              d_fc(vt, ec, b_silu, b_bias, b_split, b_cs, b_skip0, std::false_type{});
    };
    auto d_skip = [&](auto vt, auto ec, auto b_silu, auto b_bias, auto b_split, auto b_cs) {
      if (skip_zero_slot) d_nt(vt, ec, b_silu, b_bias, b_split, b_cs, std::true_type{});
      else                d_nt(vt, ec, b_silu, b_bias, b_split, b_cs, std::false_type{});
    };
    auto d_cs = [&](auto vt, auto ec, auto b_silu, auto b_bias, auto b_split) {
      if (has_cs) d_skip(vt, ec, b_silu, b_bias, b_split, std::true_type{});
      else        d_skip(vt, ec, b_silu, b_bias, b_split, std::false_type{});
    };
    auto d_split = [&](auto vt, auto ec, auto b_silu, auto b_bias) {
      if (split_qkv) d_cs(vt, ec, b_silu, b_bias, std::true_type{});
      else           d_cs(vt, ec, b_silu, b_bias, std::false_type{});
    };
    auto d_bias = [&](auto vt, auto ec, auto b_silu) {
      if (has_bias) d_split(vt, ec, b_silu, std::true_type{});
      else          d_split(vt, ec, b_silu, std::false_type{});
    };
    auto d_silu = [&](auto vt, auto ec) {
      if (silu) d_bias(vt, ec, std::true_type{});
      else      d_bias(vt, ec, std::false_type{});
    };
    if (use_b8) d_silu(B8{}, std::integral_constant<int, 8>{});
    else        d_silu(B4{}, std::integral_constant<int, 4>{});

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    if (has_cs && ((update_conv_state && !fuse_commit) || has_track)) {
      err = launch_kda_conv_state_commit_varlen(
          x, conv_state, cu_seqlens, cache_indices, has_initial_state, x_stride_t,
          cs_stride_slot, cs_stride_win, 0, C,
          (update_conv_state && !fuse_commit) ? num_seqs : -num_seqs,
          num_slots, skip_zero_slot, stream,
          track_conv_indices, track_conv_slots, num_track_conv, track_conv_2d);
    }
    return err;
  }

  const int max_chunks = (max_seq_len + 63) / 64;

  int bs = 256;
  int bpp = 1;
  dim3 grid;
  if (split_qkv) {
    const int n_vec_part = (C / 3) / 4;
    if (n_vec_part % 256 == 0) bs = 256;
    else if (n_vec_part % 192 == 0) bs = 192;
    else bs = 256;
    bpp = (n_vec_part + bs - 1) / bs;
    grid = dim3(3 * bpp, max_chunks, num_seqs);
  } else {
    const int n_vec = C / 4;
    if (n_vec % 256 == 0) bs = 256;
    else if (n_vec % 192 == 0) bs = 192;
    else bs = 256;
    bpp = (n_vec + bs - 1) / bs;
    grid = dim3(bpp, max_chunks, num_seqs);
  }

  auto launch_impl = [&](auto b_silu, auto b_bias, auto b_split, auto b_cs,
                         auto b_skip0) {
    kda_causal_conv1d_varlen_kernel<
        decltype(b_silu)::value, decltype(b_bias)::value,
        decltype(b_split)::value, decltype(b_cs)::value,
        decltype(b_skip0)::value><<<grid, bs, 0, stream>>>(
        static_cast<const BF*>(x), weight, bias, static_cast<BF*>(conv_state),
        cu_seqlens, cache_indices, has_initial_state, static_cast<BF*>(out_qkv),
        static_cast<BF*>(out_q), static_cast<BF*>(out_k),
        static_cast<BF*>(out_v), x_stride_t, out_stride_t, cs_stride_slot,
        cs_stride_win, C, bpp, num_seqs, max_chunks, num_slots);
  };
  auto dispatch_skip = [&](auto b_silu, auto b_bias, auto b_split, auto b_cs) {
    if (skip_zero_slot) launch_impl(b_silu, b_bias, b_split, b_cs, std::true_type{});
    else                launch_impl(b_silu, b_bias, b_split, b_cs, std::false_type{});
  };
  auto dispatch_cs = [&](auto b_silu, auto b_bias, auto b_split) {
    if (has_cs) dispatch_skip(b_silu, b_bias, b_split, std::true_type{});
    else        dispatch_skip(b_silu, b_bias, b_split, std::false_type{});
  };
  auto dispatch_split = [&](auto b_silu, auto b_bias) {
    if (split_qkv) dispatch_cs(b_silu, b_bias, std::true_type{});
    else           dispatch_cs(b_silu, b_bias, std::false_type{});
  };
  auto dispatch_bias = [&](auto b_silu) {
    if (has_bias) dispatch_split(b_silu, std::true_type{});
    else          dispatch_split(b_silu, std::false_type{});
  };
  if (silu) dispatch_bias(std::true_type{});
  else      dispatch_bias(std::false_type{});

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

  if (has_cs && (update_conv_state || has_track)) {
    err = launch_kda_conv_state_commit_varlen(
        x, conv_state, cu_seqlens, cache_indices, has_initial_state, x_stride_t,
        cs_stride_slot, cs_stride_win, 0, C, update_conv_state ? num_seqs : -num_seqs,
        num_slots, skip_zero_slot, stream,
        track_conv_indices, track_conv_slots, num_track_conv, track_conv_2d);
  }
  return err;
}

}  // namespace kda
}  // namespace lightop
