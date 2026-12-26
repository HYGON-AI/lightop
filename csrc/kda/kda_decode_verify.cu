// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Unified High-Occupancy KDA Decode & Speculative Verify Kernel.
// - Fast BV=128 wave-overlapped path (PACK=2 B2 coalesced Conv1D on waves 0..2
//   overlapped with Gate decay & ReplaySSM prefetch on waves 3..7, <=64 VGPRs -> 2 CTAs/CU!)
// - Adaptive Split-V (BV in {32, 64, 128}) for extreme tiny B*H or explicit override
// - Supports Fused Conv1D + ReplaySSM + Verify (STEPS in {1,2,3,4,6,8} + dynamic fallback),
//   Post-Conv Verify (HAS_CONV=false), and Single-Step Fused Decode (IS_DECODE=true, STEPS=1).

#include <type_traits>
#include "kda_kernels.h"

namespace lightop {
namespace kda {

namespace {

__device__ __forceinline__ float dot4_fma(F4 h, F4 k) {
  return fmaf(h[0], k[0], h[2] * k[2]) + fmaf(h[1], k[1], h[3] * k[3]);
}

struct StateRow {
  F4 lo, hi;
  __device__ __forceinline__ float dot(F4 x, F4 y) const {
    float left = dot4_fma(lo, x), right = dot4_fma(hi, y);
    asm("" : "+v"(left), "+v"(right));
    return dpp_sum16(left + right);
  }
  __device__ __forceinline__ void add(F4 k, F4 l, float u) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lo[i] = fmaf(k[i], u, lo[i]);
      hi[i] = fmaf(l[i], u, hi[i]);
    }
    return;
  }
};

struct StepVec {
  F4 key[32], decay[32];
};

template <int kSteps, int kBV>
struct CurrentStep {
  StepVec step;
  F4 query[32];
  using VT = typename std::conditional<(kSteps <= 4), float, BF>::type;
  VT value[kBV];
};

template <int kBV>
struct ReplayStep {
  StepVec step;
  float update[kBV];
};

__device__ __forceinline__ float l2_inv_norm_f2(F2 v) {
  float sum = dpp_sum64(v[0] * v[0] + v[1] * v[1]);
  return __builtin_amdgcn_rsqf(sum + 1.e-6f);
}

// High-occupancy wave-overlapped kernel:
// - When kBV == 128 (512 threads = 8 waves) and kPack == 2:
//     Waves 0..2 (192 threads) run B2-vectorized Conv1D (384 channels / 2 = 192 threads, 1 pass!)
//     Waves 3..7 (and all waves via shifted s index) compute Gate decay & fetch old[] ReplaySSM
//     in parallel BEFORE the first __syncthreads(), and ssm_states h[0..3] loads AFTER Conv1D
//     so Conv1D VGPRs are freed first -> keeps total VGPR <= 64 (2 CTAs/CU)!
template <int kSteps, int kBV, int kPack, bool kHasConv, bool kHasReplay,
          bool kIsDecode, bool kSafeGate, int kMaxWindow = 6>
__global__ __launch_bounds__(kBV * 4) void kda_decode_verify_kernel(
    KdaDecodeVerifyArgs a) {
  constexpr int kThreads = kBV * 4;
  constexpr int kWaves = kThreads / 64;
  constexpr int kNumVTiles = kHeadDim / kBV;

  const int bid = blockIdx.x;
  const int v_tile = (kNumVTiles == 1) ? 0 : (bid % kNumVTiles);
  const int bh = (kNumVTiles == 1) ? bid : (bid / kNumVTiles);
  const int n = bh / a.heads;
  const int head = bh % a.heads;
  const int v_base = v_tile * kBV;

  const int tid = threadIdx.x;
  const int lane = tid & 15;
  const int row_local = (tid >> 4) * 4;
  const int row_global = v_base + row_local;

  const int slot = a.cache_ids ? a.cache_ids[n] : n;
  const int scratch_id = a.scratch_ids ? a.scratch_ids[n] : n;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.slots);
  const bool valid_scratch =
      (!a.write_conv_scratch) || (scratch_id >= 0 && scratch_id < a.scratch_rows);
  if (!valid_slot || !valid_scratch) {
    for (int i = tid; i < kSteps * kBV; i += kThreads) {
      const int t = i / kBV;
      const int d = v_base + (i - t * kBV);
      a.out[static_cast<int64_t>(n * kSteps + t) * a.out_stride_t +
            static_cast<int64_t>(head) * kHeadDim + d] = static_cast<BF>(0);
    }
    return;
  }

  __shared__ CurrentStep<kSteps, kBV> cur[kSteps];
  __shared__ float betas[kSteps];
#if defined(__gfx946__)
  __shared__ float kq_dots[kSteps];
#endif
  __shared__ typename std::conditional<kHasReplay, ReplayStep<kBV>, int>::type
      old[kHasReplay ? kMaxWindow : 1];

  const int H = a.heads;
  const int wave = get_wave_id_uniform();
  const int wlane = tid & 63;
  const int col = wlane * 2;
  // Map first step indices to non-conv waves so they overlap with Conv1D!
  constexpr int kConvThreads = (256 + kBV) / kPack;
  constexpr int kConvWaves = (kConvThreads + 63) / 64;
  const int s_wave = (kHasConv && kWaves > kConvWaves)
                         ? ((wave + kWaves - kConvWaves) % kWaves)
                         : wave;

  int count = 0, src = 0, dst = 0;
  const int banks = a.banks;
  const int W = a.window;
  int64_t uoff = 0;
  if constexpr (kHasReplay) {
    const int cursor = a.cursor[n];
    const int safe_cursor = cursor > 0 ? cursor : 0;
    const int raw_count = safe_cursor / (banks ? banks : 2);
    count = raw_count > W ? W : raw_count;
    src = banks ? (safe_cursor % banks + a.layer) % banks : (safe_cursor & 1);
    dst = banks ? (src + banks - 1) % banks : (1 - src);
    uoff = static_cast<int64_t>(slot) * a.update_slot +
           static_cast<int64_t>(head) * W * kHeadDim;
  }

  // 1. Pre-compute Gate decay (independent of Conv1D!) BEFORE sync!
  const float a_exp = fast_expf_safe(a.log_a[head]);
  const F2 dtb = {a.dt_bias[head * kHeadDim + col],
                  a.dt_bias[head * kHeadDim + col + 1]};
  F2 dec_pre{};
  BF beta_pre{};
  if constexpr (kSteps <= kWaves) {
    if (s_wave < kSteps) {
      const int64_t tok = static_cast<int64_t>(n * kSteps + s_wave);
      const int64_t aoff = tok * a.sa + head * kHeadDim + col;
      const F2 xg = {bf_to_f32(a.a[aoff]) + dtb[0],
                     bf_to_f32(a.a[aoff + 1]) + dtb[1]};
      dec_pre = {
          fast_expf_safe(compute_log_decay<kSafeGate>(xg[0], a_exp, a.lower_bound)),
          fast_expf_safe(compute_log_decay<kSafeGate>(xg[1], a_exp, a.lower_bound))};
      beta_pre = a.b[tok * a.sb + head];
    }
  }

  // 2. Stage Q, K, V into cur[] via packed B2 (or BF) Conv1D + SiLU
  using Pack = BF __attribute__((ext_vector_type(kPack)));
  if constexpr (kHasConv) {
    for (int c_grp = tid; c_grp < kConvThreads; c_grp += kThreads) {
      const int c_idx = c_grp * kPack;
      int cat, d;
      if (c_idx < 128) {
        cat = 0;
        d = c_idx;
      } else if (c_idx < 256) {
        cat = 1;
        d = c_idx - 128;
      } else {
        cat = 2;
        d = v_base + (c_idx - 256);
      }
      const int gc = (cat * H + head) * kHeadDim + d;
      BF* cb = a.conv_state + static_cast<int64_t>(slot) * a.conv_slot + gc;

      Pack inputs[kSteps + 3];
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        inputs[t] = *reinterpret_cast<const Pack*>(cb + t * a.conv_win);
      }
      F4 w[kPack];
      float bv[kPack];
#pragma unroll
      for (int j = 0; j < kPack; ++j) {
        w[j] = *reinterpret_cast<const F4*>(a.conv_weights + (gc + j) * 4);
        bv[j] = a.conv_bias ? a.conv_bias[gc + j] : 0.f;
      }
#pragma unroll
      for (int t = 0; t < kSteps; ++t) {
        inputs[t + 3] = *reinterpret_cast<const Pack*>(
            a.qkv + static_cast<int64_t>(n * kSteps + t) * a.qkv_stride + gc);
      }

      const auto save_win = [&](int t) {
        if (a.write_conv_scratch && (cat == 2 || v_tile == 0)) {
          if (a.compact_conv_scratch) {
            BF* p = a.conv_scratch +
                    static_cast<int64_t>(scratch_id) * a.scratch_slot + gc;
            if (t == 0) {
              *reinterpret_cast<Pack*>(p + 0 * a.scratch_win) = inputs[1];
              *reinterpret_cast<Pack*>(p + 1 * a.scratch_win) = inputs[2];
              *reinterpret_cast<Pack*>(p + 2 * a.scratch_win) = inputs[3];
            } else {
              *reinterpret_cast<Pack*>(p + static_cast<int64_t>(t + 2) * a.scratch_win) =
                  inputs[t + 3];
            }
          } else {
            BF* p = a.conv_scratch +
                    static_cast<int64_t>(scratch_id) * a.scratch_slot +
                    static_cast<int64_t>(t) * a.scratch_step + gc;
            *reinterpret_cast<Pack*>(p + 0 * a.scratch_win) = inputs[t + 1];
            *reinterpret_cast<Pack*>(p + 1 * a.scratch_win) = inputs[t + 2];
            *reinterpret_cast<Pack*>(p + 2 * a.scratch_win) = inputs[t + 3];
          }
        }
      };

#pragma unroll
      for (int t = 0; t < kSteps; ++t) {
        Pack y;
#pragma unroll
        for (int j = 0; j < kPack; ++j) {
          float v = bv[j];
          v = fmaf(bf_to_f32(inputs[t + 0][j]), w[j][0], v);
          v = fmaf(bf_to_f32(inputs[t + 1][j]), w[j][1], v);
          v = fmaf(bf_to_f32(inputs[t + 2][j]), w[j][2], v);
          v = fmaf(bf_to_f32(inputs[t + 3][j]), w[j][3], v);
          if (a.silu_conv) v = fast_silu(v);
          y[j] = f32_to_bf_rne(v);
        }
        if (cat == 0) {
#pragma unroll
          for (int j = 0; j < kPack; ++j)
            reinterpret_cast<float*>(cur[t].query)[d + j] = bf_to_f32(y[j]);
        } else if (cat == 1) {
#pragma unroll
          for (int j = 0; j < kPack; ++j)
            reinterpret_cast<float*>(cur[t].step.key)[d + j] = bf_to_f32(y[j]);
        } else {
          const int dl = d - v_base;
          if constexpr (kSteps <= 4) {
#pragma unroll
            for (int j = 0; j < kPack; ++j) cur[t].value[dl + j] = bf_to_f32(y[j]);
          } else {
            *reinterpret_cast<Pack*>(cur[t].value + dl) = y;
          }
        }
        if constexpr (kSteps != 4) save_win(t);
      }
      if constexpr (kSteps == 4) {
#pragma unroll
        for (int t = 0; t < kSteps; ++t) save_win(t);
      }
      if (a.update_conv_state && (cat == 2 || kBV == kHeadDim)) {
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          *reinterpret_cast<Pack*>(cb + t * a.conv_win) = inputs[kSteps + t];
        }
      }
    }
  } else {
    for (int t = 0; t < kSteps; ++t) {
      const int64_t tok = static_cast<int64_t>(n * kSteps + t);
      for (int c_idx = tid; c_idx < 256 + kBV; c_idx += kThreads) {
        if (c_idx < 128) {
          const BF val = a.q_in ? a.q_in[tok * a.q_stride_t + head * kHeadDim + c_idx]
                                : a.qkv[tok * a.qkv_stride + head * kHeadDim + c_idx];
          reinterpret_cast<float*>(cur[t].query)[c_idx] = bf_to_f32(val);
        } else if (c_idx < 256) {
          const int d = c_idx - 128;
          const BF val = a.k_in ? a.k_in[tok * a.k_stride_t + head * kHeadDim + d]
                                : a.qkv[tok * a.qkv_stride + (H + head) * kHeadDim + d];
          reinterpret_cast<float*>(cur[t].step.key)[d] = bf_to_f32(val);
        } else {
          const int dl = c_idx - 256;
          const int d = v_base + dl;
          const BF val = a.v_in ? a.v_in[tok * a.v_stride_t + head * kHeadDim + d]
                                : a.qkv[tok * a.qkv_stride + (2 * H + head) * kHeadDim + d];
          if constexpr (kSteps <= 4) cur[t].value[dl] = bf_to_f32(val);
          else cur[t].value[dl] = val;
        }
      }
    }
  }

  // 3. Load ssm_states AFTER Conv1D (keeps <= 64 VGPR -> 4 CTAs/CU = 32 waves/CU on gfx946!)
  StateRow h[4];
  F4* state_base = reinterpret_cast<F4*>(
      a.state + static_cast<int64_t>(slot) * a.state_slot +
      static_cast<int64_t>(head) * kHeadDim * kHeadDim);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = (row_global + i) * 32 + lane;
    h[i].lo = state_base[j];
    h[i].hi = state_base[j + 16];
  }

  // 4. Fetch Deferred ReplaySSM accepted prefix (overlapped with state loads & other waves' Conv1D!)
  if constexpr (kHasReplay) {
    for (int s = s_wave; s < count; s += kWaves) {
      int64_t rki, gi, bi;
      if (banks) {
        const int64_t slot_linear = static_cast<int64_t>(src) * a.slots + slot;
        rki = slot_linear * a.rawk_slot + static_cast<int64_t>(head) * W * kHeadDim +
              static_cast<int64_t>(s) * kHeadDim + col;
        gi = slot_linear * a.decay_slot + static_cast<int64_t>(head) * W * kHeadDim +
             static_cast<int64_t>(s) * kHeadDim + col;
        bi = slot_linear * a.inv_norm_slot + static_cast<int64_t>(head) * W + s;
      } else {
        rki = static_cast<int64_t>(slot) * a.rawk_slot +
              static_cast<int64_t>(head) * 2 * W * kHeadDim +
              static_cast<int64_t>(src) * W * kHeadDim +
              static_cast<int64_t>(s) * kHeadDim + col;
        gi = static_cast<int64_t>(slot) * a.decay_slot +
             static_cast<int64_t>(head) * 2 * W * kHeadDim +
             static_cast<int64_t>(src) * W * kHeadDim +
             static_cast<int64_t>(s) * kHeadDim + col;
        bi = static_cast<int64_t>(slot) * a.inv_norm_slot +
             static_cast<int64_t>(head) * 2 * W +
             static_cast<int64_t>(src) * W + s;
      }
      const float inv = a.inv_norm[bi];
      reinterpret_cast<F2*>(old[s].step.key)[wlane] = {
          bf_to_f32(a.rawk[rki]) * inv, bf_to_f32(a.rawk[rki + 1]) * inv};
      reinterpret_cast<F2*>(old[s].step.decay)[wlane] = {a.decay[gi], a.decay[gi + 1]};
      if constexpr (kBV == 128) {
        reinterpret_cast<F2*>(old[s].update)[wlane] =
            *reinterpret_cast<const F2*>(a.update + uoff + s * kHeadDim + col);
      } else {
        for (int dl = wlane; dl < kBV; dl += 64) {
          old[s].update[dl] = a.update[uoff + s * kHeadDim + v_base + dl];
        }
      }
    }
  }

  __syncthreads();

  // 5. L2Norm Q/K, store decay/beta, write new Replay ring bank
  for (int s = s_wave; s < kSteps; s += kWaves) {
    F2 dec;
    BF beta_in;
    if constexpr (kSteps <= kWaves) {
      dec = dec_pre;
      beta_in = beta_pre;
    } else {
      const int64_t tok = static_cast<int64_t>(n * kSteps + s);
      const int64_t aoff = tok * a.sa + head * kHeadDim + col;
      const F2 xg = {bf_to_f32(a.a[aoff]) + dtb[0],
                     bf_to_f32(a.a[aoff + 1]) + dtb[1]};
      dec = {
          fast_expf_safe(compute_log_decay<kSafeGate>(xg[0], a_exp, a.lower_bound)),
          fast_expf_safe(compute_log_decay<kSafeGate>(xg[1], a_exp, a.lower_bound))};
      beta_in = a.b[tok * a.sb + head];
    }

    const F2 q_raw = reinterpret_cast<const F2*>(cur[s].query)[wlane];
    const F2 k_raw = reinterpret_cast<const F2*>(cur[s].step.key)[wlane];
    const float ks = l2_inv_norm_f2(k_raw);
    const float qs = l2_inv_norm_f2(q_raw);

    const F2 kn = k_raw * ks;
    const F2 qn = q_raw * (qs * a.q_scale);
    reinterpret_cast<F2*>(cur[s].step.decay)[wlane] = dec;
    reinterpret_cast<F2*>(cur[s].step.key)[wlane] = kn;
    reinterpret_cast<F2*>(cur[s].query)[wlane] = qn;
#if defined(__gfx946__)
    if constexpr (kSteps >= 6) {
      const float kq = dpp_sum64(kn[0] * qn[0] + kn[1] * qn[1]);
      if (wlane == 0) {
        betas[s] = fast_sigmoid(bf_to_f32(beta_in)) * a.beta_scale;
        kq_dots[s] = kq;
      }
    } else {
      if (wlane == 0) {
        betas[s] = fast_sigmoid(bf_to_f32(beta_in)) * a.beta_scale;
      }
    }
#else
    if (wlane == 0) {
      betas[s] = fast_sigmoid(bf_to_f32(beta_in)) * a.beta_scale;
    }
#endif

    if constexpr (kHasReplay && !kIsDecode) {
      if (v_tile == 0) {
        int64_t rko, go, bo;
        if (banks) {
          const int64_t slot_linear = static_cast<int64_t>(dst) * a.slots + slot;
          rko = slot_linear * a.rawk_slot + static_cast<int64_t>(head) * W * kHeadDim +
                static_cast<int64_t>(s) * kHeadDim + col;
          go = slot_linear * a.decay_slot + static_cast<int64_t>(head) * W * kHeadDim +
               static_cast<int64_t>(s) * kHeadDim + col;
          bo = slot_linear * a.inv_norm_slot + static_cast<int64_t>(head) * W + s;
        } else {
          rko = static_cast<int64_t>(slot) * a.rawk_slot +
                static_cast<int64_t>(head) * 2 * W * kHeadDim +
                static_cast<int64_t>(dst) * W * kHeadDim +
                static_cast<int64_t>(s) * kHeadDim + col;
          go = static_cast<int64_t>(slot) * a.decay_slot +
               static_cast<int64_t>(head) * 2 * W * kHeadDim +
               static_cast<int64_t>(dst) * W * kHeadDim +
               static_cast<int64_t>(s) * kHeadDim + col;
          bo = static_cast<int64_t>(slot) * a.inv_norm_slot +
               static_cast<int64_t>(head) * 2 * W +
               static_cast<int64_t>(dst) * W + s;
        }
        // Coalesced B2 & F2 stores!
        B2 rk_pair = {static_cast<BF>(__float_as_uint(k_raw[0]) >> 16),
                      static_cast<BF>(__float_as_uint(k_raw[1]) >> 16)};
        *reinterpret_cast<B2*>(a.rawk + rko) = rk_pair;
        *reinterpret_cast<F2*>(a.decay + go) = dec;
        if (wlane == 0) a.inv_norm[bo] = ks;
      }
    }
  }

  __syncthreads();

  // 6. Fold Deferred ReplaySSM accepted prefix (count > 0) and commit baseline state once!
  if constexpr (kHasReplay) {
#pragma unroll 1
    for (int p = 0; p < count; ++p) {
      const StepVec& z = old[p].step;
      const F4 prior = *reinterpret_cast<const F4*>(old[p].update + row_local);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[i].lo *= z.decay[lane];
        h[i].hi *= z.decay[lane + 16];
        h[i].add(z.key[lane], z.key[lane + 16], prior[i]);
      }
    }
    if constexpr (!kIsDecode) {
      if (count > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = (row_global + i) * 32 + lane;
          state_base[j] = h[i].lo;
          state_base[j + 16] = h[i].hi;
        }
      }
    }
  }

  // 7. Run kSteps Delta-Rule steps in registers!
#pragma unroll
  for (int p = 0; p < kSteps; ++p) {
    const StepVec& z = cur[p].step;
    F4 updates;
    B4 output;
    F4 vrow;
    if constexpr (kSteps <= 4) {
      vrow = *reinterpret_cast<const F4*>(cur[p].value + row_local);
    } else {
      const B4 bits = *reinterpret_cast<const B4*>(cur[p].value + row_local);
#pragma unroll
      for (int j = 0; j < 4; ++j) vrow[j] = bf_to_f32(bits[j]);
    }
#if defined(__gfx946__)
    if constexpr (kSteps >= 6) {
      // Single-row Algebraic Parallel-DPP Decoupling for deep MTP verify (S >= 6, stays <= 64 VGPR / 32W/CU!)
      const F4 dec_lo = z.decay[lane], dec_hi = z.decay[lane + 16];
      const F4 k_lo = z.key[lane], k_hi = z.key[lane + 16];
      const F4 q_lo = cur[p].query[lane], q_hi = cur[p].query[lane + 16];
      const float beta_p = betas[p];
      const float kq_p = kq_dots[p];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[i].lo *= dec_lo;
        h[i].hi *= dec_hi;
        float lk = dot4_fma(h[i].lo, k_lo), rk = dot4_fma(h[i].hi, k_hi);
        float lq = dot4_fma(h[i].lo, q_lo), rq = dot4_fma(h[i].hi, q_hi);
        asm("" : "+v"(lk), "+v"(rk), "+v"(lq), "+v"(rq));
        float dk = lk + rk, dq = lq + rq;
        dk += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk), 0x128, 15, 15, true));
        dq += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq), 0x128, 15, 15, true));
        dk += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk), 0x124, 15, 15, true));
        dq += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq), 0x124, 15, 15, true));
        dk += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk), 0x4e, 15, 15, true));
        dq += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq), 0x4e, 15, 15, true));
        dk += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk), 0xb1, 15, 15, true));
        dq += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq), 0xb1, 15, 15, true));
        const float u = (vrow[i] - dk) * beta_p;
        updates[i] = u;
        h[i].add(k_lo, k_hi, u);
        output[i] = f32_to_bf_rne(fmaf(u, kq_p, dq));
      }
    } else
#endif
    {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[i].lo *= z.decay[lane];
        h[i].hi *= z.decay[lane + 16];
        const float u =
            (vrow[i] - h[i].dot(z.key[lane], z.key[lane + 16])) * betas[p];
        updates[i] = u;
        h[i].add(z.key[lane], z.key[lane + 16], u);
        const float y = h[i].dot(cur[p].query[lane], cur[p].query[lane + 16]);
        output[i] = f32_to_bf_rne(y);
      }
    }
    if (lane == 0) {
      if constexpr (kHasReplay && !kIsDecode) {
        *reinterpret_cast<F4*>(a.update + uoff + p * kHeadDim + row_global) = updates;
      }
      *reinterpret_cast<B4*>(
          a.out + static_cast<int64_t>(n * kSteps + p) * a.out_stride_t +
          static_cast<int64_t>(head) * kHeadDim + row_global) = output;
    }
  }

  if constexpr (kIsDecode) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = (row_global + i) * 32 + lane;
      state_base[j] = h[i].lo;
      state_base[j + 16] = h[i].hi;
    }
    if (a.track_dst_slots != nullptr) {
      const int tslot = a.track_dst_slots[n];
      const bool valid_tslot =
          (a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) &&
          (tslot < a.slots) && (tslot != slot);
      if (valid_tslot) {
        F4* track_base = reinterpret_cast<F4*>(
            a.state + static_cast<int64_t>(tslot) * a.state_slot +
            static_cast<int64_t>(head) * kHeadDim * kHeadDim);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = (row_global + i) * 32 + lane;
          track_base[j] = h[i].lo;
          track_base[j + 16] = h[i].hi;
        }
      }
    }
  }
  return;
}

// Dynamic STEPS fallback (arbitrary STEPS in [1..16])
template <int kBV, bool kHasConv, bool kHasReplay, bool kIsDecode, bool kSafeGate>
__global__ __launch_bounds__(kBV * 4) void kda_decode_verify_dynamic_kernel(
    KdaDecodeVerifyArgs a) {
  constexpr int kThreads = kBV * 4;
  constexpr int kNumVTiles = kHeadDim / kBV;
  const int bid = blockIdx.x;
  const int v_tile = (kNumVTiles == 1) ? 0 : (bid % kNumVTiles);
  const int bh = (kNumVTiles == 1) ? bid : (bid / kNumVTiles);
  const int n = bh / a.heads;
  const int head = bh % a.heads;
  const int v_base = v_tile * kBV;

  const int tid = threadIdx.x;
  const int lane = tid & 15;
  const int row_local = (tid >> 4) * 4;
  const int row_global = v_base + row_local;
  const int steps = a.steps;

  const int slot = a.cache_ids ? a.cache_ids[n] : n;
  const int scratch_id = a.scratch_ids ? a.scratch_ids[n] : n;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.slots);
  const bool valid_scratch =
      (!a.write_conv_scratch) || (scratch_id >= 0 && scratch_id < a.scratch_rows);
  if (!valid_slot || !valid_scratch) {
    for (int i = tid; i < steps * kBV; i += kThreads) {
      const int t = i / kBV;
      const int d = v_base + (i - t * kBV);
      a.out[static_cast<int64_t>(n * steps + t) * a.out_stride_t +
            static_cast<int64_t>(head) * kHeadDim + d] = static_cast<BF>(0);
    }
    return;
  }

  StateRow h[4];
  F4* state_base = reinterpret_cast<F4*>(
      a.state + static_cast<int64_t>(slot) * a.state_slot +
      static_cast<int64_t>(head) * kHeadDim * kHeadDim);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = (row_global + i) * 32 + lane;
    h[i].lo = state_base[j];
    h[i].hi = state_base[j + 16];
  }

  __shared__ StepVec step_buf;
  __shared__ F4 q_buf[32];
  __shared__ float v_buf[kBV];
  __shared__ float beta_s;

  const int H = a.heads;
  const int wave = get_wave_id_uniform();
  const int wlane = tid & 63;
  const int col = wlane * 2;
  const int banks = a.banks;
  const int W = a.window;

  int count = 0, src = 0, dst = 0;
  int64_t uoff = 0;
  if constexpr (kHasReplay) {
    const int cursor = a.cursor[n];
    const int safe_cursor = cursor > 0 ? cursor : 0;
    const int raw_count = safe_cursor / (banks ? banks : 2);
    count = raw_count > W ? W : raw_count;
    src = banks ? (safe_cursor % banks + a.layer) % banks : (safe_cursor & 1);
    dst = banks ? (src + banks - 1) % banks : (1 - src);
    uoff = static_cast<int64_t>(slot) * a.update_slot +
           static_cast<int64_t>(head) * W * kHeadDim;
    for (int p = 0; p < count; ++p) {
      if (wave == 0) {
        int64_t rki, gi, bi;
        if (banks) {
          const int64_t sl = static_cast<int64_t>(src) * a.slots + slot;
          rki = sl * a.rawk_slot + static_cast<int64_t>(head) * W * kHeadDim + p * kHeadDim + col;
          gi = sl * a.decay_slot + static_cast<int64_t>(head) * W * kHeadDim + p * kHeadDim + col;
          bi = sl * a.inv_norm_slot + static_cast<int64_t>(head) * W + p;
        } else {
          rki = static_cast<int64_t>(slot) * a.rawk_slot + static_cast<int64_t>(head) * 2 * W * kHeadDim +
                static_cast<int64_t>(src) * W * kHeadDim + p * kHeadDim + col;
          gi = static_cast<int64_t>(slot) * a.decay_slot + static_cast<int64_t>(head) * 2 * W * kHeadDim +
               static_cast<int64_t>(src) * W * kHeadDim + p * kHeadDim + col;
          bi = static_cast<int64_t>(slot) * a.inv_norm_slot + static_cast<int64_t>(head) * 2 * W +
               static_cast<int64_t>(src) * W + p;
        }
        const float inv = a.inv_norm[bi];
        reinterpret_cast<F2*>(step_buf.key)[wlane] = {bf_to_f32(a.rawk[rki]) * inv, bf_to_f32(a.rawk[rki + 1]) * inv};
        reinterpret_cast<F2*>(step_buf.decay)[wlane] = {a.decay[gi], a.decay[gi + 1]};
      }
      if (tid < kBV) v_buf[tid] = a.update[uoff + p * kHeadDim + v_base + tid];
      __syncthreads();
      const F4 prior = *reinterpret_cast<const F4*>(v_buf + row_local);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h[i].lo *= step_buf.decay[lane];
        h[i].hi *= step_buf.decay[lane + 16];
        h[i].add(step_buf.key[lane], step_buf.key[lane + 16], prior[i]);
      }
      __syncthreads();
    }
    if constexpr (!kIsDecode) {
      if (count > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = (row_global + i) * 32 + lane;
          state_base[j] = h[i].lo;
          state_base[j + 16] = h[i].hi;
        }
      }
    }
  }

  const float a_exp = fast_expf_safe(a.log_a[head]);
  const F2 dtb = {a.dt_bias[head * kHeadDim + col], a.dt_bias[head * kHeadDim + col + 1]};

  for (int p = 0; p < steps; ++p) {
    const int64_t tok = static_cast<int64_t>(n * steps + p);
    for (int c_idx = tid; c_idx < 256 + kBV; c_idx += kThreads) {
      int cat = (c_idx < 128) ? 0 : (c_idx < 256 ? 1 : 2);
      int d = (cat == 0) ? c_idx : (cat == 1 ? c_idx - 128 : v_base + (c_idx - 256));
      float out_v;
      if constexpr (kHasConv) {
        const int gc = (cat * H + head) * kHeadDim + d;
        const BF* cb = a.conv_state + static_cast<int64_t>(slot) * a.conv_slot + gc;
        BF w_in[4];
        for (int k = 0; k < 4; ++k) {
          int rel = p - 3 + k;
          if (rel < 0) w_in[k] = cb[(3 + rel) * a.conv_win];
          else w_in[k] = a.qkv[static_cast<int64_t>(n * steps + rel) * a.qkv_stride + gc];
        }
        const F4 w = *reinterpret_cast<const F4*>(a.conv_weights + gc * 4);
        float acc = a.conv_bias ? a.conv_bias[gc] : 0.f;
        acc = fmaf(bf_to_f32(w_in[0]), w[0], fmaf(bf_to_f32(w_in[1]), w[1],
              fmaf(bf_to_f32(w_in[2]), w[2], fmaf(bf_to_f32(w_in[3]), w[3], acc))));
        if (a.silu_conv) acc = fast_silu(acc);
        out_v = bf_to_f32(f32_to_bf_rne(acc));
        if (a.write_conv_scratch && (cat == 2 || v_tile == 0)) {
          if (a.compact_conv_scratch) {
            BF* sp = a.conv_scratch + static_cast<int64_t>(scratch_id) * a.scratch_slot + gc;
            if (p == 0) {
              sp[0 * a.scratch_win] = w_in[1];
              sp[1 * a.scratch_win] = w_in[2];
              sp[2 * a.scratch_win] = w_in[3];
            } else {
              sp[static_cast<int64_t>(p + 2) * a.scratch_win] = w_in[3];
            }
          } else {
            BF* sp = a.conv_scratch + static_cast<int64_t>(scratch_id) * a.scratch_slot +
                     static_cast<int64_t>(p) * a.scratch_step + gc;
            sp[0 * a.scratch_win] = w_in[1];
            sp[1 * a.scratch_win] = w_in[2];
            sp[2 * a.scratch_win] = w_in[3];
          }
        }
      } else {
        BF raw;
        if (cat == 0) raw = a.q_in ? a.q_in[tok * a.q_stride_t + head * kHeadDim + d] : a.qkv[tok * a.qkv_stride + head * kHeadDim + d];
        else if (cat == 1) raw = a.k_in ? a.k_in[tok * a.k_stride_t + head * kHeadDim + d] : a.qkv[tok * a.qkv_stride + (H + head) * kHeadDim + d];
        else raw = a.v_in ? a.v_in[tok * a.v_stride_t + head * kHeadDim + d] : a.qkv[tok * a.qkv_stride + (2 * H + head) * kHeadDim + d];
        out_v = bf_to_f32(raw);
      }
      if (cat == 0) reinterpret_cast<float*>(q_buf)[d] = out_v;
      else if (cat == 1) reinterpret_cast<float*>(step_buf.key)[d] = out_v;
      else v_buf[d - v_base] = out_v;
    }
    __syncthreads();

    if (wave == 0) {
      const int64_t aoff = tok * a.sa + head * kHeadDim + col;
      const F2 xg = {bf_to_f32(a.a[aoff]) + dtb[0], bf_to_f32(a.a[aoff + 1]) + dtb[1]};
      const F2 dec = {
          fast_expf_safe(compute_log_decay<kSafeGate>(xg[0], a_exp, a.lower_bound)),
          fast_expf_safe(compute_log_decay<kSafeGate>(xg[1], a_exp, a.lower_bound))};
      const F2 qr = reinterpret_cast<const F2*>(q_buf)[wlane];
      const F2 kr = reinterpret_cast<const F2*>(step_buf.key)[wlane];
      const float ks = l2_inv_norm_f2(kr);
      const float qs = l2_inv_norm_f2(qr);
      reinterpret_cast<F2*>(step_buf.decay)[wlane] = dec;
      reinterpret_cast<F2*>(step_buf.key)[wlane] = kr * ks;
      reinterpret_cast<F2*>(q_buf)[wlane] = qr * (qs * a.q_scale);
      if (wlane == 0) beta_s = fast_sigmoid(bf_to_f32(a.b[tok * a.sb + head])) * a.beta_scale;
      if constexpr (kHasReplay && !kIsDecode) {
        if (v_tile == 0) {
          int64_t rko, go, bo;
          if (banks) {
            const int64_t sl = static_cast<int64_t>(dst) * a.slots + slot;
            rko = sl * a.rawk_slot + static_cast<int64_t>(head) * W * kHeadDim + p * kHeadDim + col;
            go = sl * a.decay_slot + static_cast<int64_t>(head) * W * kHeadDim + p * kHeadDim + col;
            bo = sl * a.inv_norm_slot + static_cast<int64_t>(head) * W + p;
          } else {
            rko = static_cast<int64_t>(slot) * a.rawk_slot + static_cast<int64_t>(head) * 2 * W * kHeadDim +
                  static_cast<int64_t>(dst) * W * kHeadDim + p * kHeadDim + col;
            go = static_cast<int64_t>(slot) * a.decay_slot + static_cast<int64_t>(head) * 2 * W * kHeadDim +
                 static_cast<int64_t>(dst) * W * kHeadDim + p * kHeadDim + col;
            bo = static_cast<int64_t>(slot) * a.inv_norm_slot + static_cast<int64_t>(head) * 2 * W +
                 static_cast<int64_t>(dst) * W + p;
          }
          B2 rk_pair = {static_cast<BF>(__float_as_uint(kr[0]) >> 16),
                        static_cast<BF>(__float_as_uint(kr[1]) >> 16)};
          *reinterpret_cast<B2*>(a.rawk + rko) = rk_pair;
          *reinterpret_cast<F2*>(a.decay + go) = dec;
          if (wlane == 0) a.inv_norm[bo] = ks;
        }
      }
    }
    __syncthreads();

    const F4 vrow = *reinterpret_cast<const F4*>(v_buf + row_local);
    F4 updates;
    B4 output;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[i].lo *= step_buf.decay[lane];
      h[i].hi *= step_buf.decay[lane + 16];
      const float u = (vrow[i] - h[i].dot(step_buf.key[lane], step_buf.key[lane + 16])) * beta_s;
      updates[i] = u;
      h[i].add(step_buf.key[lane], step_buf.key[lane + 16], u);
      const float y = h[i].dot(q_buf[lane], q_buf[lane + 16]);
      output[i] = f32_to_bf_rne(y);
    }
    if (lane == 0) {
      if constexpr (kHasReplay && !kIsDecode) {
        *reinterpret_cast<F4*>(a.update + uoff + p * kHeadDim + row_global) = updates;
      }
      *reinterpret_cast<B4*>(a.out + tok * a.out_stride_t +
                             static_cast<int64_t>(head) * kHeadDim + row_global) = output;
    }
    __syncthreads();
  }

  if constexpr (kIsDecode) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = (row_global + i) * 32 + lane;
      state_base[j] = h[i].lo;
      state_base[j + 16] = h[i].hi;
    }
    if (a.track_dst_slots != nullptr) {
      const int tslot = a.track_dst_slots[n];
      const bool valid_tslot =
          (a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) &&
          (tslot < a.slots) && (tslot != slot);
      if (valid_tslot) {
        F4* track_base = reinterpret_cast<F4*>(
            a.state + static_cast<int64_t>(tslot) * a.state_slot +
            static_cast<int64_t>(head) * kHeadDim * kHeadDim);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = (row_global + i) * 32 + lane;
          track_base[j] = h[i].lo;
          track_base[j + 16] = h[i].hi;
        }
      }
    }
  }
  return;
}

__device__ __forceinline__ float fast_exp2f_safe(float y) {
  if (y < -126.f) {
    if (y < -190.f) return 0.f;
    return __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(y + 64.f), -64);
  }
  return __builtin_amdgcn_exp2f(y);
}

// ============================================================================
// gfx938 WY-6 / WY-4 Streaming FP32 MMAC Speculative Verify Kernel
// - Replaces 6x sequential DPP-sum16 passes over 32 live state VGPRs (87 VGPR,
//   1 CTA/CU = 8 Waves/CU) with WY algebraic decoupling + 2-pass streaming
//   __builtin_hcu_mmac_f32_16x16x4f32 (256 threads = 4 waves/CTA, <=64 VGPR,
//   <=16 KB LDS -> 4 CTAs/CU = 16 Waves/CU = 4 Waves/SIMD!).
// - Supports both drop-in flush_threshold=1 (standard SGLang layout) and
//   optional lazy multi-step commit (flush_threshold > 1: zero state writeback
//   on non-flush steps by absorbing D_old into X_WQ + tiny M_old[p][2S]!).
// - Supports both drop-in 3*kSteps conv_scratch and compact (kSteps+2) strip.
// ============================================================================
template <int kSteps, int kPack, bool kHasConv, bool kHasReplay, bool kSafeGate>
__global__ __launch_bounds__(256, 4) void kda_decode_verify_wy_mmac_kernel(
    KdaDecodeVerifyArgs a) {
#if defined(__gfx938__)
  static_assert(kSteps == 4 || kSteps == 6, "WY-MMAC supports STEPS in {4, 6}");
  constexpr int kThreads = 256;
  constexpr int kWaves = 4;
  constexpr int kOutCols = 2 * kSteps;          // 12 (S=6) or 8 (S=4)
  constexpr int kAccRegs = (kOutCols + 3) / 4;  // 3 (S=6) or 2 (S=4)
  constexpr int kMaxCachedOld = 6;
  constexpr int kMaxLazyPending = 8;  // fits k_tilde[8][129] inside s_wave_lds[4][16][17] (1032 <= 1088 floats)

  const int bh = blockIdx.x;
  const int n = bh / a.heads;
  const int head = bh % a.heads;
  const int tid = threadIdx.x;
  const int wave = get_wave_id_uniform();
  const int wlane = tid & 63;
  const int col = wlane * 2;
  const int H = a.heads;

  const int slot = a.cache_ids ? a.cache_ids[n] : n;
  const int scratch_id = a.scratch_ids ? a.scratch_ids[n] : n;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.slots);
  const bool valid_scratch =
      (!a.write_conv_scratch) || (scratch_id >= 0 && scratch_id < a.scratch_rows);
  if (!valid_slot || !valid_scratch) {
    for (int i = tid; i < kSteps * kHeadDim; i += kThreads) {
      const int t = i / kHeadDim;
      const int d = i - t * kHeadDim;
      a.out[static_cast<int64_t>(n * kSteps + t) * a.out_stride_t +
            static_cast<int64_t>(head) * kHeadDim + d] = static_cast<BF>(0);
    }
    return;
  }

  // Persistent LDS (~2.35 KB for S=6 + Replay), explicitly aligned for B2/F4 vector ops!
  alignas(4)  __shared__ BF v_conv[kSteps][kHeadDim];
  alignas(4)  __shared__ float A_qk[kSteps][kSteps];
  alignas(4)  __shared__ float L_inv[kSteps][kSteps];
  alignas(4)  __shared__ float betas[kSteps];
  alignas(16) __shared__ float D_old[kHasReplay ? kHeadDim : 4];

  // Phase 1 staging (9,360 B) union-overlaid with Phase 2 MMAC buffers (10,496 B)
  union SharedOverlay {
    struct {
      float q_norm[kSteps][kHeadDim];
      float k_norm[kSteps][kHeadDim];
      float gamma[kSteps][kHeadDim];
      float A_kk[kSteps][kSteps];
    } p1;
    struct {
      float X_WQ[kHeadDim][kOutCols];
      float s_wave_lds[kWaves][16][17];
    } p2;
  };
  alignas(16) __shared__ SharedOverlay ov;

  // Replay overlay: k_old_tilde (3,072 B) vs lazy M_old (384 B)
  // Total LDS (S=6, Replay): <= 15,968 B <= 16,384 B (4 CTAs/CU)!
  union ReplayOverlay {
    float k_old_tilde[kMaxCachedOld][kHeadDim];
    float M_old[kMaxLazyPending][kOutCols];
  };
  alignas(16) __shared__ typename std::conditional<kHasReplay, ReplayOverlay, int>::type ro;

  int count = 0, src = 0, dst = 0;
  const int banks = a.banks;
  const int W = a.window;
  int64_t uoff = 0;
  bool should_commit_state = false;
  bool append_mode = false;
  if constexpr (kHasReplay) {
    const int cursor = a.cursor[n];
    const int safe_cursor = cursor > 0 ? cursor : 0;
    const int raw_count = safe_cursor / (banks ? banks : 2);
    count = raw_count > W ? W : raw_count;
    src = banks ? (safe_cursor % banks + a.layer) % banks : (safe_cursor & 1);
    dst = banks ? (src + banks - 1) % banks : (1 - src);
    uoff = static_cast<int64_t>(slot) * a.update_slot +
           static_cast<int64_t>(head) * W * kHeadDim;
    const int ft = (a.flush_threshold > 1) ? a.flush_threshold : 1;
    should_commit_state =
        (count > 0) &&
        ((count >= ft) || (count + kSteps > W) || (count > kMaxLazyPending));
    append_mode = (count > 0) && !should_commit_state;
  }

  const auto replay_offsets = [&](int bank, int step_idx, int k_off,
                                  int64_t& rki, int64_t& gi, int64_t& bi) {
    if (banks) {
      const int64_t sl = static_cast<int64_t>(bank) * a.slots + slot;
      rki = sl * a.rawk_slot + static_cast<int64_t>(head) * W * kHeadDim +
            static_cast<int64_t>(step_idx) * kHeadDim + k_off;
      gi = sl * a.decay_slot + static_cast<int64_t>(head) * W * kHeadDim +
           static_cast<int64_t>(step_idx) * kHeadDim + k_off;
      bi = sl * a.inv_norm_slot + static_cast<int64_t>(head) * W + step_idx;
    } else {
      rki = static_cast<int64_t>(slot) * a.rawk_slot +
            static_cast<int64_t>(head) * 2 * W * kHeadDim +
            static_cast<int64_t>(bank) * W * kHeadDim +
            static_cast<int64_t>(step_idx) * kHeadDim + k_off;
      gi = static_cast<int64_t>(slot) * a.decay_slot +
           static_cast<int64_t>(head) * 2 * W * kHeadDim +
           static_cast<int64_t>(bank) * W * kHeadDim +
           static_cast<int64_t>(step_idx) * kHeadDim + k_off;
      bi = static_cast<int64_t>(slot) * a.inv_norm_slot +
           static_cast<int64_t>(head) * 2 * W +
           static_cast<int64_t>(bank) * W + step_idx;
    }
  };

  // ==================== PHASE 1: Conv1D + L2Norm + WY Prep ====================
  {
    using Pack = BF __attribute__((ext_vector_type(kPack)));
    constexpr int kConvThreads = 384 / kPack;
    if constexpr (kHasConv) {
      for (int c_grp = tid; c_grp < kConvThreads; c_grp += kThreads) {
        const int c_idx = c_grp * kPack;
        int cat, d;
        if (c_idx < 128) {
          cat = 0;
          d = c_idx;
        } else if (c_idx < 256) {
          cat = 1;
          d = c_idx - 128;
        } else {
          cat = 2;
          d = c_idx - 256;
        }
        const int gc = (cat * H + head) * kHeadDim + d;
        BF* cb = a.conv_state + static_cast<int64_t>(slot) * a.conv_slot + gc;

        Pack inputs[kSteps + 3];
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          inputs[t] = *reinterpret_cast<const Pack*>(cb + t * a.conv_win);
        }
        F4 w[kPack];
        float bv[kPack];
#pragma unroll
        for (int j = 0; j < kPack; ++j) {
          w[j] = *reinterpret_cast<const F4*>(a.conv_weights + (gc + j) * 4);
          bv[j] = a.conv_bias ? a.conv_bias[gc + j] : 0.f;
        }
#pragma unroll
        for (int t = 0; t < kSteps; ++t) {
          inputs[t + 3] = *reinterpret_cast<const Pack*>(
              a.qkv + static_cast<int64_t>(n * kSteps + t) * a.qkv_stride + gc);
        }

#pragma unroll
        for (int t = 0; t < kSteps; ++t) {
          Pack y;
#pragma unroll
          for (int j = 0; j < kPack; ++j) {
            float v = bv[j];
            v = fmaf(bf_to_f32(inputs[t + 0][j]), w[j][0], v);
            v = fmaf(bf_to_f32(inputs[t + 1][j]), w[j][1], v);
            v = fmaf(bf_to_f32(inputs[t + 2][j]), w[j][2], v);
            v = fmaf(bf_to_f32(inputs[t + 3][j]), w[j][3], v);
            if (a.silu_conv) v = fast_silu(v);
            y[j] = f32_to_bf_rne(v);
          }
          if (cat == 0) {
#pragma unroll
            for (int j = 0; j < kPack; ++j) ov.p1.q_norm[t][d + j] = bf_to_f32(y[j]);
          } else if (cat == 1) {
#pragma unroll
            for (int j = 0; j < kPack; ++j) ov.p1.k_norm[t][d + j] = bf_to_f32(y[j]);
          } else {
            *reinterpret_cast<Pack*>(v_conv[t] + d) = y;
          }
        }

        if (a.write_conv_scratch) {
          if (a.compact_conv_scratch) {
            BF* p = a.conv_scratch +
                    static_cast<int64_t>(scratch_id) * a.scratch_slot + gc;
#pragma unroll
            for (int u = 0; u < kSteps + 2; ++u) {
              *reinterpret_cast<Pack*>(p + static_cast<int64_t>(u) * a.scratch_win) =
                  inputs[u + 1];
            }
          } else {
#pragma unroll
            for (int t = 0; t < kSteps; ++t) {
              BF* p = a.conv_scratch +
                      static_cast<int64_t>(scratch_id) * a.scratch_slot +
                      static_cast<int64_t>(t) * a.scratch_step + gc;
              *reinterpret_cast<Pack*>(p + 0 * a.scratch_win) = inputs[t + 1];
              *reinterpret_cast<Pack*>(p + 1 * a.scratch_win) = inputs[t + 2];
              *reinterpret_cast<Pack*>(p + 2 * a.scratch_win) = inputs[t + 3];
            }
          }
        }

        if (a.update_conv_state) {
#pragma unroll
          for (int t = 0; t < 3; ++t) {
            *reinterpret_cast<Pack*>(cb + t * a.conv_win) = inputs[kSteps + t];
          }
        }
      }
    } else {
      for (int t = 0; t < kSteps; ++t) {
        const int64_t tok = static_cast<int64_t>(n * kSteps + t);
        for (int c_idx = tid; c_idx < 384; c_idx += kThreads) {
          if (c_idx < 128) {
            const BF val = a.q_in ? a.q_in[tok * a.q_stride_t + head * kHeadDim + c_idx]
                                  : a.qkv[tok * a.qkv_stride + head * kHeadDim + c_idx];
            ov.p1.q_norm[t][c_idx] = bf_to_f32(val);
          } else if (c_idx < 256) {
            const int d = c_idx - 128;
            const BF val = a.k_in ? a.k_in[tok * a.k_stride_t + head * kHeadDim + d]
                                  : a.qkv[tok * a.qkv_stride + (H + head) * kHeadDim + d];
            ov.p1.k_norm[t][d] = bf_to_f32(val);
          } else {
            const int d = c_idx - 256;
            const BF val = a.v_in ? a.v_in[tok * a.v_stride_t + head * kHeadDim + d]
                                  : a.qkv[tok * a.qkv_stride + (2 * H + head) * kHeadDim + d];
            v_conv[t][d] = val;
          }
        }
      }
    }
    __syncthreads();
  }

  // 1b. L2Norm Q/K, compute log2 decay & write new Replay ring bank
  {
    const float a_exp = fast_expf_safe(a.log_a[head]);
    const F2 dtb = {a.dt_bias[head * kHeadDim + col],
                    a.dt_bias[head * kHeadDim + col + 1]};
    const int write_bank = append_mode ? src : dst;
    const int write_step_base = append_mode ? count : 0;

    for (int s = wave; s < kSteps; s += kWaves) {
      const int64_t tok = static_cast<int64_t>(n * kSteps + s);
      const int64_t aoff = tok * a.sa + head * kHeadDim + col;
      const F2 xg = {bf_to_f32(a.a[aoff]) + dtb[0],
                     bf_to_f32(a.a[aoff + 1]) + dtb[1]};
      const F2 g_log = {
          compute_log_decay<kSafeGate>(xg[0], a_exp, a.lower_bound),
          compute_log_decay<kSafeGate>(xg[1], a_exp, a.lower_bound)};
      ov.p1.gamma[s][col] = g_log[0] * kLog2E;
      ov.p1.gamma[s][col + 1] = g_log[1] * kLog2E;

      const F2 q_raw = {ov.p1.q_norm[s][col], ov.p1.q_norm[s][col + 1]};
      const F2 k_raw = {ov.p1.k_norm[s][col], ov.p1.k_norm[s][col + 1]};
      const float ks = l2_inv_norm_f2(k_raw);
      const float qs = l2_inv_norm_f2(q_raw);
      ov.p1.k_norm[s][col] = k_raw[0] * ks;
      ov.p1.k_norm[s][col + 1] = k_raw[1] * ks;
      ov.p1.q_norm[s][col] = q_raw[0] * (qs * a.q_scale);
      ov.p1.q_norm[s][col + 1] = q_raw[1] * (qs * a.q_scale);
      if (wlane == 0) {
        betas[s] = fast_sigmoid(bf_to_f32(a.b[tok * a.sb + head])) * a.beta_scale;
      }

      if constexpr (kHasReplay) {
        int64_t rko, go, bo;
        replay_offsets(write_bank, write_step_base + s, col, rko, go, bo);
        const B2 rk_pair = {static_cast<BF>(__float_as_uint(k_raw[0]) >> 16),
                            static_cast<BF>(__float_as_uint(k_raw[1]) >> 16)};
        const F2 dec = {fast_expf_safe(g_log[0]), fast_expf_safe(g_log[1])};
        *reinterpret_cast<B2*>(a.rawk + rko) = rk_pair;
        *reinterpret_cast<F2*>(a.decay + go) = dec;
        if (wlane == 0) a.inv_norm[bo] = ks;
      }
    }
    __syncthreads();

    // Cumulative log2 decay prefix sum across s = 0 .. kSteps-1
    if (tid < kHeadDim) {
      float acc_g = ov.p1.gamma[0][tid];
#pragma unroll
      for (int s = 1; s < kSteps; ++s) {
        acc_g += ov.p1.gamma[s][tid];
        ov.p1.gamma[s][tid] = acc_g;
      }
    }
    __syncthreads();

    // Parallel 4-wave A_qk[t][j] (j<=t) and A_kk[t][j] (j<t) dot products
    int pair_idx = 0;
#pragma unroll
    for (int t = 0; t < kSteps; ++t) {
#pragma unroll
      for (int j = 0; j <= t; ++j) {
        if ((pair_idx & 3) == wave) {
          const float kj0 = ov.p1.k_norm[j][col];
          const float kj1 = ov.p1.k_norm[j][col + 1];
          float e0 = 1.f, e1 = 1.f;
          if (j < t) {
            e0 = fast_exp2f_safe(ov.p1.gamma[t][col] - ov.p1.gamma[j][col]);
            e1 = fast_exp2f_safe(ov.p1.gamma[t][col + 1] - ov.p1.gamma[j][col + 1]);
          }
          const float ekj0 = e0 * kj0;
          const float ekj1 = e1 * kj1;
          const float qk = dpp_sum64(ov.p1.q_norm[t][col] * ekj0 +
                                     ov.p1.q_norm[t][col + 1] * ekj1);
          if (wlane == 0) A_qk[t][j] = qk;
          if (j < t) {
            const float kk = dpp_sum64(ov.p1.k_norm[t][col] * ekj0 +
                                       ov.p1.k_norm[t][col + 1] * ekj1);
            if (wlane == 0) ov.p1.A_kk[t][j] = betas[t] * kk;
          }
        }
        ++pair_idx;
      }
    }
    __syncthreads();

    // Forward substitution: invert unit-lower-triangular L = I + strict_lower(A_kk)
    if (tid == 0) {
#pragma unroll
      for (int t = 0; t < kSteps; ++t) {
        L_inv[t][t] = 1.0f;
#pragma unroll
        for (int j = 0; j < t; ++j) {
          float sum = 0.0f;
#pragma unroll
          for (int r = j; r < t; ++r) {
            sum = fmaf(ov.p1.A_kk[t][r], L_inv[r][j], sum);
          }
          L_inv[t][j] = -sum;
        }
      }
    }
    __syncthreads();
  }

  // 1c. Materialize X_WQ[128][2*kSteps] in registers, sync, then overwrite ov.p2.X_WQ!
  {
    const int k_idx = tid & 127;
    const bool is_q_half = (tid >= 128);
    float out_reg[kSteps];
    if (!is_q_half) {
      float k_dec[kSteps];
#pragma unroll
      for (int j = 0; j < kSteps; ++j) {
        k_dec[j] = betas[j] * fast_exp2f_safe(ov.p1.gamma[j][k_idx]) *
                   ov.p1.k_norm[j][k_idx];
      }
#pragma unroll
      for (int t = 0; t < kSteps; ++t) {
        float sum = k_dec[t];
#pragma unroll
        for (int j = 0; j < t; ++j) {
          sum = fmaf(L_inv[t][j], k_dec[j], sum);
        }
        out_reg[t] = sum;
      }
    } else {
#pragma unroll
      for (int t = 0; t < kSteps; ++t) {
        out_reg[t] = fast_exp2f_safe(ov.p1.gamma[t][k_idx]) *
                     ov.p1.q_norm[t][k_idx];
      }
    }
    __syncthreads();  // Hazard-free transition from ov.p1 -> ov.p2!

    const int col_base = is_q_half ? kSteps : 0;
#pragma unroll
    for (int t = 0; t < kSteps; ++t) {
      ov.p2.X_WQ[k_idx][col_base + t] = out_reg[t];
    }
    __syncthreads();
  }

  // 1d. Deferred ReplaySSM suffix decay prep (commit vs bank-conflict-free MMAC lazy append_mode!)
  if constexpr (kHasReplay) {
    if (count > 0) {
      // Reuse ov.p2.s_wave_lds (1,088 floats) as temporary kt_tmp[8][129] (1,032 floats) in append_mode
      float* kt_tmp = &ov.p2.s_wave_lds[0][0][0];
      if (wave == 0) {
        F2 suf = {1.0f, 1.0f};
#pragma unroll 1
        for (int p = count - 1; p >= 0; --p) {
          int64_t rki, gi, bi;
          replay_offsets(src, p, col, rki, gi, bi);
          const float inv = a.inv_norm[bi];
          const F2 k_old = {bf_to_f32(a.rawk[rki]) * inv,
                            bf_to_f32(a.rawk[rki + 1]) * inv};
          const F2 d_old = {a.decay[gi], a.decay[gi + 1]};
          const F2 kt = {k_old[0] * suf[0], k_old[1] * suf[1]};
          if (should_commit_state) {
            if (p < kMaxCachedOld) {
              ro.k_old_tilde[p][col] = kt[0];
              ro.k_old_tilde[p][col + 1] = kt[1];
            }
          } else {
            kt_tmp[p * 129 + col] = kt[0];
            kt_tmp[p * 129 + col + 1] = kt[1];
          }
          suf[0] *= d_old[0];
          suf[1] *= d_old[1];
        }
        D_old[col] = suf[0];
        D_old[col + 1] = suf[1];

        if (append_mode) {
          // 0-bank-conflict FP32 MMAC for M_old[count][kOutCols] = kt_tmp @ X_WQ (32 MMACs = ~0.14 us!)
          __builtin_amdgcn_wave_barrier();
          const int m = wlane & 15;
          const int g = wlane >> 4;
          F4 m_acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
          for (int ks = 0; ks < 32; ++ks) {
            const int k_idx = ks * 4 + g;
            const float a_val = (m < count) ? kt_tmp[m * 129 + k_idx] : 0.f;
            const float b_val = (m < kOutCols) ? ov.p2.X_WQ[k_idx][m] : 0.f;
            m_acc = __builtin_hcu_mmac_f32_16x16x4f32(a_val, b_val, m_acc);
          }
          if (m < count) {
#pragma unroll
            for (int i = 0; i < kAccRegs; ++i) {
              ro.M_old[m][i * 4 + g] = m_acc[i];
            }
          }
        }
      }
      __syncthreads();

      if (append_mode) {
        // Absorb D_old directly into X_WQ so Phase 2 reads raw S_init with ZERO state write!
        const int k_idx = tid & 127;
        const int col_base = (tid >= 128) ? kSteps : 0;
        const float d_k = D_old[k_idx];
#pragma unroll
        for (int t = 0; t < kSteps; ++t) {
          ov.p2.X_WQ[k_idx][col_base + t] *= d_k;
        }
        __syncthreads();
      }
    }
  }

  // ==================== PHASE 2: 2-Pass Streaming FP32 MMAC ====================
  {
    F4* state_base = reinterpret_cast<F4*>(
        a.state + static_cast<int64_t>(slot) * a.state_slot +
        static_cast<int64_t>(head) * kHeadDim * kHeadDim);
    const int r = wlane >> 2;      // 0..15 (HBM load V row)
    const int c_sub = wlane & 3;   // 0..3  (HBM load F4 K-col)
    const int m = wlane & 15;      // 0..15 (MMAC V row / X_WQ col)
    const int g = wlane >> 4;      // 0..3  (MMAC K-sub-lane)
    const int u_step_base = (kHasReplay && append_mode) ? count : 0;

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      const int v_wave_base = pass * 64 + wave * 16;
      const int v_load = v_wave_base + r;
      const int state_row_f4 = v_load * 32;
      F4 acc = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
      for (int kb = 0; kb < 8; ++kb) {
        const int k0 = kb * 16;
        const int k_f4 = kb * 4 + c_sub;
        const int k_col = k_f4 * 4;
        F4 s_val = state_base[state_row_f4 + k_f4];

        if constexpr (kHasReplay) {
          if (should_commit_state) {
            const F4 dv = *reinterpret_cast<const F4*>(D_old + k_col);
            s_val *= dv;
            const int n_cached = (count < kMaxCachedOld) ? count : kMaxCachedOld;
#pragma unroll 1
            for (int p = 0; p < n_cached; ++p) {
              const float up = a.update[uoff + static_cast<int64_t>(p) * kHeadDim + v_load];
              const F4 kv = *reinterpret_cast<const F4*>(ro.k_old_tilde[p] + k_col);
              s_val[0] = fmaf(up, kv[0], s_val[0]);
              s_val[1] = fmaf(up, kv[1], s_val[1]);
              s_val[2] = fmaf(up, kv[2], s_val[2]);
              s_val[3] = fmaf(up, kv[3], s_val[3]);
            }
            if (count > kMaxCachedOld) {
              F4 suf = {1.f, 1.f, 1.f, 1.f};
#pragma unroll 1
              for (int p = count - 1; p >= kMaxCachedOld; --p) {
                const float up = a.update[uoff + static_cast<int64_t>(p) * kHeadDim + v_load];
                int64_t rki, gi, bi;
                replay_offsets(src, p, k_col, rki, gi, bi);
                const float inv = a.inv_norm[bi];
                const B4 rk4 = *reinterpret_cast<const B4*>(a.rawk + rki);
                const F4 d4 = *reinterpret_cast<const F4*>(a.decay + gi);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const float kj = bf_to_f32(rk4[j]) * inv * suf[j];
                  s_val[j] = fmaf(up, kj, s_val[j]);
                  suf[j] *= d4[j];
                }
              }
            }
            state_base[state_row_f4 + k_f4] = s_val;
          }
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ov.p2.s_wave_lds[wave][r][c_sub * 4 + j] = s_val[j];
        }
        __builtin_amdgcn_wave_barrier();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const float a_val = ov.p2.s_wave_lds[wave][m][ks * 4 + g];
          const float b_val = (m < kOutCols) ? ov.p2.X_WQ[k0 + ks * 4 + g][m] : 0.f;
          acc = __builtin_hcu_mmac_f32_16x16x4f32(a_val, b_val, acc);
        }
        __builtin_amdgcn_wave_barrier();
      }

      // Wave-local scatter of C[16_V, 2*kSteps] into s_wave_lds
#pragma unroll
      for (int i = 0; i < kAccRegs; ++i) {
        ov.p2.s_wave_lds[wave][m][i * 4 + g] = acc[i];
      }
      __builtin_amdgcn_wave_barrier();

      // Coalesced epilogue across 16 contiguous V rows per wave (g == 0)
      if (g == 0) {
        const int v_global = v_wave_base + m;
        // Fold append_mode M_old in-place into s_wave_lds (1 global load per p instead of 12x!)
        if constexpr (kHasReplay) {
          if (append_mode) {
#pragma unroll 1
            for (int p = 0; p < count; ++p) {
              const float up = a.update[uoff + static_cast<int64_t>(p) * kHeadDim + v_global];
#pragma unroll
              for (int c = 0; c < kOutCols; ++c) {
                ov.p2.s_wave_lds[wave][m][c] =
                    fmaf(up, ro.M_old[p][c], ov.p2.s_wave_lds[wave][m][c]);
              }
            }
          }
        }
        float bv_v[kSteps];
#pragma unroll
        for (int t = 0; t < kSteps; ++t) {
          bv_v[t] = betas[t] * bf_to_f32(v_conv[t][v_global]);
        }
        float u_vec[kSteps];
#pragma unroll
        for (int t = 0; t < kSteps; ++t) {
          float u0 = bv_v[t];
#pragma unroll
          for (int j = 0; j < t; ++j) {
            u0 = fmaf(L_inv[t][j], bv_v[j], u0);
          }
          const float ut = u0 - ov.p2.s_wave_lds[wave][m][t];
          u_vec[t] = ut;
          if constexpr (kHasReplay) {
            a.update[uoff + static_cast<int64_t>(u_step_base + t) * kHeadDim + v_global] = ut;
          }
        }
#pragma unroll
        for (int t = 0; t < kSteps; ++t) {
          float cq = ov.p2.s_wave_lds[wave][m][kSteps + t];
#pragma unroll
          for (int j = 0; j <= t; ++j) {
            cq = fmaf(A_qk[t][j], u_vec[j], cq);
          }
          a.out[static_cast<int64_t>(n * kSteps + t) * a.out_stride_t +
                static_cast<int64_t>(head) * kHeadDim + v_global] = f32_to_bf_rne(cq);
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
#else
  (void)a;
#endif
  return;
}

template <int kSteps, int kPack>
hipError_t dispatch_wy_modes(const KdaDecodeVerifyArgs& args, bool has_conv,
                             bool has_replay, hipStream_t stream) {
  const int grid_x = args.batch_size * args.heads;
  const int mode = (has_conv ? 1 : 0) | (has_replay ? 2 : 0) |
                   (args.safe_gate ? 4 : 0);
  switch (mode) {
    case 0: kda_decode_verify_wy_mmac_kernel<kSteps, kPack, false, false, false><<<grid_x, 256, 0, stream>>>(args); break;
    case 1: kda_decode_verify_wy_mmac_kernel<kSteps, kPack, true,  false, false><<<grid_x, 256, 0, stream>>>(args); break;
    case 2: kda_decode_verify_wy_mmac_kernel<kSteps, kPack, false, true,  false><<<grid_x, 256, 0, stream>>>(args); break;
    case 3: kda_decode_verify_wy_mmac_kernel<kSteps, kPack, true,  true,  false><<<grid_x, 256, 0, stream>>>(args); break;
    case 4: kda_decode_verify_wy_mmac_kernel<kSteps, kPack, false, false, true ><<<grid_x, 256, 0, stream>>>(args); break;
    case 5: kda_decode_verify_wy_mmac_kernel<kSteps, kPack, true,  false, true ><<<grid_x, 256, 0, stream>>>(args); break;
    case 6: kda_decode_verify_wy_mmac_kernel<kSteps, kPack, false, true,  true ><<<grid_x, 256, 0, stream>>>(args); break;
    case 7: kda_decode_verify_wy_mmac_kernel<kSteps, kPack, true,  true,  true ><<<grid_x, 256, 0, stream>>>(args); break;
    default: return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

template <int kBV, int kPack, bool kHasConv, bool kHasReplay, bool kIsDecode, bool kSafeGate>
hipError_t dispatch_steps(const KdaDecodeVerifyArgs& args, int grid_x, bool pin_die0, hipStream_t stream) {
  constexpr int kThreads = kBV * 4;
#if defined(LIGHTOP_HAS_MULTIDIE)
  if (pin_die0) {
    hipLaunchMultiDieConfig cfg{};
    cfg.blockMode.mode = hipDispatchBlockMode;
    cfg.blockMode.dieMask = hipDie0;
    cfg.blockMode.numMcmBlockX = 1;
    cfg.blockMode.numMcmBlockY = 1;
    KdaDecodeVerifyArgs a_mut = args;
    void* kargs[] = {&a_mut};
    const void* fn = nullptr;
    if constexpr (kIsDecode) {
      fn = (args.steps == 1)
               ? (const void*)kda_decode_verify_kernel<1, kBV, kPack, kHasConv, kHasReplay, true, kSafeGate>
               : (const void*)kda_decode_verify_dynamic_kernel<kBV, kHasConv, kHasReplay, true, kSafeGate>;
    } else {
      switch (args.steps) {
        case 1: fn = (const void*)kda_decode_verify_kernel<1, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate>; break;
        case 2: fn = (const void*)kda_decode_verify_kernel<2, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate>; break;
        case 3: fn = (const void*)kda_decode_verify_kernel<3, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate>; break;
        case 4: fn = (const void*)kda_decode_verify_kernel<4, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate>; break;
        case 6: fn = (const void*)kda_decode_verify_kernel<6, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate>; break;
        case 8: fn = (const void*)kda_decode_verify_kernel<8, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate>; break;
        default: fn = (const void*)kda_decode_verify_dynamic_kernel<kBV, kHasConv, kHasReplay, false, kSafeGate>; break;
      }
    }
    return hipLaunchKernelMultiDie(fn, dim3(grid_x, 1, 1), dim3(kThreads, 1, 1), kargs, 0, stream, &cfg);
  }
#endif
  (void)pin_die0;
  if constexpr (kIsDecode) {
    if (args.steps == 1) {
      kda_decode_verify_kernel<1, kBV, kPack, kHasConv, kHasReplay, true, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args);
    } else {
      kda_decode_verify_dynamic_kernel<kBV, kHasConv, kHasReplay, true, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args);
    }
    return hipGetLastError();
  } else {
    switch (args.steps) {
      case 1: kda_decode_verify_kernel<1, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args); break;
      case 2: kda_decode_verify_kernel<2, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args); break;
      case 3: kda_decode_verify_kernel<3, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args); break;
      case 4: kda_decode_verify_kernel<4, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args); break;
      case 6: kda_decode_verify_kernel<6, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args); break;
      case 8: kda_decode_verify_kernel<8, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args); break;
      default: kda_decode_verify_dynamic_kernel<kBV, kHasConv, kHasReplay, false, kSafeGate><<<grid_x, kThreads, 0, stream>>>(args); break;
    }
    return hipGetLastError();
  }
}

template <int kBV, int kPack>
hipError_t dispatch_modes(const KdaDecodeVerifyArgs& args, bool has_conv,
                          bool has_replay, bool is_decode, bool pin_die0, hipStream_t stream) {
  const int grid_x = args.batch_size * args.heads * (kHeadDim / kBV);
  const int mode = (has_conv ? 1 : 0) | (has_replay ? 2 : 0) |
                   (is_decode ? 4 : 0) | (args.safe_gate ? 8 : 0);
  switch (mode) {
    case 0:  return dispatch_steps<kBV, kPack, false, false, false, false>(args, grid_x, pin_die0, stream);
    case 1:  return dispatch_steps<kBV, kPack, true,  false, false, false>(args, grid_x, pin_die0, stream);
    case 2:  return dispatch_steps<kBV, kPack, false, true,  false, false>(args, grid_x, pin_die0, stream);
    case 3:  return dispatch_steps<kBV, kPack, true,  true,  false, false>(args, grid_x, pin_die0, stream);
    case 4:  return dispatch_steps<kBV, kPack, false, false, true,  false>(args, grid_x, pin_die0, stream);
    case 5:  return dispatch_steps<kBV, kPack, true,  false, true,  false>(args, grid_x, pin_die0, stream);
    case 6:  return dispatch_steps<kBV, kPack, false, true,  true,  false>(args, grid_x, pin_die0, stream);
    case 7:  return dispatch_steps<kBV, kPack, true,  true,  true,  false>(args, grid_x, pin_die0, stream);
    case 8:  return dispatch_steps<kBV, kPack, false, false, false, true >(args, grid_x, pin_die0, stream);
    case 9:  return dispatch_steps<kBV, kPack, true,  false, false, true >(args, grid_x, pin_die0, stream);
    case 10: return dispatch_steps<kBV, kPack, false, true,  false, true >(args, grid_x, pin_die0, stream);
    case 11: return dispatch_steps<kBV, kPack, true,  true,  false, true >(args, grid_x, pin_die0, stream);
    case 12: return dispatch_steps<kBV, kPack, false, false, true,  true >(args, grid_x, pin_die0, stream);
    case 13: return dispatch_steps<kBV, kPack, true,  false, true,  true >(args, grid_x, pin_die0, stream);
    case 14: return dispatch_steps<kBV, kPack, false, true,  true,  true >(args, grid_x, pin_die0, stream);
    case 15: return dispatch_steps<kBV, kPack, true,  true,  true,  true >(args, grid_x, pin_die0, stream);
    default: return hipErrorInvalidValue;
  }
}

}  // namespace

hipError_t launch_kda_decode_verify(const KdaDecodeVerifyArgs& args,
                                    bool has_conv, bool has_replay,
                                    bool is_decode, int forced_bv,
                                    int num_cus, hipStream_t stream) {
  if (args.batch_size <= 0 || args.steps <= 0 || args.heads <= 0)
    return hipSuccess;

  const bool is946 = is_device_gfx946();
  const int effective_cus = (num_cus > 0) ? num_cus : get_device_cu_count();
  const int bh = args.batch_size * args.heads;
  int bv = forced_bv;
  if (bv != 32 && bv != 64 && bv != 128) {
    if (is946) {
      bv = (bh < 8) ? 64 : 128;
    } else if (has_conv && args.update_conv_state) {
      // On gfx938, BV=128 single-kernel beats BV=64 + conv_commit even at B=1, H=24
      bv = 128;
    } else {
      bv = (bh * 8 < effective_cus) ? 64 : 128;
    }
  }
  const bool pin_die0 = is946 && (bv == 128) && (is_decode ? (bh <= 16) : (bh <= 32));

  const bool can_pack2 =
      (!has_conv) ||
      ((args.qkv_stride % 2 == 0) && (args.conv_slot % 2 == 0) &&
       (args.conv_win % 2 == 0) &&
       (!args.write_conv_scratch ||
        (args.scratch_slot % 2 == 0 && args.scratch_win % 2 == 0 &&
         (args.compact_conv_scratch || args.scratch_step % 2 == 0))));

  const bool valid_replay_cfg =
      (!has_replay) || ((args.banks == 0 || args.banks >= 2) && (args.window >= args.steps));
  const bool use_wy = (!is_decode) && args.use_wy_mmac && valid_replay_cfg &&
                      (args.steps == 4 || args.steps == 6) &&
                      is_device_gfx938() && (bv == 128);
  if (has_replay && args.flush_threshold > 1 && !use_wy) {
    return hipErrorInvalidValue;
  }

  if (use_wy) {
    if (args.steps == 6) {
      return can_pack2 ? dispatch_wy_modes<6, 2>(args, has_conv, has_replay, stream)
                       : dispatch_wy_modes<6, 1>(args, has_conv, has_replay, stream);
    } else {
      return can_pack2 ? dispatch_wy_modes<4, 2>(args, has_conv, has_replay, stream)
                       : dispatch_wy_modes<4, 1>(args, has_conv, has_replay, stream);
    }
  }

  const bool dynamic_steps = is_decode
      ? (args.steps != 1)
      : !(args.steps == 1 || args.steps == 2 || args.steps == 3 ||
          args.steps == 4 || args.steps == 6 || args.steps == 8);

  hipError_t err;
  if (bv == 128) {
    err = can_pack2 ? dispatch_modes<128, 2>(args, has_conv, has_replay, is_decode, pin_die0, stream)
                    : dispatch_modes<128, 1>(args, has_conv, has_replay, is_decode, pin_die0, stream);
  } else if (bv == 64) {
    err = dispatch_modes<64, 1>(args, has_conv, has_replay, is_decode, false, stream);
  } else {
    err = dispatch_modes<32, 1>(args, has_conv, has_replay, is_decode, false, stream);
  }
  if (err != hipSuccess) return err;

  if (has_conv && args.update_conv_state && args.conv_state != nullptr) {
    if (dynamic_steps) {
      err = launch_kda_conv_state_commit_fixed(
          args.qkv, args.conv_state, args.cache_ids, args.qkv_stride,
          args.conv_slot, args.conv_win, 3 * args.heads * kHeadDim,
          args.batch_size, args.steps, args.slots, args.skip_zero_slot, stream);
    } else if (bv < kHeadDim) {
      err = launch_kda_conv_state_commit_fixed(
          args.qkv, args.conv_state, args.cache_ids, args.qkv_stride,
          args.conv_slot, args.conv_win, 2 * args.heads * kHeadDim,
          args.batch_size, args.steps, args.slots, args.skip_zero_slot, stream);
    }
  }
  return err;
}

}  // namespace kda
}  // namespace lightop
