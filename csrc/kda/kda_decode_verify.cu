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
  __device__ __forceinline__ void add_pk(F4 k, F4 l, float u) {
    const F4 uv = {u, u, u, u};
    lo = lo + k * uv;
    hi = hi + l * uv;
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
[[maybe_unused]] __device__ __forceinline__ void sched_barrier_946() {
#if defined(__gfx946__) && defined(__has_builtin)
#if __has_builtin(__builtin_hcu_sched_barrier)
  __builtin_hcu_sched_barrier(0);
#endif
#endif
  return;
}

// Packed FP32 8-element dot product: compiles cleanly to 1x v_pk_mul_f32 + 3x v_pk_fma_f32 + 1x v_add_f32
// (2x FP32 throughput on gfx946: 39.32 TF vs 19.66 TF scalar!).
[[maybe_unused]] __device__ __forceinline__ float dot8_pk_f32(
    const F4& a_lo, const F4& a_hi, const F4& b_lo, const F4& b_hi) {
  const F2 a0 = {a_lo[0], a_lo[1]}, a1 = {a_lo[2], a_lo[3]};
  const F2 a2 = {a_hi[0], a_hi[1]}, a3 = {a_hi[2], a_hi[3]};
  const F2 b0 = {b_lo[0], b_lo[1]}, b1 = {b_lo[2], b_lo[3]};
  const F2 b2 = {b_hi[0], b_hi[1]}, b3 = {b_hi[2], b_hi[3]};
  F2 acc = a0 * b0;
  acc = acc + a1 * b1;
  acc = acc + a2 * b2;
  acc = acc + a3 * b3;
  return acc[0] + acc[1];
}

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
    if (count > kMaxWindow) count = kMaxWindow;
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
  // On gfx946: 2-V-Row 2-Pass (16 state VGPRs instead of 32 -> VGPR <= 64 -> Occ=8 -> 4 CTAs/CU = exact 1.000 wave for BH=384!)
#if defined(__gfx946__)
  constexpr bool kDecode2Pass946 = (kSteps == 1) && kIsDecode && (!kHasReplay);
  constexpr bool kVerify1Pass946 = (kSteps >= 2) && (kBV == 128 || kBV == 64);
#else
  constexpr bool kDecode2Pass946 = false;
  constexpr bool kVerify1Pass946 = false;
#endif
  constexpr int kHRegs = kDecode2Pass946 ? 2 : 4;
  StateRow h[kHRegs];
  F4* state_base = reinterpret_cast<F4*>(
      a.state + static_cast<int64_t>(slot) * a.state_slot +
      static_cast<int64_t>(head) * kHeadDim * kHeadDim);
#pragma unroll
  for (int i = 0; i < kHRegs; ++i) {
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
    if (wlane == 0) {
      betas[s] = fast_sigmoid(bf_to_f32(beta_in)) * a.beta_scale;
    }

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
    if (count > 0) {
#pragma unroll 1
      for (int p = 0; p < count; ++p) {
        const StepVec& z = old[p].step;
        if constexpr (kVerify1Pass946) {
          {
            const F4 dec_lo = z.decay[lane], dec_hi = z.decay[lane + 16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              h[i].lo *= dec_lo;
              h[i].hi *= dec_hi;
            }
          }
          sched_barrier_946();
          {
            const F4 k_lo = z.key[lane], k_hi = z.key[lane + 16];
            const F4 prior = *reinterpret_cast<const F4*>(old[p].update + row_local);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              h[i].add_pk(k_lo, k_hi, prior[i]);
            }
          }
        } else {
          const F4 prior = *reinterpret_cast<const F4*>(old[p].update + row_local);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            h[i].lo *= z.decay[lane];
            h[i].hi *= z.decay[lane + 16];
            h[i].add(z.key[lane], z.key[lane + 16], prior[i]);
          }
        }
      }
      if constexpr (!kIsDecode) {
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
  if constexpr (kVerify1Pass946) {
    static_assert(kHeadDim == 128 && (kBV % 4) == 0,
                  "kVerify1Pass946 requires kHeadDim == 128 and kBV % 4 == 0");
    // gfx946 1-Pass 4-V-Row Packed-F2 Verify (only 2 barriers, 1x LDS reads, non-overlapping dec->k->q
    // keeps VGPR <= 64 -> Occ=8 [4 CTAs/CU = 384 CTAs 1-wave for B=16 H=24], zero pass=1 stall):
#pragma unroll 1
    for (int p = 0; p < kSteps; ++p) {
      const StepVec& z = cur[p].step;
      {
        const F4 dec_lo = z.decay[lane], dec_hi = z.decay[lane + 16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[i].lo *= dec_lo;
          h[i].hi *= dec_hi;
        }
      }
      sched_barrier_946();
      {
        const F4 k_lo = z.key[lane], k_hi = z.key[lane + 16];
        float dk0 = dot8_pk_f32(h[0].lo, h[0].hi, k_lo, k_hi);
        float dk1 = dot8_pk_f32(h[1].lo, h[1].hi, k_lo, k_hi);
        float dk2 = dot8_pk_f32(h[2].lo, h[2].hi, k_lo, k_hi);
        float dk3 = dot8_pk_f32(h[3].lo, h[3].hi, k_lo, k_hi);

        // 4-way lockstep 16-lane DPP (zero stall)
        dk0 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk0), 0x128, 15, 15, true));
        dk1 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk1), 0x128, 15, 15, true));
        dk2 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk2), 0x128, 15, 15, true));
        dk3 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk3), 0x128, 15, 15, true));

        dk0 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk0), 0x124, 15, 15, true));
        dk1 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk1), 0x124, 15, 15, true));
        dk2 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk2), 0x124, 15, 15, true));
        dk3 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk3), 0x124, 15, 15, true));

        dk0 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk0), 0x4e, 15, 15, true));
        dk1 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk1), 0x4e, 15, 15, true));
        dk2 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk2), 0x4e, 15, 15, true));
        dk3 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk3), 0x4e, 15, 15, true));

        dk0 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk0), 0xb1, 15, 15, true));
        dk1 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk1), 0xb1, 15, 15, true));
        dk2 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk2), 0xb1, 15, 15, true));
        dk3 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dk3), 0xb1, 15, 15, true));

        F4 vrow;
        if constexpr (kSteps <= 4) {
          vrow = *reinterpret_cast<const F4*>(cur[p].value + row_local);
        } else {
          const B4 bits = *reinterpret_cast<const B4*>(cur[p].value + row_local);
          vrow = {bf_to_f32(bits[0]), bf_to_f32(bits[1]),
                  bf_to_f32(bits[2]), bf_to_f32(bits[3])};
        }
        const float beta_p = betas[p];
        const float u0 = (vrow[0] - dk0) * beta_p;
        const float u1 = (vrow[1] - dk1) * beta_p;
        const float u2 = (vrow[2] - dk2) * beta_p;
        const float u3 = (vrow[3] - dk3) * beta_p;
        h[0].add_pk(k_lo, k_hi, u0);
        h[1].add_pk(k_lo, k_hi, u1);
        h[2].add_pk(k_lo, k_hi, u2);
        h[3].add_pk(k_lo, k_hi, u3);
        if (lane == 0) {
          if constexpr (kHasReplay && !kIsDecode) {
            *reinterpret_cast<F4*>(a.update + uoff + p * kHeadDim + row_global) =
                {u0, u1, u2, u3};
          }
        }
      }
      sched_barrier_946();
      {
        const F4 q_lo = cur[p].query[lane], q_hi = cur[p].query[lane + 16];
        float dq0 = dot8_pk_f32(h[0].lo, h[0].hi, q_lo, q_hi);
        float dq1 = dot8_pk_f32(h[1].lo, h[1].hi, q_lo, q_hi);
        float dq2 = dot8_pk_f32(h[2].lo, h[2].hi, q_lo, q_hi);
        float dq3 = dot8_pk_f32(h[3].lo, h[3].hi, q_lo, q_hi);

        // 4-way lockstep 16-lane DPP (zero stall)
        dq0 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq0), 0x128, 15, 15, true));
        dq1 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq1), 0x128, 15, 15, true));
        dq2 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq2), 0x128, 15, 15, true));
        dq3 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq3), 0x128, 15, 15, true));

        dq0 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq0), 0x124, 15, 15, true));
        dq1 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq1), 0x124, 15, 15, true));
        dq2 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq2), 0x124, 15, 15, true));
        dq3 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq3), 0x124, 15, 15, true));

        dq0 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq0), 0x4e, 15, 15, true));
        dq1 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq1), 0x4e, 15, 15, true));
        dq2 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq2), 0x4e, 15, 15, true));
        dq3 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq3), 0x4e, 15, 15, true));

        dq0 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq0), 0xb1, 15, 15, true));
        dq1 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq1), 0xb1, 15, 15, true));
        dq2 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq2), 0xb1, 15, 15, true));
        dq3 += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(dq3), 0xb1, 15, 15, true));

        if (lane == 0) {
          const B2 o01 = pk_bf16x2(dq0, dq1);
          const B2 o23 = pk_bf16x2(dq2, dq3);
          *reinterpret_cast<B4*>(
              a.out + static_cast<int64_t>(n * kSteps + p) * a.out_stride_t +
              static_cast<int64_t>(head) * kHeadDim + row_global) =
              {o01[0], o01[1], o23[0], o23[1]};
        }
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
  } else if constexpr (kDecode2Pass946) {
    // gfx946 S=1 Decode 2-V-Row 2-Pass: Pass 0 already prefetched into h[0..1] before Barrier 1.
    // Keeps VGPR <= 64 -> Occ=8 (32W/CU = 4 CTAs/CU -> exact 1.000 wave for B=16 H=24 [BH=384]).
    const StepVec& z = cur[0].step;
    const F4 dec_lo = z.decay[lane], dec_hi = z.decay[lane + 16];
    const F4 k_lo = z.key[lane], k_hi = z.key[lane + 16];
    const F4 q_lo = cur[0].query[lane], q_hi = cur[0].query[lane + 16];
    const float beta0 = betas[0];
    const F4 vrow = *reinterpret_cast<const F4*>(cur[0].value + row_local);
    F4* track_base = nullptr;
    if (a.track_dst_slots != nullptr) {
      const int tslot = a.track_dst_slots[n];
      const bool valid_tslot =
          (a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) &&
          (tslot < a.slots) && (tslot != slot);
      if (valid_tslot) {
        track_base = reinterpret_cast<F4*>(
            a.state + static_cast<int64_t>(tslot) * a.state_slot +
            static_cast<int64_t>(head) * kHeadDim * kHeadDim);
      }
    }
    B4 output;
    // Pass 0: rows 0..1 (already in h[0..1])
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      h[i].lo *= dec_lo;
      h[i].hi *= dec_hi;
      const float u = (vrow[i] - h[i].dot(k_lo, k_hi)) * beta0;
      h[i].add(k_lo, k_hi, u);
      output[i] = f32_to_bf_rne(h[i].dot(q_lo, q_hi));
      const int j = (row_global + i) * 32 + lane;
      state_base[j] = h[i].lo;
      state_base[j + 16] = h[i].hi;
      if (track_base != nullptr) {
        track_base[j] = h[i].lo;
        track_base[j + 16] = h[i].hi;
      }
    }
    // Pass 1: rows 2..3 (load -> update -> store)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = (row_global + 2 + i) * 32 + lane;
      h[i].lo = state_base[j];
      h[i].hi = state_base[j + 16];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      h[i].lo *= dec_lo;
      h[i].hi *= dec_hi;
      const float u = (vrow[2 + i] - h[i].dot(k_lo, k_hi)) * beta0;
      h[i].add(k_lo, k_hi, u);
      output[2 + i] = f32_to_bf_rne(h[i].dot(q_lo, q_hi));
      const int j = (row_global + 2 + i) * 32 + lane;
      state_base[j] = h[i].lo;
      state_base[j + 16] = h[i].hi;
      if (track_base != nullptr) {
        track_base[j] = h[i].lo;
        track_base[j + 16] = h[i].hi;
      }
    }
    if (lane == 0) {
      *reinterpret_cast<B4*>(
          a.out + static_cast<int64_t>(n) * a.out_stride_t +
          static_cast<int64_t>(head) * kHeadDim + row_global) = output;
    }
  } else {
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

#if defined(__gfx946__)
using GlobalU8C_946  = const uint8_t __attribute__((address_space(1))) *;
using GlobalU8_946   = uint8_t       __attribute__((address_space(1))) *;
using GlobalF4CP_946 = const F4      __attribute__((address_space(1))) *;
using GlobalF4P_946  = F4            __attribute__((address_space(1))) *;
using GlobalF2CP_946 = const F2      __attribute__((address_space(1))) *;
using GlobalF2P_946  = F2            __attribute__((address_space(1))) *;
using GlobalB2CP_946 = const B2      __attribute__((address_space(1))) *;
using GlobalB2P_946  = B2            __attribute__((address_space(1))) *;
using GlobalF32P_946 = float         __attribute__((address_space(1))) *;
using GlobalBFP_946  = BF            __attribute__((address_space(1))) *;

__device__ __forceinline__ GlobalU8C_946 pin_sptr_c_946(GlobalU8C_946 p) {
  asm("" : "+s"(p));
  return p;
}
__device__ __forceinline__ GlobalU8_946 pin_sptr_946(GlobalU8_946 p) {
  asm("" : "+s"(p));
  return p;
}
__device__ __forceinline__ GlobalU8C_946 as_gptr_c_946(const void* p) {
  uint64_t b = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
  uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(b));
  uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(b >> 32));
  return pin_sptr_c_946(
      (GlobalU8C_946)(uintptr_t)((uint64_t(hi) << 32) | uint64_t(lo)));
}
__device__ __forceinline__ GlobalU8_946 as_gptr_946(void* p) {
  uint64_t b = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
  uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(b));
  uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(b >> 32));
  return pin_sptr_946(
      (GlobalU8_946)(uintptr_t)((uint64_t(hi) << 32) | uint64_t(lo)));
}

template <int kImm = 0>
__device__ __forceinline__ F4 gload_f4_946(GlobalU8C_946 base, uint32_t boff) {
  return *reinterpret_cast<GlobalF4CP_946>((base + boff) + kImm);
}
template <int kImm = 0>
__device__ __forceinline__ F4 gload_f4_nt_946(GlobalU8C_946 base, uint32_t boff) {
  return __builtin_nontemporal_load(
      reinterpret_cast<GlobalF4CP_946>((base + boff) + kImm));
}
template <int kImm = 0>
__device__ __forceinline__ void gstore_f4_nt_946(GlobalU8_946 base, uint32_t boff, F4 val) {
  __builtin_nontemporal_store(
      val, reinterpret_cast<GlobalF4P_946>((base + boff) + kImm));
}
template <int kImm = 0>
__device__ __forceinline__ F2 gload_f2_946(GlobalU8C_946 base, uint32_t boff) {
  return *reinterpret_cast<GlobalF2CP_946>((base + boff) + kImm);
}
template <int kImm = 0>
__device__ __forceinline__ void gstore_f2_nt_946(GlobalU8_946 base, uint32_t boff, F2 val) {
  __builtin_nontemporal_store(
      val, reinterpret_cast<GlobalF2P_946>((base + boff) + kImm));
}
template <int kImm = 0>
__device__ __forceinline__ B2 gload_b2_946(GlobalU8C_946 base, uint32_t boff) {
  return *reinterpret_cast<GlobalB2CP_946>((base + boff) + kImm);
}
template <int kImm = 0>
__device__ __forceinline__ void gstore_b2_nt_946(GlobalU8_946 base, uint32_t boff, B2 val) {
  __builtin_nontemporal_store(
      val, reinterpret_cast<GlobalB2P_946>((base + boff) + kImm));
}
template <int kImm = 0>
__device__ __forceinline__ void gstore_f32_nt_946(GlobalU8_946 base, uint32_t boff, float val) {
  __builtin_nontemporal_store(
      val, reinterpret_cast<GlobalF32P_946>((base + boff) + kImm));
}
template <int kImm = 0>
__device__ __forceinline__ void gstore_bf_nt_946(GlobalU8_946 base, uint32_t boff, BF val) {
  __builtin_nontemporal_store(
      val, reinterpret_cast<GlobalBFP_946>((base + boff) + kImm));
}

__device__ __forceinline__ F4 mmac_bf16_lit1_946(B4s a, B4s b, F4 c) {
  return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, true, false);
}
__device__ __forceinline__ float fast_sigmoid_1rcp_946(float x) {
  return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-kLog2E * x));
}
__device__ __forceinline__ F2 fast_silu_f2_946(F2 x) {
  F2 nx = x * F2{-kLog2E, -kLog2E};
  F2 ex = {__builtin_amdgcn_exp2f(nx[0]), __builtin_amdgcn_exp2f(nx[1])};
  F2 dn = ex + F2{1.f, 1.f};
  F2 rc = {__builtin_amdgcn_rcpf(dn[0]), __builtin_amdgcn_rcpf(dn[1])};
  return x * rc;
}
template <bool kSafeGate>
__device__ __forceinline__ F2 compute_decay_f2_946(F2 x, float a_exp, float lower_bound) {
  if constexpr (kSafeGate) {
    F2 nx = x * F2{-kLog2E * a_exp, -kLog2E * a_exp};
    F2 ex = {__builtin_amdgcn_exp2f(nx[0]), __builtin_amdgcn_exp2f(nx[1])};
    F2 dn = ex + F2{1.f, 1.f};
    F2 rc = {__builtin_amdgcn_rcpf(dn[0]), __builtin_amdgcn_rcpf(dn[1])};
    F2 lg = rc * F2{lower_bound * kLog2E, lower_bound * kLog2E};
    return F2{__builtin_amdgcn_exp2f(lg[0]), __builtin_amdgcn_exp2f(lg[1])};
  } else {
    return F2{fast_expf_safe(-a_exp * softplus_f32(x[0])),
              fast_expf_safe(-a_exp * softplus_f32(x[1]))};
  }
}
__device__ __forceinline__ void dpp_sum64_pair_946(float& a, float& b) {
  a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0x118, 15, 15, true));
  b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0x118, 15, 15, true));
  a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0x114, 15, 15, true));
  b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0x114, 15, 15, true));
  a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0x112, 15, 15, true));
  b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0x112, 15, 15, true));
  a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0x111, 15, 15, true));
  b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0x111, 15, 15, true));
  a += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(a), 0x142, 10, 15, true));
  b += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(b), 0x142, 10, 15, true));
  a += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a), 0x143, 15, 15, true));
  b += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(b), 0x143, 15, 15, true));
  a = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(a), 63));
  b = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(b), 63));
}

// gfx946 High-Bandwidth WY-MMAC Speculative Verify Shared Memory Layout (<= 32,512 B -> 4 CTA/CU!)
template <int kSteps>
struct alignas(256) VerifySmemWY946 {
  union {
    struct {
      float cur_q[kSteps][128];   // S=4: 2,048 | S=6: 3,072 | S=8: 4,096 B
      float cur_k[kSteps][128];   // S=4: 2,048 | S=6: 3,072 | S=8: 4,096 B
      float cur_dec[kSteps][128]; // S=4: 2,048 | S=6: 3,072 | S=8: 4,096 B
      float old_u[8][128];        // 4,096 B
      float k_rep[8][128];        // 4,096 B
      float old_dec[8][128];      // 4,096 B (non-aliased with k_dec_bf)
      float g_rep[128];           //   512 B -> max 25,088 B
    } p1;
    U2 st_bf_stage[8][16][16];    // 16,384 B (8 waves x 2 KB/wave, 0-BC XOR-swizzled)
  } u;

  U2    k_dec_bf[8][32];          // 2,048 B (n=0..7 packed, n=8..15 masked 0)
  U2    q_dec_bf[8][32];          // 2,048 B
  BF    cur_v[8][128];            // 2,048 B
  B4s   inv_bf[64];               //   512 B (aliases float L_raw[8][8] in [0..255])
  B4s   mqk_bf[64];               //   512 B (aliases float Mqk_raw[8][8] in [0..255])
  float betas[8];                 //    32 B
};
static_assert(sizeof(VerifySmemWY946<4>) <= 32768, "VerifySmemWY946<4> must fit 32 KB");
static_assert(sizeof(VerifySmemWY946<6>) <= 32768, "VerifySmemWY946<6> must fit 32 KB");
static_assert(sizeof(VerifySmemWY946<8>) <= 32768, "VerifySmemWY946<8> must fit 32 KB");
#endif

// gfx946 High-Occupancy WY-MMAC Speculative Verify Kernel (S in {4, 6, 8}, BV=128, 4 CTA/CU):
//   - Fused Conv1D + In-Register L2Norm(Q/K) on waves 0..2 overlapped with Gate + Replay loads + S_0 on waves 3..7
//   - Parallel Backward Walk (interleaved dual DPP) + Replay Suffix between Barrier 1 & 2
//   - Exact-FP32 1-Loop Suffix-Fused Replay + immediate 256B NT S_mid writeback overlapped with Wave 0 INV / Wave 1 Mqk
//   - 2-Pass 0-BC BF16 Transpose -> 18 branchless lit=1 BF16 MMACs (P_k, U, O) + full NT streaming writes
template <int kSteps, bool kSafeGate, bool kHasBias, int kMaxW = 8>
__global__ __launch_bounds__(512, 4)
#if defined(__gfx946__)
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void kda_decode_verify_wy946_kernel(KdaDecodeVerifyArgs a_val) {
#if defined(__gfx946__)
  static_assert(kSteps == 4 || kSteps == 6 || kSteps == 8, "kSteps must be 4, 6, or 8");
  (void)a_val;
  // Read by-value kernarg struct on demand from AMDGPU hardware kernarg segment (addrspace 4)
  // via a pinned SGPR base pointer: zero static buffer / hipMalloc, 100% HIP Graph safe, and
  // keeps TotalSGPRs <= 64 (vs 92 when SROA-hoisted) so all 4 CTA/CU stay resident!
  const KdaDecodeVerifyArgs __attribute__((address_space(4)))* ap =
      reinterpret_cast<const KdaDecodeVerifyArgs __attribute__((address_space(4)))*>(
          reinterpret_cast<uintptr_t>(__builtin_amdgcn_kernarg_segment_ptr()));
  asm("" : "+s"(ap));

  const int bh    = blockIdx.x;
  const int H     = ap->heads;
  const int n     = bh / H;
  const int head  = bh % H;
  const int wid   = __builtin_amdgcn_readfirstlane(__builtin_hcu_get_wave_id());
  const int wlane = static_cast<int>(threadIdx.x) & 63;
  const int tid   = wid * 64 + wlane;
  const int col   = wlane * 2;

  const int slot       = ap->cache_ids   ? ap->cache_ids[n]   : n;
  const int scratch_id = ap->scratch_ids ? ap->scratch_ids[n] : n;
  const bool valid_slot    = (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < ap->slots);
  const bool valid_scratch = (!ap->write_conv_scratch) || (scratch_id >= 0 && scratch_id < ap->scratch_rows);
  if (!valid_slot || !valid_scratch) {
    for (int i = tid; i < kSteps * kHeadDim; i += 512) {
      const int t = i >> 7, d = i & 127;
      ap->out[static_cast<int64_t>(n * kSteps + t) * ap->out_stride_t +
              static_cast<int64_t>(head) * kHeadDim + d] = static_cast<BF>(0);
    }
    return;
  }

  __shared__ VerifySmemWY946<kSteps> sm;

  const int lane16 = wlane & 15;
  const int sub_r  = wlane >> 4;
  const int v0     = wid * 16;
  const int r_loc  = sub_r * 4;
  const int r_glob = v0 + r_loc;
  GlobalU8_946 st_wbase = as_gptr_946(
      ap->state + static_cast<int64_t>(slot) * ap->state_slot +
      static_cast<int64_t>(head) * kHeadDim * kHeadDim + v0 * kHeadDim);
  const uint32_t st_boff = static_cast<uint32_t>(r_loc * 512 + lane16 * 16);

  const int banks = ap->banks;
  const int W     = ap->window;
  const int cursor = ap->cursor ? ap->cursor[n] : 0;
  const int safe_cursor = cursor > 0 ? cursor : 0;
  const int raw_count = safe_cursor / (banks ? banks : 2);
  int count = raw_count > W ? W : raw_count;
  if (count > kMaxW) count = kMaxW;
  const int src = banks ? (safe_cursor % banks + ap->layer) % banks : (safe_cursor & 1);
  const int dst = banks ? (src + banks - 1) % banks : (1 - src);

  auto load_s0_lo = [&](F4 (&lo)[4]) {
    lo[0] = gload_f4_nt_946<0   >(st_wbase, st_boff);
    lo[1] = gload_f4_nt_946<512 >(st_wbase, st_boff);
    lo[2] = gload_f4_nt_946<1024>(st_wbase, st_boff);
    lo[3] = gload_f4_nt_946<1536>(st_wbase, st_boff);
  };
  auto load_s0_hi = [&](F4 (&hi)[4]) {
    hi[0] = gload_f4_nt_946<256 >(st_wbase, st_boff);
    hi[1] = gload_f4_nt_946<768 >(st_wbase, st_boff);
    hi[2] = gload_f4_nt_946<1280>(st_wbase, st_boff);
    hi[3] = gload_f4_nt_946<1792>(st_wbase, st_boff);
  };

  F4 h_lo[4], h_hi[4];

  if (wid >= kSteps) {
    reinterpret_cast<B2*>(sm.cur_v[wid])[wlane] = B2{0, 0};
    if (wlane == 0) sm.betas[wid] = 0.f;
  }

  if (wid >= 3) {
    const int s0 = wid - 3;
    const int s1 = wid + 2;
    const float a_exp = fast_expf_safe(ap->log_a[head]);
    const F2 dtb = gload_f2_946<0>(as_gptr_c_946(ap->dt_bias + head * kHeadDim), static_cast<uint32_t>(col * 4));

    B2 a0_raw{0, 0}, a1_raw{0, 0};
    BF b0_raw = 0, b1_raw = 0;
    if (s0 < kSteps) {
      const int64_t tok0 = static_cast<int64_t>(n * kSteps + s0);
      a0_raw = gload_b2_946<0>(as_gptr_c_946(ap->a + tok0 * ap->sa + head * kHeadDim), static_cast<uint32_t>(col * 2));
      if (wlane == 0) b0_raw = ap->b[tok0 * ap->sb + head];
    }
    if constexpr (kSteps > 5) {
      if (s1 < kSteps) {
        const int64_t tok1 = static_cast<int64_t>(n * kSteps + s1);
        a1_raw = gload_b2_946<0>(as_gptr_c_946(ap->a + tok1 * ap->sa + head * kHeadDim), static_cast<uint32_t>(col * 2));
        if (wlane == 0) b1_raw = ap->b[tok1 * ap->sb + head];
      }
    }

    auto calc_rep_offs = [&](int r, int64_t& uoff, int64_t& rki, int64_t& dci, int64_t& ini) {
      uoff = static_cast<int64_t>(slot) * ap->update_slot + static_cast<int64_t>(head) * W * kHeadDim + r * kHeadDim;
      const int64_t sl = static_cast<int64_t>(src) * ap->slots + slot;
      rki = banks ? (sl * ap->rawk_slot + static_cast<int64_t>(head) * W * kHeadDim + r * kHeadDim)
                  : (static_cast<int64_t>(slot) * ap->rawk_slot + static_cast<int64_t>(head) * 2 * W * kHeadDim + static_cast<int64_t>(src) * W * kHeadDim + r * kHeadDim);
      dci = banks ? (sl * ap->decay_slot + static_cast<int64_t>(head) * W * kHeadDim + r * kHeadDim)
                  : (static_cast<int64_t>(slot) * ap->decay_slot + static_cast<int64_t>(head) * 2 * W * kHeadDim + static_cast<int64_t>(src) * W * kHeadDim + r * kHeadDim);
      ini = banks ? (sl * ap->inv_norm_slot + static_cast<int64_t>(head) * W + r)
                  : (static_cast<int64_t>(slot) * ap->inv_norm_slot + static_cast<int64_t>(head) * 2 * W + static_cast<int64_t>(src) * W + r);
    };

    F2 r0_upd{0, 0}, r0_dec{0, 0}, r1_upd{0, 0}, r1_dec{0, 0};
    B2 r0_rk{0, 0}, r1_rk{0, 0};
    float r0_inv = 0.f, r1_inv = 0.f;
    if (s0 < count) {
      int64_t uoff, rki, dci, ini;
      calc_rep_offs(s0, uoff, rki, dci, ini);
      r0_upd = gload_f2_946<0>(as_gptr_c_946(ap->update + uoff), static_cast<uint32_t>(col * 4));
      r0_rk  = gload_b2_946<0>(as_gptr_c_946(ap->rawk   + rki ), static_cast<uint32_t>(col * 2));
      r0_dec = gload_f2_946<0>(as_gptr_c_946(ap->decay  + dci ), static_cast<uint32_t>(col * 4));
      r0_inv = ap->inv_norm[ini];
    }
    if (s1 < count) {
      int64_t uoff, rki, dci, ini;
      calc_rep_offs(s1, uoff, rki, dci, ini);
      r1_upd = gload_f2_946<0>(as_gptr_c_946(ap->update + uoff), static_cast<uint32_t>(col * 4));
      r1_rk  = gload_b2_946<0>(as_gptr_c_946(ap->rawk   + rki ), static_cast<uint32_t>(col * 2));
      r1_dec = gload_f2_946<0>(as_gptr_c_946(ap->decay  + dci ), static_cast<uint32_t>(col * 4));
      r1_inv = ap->inv_norm[ini];
    }

    load_s0_lo(h_lo);
    load_s0_hi(h_hi);
    sched_barrier_946();

    auto finish_gate = [&](int s, B2 a_raw, BF b_raw) {
      const F2 xg = {bf_to_f32(a_raw[0]) + dtb[0], bf_to_f32(a_raw[1]) + dtb[1]};
      const F2 dec = compute_decay_f2_946<kSafeGate>(xg, a_exp, ap->lower_bound);
      reinterpret_cast<F2*>(sm.u.p1.cur_dec[s])[wlane] = dec;
      if (wlane == 0) sm.betas[s] = fast_sigmoid_1rcp_946(bf_to_f32(b_raw)) * ap->beta_scale;
      const int64_t go = banks
          ? ((static_cast<int64_t>(dst) * ap->slots + slot) * ap->decay_slot + static_cast<int64_t>(head) * W * kHeadDim + static_cast<int64_t>(s) * kHeadDim)
          : (static_cast<int64_t>(slot) * ap->decay_slot + static_cast<int64_t>(head) * 2 * W * kHeadDim + static_cast<int64_t>(dst) * W * kHeadDim + static_cast<int64_t>(s) * kHeadDim);
      gstore_f2_nt_946<0>(as_gptr_946(ap->decay + go), static_cast<uint32_t>(col * 4), dec);
    };
    if (s0 < kSteps) finish_gate(s0, a0_raw, b0_raw);
    if constexpr (kSteps > 5) {
      if (s1 < kSteps) finish_gate(s1, a1_raw, b1_raw);
    }
    if (s0 < count) {
      reinterpret_cast<F2*>(sm.u.p1.old_u[s0])[wlane]   = r0_upd;
      reinterpret_cast<F2*>(sm.u.p1.k_rep[s0])[wlane]   = {bf_to_f32(r0_rk[0]) * r0_inv, bf_to_f32(r0_rk[1]) * r0_inv};
      reinterpret_cast<F2*>(sm.u.p1.old_dec[s0])[wlane] = r0_dec;
    }
    if (s1 < count) {
      reinterpret_cast<F2*>(sm.u.p1.old_u[s1])[wlane]   = r1_upd;
      reinterpret_cast<F2*>(sm.u.p1.k_rep[s1])[wlane]   = {bf_to_f32(r1_rk[0]) * r1_inv, bf_to_f32(r1_rk[1]) * r1_inv};
      reinterpret_cast<F2*>(sm.u.p1.old_dec[s1])[wlane] = r1_dec;
    }
  } else {
    const int cat = wid;
    const int d   = col;
    const int gc  = (cat * H + head) * kHeadDim;
    const uint32_t d_b2 = static_cast<uint32_t>(d * 2);

    GlobalU8_946 cs_base = as_gptr_946(ap->conv_state + static_cast<int64_t>(slot) * ap->conv_slot + gc);
    const int64_t cs_win_b = ap->conv_win * 2;
    B2 inputs[kSteps + 3];
    inputs[0] = gload_b2_946<0>(pin_sptr_c_946(cs_base + 0 * cs_win_b), d_b2);
    inputs[1] = gload_b2_946<0>(pin_sptr_c_946(cs_base + 1 * cs_win_b), d_b2);
    inputs[2] = gload_b2_946<0>(pin_sptr_c_946(cs_base + 2 * cs_win_b), d_b2);

    GlobalU8C_946 qkv_base = as_gptr_c_946(ap->qkv + static_cast<int64_t>(n * kSteps) * ap->qkv_stride + gc);
    const int64_t qkv_st_b = ap->qkv_stride * 2;
#pragma unroll
    for (int t = 0; t < kSteps; ++t) {
      inputs[t + 3] = gload_b2_946<0>(pin_sptr_c_946(qkv_base + t * qkv_st_b), d_b2);
    }

    GlobalU8C_946 cw_base = as_gptr_c_946(ap->conv_weights + static_cast<int64_t>(gc) * 4);
    const uint32_t cw_boff = static_cast<uint32_t>(d * 16);
    const F4 w0 = gload_f4_946<0>(cw_base, cw_boff);
    const F4 w1 = gload_f4_946<16>(cw_base, cw_boff);
    F2 cb2{0.f, 0.f};
    if constexpr (kHasBias) {
      cb2 = gload_f2_946<0>(as_gptr_c_946(ap->conv_bias + gc), static_cast<uint32_t>(d * 4));
    }

    load_s0_lo(h_lo);
    sched_barrier_946();

    GlobalU8_946 scr_base = ap->write_conv_scratch
        ? as_gptr_946(ap->conv_scratch + static_cast<int64_t>(scratch_id) * ap->scratch_slot + gc)
        : GlobalU8_946(nullptr);
    const int64_t scr_step_b = ap->scratch_step * 2;
    const int64_t scr_win_b  = ap->scratch_win * 2;

    const int64_t dst_sl = static_cast<int64_t>(dst) * ap->slots + slot;
    const int64_t rk_base = banks
        ? (dst_sl * ap->rawk_slot + static_cast<int64_t>(head) * W * kHeadDim)
        : (static_cast<int64_t>(slot) * ap->rawk_slot + static_cast<int64_t>(head) * 2 * W * kHeadDim + static_cast<int64_t>(dst) * W * kHeadDim);
    const int64_t in_base = banks
        ? (dst_sl * ap->inv_norm_slot + static_cast<int64_t>(head) * W)
        : (static_cast<int64_t>(slot) * ap->inv_norm_slot + static_cast<int64_t>(head) * 2 * W + static_cast<int64_t>(dst) * W);

#pragma unroll
    for (int t = 0; t < kSteps; ++t) {
      float y0 = fmaf(bf_to_f32(inputs[t + 0][0]), w0[0], fmaf(bf_to_f32(inputs[t + 1][0]), w0[1],
                 fmaf(bf_to_f32(inputs[t + 2][0]), w0[2], bf_to_f32(inputs[t + 3][0]) * w0[3])));
      float y1 = fmaf(bf_to_f32(inputs[t + 0][1]), w1[0], fmaf(bf_to_f32(inputs[t + 1][1]), w1[1],
                 fmaf(bf_to_f32(inputs[t + 2][1]), w1[2], bf_to_f32(inputs[t + 3][1]) * w1[3])));
      if constexpr (kHasBias) { y0 += cb2[0]; y1 += cb2[1]; }
      F2 y = {y0, y1};
      if (ap->silu_conv) y = fast_silu_f2_946(y);
      B2 yb = {f32_to_bf_rne(y[0]), f32_to_bf_rne(y[1])};
      if (cat == 0) {
        F2 q_raw = {bf_to_f32(yb[0]), bf_to_f32(yb[1])};
        const float qs = l2_inv_norm_f2(q_raw);
        reinterpret_cast<F2*>(sm.u.p1.cur_q[t])[wlane] = q_raw * (qs * ap->q_scale);
      } else if (cat == 1) {
        F2 k_raw = {bf_to_f32(yb[0]), bf_to_f32(yb[1])};
        const float ks = l2_inv_norm_f2(k_raw);
        reinterpret_cast<F2*>(sm.u.p1.cur_k[t])[wlane] = k_raw * ks;
        gstore_b2_nt_946<0>(as_gptr_946(ap->rawk + rk_base + static_cast<int64_t>(t) * kHeadDim), d_b2, yb);
        if (wlane == 0) ap->inv_norm[in_base + t] = ks;
      } else {
        reinterpret_cast<B2*>(sm.cur_v[t])[wlane] = yb;
      }
      if (ap->write_conv_scratch) {
        GlobalU8_946 sp = scr_base + t * scr_step_b;
        gstore_b2_nt_946<0>(pin_sptr_946(sp + 0 * scr_win_b), d_b2, inputs[t + 1]);
        gstore_b2_nt_946<0>(pin_sptr_946(sp + 1 * scr_win_b), d_b2, inputs[t + 2]);
        gstore_b2_nt_946<0>(pin_sptr_946(sp + 2 * scr_win_b), d_b2, inputs[t + 3]);
      }
    }
    if (ap->update_conv_state) {
      gstore_b2_nt_946<0>(pin_sptr_946(cs_base + 0 * cs_win_b), d_b2, inputs[kSteps + 0]);
      gstore_b2_nt_946<0>(pin_sptr_946(cs_base + 1 * cs_win_b), d_b2, inputs[kSteps + 1]);
      gstore_b2_nt_946<0>(pin_sptr_946(cs_base + 2 * cs_win_b), d_b2, inputs[kSteps + 2]);
    }
    load_s0_hi(h_hi);
  }
  __syncthreads();  // Barrier 1

  const int kt_d = wlane >> 3;
  const int g_d  = (wlane >> 1) & 3;
  const int h_d  = wlane & 1;

  float* L_raw   = reinterpret_cast<float*>(sm.inv_bf);
  float* Mqk_raw = reinterpret_cast<float*>(sm.mqk_bf);
  if (wid < kSteps) {
    const int t = wid;
    const F2 kt_v = reinterpret_cast<const F2*>(sm.u.p1.cur_k[t])[wlane];
    const F2 qt_v = reinterpret_cast<const F2*>(sm.u.p1.cur_q[t])[wlane];
    const float beta_t = sm.betas[t];
    F2 suf = {1.0f, 1.0f};
    {
      const float dqk = dpp_sum64(qt_v[0] * kt_v[0] + qt_v[1] * kt_v[1]);
      if (wlane == 0) Mqk_raw[t * 8 + t] = dqk;
    }
    for (int s = t - 1; s >= 0; --s) {
      suf *= reinterpret_cast<const F2*>(sm.u.p1.cur_dec[s + 1])[wlane];
      const F2 ks = reinterpret_cast<const F2*>(sm.u.p1.cur_k[s])[wlane] * suf;
      float dqk = qt_v[0] * ks[0] + qt_v[1] * ks[1];
      float dkk = kt_v[0] * ks[0] + kt_v[1] * ks[1];
      dpp_sum64_pair_946(dqk, dkk);
      if (wlane == 0) {
        Mqk_raw[t * 8 + s] = dqk;
        L_raw[t * 8 + s]   = beta_t * dkk;
      }
    }
    const F2 pref = suf * reinterpret_cast<const F2*>(sm.u.p1.cur_dec[0])[wlane];
    const F2 kd = kt_v * pref;
    const F2 qd = qt_v * pref;
    sm.k_dec_bf[kt_d][g_d * 8 + t][h_d] = pk_bf16_u32(kd[0], kd[1]);
    sm.q_dec_bf[kt_d][g_d * 8 + t][h_d] = pk_bf16_u32(qd[0], qd[1]);
    if (wlane == 0) {
      for (int s = t + 1; s < 8; ++s) { Mqk_raw[t * 8 + s] = 0.0f; L_raw[t * 8 + s] = 0.0f; }
    }
  } else {
    sm.k_dec_bf[kt_d][g_d * 8 + wid][h_d] = 0u;
    sm.q_dec_bf[kt_d][g_d * 8 + wid][h_d] = 0u;
    if (wid == 7) {
      const int r = wlane >> 3, c = wlane & 7;
      if (r >= kSteps) { L_raw[r * 8 + c] = 0.f; Mqk_raw[r * 8 + c] = 0.f; }
    }
  }

  constexpr int kSufWid = (kSteps < 8) ? 7 : 0;
  if (wid == kSufWid && count > 0) {
    F2 suf = {1.f, 1.f};
    for (int r = count - 1; r >= 0; --r) {
      const F2 kr = reinterpret_cast<const F2*>(sm.u.p1.k_rep[r])[wlane] * suf;
      reinterpret_cast<F2*>(sm.u.p1.k_rep[r])[wlane] = kr;
      suf *= reinterpret_cast<const F2*>(sm.u.p1.old_dec[r])[wlane];
    }
    reinterpret_cast<F2*>(sm.u.p1.g_rep)[wlane] = suf;
  }
  __syncthreads();  // Barrier 2

  if (count > 0) {
    const F4 g_lo = *reinterpret_cast<const F4*>(sm.u.p1.g_rep + lane16 * 4);
    const F4 g_hi = *reinterpret_cast<const F4*>(sm.u.p1.g_rep + 64 + lane16 * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h_lo[i] *= g_lo;
      h_hi[i] *= g_hi;
    }
#pragma unroll 1
    for (int r = 0; r < count; ++r) {
      const F4 kr_lo = *reinterpret_cast<const F4*>(sm.u.p1.k_rep[r] + lane16 * 4);
      const F4 kr_hi = *reinterpret_cast<const F4*>(sm.u.p1.k_rep[r] + 64 + lane16 * 4);
      const F4 u4    = *reinterpret_cast<const F4*>(sm.u.p1.old_u[r] + r_glob);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const F4 ui = {u4[i], u4[i], u4[i], u4[i]};
        h_lo[i] = h_lo[i] + kr_lo * ui;
        h_hi[i] = h_hi[i] + kr_hi * ui;
      }
    }
    gstore_f4_nt_946<0   >(st_wbase, st_boff, h_lo[0]); gstore_f4_nt_946<256 >(st_wbase, st_boff, h_hi[0]);
    gstore_f4_nt_946<512 >(st_wbase, st_boff, h_lo[1]); gstore_f4_nt_946<768 >(st_wbase, st_boff, h_hi[1]);
    gstore_f4_nt_946<1024>(st_wbase, st_boff, h_lo[2]); gstore_f4_nt_946<1280>(st_wbase, st_boff, h_hi[2]);
    gstore_f4_nt_946<1536>(st_wbase, st_boff, h_lo[3]); gstore_f4_nt_946<1792>(st_wbase, st_boff, h_hi[3]);
  }

  U2 bf_lo[4], bf_hi[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    bf_lo[i] = __builtin_bit_cast(U2, f4_to_b4s(h_lo[i]));
    bf_hi[i] = __builtin_bit_cast(U2, f4_to_b4s(h_hi[i]));
  }

  if (wid == 0) {
    float col_inv[kSteps];
    if (wlane < kSteps) {
      const int c = wlane;
#pragma unroll
      for (int r = 0; r < kSteps; ++r) col_inv[r] = (r == c) ? 1.0f : 0.0f;
#pragma unroll
      for (int r = 1; r < kSteps; ++r) {
        if (r > c) {
          float acc = 0.0f;
#pragma unroll
          for (int k = 0; k < r; ++k) {
            if (k >= c) acc = fmaf(L_raw[r * 8 + k], col_inv[k], acc);
          }
          col_inv[r] = -acc;
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
    if (wlane < kSteps) {
#pragma unroll
      for (int r = 0; r < kSteps; ++r) L_raw[r * 8 + wlane] = col_inv[r];
    }
    __builtin_amdgcn_wave_barrier();
    const int m0 = wlane & 15, g0 = wlane >> 4;
    F4 iv = {0.f, 0.f, 0.f, 0.f};
    if (m0 < kSteps && g0 < 2) iv = *reinterpret_cast<const F4*>(L_raw + m0 * 8 + g0 * 4);
    __builtin_amdgcn_wave_barrier();
    sm.inv_bf[wlane] = f4_to_b4s(iv);
  } else if (wid == 1) {
    const int m1 = wlane & 15, g1 = wlane >> 4;
    F4 mv = {0.f, 0.f, 0.f, 0.f};
    if (m1 < kSteps && g1 < 2) mv = *reinterpret_cast<const F4*>(Mqk_raw + m1 * 8 + g1 * 4);
    __builtin_amdgcn_wave_barrier();
    sm.mqk_bf[wlane] = f4_to_b4s(mv);
  }
  __syncthreads();  // Barrier 3 (final)

  const int m = wlane & 15;
  const int g = wlane >> 4;
  const int rd_r_ord = ((m & 3) << 2) | (m >> 2);
  const int rd_f     = ((m & 3) << 1) | (m & 8);
  B4s st_bf[8];

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r_loc + i;
    const int wr_r_ord = (i << 2) | sub_r;
    const int wr_f     = (i << 1) | (r & 8);
    sm.u.st_bf_stage[wid][wr_r_ord][lane16 ^ wr_f] = bf_lo[i];
  }
  __builtin_amdgcn_wave_barrier();
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    st_bf[kt] = __builtin_bit_cast(B4s, sm.u.st_bf_stage[wid][rd_r_ord][(kt * 4 + g) ^ rd_f]);
  }
  __builtin_amdgcn_wave_barrier();

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r_loc + i;
    const int wr_r_ord = (i << 2) | sub_r;
    const int wr_f     = (i << 1) | (r & 8);
    sm.u.st_bf_stage[wid][wr_r_ord][lane16 ^ wr_f] = bf_hi[i];
  }
  __builtin_amdgcn_wave_barrier();
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    st_bf[4 + kt] = __builtin_bit_cast(B4s, sm.u.st_bf_stage[wid][rd_r_ord][(kt * 4 + g) ^ rd_f]);
  }

  const int kd_idx = ((wlane & 0x30) >> 1) | (wlane & 7);
  const uint32_t kd_msk = ((wlane & 8) == 0) ? 0xFFFFFFFFu : 0u;

  F4 pk = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const U2 raw = sm.k_dec_bf[kt][kd_idx];
    const U2 msk = {raw[0] & kd_msk, raw[1] & kd_msk};
    pk = mmac_bf16_lit1_946(st_bf[kt], __builtin_bit_cast(B4s, msk), pk);
  }

  const int t0 = (g & 1) * 4;
  F4 R = {
      (bf_to_f32(sm.cur_v[t0 + 0][v0 + m]) - pk[0]) * sm.betas[t0 + 0],
      (bf_to_f32(sm.cur_v[t0 + 1][v0 + m]) - pk[1]) * sm.betas[t0 + 1],
      (bf_to_f32(sm.cur_v[t0 + 2][v0 + m]) - pk[2]) * sm.betas[t0 + 2],
      (bf_to_f32(sm.cur_v[t0 + 3][v0 + m]) - pk[3]) * sm.betas[t0 + 3]};
  if (g >= 2) R = F4{0.f, 0.f, 0.f, 0.f};
  const F4 U = mmac_bf16_lit1_946(f4_to_b4s(R), sm.inv_bf[wlane], F4{0.f, 0.f, 0.f, 0.f});

  asm("" : "+s"(ap));
  GlobalU8_946 upd_wbase = as_gptr_946(
      ap->update + static_cast<int64_t>(slot) * ap->update_slot +
      static_cast<int64_t>(head) * W * kHeadDim + v0);
  const uint32_t m_f32 = static_cast<uint32_t>(m * 4);
  if (g == 0) {
    gstore_f32_nt_946<0 * 512>(upd_wbase, m_f32, U[0]);
    gstore_f32_nt_946<1 * 512>(upd_wbase, m_f32, U[1]);
    gstore_f32_nt_946<2 * 512>(upd_wbase, m_f32, U[2]);
    gstore_f32_nt_946<3 * 512>(upd_wbase, m_f32, U[3]);
  } else if (g == 1) {
    if constexpr (kSteps > 4) gstore_f32_nt_946<4 * 512>(upd_wbase, m_f32, U[0]);
    if constexpr (kSteps > 5) gstore_f32_nt_946<5 * 512>(upd_wbase, m_f32, U[1]);
    if constexpr (kSteps > 6) gstore_f32_nt_946<6 * 512>(upd_wbase, m_f32, U[2]);
    if constexpr (kSteps > 7) gstore_f32_nt_946<7 * 512>(upd_wbase, m_f32, U[3]);
  }

  F4 O = mmac_bf16_lit1_946(f4_to_b4s(U), sm.mqk_bf[wlane], F4{0.f, 0.f, 0.f, 0.f});
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const U2 raw = sm.q_dec_bf[kt][kd_idx];
    const U2 msk = {raw[0] & kd_msk, raw[1] & kd_msk};
    O = mmac_bf16_lit1_946(st_bf[kt], __builtin_bit_cast(B4s, msk), O);
  }

  GlobalU8_946 out_wbase = as_gptr_946(
      ap->out + static_cast<int64_t>(n * kSteps) * ap->out_stride_t +
      static_cast<int64_t>(head) * kHeadDim + v0);
  const int64_t os_b = ap->out_stride_t * 2;
  const uint32_t m_bf = static_cast<uint32_t>(m * 2);
  if (g == 0) {
    gstore_bf_nt_946<0>(pin_sptr_946(out_wbase + 0 * os_b), m_bf, f32_to_bf_rne(O[0]));
    gstore_bf_nt_946<0>(pin_sptr_946(out_wbase + 1 * os_b), m_bf, f32_to_bf_rne(O[1]));
    gstore_bf_nt_946<0>(pin_sptr_946(out_wbase + 2 * os_b), m_bf, f32_to_bf_rne(O[2]));
    gstore_bf_nt_946<0>(pin_sptr_946(out_wbase + 3 * os_b), m_bf, f32_to_bf_rne(O[3]));
  } else if (g == 1) {
    if constexpr (kSteps > 4) gstore_bf_nt_946<0>(pin_sptr_946(out_wbase + 4 * os_b), m_bf, f32_to_bf_rne(O[0]));
    if constexpr (kSteps > 5) gstore_bf_nt_946<0>(pin_sptr_946(out_wbase + 5 * os_b), m_bf, f32_to_bf_rne(O[1]));
    if constexpr (kSteps > 6) gstore_bf_nt_946<0>(pin_sptr_946(out_wbase + 6 * os_b), m_bf, f32_to_bf_rne(O[2]));
    if constexpr (kSteps > 7) gstore_bf_nt_946<0>(pin_sptr_946(out_wbase + 7 * os_b), m_bf, f32_to_bf_rne(O[3]));
  }
#else
  (void)a_val;
#endif
  return;
}

template <int kSteps>
hipError_t dispatch_wy946_modes(const KdaDecodeVerifyArgs& args, bool pin_die0,
                                hipStream_t stream) {
  const int grid_x = args.batch_size * args.heads;
  const int mode = (args.safe_gate ? 1 : 0) | (args.conv_bias != nullptr ? 2 : 0);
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
    switch (mode) {
      case 0: fn = (const void*)kda_decode_verify_wy946_kernel<kSteps, false, false, 8>; break;
      case 1: fn = (const void*)kda_decode_verify_wy946_kernel<kSteps, true,  false, 8>; break;
      case 2: fn = (const void*)kda_decode_verify_wy946_kernel<kSteps, false, true,  8>; break;
      case 3: fn = (const void*)kda_decode_verify_wy946_kernel<kSteps, true,  true,  8>; break;
      default: return hipErrorInvalidValue;
    }
    return hipLaunchKernelMultiDie(fn, dim3(grid_x, 1, 1), dim3(512, 1, 1), kargs, 0, stream, &cfg);
  }
#endif
  (void)pin_die0;
  switch (mode) {
    case 0: kda_decode_verify_wy946_kernel<kSteps, false, false, 8><<<grid_x, 512, 0, stream>>>(args); break;
    case 1: kda_decode_verify_wy946_kernel<kSteps, true,  false, 8><<<grid_x, 512, 0, stream>>>(args); break;
    case 2: kda_decode_verify_wy946_kernel<kSteps, false, true,  8><<<grid_x, 512, 0, stream>>>(args); break;
    case 3: kda_decode_verify_wy946_kernel<kSteps, true,  true,  8><<<grid_x, 512, 0, stream>>>(args); break;
    default: return hipErrorInvalidValue;
  }
  return hipGetLastError();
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
        case 8: fn = (const void*)kda_decode_verify_kernel<8, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate, 8>; break;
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
      case 8: kda_decode_verify_kernel<8, kBV, kPack, kHasConv, kHasReplay, false, kSafeGate, 8><<<grid_x, kThreads, 0, stream>>>(args); break;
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

  const bool use_wy946 =
      is946 && (!is_decode) && has_conv && has_replay && (bv == 128) &&
      can_pack2 && valid_replay_cfg &&
      (args.steps == 4 || args.steps == 6 || args.steps == 8) &&
      (args.window <= 8) && (args.flush_threshold <= 1) &&
      (args.qkv != nullptr) && (args.conv_weights != nullptr) &&
      (args.conv_state != nullptr) &&
      (!args.write_conv_scratch ||
       (args.conv_scratch != nullptr && !args.compact_conv_scratch)) &&
      (args.update != nullptr) && (args.rawk != nullptr) &&
      (args.decay != nullptr) && (args.inv_norm != nullptr) &&
      (args.track_dst_slots == nullptr) &&
      (args.sa % 2 == 0) && (args.state_slot % 4 == 0) &&
      (args.update_slot % 4 == 0) && (args.rawk_slot % 2 == 0) &&
      (args.decay_slot % 2 == 0);
  if (use_wy946) {
    if (args.steps == 4) {
      return dispatch_wy946_modes<4>(args, pin_die0, stream);
    } else if (args.steps == 6) {
      return dispatch_wy946_modes<6>(args, pin_die0, stream);
    } else {
      return dispatch_wy946_modes<8>(args, pin_die0, stream);
    }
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
