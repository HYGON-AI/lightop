// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Fused 4-stream iHC finish + RMSNorm + per-token symmetric INT8 quantization
// HIP kernels for gfx938.
//
// Given per-split gate partials [rows, splits, 8] and squared-norm partials
// [rows, splits] together with 4-stream BF16 residual [rows, 4 * D] and
// RMSNorm weight [D], produces:
//   - post     [rows, 4]    FP32
//   - out_bf16 [rows, D]    BF16 (post-RMSNorm output)
//   - out_q    [rows, D]    INT8 (per-token symmetric quantized out_bf16)
//   - out_s    [rows, 1]    FP32 (absmax / 127.0, clamped at 1e-10)
//
// For D=7168 (splits=28):
//   - rows <= 256: 512 threads (8 wave64s/token, 1..2 B8/thread) for low latency
//   - rows >  256: 128 threads (2 wave64s/token, 7 B8/thread, 4-half parallel
//                  gate reduction + DPP) for peak large-batch throughput.

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ B2 pack_bf16(float a, float b) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
  return __builtin_bit_cast(B2, v);
}

__device__ __forceinline__ float wave32_sum_dpp(float v) {
  v += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x128, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x124, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4e, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xb1, 15, 15, true));
  v += __shfl_xor(v, 16, 64);
  return v;
}

__device__ __forceinline__ float wave64_sum_dpp(float v) {
  v = wave32_sum_dpp(v);
  v += __shfl_xor(v, 32, 64);
  return v;
}

__device__ __forceinline__ int wave64_max_dpp(int peak) {
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x128, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x124, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x4e, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0xb1, 15, 15, true));
  peak = max(peak, __shfl_xor(peak, 16, 64));
  peak = max(peak, __shfl_xor(peak, 32, 64));
  return peak;
}

template <bool RoundAway>
__device__ __forceinline__ int8_t quantize_bf16_to_i8(uint16_t bits,
                                                      float inv_s) {
  if ((bits & 0x7fffu) > 0x7f80u) {
    return static_cast<int8_t>(0);
  }
  const float scaled = bf16_to_f32(bits) * inv_s;
  if (isnan(scaled)) {
    return static_cast<int8_t>(0);
  }
  const float r = RoundAway ? __builtin_roundf(scaled)
                            : __builtin_nearbyintf(scaled);
  return static_cast<int8_t>(__builtin_amdgcn_fmed3f(r, -127.0f, 127.0f));
}

// Compute the 4 pre weights (into sh_w[0..3]) and write post[row, 0..3]
// using wave 0 (lanes 0..63). Supports arbitrary 1 <= splits <= 64.
__device__ __forceinline__ void compute_ihc_gates_wave0(
    const float *__restrict__ partial, const float *__restrict__ squares,
    const float *__restrict__ scale, const float *__restrict__ base,
    float *__restrict__ post, float *sh_w, int64_t row, int D, int splits,
    float rms_eps, float hc_eps, float magnitude) {
  const int lane = threadIdx.x;
  if (lane >= 64) {
    return;
  }
  const float sq_val =
      (lane < splits) ? squares[row * splits + lane] : 0.0f;
  const float sq_sum = wave64_sum_dpp(sq_val);
  const float inv =
      1.0f / sqrtf(sq_sum / static_cast<float>(4 * D) + rms_eps);
  const float s0 = scale[0];
  const float s1 = scale[1];

#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const float p_val =
        (lane < splits) ? partial[(row * splits + lane) * 8 + g] : 0.0f;
    const float p_sum = wave64_sum_dpp(p_val);
    if (lane == 0) {
      const float logit = p_sum * inv;
      const float sc = (g < 4) ? s0 : s1;
      const float gate = 1.0f / (1.0f + expf(-(logit * sc + base[g])));
      if (g < 4) {
        sh_w[g] = gate + hc_eps;
      } else {
        post[row * 4 + (g - 4)] = gate * magnitude;
      }
    }
  }
}

// Low-latency 512-thread (8 wave64s/token) kernel for D=7168, rows <= 256.
// All 8 gate reductions + squares run in parallel in a single wave32 DPP step.
template <bool RoundAway>
__global__ __launch_bounds__(512) void ihc_finish_rms_quant_d7168_512t_kernel(
    const B8 *__restrict__ residual, const float *__restrict__ partial,
    const float *__restrict__ squares, const float *__restrict__ scale,
    const float *__restrict__ base, const B8 *__restrict__ rms_weight,
    B8 *__restrict__ out_bf16, Q8 *__restrict__ out_q,
    float *__restrict__ out_s, float *__restrict__ post, int rows,
    float rms_eps, float hc_eps, float magnitude, float rms_norm_eps) {
  constexpr int D = 7168;
  constexpr int kVecCols = D / 8;  // 896
  constexpr int kSplits = 28;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int t = threadIdx.x;
  const int wave = t >> 6;
  const int lane = t & 63;

  __shared__ float sh_p[8];
  __shared__ float sh_gsq;
  __shared__ float sh_w[4];
  __shared__ float sh_sq[8];
  __shared__ int sh_peak[8];

  if (lane < 32) {
    const float pv =
        (lane < kSplits) ? partial[(row * kSplits + lane) * 8 + wave] : 0.0f;
    const float ps = wave32_sum_dpp(pv);
    if (lane == 0) {
      sh_p[wave] = ps;
    }
  } else if (wave == 0) {
    const int sub = lane - 32;
    const float sqv =
        (sub < kSplits) ? squares[row * kSplits + sub] : 0.0f;
    const float sqs = wave32_sum_dpp(sqv);
    if (sub == 0) {
      sh_gsq = sqs;
    }
  }
  __syncthreads();

  if (t < 8) {
    const float inv =
        1.0f / sqrtf(sh_gsq / static_cast<float>(4 * D) + rms_eps);
    const float sc = scale[t >= 4 ? 1 : 0];
    const float gate = 1.0f / (1.0f + expf(-(sh_p[t] * inv * sc + base[t])));
    if (t < 4) {
      sh_w[t] = gate + hc_eps;
    } else {
      post[row * 4 + (t - 4)] = gate * magnitude;
    }
  }
  __syncthreads();

  const float w0 = sh_w[0];
  const float w1 = sh_w[1];
  const float w2 = sh_w[2];
  const float w3 = sh_w[3];

  const B8 *res_s0 = residual + (row * 4 + 0) * kVecCols;
  const B8 *res_s1 = residual + (row * 4 + 1) * kVecCols;
  const B8 *res_s2 = residual + (row * 4 + 2) * kVecCols;
  const B8 *res_s3 = residual + (row * 4 + 3) * kVecCols;

  B8 buf0, buf1;
  float sq_acc = 0.0f;
  const bool has1 = (t < (kVecCols - 512));  // 384

  {
    const B8 r0 = res_s0[t];
    const B8 r1 = res_s1[t];
    const B8 r2 = res_s2[t];
    const B8 r3 = res_s3[t];
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const float m0 =
          ((bf16_to_f32(r0[j]) * w0 + bf16_to_f32(r1[j]) * w1) +
           bf16_to_f32(r2[j]) * w2) +
          bf16_to_f32(r3[j]) * w3;
      const float m1 =
          ((bf16_to_f32(r0[j + 1]) * w0 + bf16_to_f32(r1[j + 1]) * w1) +
           bf16_to_f32(r2[j + 1]) * w2) +
          bf16_to_f32(r3[j + 1]) * w3;
      const B2 p = pack_bf16(m0, m1);
      buf0[j] = p[0];
      buf0[j + 1] = p[1];
      const float f0 = bf16_to_f32(p[0]);
      const float f1 = bf16_to_f32(p[1]);
      sq_acc += f0 * f0 + f1 * f1;
    }
  }
  if (has1) {
    const int c1 = t + 512;
    const B8 r0 = res_s0[c1];
    const B8 r1 = res_s1[c1];
    const B8 r2 = res_s2[c1];
    const B8 r3 = res_s3[c1];
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const float m0 =
          ((bf16_to_f32(r0[j]) * w0 + bf16_to_f32(r1[j]) * w1) +
           bf16_to_f32(r2[j]) * w2) +
          bf16_to_f32(r3[j]) * w3;
      const float m1 =
          ((bf16_to_f32(r0[j + 1]) * w0 + bf16_to_f32(r1[j + 1]) * w1) +
           bf16_to_f32(r2[j + 1]) * w2) +
          bf16_to_f32(r3[j + 1]) * w3;
      const B2 p = pack_bf16(m0, m1);
      buf1[j] = p[0];
      buf1[j + 1] = p[1];
      const float f0 = bf16_to_f32(p[0]);
      const float f1 = bf16_to_f32(p[1]);
      sq_acc += f0 * f0 + f1 * f1;
    }
  }

  sq_acc = wave64_sum_dpp(sq_acc);
  if (lane == 0) {
    sh_sq[wave] = sq_acc;
  }
  __syncthreads();
  const float total_sq =
      ((sh_sq[0] + sh_sq[1]) + (sh_sq[2] + sh_sq[3])) +
      ((sh_sq[4] + sh_sq[5]) + (sh_sq[6] + sh_sq[7]));
  const float rstd =
      1.0f / sqrtf(total_sq / static_cast<float>(D) + rms_norm_eps);

  B8 *out_b_row = out_bf16 + row * kVecCols;
  int peak = 0;
  {
    const B8 rw = rms_weight[t];
    B8 nb;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 p = pack_bf16(bf16_to_f32(buf0[j]) * rstd * bf16_to_f32(rw[j]),
                             bf16_to_f32(buf0[j + 1]) * rstd *
                                 bf16_to_f32(rw[j + 1]));
      nb[j] = p[0];
      nb[j + 1] = p[1];
      const uint16_t a0 = p[0] & 0x7fffu;
      const uint16_t a1 = p[1] & 0x7fffu;
      if (a0 <= 0x7f80u) peak = max(peak, static_cast<int>(a0));
      if (a1 <= 0x7f80u) peak = max(peak, static_cast<int>(a1));
    }
    buf0 = nb;
    out_b_row[t] = nb;
  }
  if (has1) {
    const int c1 = t + 512;
    const B8 rw = rms_weight[c1];
    B8 nb;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 p = pack_bf16(bf16_to_f32(buf1[j]) * rstd * bf16_to_f32(rw[j]),
                             bf16_to_f32(buf1[j + 1]) * rstd *
                                 bf16_to_f32(rw[j + 1]));
      nb[j] = p[0];
      nb[j + 1] = p[1];
      const uint16_t a0 = p[0] & 0x7fffu;
      const uint16_t a1 = p[1] & 0x7fffu;
      if (a0 <= 0x7f80u) peak = max(peak, static_cast<int>(a0));
      if (a1 <= 0x7f80u) peak = max(peak, static_cast<int>(a1));
    }
    buf1 = nb;
    out_b_row[c1] = nb;
  }

  peak = wave64_max_dpp(peak);
  if (lane == 0) {
    sh_peak[wave] = peak;
  }
  __syncthreads();
  const int row_peak =
      max(max(max(sh_peak[0], sh_peak[1]), max(sh_peak[2], sh_peak[3])),
          max(max(sh_peak[4], sh_peak[5]), max(sh_peak[6], sh_peak[7])));
  const float absmax =
      fmaxf(bf16_to_f32(static_cast<uint16_t>(row_peak)), 1.0e-10f);
  const float inv_s = 127.0f / absmax;
  if (t == 0) {
    out_s[row] = absmax / 127.0f;
  }

  Q8 *out_q_row = out_q + row * kVecCols;
  {
    Q8 qv;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      qv[j] = quantize_bf16_to_i8<RoundAway>(buf0[j], inv_s);
    }
    out_q_row[t] = qv;
  }
  if (has1) {
    Q8 qv;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      qv[j] = quantize_bf16_to_i8<RoundAway>(buf1[j], inv_s);
    }
    out_q_row[t + 512] = qv;
  }
}

// High-throughput 128-thread (2 wave64s/token, 7 B8/thread) kernel for D=7168,
// rows > 256. Uses 4-half parallel gate reduction and DPP wave reductions.
template <bool RoundAway>
__global__ __launch_bounds__(128) void ihc_finish_rms_quant_d7168_128t_kernel(
    const B8 *__restrict__ residual, const float *__restrict__ partial,
    const float *__restrict__ squares, const float *__restrict__ scale,
    const float *__restrict__ base, const B8 *__restrict__ rms_weight,
    B8 *__restrict__ out_bf16, Q8 *__restrict__ out_q,
    float *__restrict__ out_s, float *__restrict__ post, int rows,
    float rms_eps, float hc_eps, float magnitude, float rms_norm_eps) {
  constexpr int D = 7168;
  constexpr int kVecCols = D / 8;  // 896
  constexpr int kSplits = 28;
  constexpr int kIters = 7;  // 896 / 128 = 7

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int t = threadIdx.x;
  const int wave = t >> 6;
  const int lane = t & 63;
  const int half = lane >> 5;
  const int sub = lane & 31;

  __shared__ float sh_p[8];
  __shared__ float sh_gsq;
  __shared__ float sh_w[4];
  __shared__ float sh_sq[2];
  __shared__ int sh_peak[2];

  const int h_id = wave * 2 + half;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int g = h_id * 2 + k;
    const float pv =
        (sub < kSplits) ? partial[(row * kSplits + sub) * 8 + g] : 0.0f;
    const float ps = wave32_sum_dpp(pv);
    if (sub == 0) {
      sh_p[g] = ps;
    }
  }
  if (h_id == 0) {
    const float sqv =
        (sub < kSplits) ? squares[row * kSplits + sub] : 0.0f;
    const float sqs = wave32_sum_dpp(sqv);
    if (sub == 0) {
      sh_gsq = sqs;
    }
  }
  __syncthreads();

  if (t < 8) {
    const float inv =
        1.0f / sqrtf(sh_gsq / static_cast<float>(4 * D) + rms_eps);
    const float sc = scale[t >= 4 ? 1 : 0];
    const float gate = 1.0f / (1.0f + expf(-(sh_p[t] * inv * sc + base[t])));
    if (t < 4) {
      sh_w[t] = gate + hc_eps;
    } else {
      post[row * 4 + (t - 4)] = gate * magnitude;
    }
  }
  __syncthreads();

  const float w0 = sh_w[0];
  const float w1 = sh_w[1];
  const float w2 = sh_w[2];
  const float w3 = sh_w[3];

  const B8 *res_s0 = residual + (row * 4 + 0) * kVecCols;
  const B8 *res_s1 = residual + (row * 4 + 1) * kVecCols;
  const B8 *res_s2 = residual + (row * 4 + 2) * kVecCols;
  const B8 *res_s3 = residual + (row * 4 + 3) * kVecCols;

  B8 buf[kIters];
  float sq_acc = 0.0f;

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int col = it * 128 + t;
    const B8 r0 = res_s0[col];
    const B8 r1 = res_s1[col];
    const B8 r2 = res_s2[col];
    const B8 r3 = res_s3[col];
    B8 vb;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const float m0 =
          ((bf16_to_f32(r0[j]) * w0 + bf16_to_f32(r1[j]) * w1) +
           bf16_to_f32(r2[j]) * w2) +
          bf16_to_f32(r3[j]) * w3;
      const float m1 =
          ((bf16_to_f32(r0[j + 1]) * w0 + bf16_to_f32(r1[j + 1]) * w1) +
           bf16_to_f32(r2[j + 1]) * w2) +
          bf16_to_f32(r3[j + 1]) * w3;
      const B2 p = pack_bf16(m0, m1);
      vb[j] = p[0];
      vb[j + 1] = p[1];
      const float f0 = bf16_to_f32(p[0]);
      const float f1 = bf16_to_f32(p[1]);
      sq_acc += f0 * f0 + f1 * f1;
    }
    buf[it] = vb;
  }

  sq_acc = wave64_sum_dpp(sq_acc);
  if (lane == 0) {
    sh_sq[wave] = sq_acc;
  }
  __syncthreads();
  const float total_sq = sh_sq[0] + sh_sq[1];
  const float rstd =
      1.0f / sqrtf(total_sq / static_cast<float>(D) + rms_norm_eps);

  B8 *out_b_row = out_bf16 + row * kVecCols;
  int peak = 0;

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int col = it * 128 + t;
    const B8 rw = rms_weight[col];
    const B8 vb = buf[it];
    B8 nb;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 p = pack_bf16(bf16_to_f32(vb[j]) * rstd * bf16_to_f32(rw[j]),
                             bf16_to_f32(vb[j + 1]) * rstd *
                                 bf16_to_f32(rw[j + 1]));
      nb[j] = p[0];
      nb[j + 1] = p[1];
      const uint16_t a0 = p[0] & 0x7fffu;
      const uint16_t a1 = p[1] & 0x7fffu;
      if (a0 <= 0x7f80u) peak = max(peak, static_cast<int>(a0));
      if (a1 <= 0x7f80u) peak = max(peak, static_cast<int>(a1));
    }
    buf[it] = nb;
    out_b_row[col] = nb;
  }

  peak = wave64_max_dpp(peak);
  if (lane == 0) {
    sh_peak[wave] = peak;
  }
  __syncthreads();
  const int row_peak = max(sh_peak[0], sh_peak[1]);
  const float absmax =
      fmaxf(bf16_to_f32(static_cast<uint16_t>(row_peak)), 1.0e-10f);
  const float inv_s = 127.0f / absmax;
  if (t == 0) {
    out_s[row] = absmax / 127.0f;
  }

  Q8 *out_q_row = out_q + row * kVecCols;
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int col = it * 128 + t;
    const B8 nb = buf[it];
    Q8 qv;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      qv[j] = quantize_bf16_to_i8<RoundAway>(nb[j], inv_s);
    }
    out_q_row[col] = qv;
  }
}

// Generic kernel for any D that is a multiple of 1024 (1024 <= D <= 16384,
// splits = 4 * D / 1024 <= 64). Uses 256 threads (4 wave64s) per token.
template <bool RoundAway>
__global__ __launch_bounds__(256) void ihc_finish_rms_quant_generic_kernel(
    const B8 *__restrict__ residual, const float *__restrict__ partial,
    const float *__restrict__ squares, const float *__restrict__ scale,
    const float *__restrict__ base, const B8 *__restrict__ rms_weight,
    B8 *__restrict__ out_bf16, Q8 *__restrict__ out_q,
    float *__restrict__ out_s, float *__restrict__ post, int rows, int D,
    int splits, float rms_eps, float hc_eps, float magnitude,
    float rms_norm_eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int t = threadIdx.x;
  const int wave = t >> 6;
  const int lane = t & 63;
  const int vec_cols = D / 8;

  __shared__ float sh_w[4];
  __shared__ float sh_sq[4];
  __shared__ int sh_peak[4];

  compute_ihc_gates_wave0(partial, squares, scale, base, post, sh_w, row, D,
                          splits, rms_eps, hc_eps, magnitude);
  __syncthreads();

  const float w0 = sh_w[0];
  const float w1 = sh_w[1];
  const float w2 = sh_w[2];
  const float w3 = sh_w[3];

  const B8 *res_s0 = residual + (row * 4 + 0) * vec_cols;
  const B8 *res_s1 = residual + (row * 4 + 1) * vec_cols;
  const B8 *res_s2 = residual + (row * 4 + 2) * vec_cols;
  const B8 *res_s3 = residual + (row * 4 + 3) * vec_cols;
  B8 *out_b_row = out_bf16 + row * vec_cols;

  float sq_acc = 0.0f;
  for (int col = t; col < vec_cols; col += 256) {
    const B8 r0 = res_s0[col];
    const B8 r1 = res_s1[col];
    const B8 r2 = res_s2[col];
    const B8 r3 = res_s3[col];
    B8 vb;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const float m0 =
          ((bf16_to_f32(r0[j]) * w0 + bf16_to_f32(r1[j]) * w1) +
           bf16_to_f32(r2[j]) * w2) +
          bf16_to_f32(r3[j]) * w3;
      const float m1 =
          ((bf16_to_f32(r0[j + 1]) * w0 + bf16_to_f32(r1[j + 1]) * w1) +
           bf16_to_f32(r2[j + 1]) * w2) +
          bf16_to_f32(r3[j + 1]) * w3;
      const B2 p = pack_bf16(m0, m1);
      vb[j] = p[0];
      vb[j + 1] = p[1];
      const float f0 = bf16_to_f32(p[0]);
      const float f1 = bf16_to_f32(p[1]);
      sq_acc += f0 * f0 + f1 * f1;
    }
    out_b_row[col] = vb;
  }

  sq_acc = wave64_sum_dpp(sq_acc);
  if (lane == 0) {
    sh_sq[wave] = sq_acc;
  }
  __syncthreads();
  const float total_sq = (sh_sq[0] + sh_sq[1]) + (sh_sq[2] + sh_sq[3]);
  const float rstd =
      1.0f / sqrtf(total_sq / static_cast<float>(D) + rms_norm_eps);

  int peak = 0;
  for (int col = t; col < vec_cols; col += 256) {
    const B8 vb = out_b_row[col];
    const B8 rw = rms_weight[col];
    B8 nb;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 p = pack_bf16(bf16_to_f32(vb[j]) * rstd * bf16_to_f32(rw[j]),
                             bf16_to_f32(vb[j + 1]) * rstd *
                                 bf16_to_f32(rw[j + 1]));
      nb[j] = p[0];
      nb[j + 1] = p[1];
      const uint16_t a0 = p[0] & 0x7fffu;
      const uint16_t a1 = p[1] & 0x7fffu;
      if (a0 <= 0x7f80u) peak = max(peak, static_cast<int>(a0));
      if (a1 <= 0x7f80u) peak = max(peak, static_cast<int>(a1));
    }
    out_b_row[col] = nb;
  }

  peak = wave64_max_dpp(peak);
  if (lane == 0) {
    sh_peak[wave] = peak;
  }
  __syncthreads();
  const int row_peak =
      max(max(sh_peak[0], sh_peak[1]), max(sh_peak[2], sh_peak[3]));
  const float absmax =
      fmaxf(bf16_to_f32(static_cast<uint16_t>(row_peak)), 1.0e-10f);
  const float inv_s = 127.0f / absmax;
  if (t == 0) {
    out_s[row] = absmax / 127.0f;
  }

  Q8 *out_q_row = out_q + row * vec_cols;
  for (int col = t; col < vec_cols; col += 256) {
    const B8 nb = out_b_row[col];
    Q8 qv;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      qv[j] = quantize_bf16_to_i8<RoundAway>(nb[j], inv_s);
    }
    out_q_row[col] = qv;
  }
}

template <bool RoundAway>
inline int dispatch_width(
    const B8 *residual, const float *partial, const float *squares,
    const float *scale, const float *base, const B8 *rms_weight, B8 *out_bf16,
    Q8 *out_q, float *out_s, float *post, int rows, int D, int splits,
    float rms_eps, float hc_eps, float magnitude, float rms_norm_eps,
    hipStream_t stream) {
  if (D == 7168 && splits == 28) {
    if (rows <= 256) {
      ihc_finish_rms_quant_d7168_512t_kernel<RoundAway><<<rows, 512, 0, stream>>>(
          residual, partial, squares, scale, base, rms_weight, out_bf16, out_q,
          out_s, post, rows, rms_eps, hc_eps, magnitude, rms_norm_eps);
    } else {
      ihc_finish_rms_quant_d7168_128t_kernel<RoundAway><<<rows, 128, 0, stream>>>(
          residual, partial, squares, scale, base, rms_weight, out_bf16, out_q,
          out_s, post, rows, rms_eps, hc_eps, magnitude, rms_norm_eps);
    }
  } else {
    ihc_finish_rms_quant_generic_kernel<RoundAway><<<rows, 256, 0, stream>>>(
        residual, partial, squares, scale, base, rms_weight, out_bf16, out_q,
        out_s, post, rows, D, splits, rms_eps, hc_eps, magnitude, rms_norm_eps);
  }
  return static_cast<int>(hipGetLastError());
}

}  // namespace

extern "C" int launch_ihc_finish_rms_quant_int8(
    const B8 *residual, const float *partial, const float *squares,
    const float *scale, const float *base, const B8 *rms_weight, B8 *out_bf16,
    Q8 *out_q, float *out_s, float *post, int rows, int D, int splits,
    float rms_eps, float hc_eps, float magnitude, float rms_norm_eps,
    int round_away, hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  if (D <= 0 || (D % 1024) != 0 || splits <= 0 || splits > 64 ||
      splits != (4 * D) / 1024) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (round_away) {
    return dispatch_width<true>(residual, partial, squares, scale, base,
                                rms_weight, out_bf16, out_q, out_s, post, rows,
                                D, splits, rms_eps, hc_eps, magnitude,
                                rms_norm_eps, stream);
  }
  return dispatch_width<false>(residual, partial, squares, scale, base,
                               rms_weight, out_bf16, out_q, out_s, post, rows,
                               D, splits, rms_eps, hc_eps, magnitude,
                               rms_norm_eps, stream);
}
