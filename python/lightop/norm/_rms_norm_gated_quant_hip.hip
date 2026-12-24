// SPDX-License-Identifier: Apache-2.0
// Fused KDA RMSNorm(head_dim=128) + sigmoid gate + per-token INT8 quant for gfx938.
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

__device__ __forceinline__ float fast_sigmoid(float x) {
  float d = 1.0f + __builtin_amdgcn_exp2f(-0x1.715476p+0f * x);
  float r = __builtin_amdgcn_rcpf(d);
  return r == 0.0f ? 0.0f : fmaf(r, fmaf(-d, r, 1.0f), r);
}

__device__ __forceinline__ float head16_sum(float s) {
  s += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(s), 0x128, 15, 15, true));
  s += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(s), 0x124, 15, 15, true));
  s += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(s), 0x4e, 15, 15, true));
  s += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(s), 0xb1, 15, 15, true));
  return s;
}

__device__ __forceinline__ int wave64_max(int peak) {
  peak = max(peak, __shfl_xor(peak, 32, 64));
  peak = max(peak, __shfl_xor(peak, 16, 64));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x128, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x124, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x4e, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0xb1, 15, 15, true));
  return peak;
}

// Multi-wave independent-row kernel for H=12 (1 wave64 per row, 0 syncthreads, 0 LDS).
template <int RowsPerBlock>
__global__ __launch_bounds__(RowsPerBlock * 64) void rms_norm_gated_h12_wave_kernel(
    const B8 *__restrict__ x,
    const B8 *__restrict__ gate,
    const B8 *__restrict__ weight,
    Q8 *__restrict__ q,
    float *__restrict__ scale,
    int rows,
    float eps) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * RowsPerBlock + wave;
  if (row >= rows) {
    return;
  }
  constexpr int VecCols = 12 * 16;  // 192 B8s = 3 * 64
  const int64_t row_off = row * VecCols + lane;

  const B8 w = weight[lane & 15];
  // Issue all 6 vector loads upfront to overlap HBM latency with ALU.
  const B8 a0 = x[row_off];
  const B8 g0 = gate[row_off];
  const B8 a1 = x[row_off + 64];
  const B8 g1 = gate[row_off + 64];
  const B8 a2 = x[row_off + 128];
  const B8 g2 = gate[row_off + 128];

  const B8 a_arr[3] = {a0, a1, a2};
  const B8 g_arr[3] = {g0, g1, g2};
  B8 y[3];
  int peak = 0;

#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const B8 a = a_arr[i];
    const B8 g = g_arr[i];
    float sq[8], v[8], sig[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf16_to_f32(a[j]);
      sq[j] = v[j] * v[j];
      sig[j] = fast_sigmoid(bf16_to_f32(g[j]));
    }
    float s = ((sq[0] + sq[2]) + (sq[4] + sq[6])) +
              ((sq[1] + sq[3]) + (sq[5] + sq[7]));
    s = head16_sum(s);
    const float inv = 1.0f / __builtin_amdgcn_sqrtf(s * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      B2 z = pack_bf16(v[j] * inv * bf16_to_f32(w[j]) * sig[j],
                       v[j + 1] * inv * bf16_to_f32(w[j + 1]) * sig[j + 1]);
      y[i][j] = z[0];
      y[i][j + 1] = z[1];
      const uint16_t a0_bits = z[0] & 0x7fffu;
      const uint16_t a1_bits = z[1] & 0x7fffu;
      if (a0_bits <= 0x7f80u) peak = max(peak, static_cast<int>(a0_bits));
      if (a1_bits <= 0x7f80u) peak = max(peak, static_cast<int>(a1_bits));
    }
  }

  peak = wave64_max(peak);
  const float mx = fmaxf(bf16_to_f32(static_cast<uint16_t>(peak)), 1.0e-10f);
  const float fac = 127.0f / mx;
  if (lane == 0) {
    scale[row] = mx / 127.0f;
  }

#pragma unroll
  for (int i = 0; i < 3; ++i) {
    Q8 bytes;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      bytes[j] = static_cast<int8_t>(nearbyintf(bf16_to_f32(y[i][j]) * fac));
    }
    q[row_off + i * 64] = bytes;
  }
}

template <int Heads, int Threads>
__global__ __launch_bounds__(Threads) void rms_norm_gated_sigmoid_quant_int8_kernel(
    const B8 *__restrict__ x,
    const B8 *__restrict__ gate,
    const B8 *__restrict__ weight,
    Q8 *__restrict__ q,
    float *__restrict__ scale,
    float eps) {
  static_assert((Heads * 16) % Threads == 0, "Heads * 16 must divide Threads");
  static_assert(Threads % 64 == 0, "Threads must be a multiple of 64");
  constexpr int VecCols = Heads * 16;
  constexpr int Chunks = VecCols / Threads;
  constexpr int Waves = Threads / 64;

  const int t = threadIdx.x;
  const int64_t row = blockIdx.x;
  const int64_t row_off = row * VecCols + t;

  const B8 w = weight[t & 15];
  B8 y[Chunks];
  int peak = 0;

#pragma unroll
  for (int i = 0; i < Chunks; ++i) {
    const int64_t off = row_off + static_cast<int64_t>(i) * Threads;
    const B8 a = x[off];
    const B8 g = gate[off];
    float sq[8], v[8], sig[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf16_to_f32(a[j]);
      sq[j] = v[j] * v[j];
      sig[j] = fast_sigmoid(bf16_to_f32(g[j]));
    }
    float s = ((sq[0] + sq[2]) + (sq[4] + sq[6])) +
              ((sq[1] + sq[3]) + (sq[5] + sq[7]));
    s = head16_sum(s);
    const float inv = 1.0f / __builtin_amdgcn_sqrtf(s * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      B2 z = pack_bf16(v[j] * inv * bf16_to_f32(w[j]) * sig[j],
                       v[j + 1] * inv * bf16_to_f32(w[j + 1]) * sig[j + 1]);
      y[i][j] = z[0];
      y[i][j + 1] = z[1];
      const uint16_t a0_bits = z[0] & 0x7fffu;
      const uint16_t a1_bits = z[1] & 0x7fffu;
      if (a0_bits <= 0x7f80u) peak = max(peak, static_cast<int>(a0_bits));
      if (a1_bits <= 0x7f80u) peak = max(peak, static_cast<int>(a1_bits));
    }
  }

  peak = wave64_max(peak);

  if constexpr (Waves > 1) {
    __shared__ int maxima[Waves];
    if ((t & 63) == 0) {
      maxima[t >> 6] = peak;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Waves; ++i) {
      peak = max(peak, maxima[i]);
    }
  }

  const float mx = fmaxf(bf16_to_f32(static_cast<uint16_t>(peak)), 1.0e-10f);
  const float fac = 127.0f / mx;
  if (t == 0) {
    scale[row] = mx / 127.0f;
  }

#pragma unroll
  for (int i = 0; i < Chunks; ++i) {
    Q8 bytes;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      bytes[j] = static_cast<int8_t>(nearbyintf(bf16_to_f32(y[i][j]) * fac));
    }
    q[row_off + static_cast<int64_t>(i) * Threads] = bytes;
  }
}

}  // namespace

extern "C" int launch_rms_norm_gated_sigmoid_quant_int8(
    const void *x,
    const void *gate,
    const void *weight,
    void *q,
    void *scale,
    int rows,
    int heads,
    int mode,
    float eps,
    hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  const auto *xp = static_cast<const B8 *>(x);
  const auto *gp = static_cast<const B8 *>(gate);
  const auto *wp = static_cast<const B8 *>(weight);
  auto *qp = static_cast<Q8 *>(q);
  auto *sp = static_cast<float *>(scale);
  switch (heads) {
    case 12:
      if (mode == 1) {
        rms_norm_gated_h12_wave_kernel<1><<<rows, 64, 0, stream>>>(
            xp, gp, wp, qp, sp, rows, eps);
      } else if (mode == 2) {
        rms_norm_gated_h12_wave_kernel<2><<<(rows + 1) / 2, 128, 0, stream>>>(
            xp, gp, wp, qp, sp, rows, eps);
      } else if (mode == 4) {
        rms_norm_gated_h12_wave_kernel<4><<<(rows + 3) / 4, 256, 0, stream>>>(
            xp, gp, wp, qp, sp, rows, eps);
      } else {
        rms_norm_gated_sigmoid_quant_int8_kernel<12, 192><<<rows, 192, 0, stream>>>(
            xp, gp, wp, qp, sp, eps);
      }
      break;
    case 24:
      rms_norm_gated_sigmoid_quant_int8_kernel<24, 192><<<rows, 192, 0, stream>>>(
          xp, gp, wp, qp, sp, eps);
      break;
    case 48:
      rms_norm_gated_sigmoid_quant_int8_kernel<48, 384><<<rows, 384, 0, stream>>>(
          xp, gp, wp, qp, sp, eps);
      break;
    case 96:
      rms_norm_gated_sigmoid_quant_int8_kernel<96, 768><<<rows, 768, 0, stream>>>(
          xp, gp, wp, qp, sp, eps);
      break;
    default:
      return -1;
  }
  return static_cast<int>(hipGetLastError());
}
