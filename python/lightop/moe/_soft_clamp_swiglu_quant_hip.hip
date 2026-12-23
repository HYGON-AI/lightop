// SPDX-License-Identifier: Apache-2.0
// Vectorized gfx938 wave64 soft-clamp SwiGLU (limit=10.0) + per-token INT8 quant (6144 -> 3072).
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));

constexpr int Packs = 3072 / 8;  // 384 = 6 * 64
constexpr int Items = Packs / 64;  // 6
constexpr int WaveRowsPerBlock = 4;

__device__ __forceinline__ float soften_safe_rcp(uint16_t x) {
  // Branchless soft-clamp 10 * tanh(v / 10):
  // - For |v/10| < 1/64, Taylor series preserves sub-1e-4 values to <1e-10 rel err.
  // - Otherwise e = exp2(-2*log2e*|u|) is in (0, 1], never overflows.
  const float v = __uint_as_float(static_cast<uint32_t>(x) << 16);
  const float u = v * 0.1f;
  const float au = fabsf(u);
  const float e = __builtin_amdgcn_exp2f(-2.8853900817779268f * au);
  const float t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
  const float big = copysignf(10.0f * t, v);
  const float small = v * fmaf(-(u * u), 0.3333333432674408f, 1.0f);
  return (au < 0.015625f) ? small : big;
}

__device__ __forceinline__ float round_bf16(float x) {
  const uint32_t u = __float_as_uint(x);
  return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

__device__ __forceinline__ float wave_reduce_max(float mx) {
#pragma unroll
  for (int step = 32; step >= 16; step >>= 1) {
    mx = fmaxf(mx, __shfl_xor(mx, step, 64));
  }
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0x128, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0x124, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0x4e, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0xb1, 15, 15, true)));
  return mx;
}

__global__ __launch_bounds__(WaveRowsPerBlock * 64) void soft_clamp_swiglu_quant_wave4_kernel(
    const B8 *__restrict__ input,
    Q8 *__restrict__ out,
    float *__restrict__ scales,
    int rows) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * WaveRowsPerBlock + wave;
  if (row >= rows) {
    return;
  }

  const int64_t pos = row * Packs;
  float a[Items][8];
  float mx = 0.0f;

#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int64_t offset = 2 * pos + i * 64 + lane;
    const B8 gate = input[offset];
    const B8 up = input[offset + Packs];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float g = soften_safe_rcp(gate[j]);
      const float u = soften_safe_rcp(up[j]);
      const float sig =
          g * __builtin_amdgcn_rcpf(
                  1.0f + __builtin_amdgcn_exp2f(-1.4426950408889634f * g));
      const float val = round_bf16(sig * u);
      a[i][j] = val;
      mx = fmaxf(mx, fabsf(val));
    }
  }

  mx = wave_reduce_max(mx);
  mx = fmaxf(mx, 1.0e-10f);
  if (lane == 0) {
    scales[row] = mx / 127.0f;
  }
  const float inv = 127.0f / mx;

#pragma unroll
  for (int i = 0; i < Items; ++i) {
    Q8 q;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      q[j] = static_cast<int8_t>(
          __float2int_rn(fminf(127.0f, fmaxf(-127.0f, a[i][j] * inv))));
    }
    out[pos + i * 64 + lane] = q;
  }
}

}  // namespace

extern "C" int launch_soft_clamp_swiglu_quant_int8(
    const void *input,
    void *out,
    void *scales,
    int rows,
    hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  const int blocks = (rows + WaveRowsPerBlock - 1) / WaveRowsPerBlock;
  soft_clamp_swiglu_quant_wave4_kernel<<<blocks, WaveRowsPerBlock * 64, 0, stream>>>(
      static_cast<const B8 *>(input),
      static_cast<Q8 *>(out),
      static_cast<float *>(scales),
      rows);
  return static_cast<int>(hipGetLastError());
}
