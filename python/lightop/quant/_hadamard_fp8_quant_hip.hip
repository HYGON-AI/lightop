// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Fused Walsh-Hadamard transform (D = 128) + per-row OCP FP8 E4M3FN dynamic
// quantization HIP kernel for gfx938.
//
// Geometry: 4 lanes per row (32 elements/lane), 16 rows per wave64, 64 rows per
// 256-thread block. Stages 0..4 run purely in registers, stages 5..6 use
// single-cycle DPP quad_perm (0xb1 / 0x4e). Zero LDS, zero __syncthreads(),
// 16B coalesced BF16 loads and 16B coalesced FP8 stores.

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using U8_16 = uint8_t __attribute__((ext_vector_type(16)));

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float a) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(a));
  return static_cast<uint16_t>(v & 0xffffu);
}

__device__ __forceinline__ B2 pack_bf16(float a, float b) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
  return __builtin_bit_cast(B2, v);
}

template <int Op>
__device__ __forceinline__ float dpp_b32(float v) {
  return __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(v), Op, 15, 15, true));
}

// Branchless exact IEEE-754 float32 -> OCP float8_e4m3fn RTNE with saturation
// to [-448.0, 448.0] (matching clamp(-448, 448) before cast) and NaN -> sign | 0x7f.
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn_sat(float x) {
  const uint32_t u = __float_as_uint(x);
  const uint32_t sign = (u >> 24) & 0x80u;
  const uint32_t mag = u & 0x7fffffffu;

  // Normal path (|x| >= 2^-6 = 0x3c800000): subtract bias delta (120 << 23)
  // and apply RTNE rounding on mantissa bits [19:0].
  const uint32_t lsb_norm = (mag >> 20) & 1u;
  const uint32_t norm_code =
      ((mag - 0x3c000000u) + 0x7ffffu + lsb_norm) >> 20;

  // Subnormal path (|x| < 2^-6): adding 2^14 (ULP = 2^-9, the e4m3fn
  // subnormal quantum) performs exact IEEE-754 RTNE rounding to multiples of
  // 2^-9, naturally carrying 8*2^-9 into normal code 0x08.
  const float sub_rounded = __uint_as_float(mag) + 16384.0f;
  const uint32_t sub_code = __float_as_uint(sub_rounded) - 0x46800000u;

  uint32_t code = (mag < 0x3c800000u) ? sub_code : norm_code;
  code = (code > 0x7eu) ? 0x7eu : code;
  code = (mag > 0x7f800000u) ? 0x7fu : code;
  return static_cast<uint8_t>(sign | code);
}

template <bool IsQuery, bool WeightIsF32>
__global__ __launch_bounds__(256) void hadamard_fp8_quant_d128_4t_kernel(
    const B8 *__restrict__ x,
    const void *__restrict__ weights,
    U8_16 *__restrict__ out,
    float *__restrict__ scales,
    int64_t rows,
    float score_scale) {
  const int lane4 = threadIdx.x & 3;
  const int row_in_blk = threadIdx.x >> 2;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 64 + row_in_blk;
  if (row >= rows) return;

  float v[32];
  const B8 *xp = x + row * 16 + lane4 * 4;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const B8 r = xp[k];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[k * 8 + i] = bf16_to_f32(r[i]);
    }
  }

  // Stage 0 (step = 1): in-register
#pragma unroll
  for (int i = 0; i < 32; i += 2) {
    const float a = v[i] + v[i + 1];
    const float b = v[i] - v[i + 1];
    v[i] = a;
    v[i + 1] = b;
  }
  // Stage 1 (step = 2): in-register
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    const float a0 = v[i] + v[i + 2];
    const float b0 = v[i] - v[i + 2];
    const float a1 = v[i + 1] + v[i + 3];
    const float b1 = v[i + 1] - v[i + 3];
    v[i] = a0;
    v[i + 2] = b0;
    v[i + 1] = a1;
    v[i + 3] = b1;
  }
  // Stage 2 (step = 4): in-register
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = v[i + j] + v[i + j + 4];
      const float b = v[i + j] - v[i + j + 4];
      v[i + j] = a;
      v[i + j + 4] = b;
    }
  }
  // Stage 3 (step = 8): in-register
#pragma unroll
  for (int i = 0; i < 32; i += 16) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float a = v[i + j] + v[i + j + 8];
      const float b = v[i + j] - v[i + j + 8];
      v[i + j] = a;
      v[i + j + 8] = b;
    }
  }
  // Stage 4 (step = 16): in-register
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float a = v[j] + v[j + 16];
    const float b = v[j] - v[j + 16];
    v[j] = a;
    v[j + 16] = b;
  }
  // Stage 5 (step = 32 -> lane4 ^ 1): DPP quad_perm[1,0,3,2] = 0xb1
  {
    const bool lo = (lane4 & 1) == 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float o = dpp_b32<0xb1>(v[i]);
      v[i] = lo ? (v[i] + o) : (o - v[i]);
    }
  }
  // Stage 6 (step = 64 -> lane4 ^ 2): DPP quad_perm[2,3,0,1] = 0x4e
  {
    const bool lo = (lane4 & 2) == 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float o = dpp_b32<0x4e>(v[i]);
      v[i] = lo ? (v[i] + o) : (o - v[i]);
    }
  }

  // Scale by 1 / sqrt(128) and round through BF16 back to FP32.
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  float mx = 0.0f;
  int local_nan = 0;
#pragma unroll
  for (int i = 0; i < 32; i += 2) {
    const B2 p = pack_bf16(v[i] * kInvSqrt128, v[i + 1] * kInvSqrt128);
    v[i] = bf16_to_f32(p[0]);
    v[i + 1] = bf16_to_f32(p[1]);
    local_nan |=
        ((p[0] & 0x7fffu) > 0x7f80u || (p[1] & 0x7fffu) > 0x7f80u) ? 1 : 0;
    mx = fmaxf(mx, fmaxf(fabsf(v[i]), fabsf(v[i + 1])));
  }

  mx = fmaxf(mx, dpp_b32<0xb1>(mx));
  mx = fmaxf(mx, dpp_b32<0x4e>(mx));
  int has_nan = local_nan;
  has_nan |= __builtin_amdgcn_mov_dpp(has_nan, 0xb1, 15, 15, true);
  has_nan |= __builtin_amdgcn_mov_dpp(has_nan, 0x4e, 15, 15, true);

  mx = fmaxf(mx, 1.0e-4f);
  if (has_nan) {
    mx = __uint_as_float(0x7fc00000u);
  }

  float inv_scale;
  if constexpr (IsQuery) {
    const float ratio = mx * (1.0f / 448.0f);
    float scale;
    if (isnan(ratio) || isinf(ratio)) {
      scale = ratio;
      inv_scale = 1.0f / scale;
    } else {
      // Exact power-of-2 ceil(log2(ratio)) for positive finite float32.
      // Because mx >= 1e-4, ratio >= 2.23e-7 (normal) and <= 7.6e35 (normal),
      // so both scale = 2^e and inv_scale = 2^-e are exact normal powers of 2
      // and v * inv_scale is bit-identical to v / scale.
      const uint32_t ru = __float_as_uint(ratio);
      uint32_t exp_bits = ru & 0x7f800000u;
      if ((ru & 0x007fffffu) != 0u) {
        exp_bits += 0x00800000u;
      }
      scale = __uint_as_float(exp_bits);
      inv_scale = __uint_as_float(0x7f000000u - exp_bits);
    }
    if (lane4 == 0) {
      float vote;
      if constexpr (WeightIsF32) {
        vote = static_cast<const float *>(weights)[row] * score_scale;
      } else {
        const float w =
            bf16_to_f32(static_cast<const uint16_t *>(weights)[row]) *
            score_scale;
        vote = bf16_to_f32(f32_to_bf16_bits(w));
      }
      scales[row] = vote * scale;
    }
  } else {
    const float scale = mx / 448.0f;
    inv_scale = 1.0f / scale;
    if (lane4 == 0) {
      scales[row] = scale;
    }
  }

  U8_16 q0, q1;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    q0[i] = f32_to_fp8_e4m3fn_sat(v[i] * inv_scale);
    q1[i] = f32_to_fp8_e4m3fn_sat(v[i + 16] * inv_scale);
  }
  out[row * 8 + lane4 * 2] = q0;
  out[row * 8 + lane4 * 2 + 1] = q1;
}

}  // namespace

extern "C" int launch_hadamard_fp8_quant_d128(
    const void *x,
    const void *weights,
    void *out,
    void *scales,
    int64_t rows,
    int is_query,
    int weight_is_f32,
    float score_scale,
    hipStream_t stream) {
  if (rows <= 0) return 0;
  const int64_t blocks64 = (rows + 63) / 64;
  if (blocks64 > 0x7fffffffLL) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(blocks64));
  const dim3 block(256);
  if (is_query) {
    if (weight_is_f32) {
      hadamard_fp8_quant_d128_4t_kernel<true, true><<<grid, block, 0, stream>>>(
          static_cast<const B8 *>(x),
          weights,
          static_cast<U8_16 *>(out),
          static_cast<float *>(scales),
          rows,
          score_scale);
    } else {
      hadamard_fp8_quant_d128_4t_kernel<true, false><<<grid, block, 0, stream>>>(
          static_cast<const B8 *>(x),
          weights,
          static_cast<U8_16 *>(out),
          static_cast<float *>(scales),
          rows,
          score_scale);
    }
  } else {
    hadamard_fp8_quant_d128_4t_kernel<false, false><<<grid, block, 0, stream>>>(
        static_cast<const B8 *>(x),
        nullptr,
        static_cast<U8_16 *>(out),
        static_cast<float *>(scales),
        rows,
        score_scale);
  }
  return static_cast<int>(hipGetLastError());
}
