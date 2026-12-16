// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Shared device helpers for the SiTU (SoftCap-GLU) + per-token FP8 kernels.
// The FP8 quant contract mirrors the existing SiLU FP8 ops:
//   output : float8_e4m3fn (fp8type=0) or float8_e5m2 (fp8type=1), passed as uint8
//   scales : float32 [rows, 1], scale = max(amax / fp8_max, 1 / (fp8_max * 512))

#pragma once

#include <cstdint>

#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

#if defined(USE_ROCM)
#include <hip/hip_fp8.h>
#else
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Float8_e5m2.h>
#endif

namespace at {
namespace native {
namespace situ_fp8_detail {

constexpr int kHidden3072 = 3072;
constexpr int kWaveSize = 64;
constexpr int kElemsPerLane = kHidden3072 / kWaveSize;  // 48
constexpr int kChunks = kElemsPerLane / 8;              // 6 x 16B loads
constexpr int kDenseRowsPerBlock = 32;
constexpr int kCompactBlocks = 1024;

#if defined(USE_ROCM)
inline __device__ float dev_exp(float x) { return __expf(x); }
inline __device__ float dev_rcp(float x) { return __frcp_rn(x); }
#else
inline __device__ float dev_exp(float x) { return ::expf(x); }
inline __device__ float dev_rcp(float x) { return 1.0f / x; }
#endif

template <bool E4M3>
inline __device__ uint8_t cast_fp8(float v) {
#if defined(USE_ROCM)
  if (E4M3) {
    return static_cast<uint8_t>(__hip_fp8_e4m3(v).__x);
  }
  return static_cast<uint8_t>(__hip_fp8_e5m2(v).__x);
#else
  if (E4M3) {
    return static_cast<uint8_t>(c10::Float8_e4m3fn(v).x);
  }
  return static_cast<uint8_t>(c10::Float8_e5m2(v).x);
#endif
}

template <bool E4M3>
inline __device__ float fp8_max() {
  return E4M3 ? 448.0f : 57344.0f;
}

template <typename scalar_t>
struct RowLoader;

template <>
struct RowLoader<c10::BFloat16> {
  static inline __device__ void load8(const c10::BFloat16* p, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const c10::BFloat16* h = reinterpret_cast<const c10::BFloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out[i] = static_cast<float>(h[i]);
    }
  }
};

template <>
struct RowLoader<c10::Half> {
  static inline __device__ void load8(const c10::Half* p, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const c10::Half* h = reinterpret_cast<const c10::Half*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out[i] = static_cast<float>(h[i]);
    }
  }
};

template <>
struct RowLoader<float> {
  static inline __device__ void load8(const float* p, float* out) {
    const float4 lo = *reinterpret_cast<const float4*>(p);
    const float4 hi = *reinterpret_cast<const float4*>(p + 4);
    out[0] = lo.x;
    out[1] = lo.y;
    out[2] = lo.z;
    out[3] = lo.w;
    out[4] = hi.x;
    out[5] = hi.y;
    out[6] = hi.z;
    out[7] = hi.w;
  }
};

// SiTU(SoftCap-GLU): gate = beta * tanh(g / beta) * sigmoid(g),
//                    up   = linear_beta * tanh(u / linear_beta),
//                    y    = gate * up.
// tanh(z) = 2 * sigmoid(2z) - 1 = 2 / (1 + exp(-2z)) - 1 keeps the parity
// with the Triton reference while staying saturating for very negative z
// (exp overflows to +inf, 2 / (1 + inf) - 1 = -1; the (1 - e) / (1 + e)
// form would evaluate -inf * 0 and produce NaN).
template <typename scalar_t>
inline __device__ float situ_value(float g,
                                   float u,
                                   float beta,
                                   float inv_beta,
                                   float linear_beta,
                                   float inv_linear_beta,
                                   float limit) {
  if (limit > 0.0f) {
    g = fminf(fmaxf(g, -limit), limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  const float eg = dev_exp(-2.0f * g * inv_beta);
  const float tg = 2.0f * dev_rcp(1.0f + eg) - 1.0f;
  const float sg = dev_rcp(1.0f + dev_exp(-g));
  const float eu = dev_exp(-2.0f * u * inv_linear_beta);
  const float up = linear_beta * (2.0f * dev_rcp(1.0f + eu) - 1.0f);
  return beta * tg * sg * up;
}

// Fast path: hidden == 3072, one 64-lane wave covers one token.
// The 48 intermediate values stay in VGPRs, so gate/up are read once and the
// per-token amax is produced by a wave-local shuffle reduction (no LDS).
template <typename scalar_t, bool E4M3>
inline __device__ void situ_row_3072(const scalar_t* __restrict__ x,
                                     uint8_t* __restrict__ q,
                                     float* __restrict__ scales,
                                     int64_t row,
                                     int lane,
                                     float beta,
                                     float inv_beta,
                                     float linear_beta,
                                     float inv_linear_beta,
                                     float limit) {
  const scalar_t* __restrict__ xg = x + row * (2 * kHidden3072);
  const scalar_t* __restrict__ xu = xg + kHidden3072;
  float v[kElemsPerLane];

#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int off = c * 512 + lane * 8;
    float gv[8];
    float uv[8];
    RowLoader<scalar_t>::load8(xg + off, gv);
    RowLoader<scalar_t>::load8(xu + off, uv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[c * 8 + i] = situ_value<scalar_t>(gv[i], uv[i], beta, inv_beta,
                                          linear_beta, inv_linear_beta, limit);
    }
  }

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
  }
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_down(amax, off, 64));
  }
  amax = __shfl(amax, 0, 64);

  const float maxv = fp8_max<E4M3>();
  const float scale = fmaxf(amax / maxv, 1.0f / (maxv * 512.0f));
  if (lane == 0) {
    scales[row] = scale;
  }
  const float inv = 1.0f / scale;

  uint8_t* __restrict__ qo = q + row * kHidden3072;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int off = c * 512 + lane * 8;
    unsigned int p0 = 0u;
    unsigned int p1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p0 |= static_cast<unsigned int>(cast_fp8<E4M3>(v[c * 8 + i] * inv)) << (8 * i);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p1 |= static_cast<unsigned int>(cast_fp8<E4M3>(v[c * 8 + 4 + i] * inv)) << (8 * i);
    }
    uint2 outv;
    outv.x = p0;
    outv.y = p1;
    *reinterpret_cast<uint2*>(qo + off) = outv;
  }
}

// Generic path for hidden != 3072 (multiple of 64): two passes over the row so
// the code does not depend on a compile-time hidden size.
template <typename scalar_t, bool E4M3>
inline __device__ void situ_row_generic(const scalar_t* __restrict__ x,
                                        uint8_t* __restrict__ q,
                                        float* __restrict__ scales,
                                        int64_t row,
                                        int lane,
                                        int hidden,
                                        float beta,
                                        float inv_beta,
                                        float linear_beta,
                                        float inv_linear_beta,
                                        float limit) {
  const scalar_t* __restrict__ xg = x + row * (2 * static_cast<int64_t>(hidden));
  const scalar_t* __restrict__ xu = xg + hidden;

  float amax = 0.0f;
  for (int j = lane; j < hidden; j += kWaveSize) {
    const float y = situ_value<scalar_t>(static_cast<float>(xg[j]), static_cast<float>(xu[j]),
                                         beta, inv_beta, linear_beta, inv_linear_beta, limit);
    amax = fmaxf(amax, fabsf(y));
  }
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_down(amax, off, 64));
  }
  amax = __shfl(amax, 0, 64);

  const float maxv = fp8_max<E4M3>();
  const float scale = fmaxf(amax / maxv, 1.0f / (maxv * 512.0f));
  if (lane == 0) {
    scales[row] = scale;
  }
  const float inv = 1.0f / scale;

  uint8_t* __restrict__ qo = q + row * static_cast<int64_t>(hidden);
  for (int j = lane; j < hidden; j += kWaveSize) {
    const float y = situ_value<scalar_t>(static_cast<float>(xg[j]), static_cast<float>(xu[j]),
                                         beta, inv_beta, linear_beta, inv_linear_beta, limit);
    qo[j] = cast_fp8<E4M3>(y * inv);
  }
}

}  // namespace situ_fp8_detail
}  // namespace native
}  // namespace at
