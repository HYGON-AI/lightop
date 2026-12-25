// SPDX-License-Identifier: Apache-2.0
// W4A8 gate/up activation on gfx938.
#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float sigmoid(float x) {
  // Match Triton's exp2 lowering. Correct the hardware reciprocal with the
  // residual of 1 - d*r. An overflowing exponential gives an exact zero.
  float d = 1.0f + __builtin_amdgcn_exp2f(-0x1.715476p+0f * x);
  float r = __builtin_amdgcn_rcpf(d);
  return r == 0.0f ? 0.0f : fmaf(r, fmaf(-d, r, 1.0f), r);
}

template <bool Masked = false>
__device__ __forceinline__ float soften(uint16_t x) {
  float v = __uint_as_float(unsigned(x) << 16);
  // BF16 inputs: combining the power of two with 0.1 preserves rounding.
  // Where 2*v would overflow, sigmoid already saturates to exactly 0 or 1.
  if constexpr (Masked)
    return 10.0f * fmaf(2.0f, sigmoid(v * 0.2f), -1.0f);
  return 10.0f * (2.0f * sigmoid(2.0f * v * 0.1f) - 1.0f);
}

__device__ __forceinline__ float round_bf16(float x) {
  unsigned u = __float_as_uint(x);
  return __uint_as_float((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
}

// On gfx938 the FP32 gate is identical to its endpoint for all
// |x| <= 2^-26 and |x| >= 256, excluding NaNs. Keep their original
// encodings and reduce the working set for wide exponent ranges.
__device__ __forceinline__ unsigned gate_index(unsigned bits) {
  const unsigned a = bits & 0x7fff;
  return (bits & 0x8000) | (a > 0x7f80 ? a : min(0x4380u, max(0x3280u, a)));
}

constexpr int Threads = 192;
template <bool Masked = false, bool LookupGate = false>
__device__ __forceinline__ void
swiglu_row(int row, const B8 *__restrict__ input, Q8 *__restrict__ out,
           float *__restrict__ scales, int nan_column = 0,
           const float *__restrict__ gate_values = nullptr) {
  constexpr int Packs = 3072 / 8;
  constexpr int Items = Packs / Threads;
  int t = threadIdx.x;
  __shared__ float maxima[Threads / 64];
  int pos = row * Packs;
  float a[Items][8], mx = Masked ? __uint_as_float(0x7fc00000u) : 0.0f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int offset = 2 * pos + i * Threads + t;
    B8 gate = input[offset], up = input[offset + Packs];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float a_gate;
      if constexpr (LookupGate) {
        static_assert(Masked);
        a_gate = gate_values[gate_index(gate[j])];
      } else {
        float g = soften<Masked>(gate[j]);
        a_gate = g * sigmoid(g);
      }
      float v = a_gate * soften<Masked>(up[j]);
      if constexpr (Masked) {
        // Native conversion keeps NaNs as NaNs. The all-NaN scale still
        // uses the reference payload selected below.
        const unsigned bits = __builtin_hcu_cvt_bf16_f32(v, false, false);
        a[i][j] = __uint_as_float(bits << 16);
      } else {
        a[i][j] = round_bf16(v);
      }
      mx = fmaxf(mx, fabsf(a[i][j]));
    }
  }
  // Only the first two exchanges cross a 16-lane DPP row.
#pragma unroll
  for (int step = 32; step >= 16; step >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, step, 64));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0x128, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0x124, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(mx),
                                                          0x4e, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(mx),
                                                          0xb1, 15, 15, true)));
  if (t % 64 == 0)
    maxima[t / 64] = mx;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < Threads / 64; ++i)
    mx = fmaxf(mx, maxima[i]);
  if (t == 0) {
    if constexpr (Masked) {
      if (__builtin_isnan(mx)) {
        // The reference reduction propagates one payload on all-NaN rows.
        // Its selected element depends on the compiled Triton layout.
        const auto *v = reinterpret_cast<const uint16_t *>(input) + row * 6144;
        unsigned u = v[nan_column + 3072] & 0x7fff;
        if (u <= 0x7f80)
          u = v[nan_column] & 0x7fff;
        mx = __uint_as_float((u | 0x40u) << 16);
      }
    }
    scales[row] = mx / 127.0f;
  }
  float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    Q8 q;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = a[i][j] * inv;
      // Truncate toward zero after the signed half-step, matching Triton.
      float biased = v + copysignf(0.5f, v);
      // The masked Triton kernel applies min first, mapping NaN to +127.
      if constexpr (Masked)
        q[j] = static_cast<int8_t>(fmaxf(-128.0f, fminf(127.0f, biased)));
      else
        q[j] = static_cast<int8_t>(fminf(127.0f, fmaxf(-128.0f, biased)));
    }
    out[pos + i * Threads + t] = q;
  }
}
} // namespace
