// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
constexpr int D = 7168, Splits = 28;
using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B4 = uint16_t __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float fp(uint16_t v) {
  return __uint_as_float(unsigned(v) << 16);
}

__device__ __forceinline__ B2 pack(float a, float b) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
  return __builtin_bit_cast(B2, v);
}

// Tested across all finite BF16 inputs. For |x| <= 2048 the soft cap rounds
// back to the input. Outside that interval evaluate the original tanh.
__device__ __forceinline__ B2 soften(B2 b) {
  if (((b[0] & 0x7fff) > 0x4500) || ((b[1] & 0x7fff) > 0x4500))
    return pack(50000.f * tanhf(fp(b[0]) / 50000.f),
                50000.f * tanhf(fp(b[1]) / 50000.f));
  return b;
}

// Preserve the actual gfx938 _ihc_write / _ihc_reduce operand order, even
// for two NaNs with different payloads. Disabling contraction alone does not
// prevent commuting FP32 adds/multiplies when lowering to packed VALU ops.
__device__ __forceinline__ float add_ordered(float a, float b) {
  float out;
  asm("v_add_f32_e32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
  return out;
}

__device__ __forceinline__ float mul_ordered(float a, float b) {
  float out;
  asm("v_mul_f32_e32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
  return out;
}

using F2N = float __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float ordered_dot(F4 a, F4 w) {
  F2N lo = {a[0], a[1]}, hi = {a[2], a[3]};
  F2N wl = {w[0], w[1]}, wh = {w[2], w[3]};
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(lo) : "v"(lo), "v"(wl));
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(hi) : "v"(hi), "v"(wh));
  asm("v_pk_add_f32 %0, %1, %2" : "=v"(lo) : "v"(lo), "v"(hi));
  return add_ordered(lo[0], lo[1]);
}

// Triton's gfx938 reduction sums four 16-lane rows, then the two halves.
template <bool Ipc = false> __device__ __forceinline__ float wave_sum(float v) {
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 280, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 276, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 274, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 273, 15, 15, true));
  if constexpr (Ipc) {
    // Preserve the existing AITER IPC reduction's order.
    v += __uint_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 322, 10, 15, true));
    return v + __uint_as_float(__builtin_amdgcn_update_dpp(
                   0, __float_as_uint(v), 323, 15, 15, true));
  }
  v = add_ordered(v, __uint_as_float(__builtin_amdgcn_update_dpp(
                         0, __float_as_uint(v), 322, 10, 15, true)));
  return add_ordered(__uint_as_float(__builtin_amdgcn_update_dpp(
                         0, __float_as_uint(v), 323, 15, 15, true)),
                     v);
}

} // namespace
