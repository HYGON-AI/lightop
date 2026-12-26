// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace lightop {
namespace kda {

constexpr int kHeadDim = 128;
constexpr int kChunkSize = 64;
constexpr int kWaveSize = 64;
constexpr float kLog2E = 1.4426950408889634f;       // 0x1.715476p+0f
constexpr float kInvSqrt128 = 0.08838834764831845f; // 0x1.6a09e6p-4f

using BF = uint16_t;
using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B4 = uint16_t __attribute__((ext_vector_type(4)));
using B4s = short __attribute__((ext_vector_type(4)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using U2 = uint32_t __attribute__((ext_vector_type(2)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf_to_f32(BF x) {
  return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ BF f32_to_bf_rne(float x) {
#if defined(__gfx938__) || defined(__gfx946__)
  return static_cast<BF>(__builtin_hcu_cvt_bf16_f32(x, false, false));
#else
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<BF>((u >> 16) | 0x40U);
  }
  return static_cast<BF>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
#endif
}

__device__ __forceinline__ uint32_t pk_bf16_u32(float lo, float hi) {
#if defined(__gfx938__) || defined(__gfx946__)
  auto v = __builtin_hcu_cvt_pk_bf16_f32(0, lo, 0, hi, false);
  return __builtin_bit_cast(uint32_t, v);
#else
  return static_cast<uint32_t>(f32_to_bf_rne(lo)) |
         (static_cast<uint32_t>(f32_to_bf_rne(hi)) << 16);
#endif
}

__device__ __forceinline__ B2 pk_bf16x2(float lo, float hi) {
  return __builtin_bit_cast(B2, pk_bf16_u32(lo, hi));
}

__device__ __forceinline__ float bf_lo_u32(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf_hi_u32(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ float fast_exp2f(float y) {
  return __builtin_amdgcn_exp2f(y);
}

__device__ __forceinline__ float fast_expf_safe(float v) {
  float y = v * 0x1.715476p0f;
  if (y < -126.f) {
    return __builtin_amdgcn_ldexpf(
        __builtin_amdgcn_exp2f(fmaf(v, 0x1.715476p0f, 64.f)), -64);
  }
  return __builtin_amdgcn_exp2f(y);
}

__device__ __forceinline__ float fast_rcpf_nr(float d) {
  float r = __builtin_amdgcn_rcpf(d);
  return r == 0.f ? 0.f : fmaf(r, fmaf(-d, r, 1.f), r);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  float d = 1.f + __builtin_amdgcn_exp2f(-0x1.715476p+0f * x);
  return fast_rcpf_nr(d);
}

__device__ __forceinline__ float fast_silu(float x) {
  return x * fast_sigmoid(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
  if (x > 20.f) return x;
  return log1pf(fast_expf_safe(x));
}

template <bool kSafeGate>
__device__ __forceinline__ float compute_log_decay(float x, float a_exp,
                                                   float lower_bound) {
  if constexpr (kSafeGate) {
    return lower_bound * fast_sigmoid(a_exp * x);
  } else {
    return -a_exp * softplus_f32(x);
  }
}

__device__ __forceinline__ int get_wave_id_uniform() {
#if defined(__gfx946__)
  return __builtin_hcu_get_wave_id();
#else
  return static_cast<int>(threadIdx.x) >> 6;
#endif
}

// Fast Wave64 DPP reductions
__device__ __forceinline__ float dpp_sum16(float s) {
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

__device__ __forceinline__ float dpp_sum64(float x) {
  x += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x118, 15, 15, true));
  x += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x114, 15, 15, true));
  x += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x112, 15, 15, true));
  x += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x111, 15, 15, true));
  x += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(x), 0x142, 10, 15, true));
  x += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x143, 15, 15, true));
  return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 63));
}

__device__ __forceinline__ int dpp_max64_int(int peak) {
#if defined(__gfx946__)
  U2 r16 = __builtin_hcu_permlane16_swap_b32(
      static_cast<uint32_t>(peak), static_cast<uint32_t>(peak), false, false);
  peak = max(static_cast<int>(r16[0]), static_cast<int>(r16[1]));
  U2 r32 = __builtin_hcu_permlane32_swap_b32(
      static_cast<uint32_t>(peak), static_cast<uint32_t>(peak), false, false);
  peak = max(static_cast<int>(r32[0]), static_cast<int>(r32[1]));
#else
#pragma unroll
  for (int i = 32; i >= 16; i >>= 1) {
    peak = max(peak, __shfl_xor(peak, i, 64));
  }
#endif
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x128, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x124, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x4e, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0xb1, 15, 15, true));
  return peak;
}

__device__ __forceinline__ float lane_shfl_f32(float x, int src_lane) {
  return __int_as_float(
      __builtin_amdgcn_ds_bpermute(src_lane << 2, __float_as_int(x)));
}

__device__ __forceinline__ float shfl_up64_f32(float x, int d) {
  int lane = static_cast<int>(threadIdx.x) & 63;
  return lane_shfl_f32(x, lane >= d ? lane - d : lane);
}

// Verified gfx938/gfx946 MMAC 16x16x16 BF16 & 16x16x8 TF32 wrappers:
// Input A[16, 16]: lane = g*16 + m -> a[i] = A[m, g*4 + i] (i=0..3)
// Input B[16, 16]: lane = g*16 + n -> b[i] = B[n, g*4 + i] (i=0..3)
// Output C[16, 16] = A * B^T: lane = g*16 + m -> c[i] = C[m, i*4 + g] (i=0..3)
__device__ __forceinline__ F4 mmac_bf16_16x16x16(B4s a, B4s b, F4 c) {
#if defined(__gfx938__) || defined(__gfx946__)
  return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, false, false);
#elif defined(__gfx92a__)
  return __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
#else
  return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#endif
}

#if defined(__gfx946__)
using I32x4 = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ F4 mmac_bf16_16x16x16_lts1(B4s a, B4s b, F4 c) {
  return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, false, true);
}

__device__ __forceinline__ uint32_t mk_dw3_946(int m_pad, int nm_pad) {
  return uint32_t((m_pad & 0xFF) | ((nm_pad & 0xFF) << 8)
       | (((m_pad >> 8) & 1) << 20) | (((nm_pad >> 8) & 1) << 22));
}

// Verified gfx946 zero-LDS 16x16 lts=true BF16 packer for matrix_store_32x16_b16 (t=true, m_pad=16)
__device__ __forceinline__ void store_16x16_lts1_direct_946(
    F4 acc, BF* dst_base, int64_t out_stride_t, int valid_rows, int lane) {
  __builtin_hcu_sched_barrier(0);
  const int q16 = lane >> 4;
  const int r16 = lane & 15;
  const int perm_addr = (q16 * 16 + ((r16 & 7) << 1)) * 4;
  I32x4 vdata;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float x = acc[j], s;
    asm volatile(
        "s_nop 1\n\tv_mov_b32_dpp %0, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
        : "=v"(s) : "v"(x));
    auto p = __builtin_hcu_cvt_pk_bf16_f32(0, x, 0, s, false);
    int pi = __builtin_bit_cast(int, p);
    vdata[j] = __builtin_amdgcn_ds_bpermute(perm_addr, pi);
  }
  const uint64_t addr = reinterpret_cast<uint64_t>(dst_base);
  const int pad_r = (valid_rows < 16) ? (16 - valid_rows) : 0;
  I32x4 rsrc = {static_cast<int>(addr & 0xFFFFFFFFu), static_cast<int>(addr >> 32),
                static_cast<int>(out_stride_t), static_cast<int>(mk_dw3_946(16, pad_r))};
  __builtin_hcu_matrix_store_32x16_b16(vdata, rsrc, 0, true, false, true, false);
}
#endif

__device__ __forceinline__ F4 mmac_bf16_u2(U2 a, U2 b, F4 c) {
  return mmac_bf16_16x16x16(__builtin_bit_cast(B4s, a),
                            __builtin_bit_cast(B4s, b), c);
}

__device__ __forceinline__ F4 mmac_tf32_16x16x8(F2 a, F2 b, F4 c) {
#if defined(__gfx938__) || defined(__gfx946__)
  return __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(a, b, c, false, false);
#elif defined(__gfx92a__)
  return __builtin_hcu_mmac_f32_16x16x8_tf32(a, b, c);
#else
  return __builtin_amdgcn_mmac_f32_16x16x8tf32(a, b, c);
#endif
}

// Convert FP32 F4 -> packed B4s (2x v_cvt_pk_bf16_f32)
__device__ __forceinline__ B4s f4_to_b4s(F4 v) {
  U2 u;
  u[0] = pk_bf16_u32(v[0], v[1]);
  u[1] = pk_bf16_u32(v[2], v[3]);
  return __builtin_bit_cast(B4s, u);
}

__device__ __forceinline__ U2 f4_to_u2_bf16(F4 v) {
  U2 u;
  u[0] = pk_bf16_u32(v[0], v[1]);
  u[1] = pk_bf16_u32(v[2], v[3]);
  return u;
}


// Dynamically query hardware CU count (cached per device, covers 64-CU & 72-CU gfx938, gfx946, etc.)
inline int get_device_cu_count(int device_id = -1) {
  static int cached_cus[64] = {0};
  int dev = device_id;
  if (dev < 0) {
    if (hipGetDevice(&dev) != hipSuccess) return 64;
  }
  if (dev >= 0 && dev < 64 && cached_cus[dev] > 0) {
    return cached_cus[dev];
  }
  int cus = 64;
  if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && cus > 0) {
    if (dev >= 0 && dev < 64) cached_cus[dev] = cus;
    return cus;
  }
  return 64;
}

inline bool is_device_gfx946(int device_id = -1) {
  static int8_t cached[64] = {0};  // 0=unknown, 1=false, 2=true
  int dev = device_id;
  if (dev < 0) {
    if (hipGetDevice(&dev) != hipSuccess) return false;
  }
  if (dev >= 0 && dev < 64 && cached[dev] != 0) {
    return cached[dev] == 2;
  }
  hipDeviceProp_t prop{};
  bool is946 = false;
  if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
    is946 = (prop.gcnArch == 21776);
    if (!is946 && prop.gcnArchName[0] != '\0') {
      const char* p = prop.gcnArchName;
      for (int i = 0; p[i] != '\0' && i < 240; ++i) {
        if (p[i] == '9' && p[i + 1] == '4' && p[i + 2] == '6') {
          is946 = true;
          break;
        }
      }
    }
  }
  if (dev >= 0 && dev < 64) cached[dev] = is946 ? 2 : 1;
  return is946;
}

inline bool is_device_gfx938(int device_id = -1) {
  static int8_t cached[64] = {0};  // 0=unknown, 1=false, 2=true
  int dev = device_id;
  if (dev < 0) {
    if (hipGetDevice(&dev) != hipSuccess) return false;
  }
  if (dev >= 0 && dev < 64 && cached[dev] != 0) {
    return cached[dev] == 2;
  }
  hipDeviceProp_t prop{};
  bool is938 = false;
  if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
    if (prop.gcnArchName[0] != '\0') {
      const char* p = prop.gcnArchName;
      for (int i = 0; p[i] != '\0' && i < 240; ++i) {
        if (p[i] == '9' && p[i + 1] == '3' && p[i + 2] == '8') {
          is938 = true;
          break;
        }
      }
    }
  }
  if (dev >= 0 && dev < 64) cached[dev] = is938 ? 2 : 1;
  return is938;
}

}  // namespace kda
}  // namespace lightop
