// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Generalized high-bandwidth Per-Head Gated RMSNorm (+ optional Per-Token INT8 Quant)
// Supports D=128, arbitrary H >= 1, sigmoid/silu gate, shared [128] or per-head [H, 128] weight.
// Uses Zero-LDS, Zero-__syncthreads() Wave-Per-Token (4 tokens / 256-thread CTA) for large T & H<=24,
// and exact multi-wave CTA-Per-Token (Occupancy=8 for HeadsPerGroup=1) for INT8 H=12/16, Decode, or wide H>24.

#include <type_traits>
#include "kda_common.cuh"

namespace lightop {
namespace kda {

namespace {

using B2s = short __attribute__((ext_vector_type(2)));

template <bool kUseSilu>
__device__ __forceinline__ float apply_gate(float g) {
#if defined(__gfx946__)
  float s = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-kLog2E * g));
#else
  float s = fast_sigmoid(g);
#endif
  return kUseSilu ? (g * s) : s;
}

#if !defined(__gfx946__)
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_sw(float v) {
  uint32_t bits = __float_as_uint(v);
  uint32_t sign = (bits >> 24) & 0x80u;
  float av = fabsf(v);
  if (av >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (av < 0.0009765625f) return static_cast<uint8_t>(sign);
  int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp_u <= 0) {
    uint32_t full = (0x800000u | mant);
    int shift = 21 - exp_u;
    uint32_t m3 = (full + (1u << (shift - 1))) >> shift;
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(m3));
  }
  uint32_t rounded = (mant + 0x80000u) >> 20;
  if (rounded >= 8u) { rounded = 0u; ++exp_u; }
  if (exp_u > 15 || (exp_u == 15 && rounded >= 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_u) << 3) | rounded);
}
#endif

// gfx946 High-Bandwidth Contiguous-Row 8-Lane/Head MXFP8 + E8M0 Kernel:
// - kThreads in {64 (2 tok/CTA, 2D small T), 256 (8 tok/CTA, medium/large T)}
// - 4 heads/pass x 8 lanes/head = 32 lanes (2 tokens/wave -> 100% lane utilization for H % 4 == 0!)
// - Each lane loads 16 BF16 (2x B8 dwordx4) of x & gate, reduces 128-dim RMS via 3-op dpp_sum8,
//   reduces MX32 absmax across 2 adjacent lanes via 1 single DPP 0xb1, emits branchless E8M0,
//   writes FULL 16-Byte U4 (global_store_dwordx4!) for out_fp8, and packs 4 E8M0 via 1 DPP + 1 swizzle!
template <int kThreads, bool kUseSilu, bool kPerHeadWeight, bool kScaleKMajor>
__global__ __launch_bounds__(kThreads) void kda_rms_norm_gated_mxfp8_946_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, U4* __restrict__ out_fp8,
    uint32_t* __restrict__ out_scale_u32, int64_t num_tokens, int heads,
    int heads_per_cta, float eps) {
#if defined(__gfx946__)
  constexpr int kTokPerCta = (kThreads / 64) * 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = (kThreads == 64) ? 0 : get_wave_id_uniform();
  const int wlane = tid & 63;
  const int tok_in_w = wlane >> 5;       // 0..1 (2 tokens per wave)
  const int h_in_w = (wlane >> 3) & 3;   // 0..3 (4 heads per token per pass)
  const int lane8 = wlane & 7;           // 0..7 (8 lanes = 128 dims, 16 elems/lane!)
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kTokPerCta + wave * 2 + tok_in_w;
  if (row >= num_tokens) return;

  const int h_begin = static_cast<int>(blockIdx.y) * heads_per_cta;
  const int h_end = (h_begin + heads_per_cta < heads) ? (h_begin + heads_per_cta) : heads;
  const int64_t row_b8 = row * static_cast<int64_t>(heads) * 16;
  const int64_t row_u4 = row * static_cast<int64_t>(heads) * 8;
  const int64_t row_h = row * static_cast<int64_t>(heads);

  B8 w0_sh{}, w1_sh{};
  if constexpr (!kPerHeadWeight) {
    w0_sh = weight[lane8 * 2 + 0];
    w1_sh = weight[lane8 * 2 + 1];
  }

  auto abs_b2 = [](B2s pr) -> B2s {
    uint32_t u = __builtin_bit_cast(uint32_t, pr) & 0x7FFF7FFFu;
    return __builtin_bit_cast(B2s, u);
  };

  for (int h = h_begin + h_in_w; h < h_end; h += 4) {
    const int64_t h_b8 = static_cast<int64_t>(h) * 16 + lane8 * 2;
    const B8 a0 = x[row_b8 + h_b8 + 0];
    const B8 a1 = x[row_b8 + h_b8 + 1];
    const B8 g0 = gate[row_b8 + h_b8 + 0];
    const B8 g1 = gate[row_b8 + h_b8 + 1];
    const B8 w0 = kPerHeadWeight ? weight[h_b8 + 0] : w0_sh;
    const B8 w1 = kPerHeadWeight ? weight[h_b8 + 1] : w1_sh;

    float v[16], gv[16];
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j]     = bf_to_f32(a0[j]);
      v[j + 8] = bf_to_f32(a1[j]);
      s0 = fmaf(v[j], v[j], s0);
      s1 = fmaf(v[j + 8], v[j + 8], s1);
      gv[j]     = apply_gate<kUseSilu>(bf_to_f32(g0[j]));
      gv[j + 8] = apply_gate<kUseSilu>(bf_to_f32(g1[j]));
    }
    float s = s0 + s1;
    // Exact 8-lane reduction: xor 1 (DPP 0xb1) + xor 2 (DPP 0x4e) + xor 4 (ds_swizzle 0x101F)
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0xb1, 15, 15, true));
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0x4e, 15, 15, true));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x101F));
    const float inv = 1.f / __builtin_amdgcn_sqrtf(s * (1.f / 128.f) + eps);

    B2s y_pk[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float y0 = v[2 * j + 0] * inv * bf_to_f32(w0[2 * j + 0]) * gv[2 * j + 0];
      const float y1 = v[2 * j + 1] * inv * bf_to_f32(w0[2 * j + 1]) * gv[2 * j + 1];
      y_pk[j] = __builtin_bit_cast(B2s, pk_bf16_u32(y0, y1));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float y0 = v[8 + 2 * j + 0] * inv * bf_to_f32(w1[2 * j + 0]) * gv[8 + 2 * j + 0];
      const float y1 = v[8 + 2 * j + 1] * inv * bf_to_f32(w1[2 * j + 1]) * gv[8 + 2 * j + 1];
      y_pk[4 + j] = __builtin_bit_cast(B2s, pk_bf16_u32(y0, y1));
    }

    // 16-elem local absmax -> 1 single DPP 0xb1 (xor 1) gives full 32-elem MX32 absmax!
    B2s m0 = __builtin_hcu_pk_max_bf16(abs_b2(y_pk[0]), abs_b2(y_pk[1]), 0, 3);
    B2s m1 = __builtin_hcu_pk_max_bf16(abs_b2(y_pk[2]), abs_b2(y_pk[3]), 0, 3);
    B2s m2 = __builtin_hcu_pk_max_bf16(abs_b2(y_pk[4]), abs_b2(y_pk[5]), 0, 3);
    B2s m3 = __builtin_hcu_pk_max_bf16(abs_b2(y_pk[6]), abs_b2(y_pk[7]), 0, 3);
    B2s vm = __builtin_hcu_pk_max_bf16(
        __builtin_hcu_pk_max_bf16(m0, m1, 0, 3),
        __builtin_hcu_pk_max_bf16(m2, m3, 0, 3), 0, 3);
    uint32_t vu = __builtin_bit_cast(uint32_t, vm);
    uint32_t p1 = __builtin_amdgcn_mov_dpp(vu, 0xb1, 15, 15, true);
    vm = __builtin_hcu_pk_max_bf16(vm, __builtin_bit_cast(B2s, p1), 0, 3);
    vu = __builtin_bit_cast(uint32_t, vm);
    const float max_abs = fmaxf(bf_lo_u32(vu), bf_hi_u32(vu));

    const int raw = __builtin_hcu_cvt_pkrp_e8m0_f32(max_abs * (1.0f / 448.0f), 0.0f, 0, false) & 0xFF;
    const uint32_t e8m0 = (max_abs > 0.0f) ? static_cast<uint32_t>(raw > 1 ? raw : 1) : 127u;

    // Pack 16 FP8 bytes -> single 16-Byte U4 global_store_dwordx4!
    int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    q0 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[0], static_cast<int>(e8m0), q0, false, 0);
    q0 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[1], static_cast<int>(e8m0), q0, true,  0);
    q1 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[2], static_cast<int>(e8m0), q1, false, 0);
    q1 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[3], static_cast<int>(e8m0), q1, true,  0);
    q2 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[4], static_cast<int>(e8m0), q2, false, 0);
    q2 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[5], static_cast<int>(e8m0), q2, true,  0);
    q3 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[6], static_cast<int>(e8m0), q3, false, 0);
    q3 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[7], static_cast<int>(e8m0), q3, true,  0);
    U4 qv = {static_cast<uint32_t>(q0), static_cast<uint32_t>(q1),
             static_cast<uint32_t>(q2), static_cast<uint32_t>(q3)};
    out_fp8[row_u4 + static_cast<int64_t>(h) * 8 + lane8] = qv;

    // Pack 4 MX32 scales (lane8 = 0, 2, 4, 6) into 1 uint32_t via 1 DPP (0x4e) + 1 swizzle (0x101F)
    const uint32_t sc_x2 = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(e8m0), 0x4e, 15, 15, true));
    const uint32_t pk01 = e8m0 | (sc_x2 << 8);
    const uint32_t pk23 = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(pk01), 0x101F));
    if (lane8 == 0) {
      const uint32_t packed = pk01 | (pk23 << 16);
      if constexpr (kScaleKMajor) {
        out_scale_u32[static_cast<int64_t>(h) * num_tokens + row] = packed;
      } else {
        out_scale_u32[row_h + h] = packed;
      }
    }
  }
#else
  (void)x; (void)gate; (void)weight; (void)out_fp8; (void)out_scale_u32;
  (void)num_tokens; (void)heads; (void)heads_per_cta; (void)eps;
#endif
  return;
}

// Zero-LDS, Zero-Barrier, Zero-Division Fused Per-Head Gated RMSNorm + Native OCP MXFP8 + E8M0!
// Fast Wave-Per-Token path (4 tokens / 256t CTA, w_shared cached across kPasses heads)
// mirrors our 1,535 GB/s BF16 skeleton -> pushes MXFP8+E8M0 straight to the 4:1 R:W Roofline!
template <int kPasses, bool kUseSilu, bool kPerHeadWeight, bool kScaleKMajor>
__global__ __launch_bounds__(256) void kda_rms_norm_gated_mxfp8_wave_token_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, U2* __restrict__ out_fp8,
    uint32_t* __restrict__ out_scale_u32, int64_t num_tokens, int heads,
    float eps) {
  const int wave = get_wave_id_uniform();
  const int wlane = static_cast<int>(threadIdx.x) & 63;
  const int head_in_wave = wlane >> 4;  // 0..3
  const int lane16 = wlane & 15;        // 0..15
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + wave;
  if (row >= num_tokens) return;

  const int total_b8 = heads * 16;
  const int64_t row_b8 = row * static_cast<int64_t>(total_b8);
  const int64_t row_h = row * static_cast<int64_t>(heads);

  B8 w_shared{};
  if constexpr (!kPerHeadWeight) {
    w_shared = weight[lane16];
  }

#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int h = p * 4 + head_in_wave;
    if (h < heads) {
      const int b8_idx = h * 16 + lane16;
      const int64_t off = row_b8 + b8_idx;
      const B8 a = x[off];
      const B8 g = gate[off];
      const B8 w = kPerHeadWeight ? weight[b8_idx] : w_shared;

      float v[8], sq[8], gv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[j] = bf_to_f32(a[j]);
        sq[j] = v[j] * v[j];
        gv[j] = apply_gate<kUseSilu>(bf_to_f32(g[j]));
      }
      float s = ((sq[0] + sq[2]) + (sq[4] + sq[6])) +
                ((sq[1] + sq[3]) + (sq[5] + sq[7]));
      s = dpp_sum16(s);
      const float inv = 1.f / __builtin_amdgcn_sqrtf(s * (1.f / 128.f) + eps);

      B2s y_pk[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float y0 = v[2 * j + 0] * inv * bf_to_f32(w[2 * j + 0]) * gv[2 * j + 0];
        const float y1 = v[2 * j + 1] * inv * bf_to_f32(w[2 * j + 1]) * gv[2 * j + 1];
        y_pk[j] = __builtin_bit_cast(B2s, pk_bf16_u32(y0, y1));
      }

#if defined(__gfx946__)
      auto abs_b2 = [](B2s pr) -> B2s {
        uint32_t u = __builtin_bit_cast(uint32_t, pr) & 0x7FFF7FFFu;
        return __builtin_bit_cast(B2s, u);
      };
      B2s m0 = __builtin_hcu_pk_max_bf16(abs_b2(y_pk[0]), abs_b2(y_pk[1]), 0, 3);
      B2s m1 = __builtin_hcu_pk_max_bf16(abs_b2(y_pk[2]), abs_b2(y_pk[3]), 0, 3);
      B2s vm = __builtin_hcu_pk_max_bf16(m0, m1, 0, 3);
      uint32_t vu = __builtin_bit_cast(uint32_t, vm);
      uint32_t p1 = __builtin_amdgcn_mov_dpp(vu, 0xb1, 15, 15, true);
      vm = __builtin_hcu_pk_max_bf16(vm, __builtin_bit_cast(B2s, p1), 0, 3);
      vu = __builtin_bit_cast(uint32_t, vm);
      uint32_t p2 = __builtin_amdgcn_mov_dpp(vu, 0x4e, 15, 15, true);
      vm = __builtin_hcu_pk_max_bf16(vm, __builtin_bit_cast(B2s, p2), 0, 3);
      vu = __builtin_bit_cast(uint32_t, vm);
      const float max_abs = fmaxf(bf_lo_u32(vu), bf_hi_u32(vu));

      uint32_t e8m0 = 127u;
      if (max_abs > 0.0f) {
        int raw = __builtin_hcu_cvt_pkrp_e8m0_f32(max_abs * (1.0f / 448.0f), 0.0f, 0, false);
        e8m0 = static_cast<uint32_t>(raw & 0xFF);
        if (e8m0 == 0u) e8m0 = 1u;
      }

      U2 qv;
      int w0 = 0;
      w0 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[0], static_cast<int>(e8m0), w0, false, 0);
      w0 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[1], static_cast<int>(e8m0), w0, true,  0);
      int w1 = 0;
      w1 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[2], static_cast<int>(e8m0), w1, false, 0);
      w1 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[3], static_cast<int>(e8m0), w1, true,  0);
      qv[0] = static_cast<uint32_t>(w0);
      qv[1] = static_cast<uint32_t>(w1);
      out_fp8[off] = qv;

      const uint32_t sc_x4 = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(e8m0), 0x101F));
      const uint32_t pk01 = e8m0 | (sc_x4 << 8);
      const uint32_t pk23 = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(pk01), 0x201F));
      if (lane16 == 0) {
        const uint32_t packed = pk01 | (pk23 << 16);
        if constexpr (kScaleKMajor) {
          out_scale_u32[static_cast<int64_t>(h) * num_tokens + row] = packed;
        } else {
          out_scale_u32[row_h + h] = packed;
        }
      }
#else
      float local_max = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t u = __builtin_bit_cast(uint32_t, y_pk[j]);
        local_max = fmaxf(local_max, fmaxf(fabsf(bf_lo_u32(u)), fabsf(bf_hi_u32(u))));
      }
      local_max = fmaxf(local_max, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(local_max), 0xb1, 15, 15, true)));
      local_max = fmaxf(local_max, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(local_max), 0x4e, 15, 15, true)));
      uint32_t e8m0 = 127u;
      float inv_sc = 1.0f;
      if (local_max > 0.0f) {
        float r = local_max * (1.0f / 448.0f);
        uint32_t rb = __float_as_uint(r);
        int e = static_cast<int>((rb >> 23) & 0xFFu) + ((rb & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < 1) e = 1;
        if (e > 254) e = 254;
        e8m0 = static_cast<uint32_t>(e);
        inv_sc = __uint_as_float(static_cast<uint32_t>(254 - e) << 23);
      }
      uint8_t qbytes[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t u = __builtin_bit_cast(uint32_t, y_pk[j]);
        qbytes[2 * j + 0] = f32_to_fp8_e4m3_sw(bf_lo_u32(u) * inv_sc);
        qbytes[2 * j + 1] = f32_to_fp8_e4m3_sw(bf_hi_u32(u) * inv_sc);
      }
      U2 qv;
      __builtin_memcpy(&qv, qbytes, 8);
      out_fp8[off] = qv;
      const int wlane_b = static_cast<int>(threadIdx.x) & 63;
      const uint32_t sc_x4 = static_cast<uint32_t>(
          __builtin_amdgcn_ds_bpermute((wlane_b ^ 4) << 2, static_cast<int>(e8m0)));
      const uint32_t pk01 = e8m0 | (sc_x4 << 8);
      const uint32_t pk23 = static_cast<uint32_t>(
          __builtin_amdgcn_ds_bpermute((wlane_b ^ 8) << 2, static_cast<int>(pk01)));
      if (lane16 == 0) {
        const uint32_t packed = pk01 | (pk23 << 16);
        if constexpr (kScaleKMajor) {
          out_scale_u32[static_cast<int64_t>(h) * num_tokens + row] = packed;
        } else {
          out_scale_u32[row_h + h] = packed;
        }
      }
#endif
    }
  }
}

// 2D Zero-Division fallback for tiny T (< 64) or wide H (> 24): grid = (ceil(H/4), T), block = 64
template <bool kUseSilu, bool kPerHeadWeight, bool kScaleKMajor>
__global__ __launch_bounds__(64) void kda_rms_norm_gated_mxfp8_2d_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, U2* __restrict__ out_fp8,
    uint32_t* __restrict__ out_scale_u32, int64_t num_tokens, int heads,
    float eps) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane16 = tid & 15;
  const int h = static_cast<int>(blockIdx.x) * 4 + (tid >> 4);
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  if (h >= heads || row >= num_tokens) return;

  const int64_t th = row * static_cast<int64_t>(heads) + h;
  const int64_t off = th * 16 + lane16;
  const B8 a = x[off];
  const B8 g = gate[off];
  const B8 w = kPerHeadWeight ? weight[static_cast<int64_t>(h) * 16 + lane16] : weight[lane16];

  float v[8], sq[8], gv[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = bf_to_f32(a[j]);
    sq[j] = v[j] * v[j];
    gv[j] = apply_gate<kUseSilu>(bf_to_f32(g[j]));
  }
  float s = ((sq[0] + sq[2]) + (sq[4] + sq[6])) +
            ((sq[1] + sq[3]) + (sq[5] + sq[7]));
  s = dpp_sum16(s);
  const float inv = 1.f / __builtin_amdgcn_sqrtf(s * (1.f / 128.f) + eps);

  B2s y_pk[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float y0 = v[2 * j + 0] * inv * bf_to_f32(w[2 * j + 0]) * gv[2 * j + 0];
    const float y1 = v[2 * j + 1] * inv * bf_to_f32(w[2 * j + 1]) * gv[2 * j + 1];
    y_pk[j] = __builtin_bit_cast(B2s, pk_bf16_u32(y0, y1));
  }

#if defined(__gfx946__)
  auto abs_b2 = [](B2s pr) -> B2s {
    uint32_t u = __builtin_bit_cast(uint32_t, pr) & 0x7FFF7FFFu;
    return __builtin_bit_cast(B2s, u);
  };
  B2s m0 = __builtin_hcu_pk_max_bf16(abs_b2(y_pk[0]), abs_b2(y_pk[1]), 0, 3);
  B2s m1 = __builtin_hcu_pk_max_bf16(abs_b2(y_pk[2]), abs_b2(y_pk[3]), 0, 3);
  B2s vm = __builtin_hcu_pk_max_bf16(m0, m1, 0, 3);
  uint32_t vu = __builtin_bit_cast(uint32_t, vm);
  uint32_t p1 = __builtin_amdgcn_mov_dpp(vu, 0xb1, 15, 15, true);
  vm = __builtin_hcu_pk_max_bf16(vm, __builtin_bit_cast(B2s, p1), 0, 3);
  vu = __builtin_bit_cast(uint32_t, vm);
  uint32_t p2 = __builtin_amdgcn_mov_dpp(vu, 0x4e, 15, 15, true);
  vm = __builtin_hcu_pk_max_bf16(vm, __builtin_bit_cast(B2s, p2), 0, 3);
  vu = __builtin_bit_cast(uint32_t, vm);
  const float max_abs = fmaxf(bf_lo_u32(vu), bf_hi_u32(vu));

  uint32_t e8m0 = 127u;
  if (max_abs > 0.0f) {
    int raw = __builtin_hcu_cvt_pkrp_e8m0_f32(max_abs * (1.0f / 448.0f), 0.0f, 0, false);
    e8m0 = static_cast<uint32_t>(raw & 0xFF);
    if (e8m0 == 0u) e8m0 = 1u;
  }

  U2 qv;
  int w0 = 0;
  w0 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[0], static_cast<int>(e8m0), w0, false, 0);
  w0 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[1], static_cast<int>(e8m0), w0, true,  0);
  int w1 = 0;
  w1 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[2], static_cast<int>(e8m0), w1, false, 0);
  w1 = __builtin_hcu_cvt_scale_pk_fp8_bf16(y_pk[3], static_cast<int>(e8m0), w1, true,  0);
  qv[0] = static_cast<uint32_t>(w0);
  qv[1] = static_cast<uint32_t>(w1);
  out_fp8[off] = qv;

  const uint32_t sc_x4 = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(e8m0), 0x101F));
  const uint32_t pk01 = e8m0 | (sc_x4 << 8);
  const uint32_t pk23 = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(pk01), 0x201F));
  if (lane16 == 0) {
    const uint32_t packed = pk01 | (pk23 << 16);
    if constexpr (kScaleKMajor) {
      out_scale_u32[static_cast<int64_t>(h) * num_tokens + row] = packed;
    } else {
      out_scale_u32[th] = packed;
    }
  }
#else
  float local_max = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t u = __builtin_bit_cast(uint32_t, y_pk[j]);
    local_max = fmaxf(local_max, fmaxf(fabsf(bf_lo_u32(u)), fabsf(bf_hi_u32(u))));
  }
  local_max = fmaxf(local_max, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(local_max), 0xb1, 15, 15, true)));
  local_max = fmaxf(local_max, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(local_max), 0x4e, 15, 15, true)));
  uint32_t e8m0 = 127u;
  float inv_sc = 1.0f;
  if (local_max > 0.0f) {
    float r = local_max * (1.0f / 448.0f);
    uint32_t rb = __float_as_uint(r);
    int e = static_cast<int>((rb >> 23) & 0xFFu) + ((rb & 0x7FFFFFu) != 0u ? 1 : 0);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    e8m0 = static_cast<uint32_t>(e);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - e) << 23);
  }
  uint8_t qbytes[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t u = __builtin_bit_cast(uint32_t, y_pk[j]);
    qbytes[2 * j + 0] = f32_to_fp8_e4m3_sw(bf_lo_u32(u) * inv_sc);
    qbytes[2 * j + 1] = f32_to_fp8_e4m3_sw(bf_hi_u32(u) * inv_sc);
  }
  U2 qv;
  __builtin_memcpy(&qv, qbytes, 8);
  out_fp8[off] = qv;
  const int wlane_b = static_cast<int>(threadIdx.x) & 63;
  const uint32_t sc_x4 = static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute((wlane_b ^ 4) << 2, static_cast<int>(e8m0)));
  const uint32_t pk01 = e8m0 | (sc_x4 << 8);
  const uint32_t pk23 = static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute((wlane_b ^ 8) << 2, static_cast<int>(pk01)));
  if (lane16 == 0) {
    const uint32_t packed = pk01 | (pk23 << 16);
    if constexpr (kScaleKMajor) {
      out_scale_u32[static_cast<int64_t>(h) * num_tokens + row] = packed;
    } else {
      out_scale_u32[th] = packed;
    }
  }
#endif
}

template <bool kUseSilu, bool kPerHeadWeight, bool kScaleKMajor>
hipError_t dispatch_epilogue_mxfp8(
    const B8* x, const B8* gate, const B8* weight, U2* out_fp8,
    uint32_t* out_scale_u32, int64_t num_tokens, int heads, float eps,
    hipStream_t stream) {
  if (num_tokens <= 0 || heads <= 0) return hipSuccess;
  const bool is946 = is_device_gfx946();
  if (is946 && (heads & 3) == 0 && num_tokens >= 512) {
    U4* out_u4 = reinterpret_cast<U4*>(out_fp8);
    if (num_tokens >= 2048) {
      dim3 grid(static_cast<unsigned int>((num_tokens + 7) / 8), 1, 1);
      kda_rms_norm_gated_mxfp8_946_kernel<256, kUseSilu, kPerHeadWeight, kScaleKMajor>
          <<<grid, 256, 0, stream>>>(x, gate, weight, out_u4, out_scale_u32,
                                     num_tokens, heads, heads, eps);
      return hipGetLastError();
    } else {
      int hpc = 4;
      dim3 grid(static_cast<unsigned int>((num_tokens + 7) / 8),
                static_cast<unsigned int>(heads / 4), 1);
      kda_rms_norm_gated_mxfp8_946_kernel<256, kUseSilu, kPerHeadWeight, kScaleKMajor>
          <<<grid, 256, 0, stream>>>(x, gate, weight, out_u4, out_scale_u32,
                                     num_tokens, heads, hpc, eps);
      return hipGetLastError();
    }
  }
  if (!is946 && num_tokens >= 64 && heads <= 24) {
    const unsigned int gx = static_cast<unsigned int>((num_tokens + 3) / 4);
    const int passes = (heads + 3) / 4;
    switch (passes) {
      case 1: kda_rms_norm_gated_mxfp8_wave_token_kernel<1, kUseSilu, kPerHeadWeight, kScaleKMajor><<<gx, 256, 0, stream>>>(x, gate, weight, out_fp8, out_scale_u32, num_tokens, heads, eps); return hipGetLastError();
      case 2: kda_rms_norm_gated_mxfp8_wave_token_kernel<2, kUseSilu, kPerHeadWeight, kScaleKMajor><<<gx, 256, 0, stream>>>(x, gate, weight, out_fp8, out_scale_u32, num_tokens, heads, eps); return hipGetLastError();
      case 3: kda_rms_norm_gated_mxfp8_wave_token_kernel<3, kUseSilu, kPerHeadWeight, kScaleKMajor><<<gx, 256, 0, stream>>>(x, gate, weight, out_fp8, out_scale_u32, num_tokens, heads, eps); return hipGetLastError();
      case 4: kda_rms_norm_gated_mxfp8_wave_token_kernel<4, kUseSilu, kPerHeadWeight, kScaleKMajor><<<gx, 256, 0, stream>>>(x, gate, weight, out_fp8, out_scale_u32, num_tokens, heads, eps); return hipGetLastError();
      case 5: kda_rms_norm_gated_mxfp8_wave_token_kernel<5, kUseSilu, kPerHeadWeight, kScaleKMajor><<<gx, 256, 0, stream>>>(x, gate, weight, out_fp8, out_scale_u32, num_tokens, heads, eps); return hipGetLastError();
      case 6: kda_rms_norm_gated_mxfp8_wave_token_kernel<6, kUseSilu, kPerHeadWeight, kScaleKMajor><<<gx, 256, 0, stream>>>(x, gate, weight, out_fp8, out_scale_u32, num_tokens, heads, eps); return hipGetLastError();
    }
  }
  dim3 grid(static_cast<unsigned int>((heads + 3) / 4), static_cast<unsigned int>(num_tokens), 1);
  kda_rms_norm_gated_mxfp8_2d_kernel<kUseSilu, kPerHeadWeight, kScaleKMajor>
      <<<grid, 64, 0, stream>>>(x, gate, weight, out_fp8, out_scale_u32, num_tokens, heads, eps);
  return hipGetLastError();
}

// Fast 8-element INT8 packer: converts 8 BF16 values * fac -> Q8 (8 bytes = uint2)
// using hardware v_cvt_pki16_f32 + v_perm_b32 (6 VALU instructions total, 0 byte shifts!).
template <bool kRoundAway>
__device__ __forceinline__ Q8 pack_q8_from_bf16(const B8& y, float fac) {
  float r[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float val = bf_to_f32(y[j]) * fac;
    if constexpr (kRoundAway) {
      r[j] = copysignf(floorf(fabsf(val) + 0.5f), val);
    } else {
      r[j] = rintf(val);
    }
  }
  const uint32_t p01 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pk_i16(r[0], r[1]));
  const uint32_t p23 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pk_i16(r[2], r[3]));
  const uint32_t p45 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pk_i16(r[4], r[5]));
  const uint32_t p67 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pk_i16(r[6], r[7]));
  U2 out_u;
  out_u[0] = __builtin_amdgcn_perm(p23, p01, 0x06040200u);
  out_u[1] = __builtin_amdgcn_perm(p67, p45, 0x06040200u);
  return __builtin_bit_cast(Q8, out_u);
}

// Zero-LDS, Zero-__syncthreads() Wave-Per-Token kernel (4 tokens / 256-thread CTA):
template <int kPasses, bool kQuantInt8, bool kUseSilu, bool kPerHeadWeight,
          bool kRoundAway>
__global__ __launch_bounds__(256) void kda_rms_norm_gated_wave_token_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, BF* __restrict__ out_bf16,
    Q8* __restrict__ out_q8, float* __restrict__ out_scale, int64_t num_tokens,
    int heads, float eps, float scale_floor) {
  const int wave = threadIdx.x >> 6;
  const int wlane = threadIdx.x & 63;
  const int head_in_wave = wlane >> 4;  // 0..3
  const int lane16 = wlane & 15;        // 0..15
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + wave;
  if (row >= num_tokens) return;

  const int total_b8 = heads * 16;
  const int64_t row_b8 = row * static_cast<int64_t>(total_b8);
  int peak = 0;
#if defined(__gfx946__)
  B2s peak_b2 = {0, 0};
  auto abs_b2 = [](B2s pr) -> B2s {
    uint32_t u = __builtin_bit_cast(uint32_t, pr) & 0x7FFF7FFFu;
    return __builtin_bit_cast(B2s, u);
  };
#endif

  B8 w_shared{};
  if constexpr (!kPerHeadWeight) {
    w_shared = weight[lane16];
  }

  B8 y[kPasses];
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int h = p * 4 + head_in_wave;
    if (h < heads) {
      const int b8_idx = h * 16 + lane16;
      const int64_t off = row_b8 + b8_idx;
      const B8 a = x[off];
      const B8 g = gate[off];
      const B8 w = kPerHeadWeight ? weight[b8_idx] : w_shared;

      float v[8], sq[8], gv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[j] = bf_to_f32(a[j]);
        sq[j] = v[j] * v[j];
        gv[j] = apply_gate<kUseSilu>(bf_to_f32(g[j]));
      }
      float s = ((sq[0] + sq[2]) + (sq[4] + sq[6])) +
                ((sq[1] + sq[3]) + (sq[5] + sq[7]));
      s = dpp_sum16(s);
      const float var = s * (1.f / 128.f) + eps;
      const float inv = kRoundAway ? __builtin_amdgcn_rsqf(var)
                                   : (1.f / __builtin_amdgcn_sqrtf(var));

      B8 out_vec;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const uint32_t u = pk_bf16_u32(
            v[j] * inv * bf_to_f32(w[j]) * gv[j],
            v[j + 1] * inv * bf_to_f32(w[j + 1]) * gv[j + 1]);
        const B2 z = __builtin_bit_cast(B2, u);
        out_vec[j] = z[0];
        out_vec[j + 1] = z[1];
        if constexpr (kQuantInt8) {
#if defined(__gfx946__)
          peak_b2 = __builtin_hcu_pk_max_bf16(peak_b2, abs_b2(__builtin_bit_cast(B2s, u)), 0, 3);
#else
          peak = max(peak, max(static_cast<int>(z[0] & 0x7fffU),
                               static_cast<int>(z[1] & 0x7fffU)));
#endif
        }
      }
      if constexpr (kQuantInt8) {
        y[p] = out_vec;
      } else {
        reinterpret_cast<B8*>(out_bf16)[off] = out_vec;
      }
    }
  }

  if constexpr (kQuantInt8) {
#if defined(__gfx946__)
    const uint32_t pu = __builtin_bit_cast(uint32_t, peak_b2);
    peak = max(static_cast<int>(pu & 0x7fffu), static_cast<int>((pu >> 16) & 0x7fffu));
#endif
    peak = dpp_max64_int(peak);
    const float mx = fmaxf(bf_to_f32(static_cast<BF>(peak)), scale_floor);
    const float fac = 127.f / mx;
    if (wlane == 0) out_scale[row] = mx / 127.f;

#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
      const int h = p * 4 + head_in_wave;
      if (h < heads) {
        out_q8[row_b8 + h * 16 + lane16] = pack_q8_from_bf16<kRoundAway>(y[p], fac);
      }
    }
  }
}

// Multi-wave CTA-per-token exact path (HeadsPerGroup=1 hits 32 VGPRs -> 8 waves/SIMD!).
template <int Threads, int HeadsPerGroup, bool kQuantInt8, bool kUseSilu,
          bool kPerHeadWeight, bool kRoundAway>
__global__ __launch_bounds__(Threads) void kda_rms_norm_gated_exact_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, BF* __restrict__ out_bf16,
    Q8* __restrict__ out_q8, float* __restrict__ out_scale, int64_t num_tokens,
    int heads, float eps, float scale_floor) {
  __shared__ int maxima[Threads / 64];
  const int t = threadIdx.x;
  const int64_t row = blockIdx.x;
  if (row >= num_tokens) return;

  const int64_t row_b8 = row * (static_cast<int64_t>(heads) * 16);
  const int lane16 = t & 15;
  int peak = 0;

  B8 w_shared{};
  if constexpr (!kPerHeadWeight) {
    w_shared = weight[lane16];
  }

  B8 y[HeadsPerGroup];
#pragma unroll
  for (int i = 0; i < HeadsPerGroup; ++i) {
    const int64_t b8_idx = t + i * Threads;
    const int64_t off = row_b8 + b8_idx;
    const B8 a = x[off];
    const B8 g = gate[off];
    const B8 w = kPerHeadWeight ? weight[b8_idx] : w_shared;

    float v[8], sq[8], gv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf_to_f32(a[j]);
      sq[j] = v[j] * v[j];
      gv[j] = apply_gate<kUseSilu>(bf_to_f32(g[j]));
    }
    float s = ((sq[0] + sq[2]) + (sq[4] + sq[6])) +
              ((sq[1] + sq[3]) + (sq[5] + sq[7]));
    s = dpp_sum16(s);
    const float var = s * (1.f / 128.f) + eps;
    const float inv = kRoundAway ? __builtin_amdgcn_rsqf(var)
                                 : (1.f / __builtin_amdgcn_sqrtf(var));

    B8 out_vec;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 z = pk_bf16x2(v[j] * inv * bf_to_f32(w[j]) * gv[j],
                             v[j + 1] * inv * bf_to_f32(w[j + 1]) * gv[j + 1]);
      out_vec[j] = z[0];
      out_vec[j + 1] = z[1];
      if constexpr (kQuantInt8) {
        peak = max(peak, max(static_cast<int>(z[0] & 0x7fffU),
                             static_cast<int>(z[1] & 0x7fffU)));
      }
    }
    if constexpr (kQuantInt8) {
      y[i] = out_vec;
    } else {
      reinterpret_cast<B8*>(out_bf16)[off] = out_vec;
    }
  }

  if constexpr (kQuantInt8) {
    peak = dpp_max64_int(peak);
    if ((t & 63) == 0) maxima[t >> 6] = peak;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Threads / 64; ++w) {
      peak = max(peak, maxima[w]);
    }
    const float mx = fmaxf(bf_to_f32(static_cast<BF>(peak)), scale_floor);
    const float fac = 127.f / mx;
    if (t == 0) out_scale[row] = mx / 127.f;

#pragma unroll
    for (int i = 0; i < HeadsPerGroup; ++i) {
      out_q8[row_b8 + t + i * Threads] = pack_q8_from_bf16<kRoundAway>(y[i], fac);
    }
  }
}

// Generic kernel supporting ANY H >= 1 (D=128) with ZERO scratch spill!
template <int Threads, int MaxPassesReg, bool kQuantInt8, bool kUseSilu,
          bool kPerHeadWeight, bool kRoundAway>
__global__ __launch_bounds__(Threads) void kda_rms_norm_gated_generic_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, BF* __restrict__ out_bf16,
    Q8* __restrict__ out_q8, float* __restrict__ out_scale, int64_t num_tokens,
    int heads, float eps, float scale_floor) {
  __shared__ int maxima[Threads / 64];
  const int t = threadIdx.x;
  const int64_t row = blockIdx.x;
  if (row >= num_tokens) return;

  const int total_b8 = heads * 16;
  const int64_t row_b8 = row * static_cast<int64_t>(total_b8);
  const int lane16 = t & 15;
  int peak = 0;

  B8 w_shared{};
  if constexpr (!kPerHeadWeight) {
    w_shared = weight[lane16];
  }

  auto compute_b8 = [&](int b8_idx) -> B8 {
    const int64_t off = row_b8 + b8_idx;
    const B8 a = x[off];
    const B8 g = gate[off];
    const B8 w = kPerHeadWeight ? weight[b8_idx] : w_shared;
    float v[8], sq[8], gv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf_to_f32(a[j]);
      sq[j] = v[j] * v[j];
      gv[j] = apply_gate<kUseSilu>(bf_to_f32(g[j]));
    }
    float s = ((sq[0] + sq[2]) + (sq[4] + sq[6])) +
              ((sq[1] + sq[3]) + (sq[5] + sq[7]));
    s = dpp_sum16(s);
    const float var = s * (1.f / 128.f) + eps;
    const float inv = kRoundAway ? __builtin_amdgcn_rsqf(var)
                                 : (1.f / __builtin_amdgcn_sqrtf(var));
    B8 out_vec;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 z = pk_bf16x2(v[j] * inv * bf_to_f32(w[j]) * gv[j],
                             v[j + 1] * inv * bf_to_f32(w[j + 1]) * gv[j + 1]);
      out_vec[j] = z[0];
      out_vec[j + 1] = z[1];
    }
    return out_vec;
  };

  const int num_passes = (total_b8 + Threads - 1) / Threads;
  B8 y_reg[MaxPassesReg];

#pragma unroll
  for (int p = 0; p < MaxPassesReg; ++p) {
    const int b8_idx = t + p * Threads;
    if (b8_idx < total_b8) {
      const B8 out_vec = compute_b8(b8_idx);
      if constexpr (kQuantInt8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          peak = max(peak, static_cast<int>(out_vec[j] & 0x7fffU));
        }
        y_reg[p] = out_vec;
      } else {
        reinterpret_cast<B8*>(out_bf16)[row_b8 + b8_idx] = out_vec;
      }
    }
  }

  for (int p = MaxPassesReg; p < num_passes; ++p) {
    const int b8_idx = t + p * Threads;
    if (b8_idx < total_b8) {
      const B8 out_vec = compute_b8(b8_idx);
      if constexpr (kQuantInt8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          peak = max(peak, static_cast<int>(out_vec[j] & 0x7fffU));
        }
      } else {
        reinterpret_cast<B8*>(out_bf16)[row_b8 + b8_idx] = out_vec;
      }
    }
  }

  if constexpr (kQuantInt8) {
    peak = dpp_max64_int(peak);
    if ((t & 63) == 0) maxima[t >> 6] = peak;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Threads / 64; ++w) peak = max(peak, maxima[w]);
    const float mx = fmaxf(bf_to_f32(static_cast<BF>(peak)), scale_floor);
    const float fac = 127.f / mx;
    if (t == 0) out_scale[row] = mx / 127.f;

#pragma unroll
    for (int p = 0; p < MaxPassesReg; ++p) {
      const int b8_idx = t + p * Threads;
      if (b8_idx < total_b8) {
        out_q8[row_b8 + b8_idx] = pack_q8_from_bf16<kRoundAway>(y_reg[p], fac);
      }
    }
    for (int p = MaxPassesReg; p < num_passes; ++p) {
      const int b8_idx = t + p * Threads;
      if (b8_idx < total_b8) {
        const B8 out_vec = compute_b8(b8_idx);
        out_q8[row_b8 + b8_idx] = pack_q8_from_bf16<kRoundAway>(out_vec, fac);
      }
    }
  }
}

// gfx946 Zero-LDS, Zero-Barrier 8-Lane/Head BF16 Epilogue for ALL H % 4 == 0 (incl. H=32, 48 TP2!)
// and small/medium T (adaptive 2D grid.y head split + hipDie0 for tiny T).
template <int kThreads, bool kUseSilu, bool kPerHeadWeight, bool kRoundAway>
__global__ __launch_bounds__(kThreads) void kda_rms_norm_gated_bf16_946_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, B8* __restrict__ out_bf16,
    int64_t num_tokens, int heads, int heads_per_cta, float eps) {
#if defined(__gfx946__)
  constexpr int kTokPerCta = (kThreads / 64) * 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = (kThreads == 64) ? 0 : get_wave_id_uniform();
  const int wlane = tid & 63;
  const int tok_in_w = wlane >> 5;       // 0..1
  const int h_in_w = (wlane >> 3) & 3;   // 0..3
  const int lane8 = wlane & 7;           // 0..7 (16 BF16 = 2x B8 dwordx4 per lane!)
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kTokPerCta + wave * 2 + tok_in_w;
  if (row >= num_tokens) return;

  const int h_begin = static_cast<int>(blockIdx.y) * heads_per_cta;
  const int h_end = (h_begin + heads_per_cta < heads) ? (h_begin + heads_per_cta) : heads;
  const int64_t row_b8 = row * static_cast<int64_t>(heads) * 16;

  B8 w0_sh{}, w1_sh{};
  if constexpr (!kPerHeadWeight) {
    w0_sh = weight[lane8 * 2 + 0];
    w1_sh = weight[lane8 * 2 + 1];
  }

  for (int h = h_begin + h_in_w; h < h_end; h += 4) {
    const int64_t h_b8 = static_cast<int64_t>(h) * 16 + lane8 * 2;
    const B8 a0 = x[row_b8 + h_b8 + 0];
    const B8 a1 = x[row_b8 + h_b8 + 1];
    const B8 g0 = gate[row_b8 + h_b8 + 0];
    const B8 g1 = gate[row_b8 + h_b8 + 1];
    const B8 w0 = kPerHeadWeight ? weight[h_b8 + 0] : w0_sh;
    const B8 w1 = kPerHeadWeight ? weight[h_b8 + 1] : w1_sh;

    float v[16], gv[16];
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j]     = bf_to_f32(a0[j]);
      v[j + 8] = bf_to_f32(a1[j]);
      s0 = fmaf(v[j], v[j], s0);
      s1 = fmaf(v[j + 8], v[j + 8], s1);
      gv[j]     = apply_gate<kUseSilu>(bf_to_f32(g0[j]));
      gv[j + 8] = apply_gate<kUseSilu>(bf_to_f32(g1[j]));
    }
    float s = s0 + s1;
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0xb1, 15, 15, true));
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0x4e, 15, 15, true));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x101F));
    const float var = s * (1.f / 128.f) + eps;
    const float inv = kRoundAway ? __builtin_amdgcn_rsqf(var)
                                 : (1.f / __builtin_amdgcn_sqrtf(var));

    B8 y0_b8, y1_b8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const B2 z0 = pk_bf16x2(v[2 * j] * inv * bf_to_f32(w0[2 * j]) * gv[2 * j],
                              v[2 * j + 1] * inv * bf_to_f32(w0[2 * j + 1]) * gv[2 * j + 1]);
      const B2 z1 = pk_bf16x2(v[8 + 2 * j] * inv * bf_to_f32(w1[2 * j]) * gv[8 + 2 * j],
                              v[8 + 2 * j + 1] * inv * bf_to_f32(w1[2 * j + 1]) * gv[8 + 2 * j + 1]);
      y0_b8[2 * j] = z0[0]; y0_b8[2 * j + 1] = z0[1];
      y1_b8[2 * j] = z1[0]; y1_b8[2 * j + 1] = z1[1];
    }
    out_bf16[row_b8 + h_b8 + 0] = y0_b8;
    out_bf16[row_b8 + h_b8 + 1] = y1_b8;
  }
#else
  (void)x; (void)gate; (void)weight; (void)out_bf16;
  (void)num_tokens; (void)heads; (void)heads_per_cta; (void)eps;
#endif
  return;
}

// gfx946 LDS-staged 2-pass Per-Token INT8 kernel for H in [13..48]:
// - 256t (4 waves = 4 tokens/CTA), zero cross-wave __syncthreads()!
// - Padded stride 17*B8 (272B) per head eliminates 64-bank conflicts on gfx946 LDS.
// - Per-lane peak accumulation across all heads -> single dpp_max64_int at end, VGPR < 48!
template <int kMaxHeads, bool kUseSilu, bool kPerHeadWeight, bool kRoundAway>
__global__ __launch_bounds__(256) void kda_rms_norm_gated_int8_lds_946_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, Q8* __restrict__ out_q8,
    float* __restrict__ out_scale, int64_t num_tokens, int heads, float eps,
    float scale_floor) {
#if defined(__gfx946__)
  __shared__ B8 y_lds[4][kMaxHeads * 17];
  const int wave = get_wave_id_uniform();
  const int wlane = static_cast<int>(threadIdx.x) & 63;
  const int head_in_wave = wlane >> 4;  // 0..3
  const int lane16 = wlane & 15;        // 0..15
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + wave;
  if (row >= num_tokens) return;

  const int total_b8 = heads * 16;
  const int64_t row_b8 = row * static_cast<int64_t>(total_b8);
  B8* my_lds = y_lds[wave];

  B8 w_shared{};
  if constexpr (!kPerHeadWeight) {
    w_shared = weight[lane16];
  }

  B2s peak_b2 = {0, 0};
  auto abs_b2 = [](B2s pr) -> B2s {
    uint32_t u = __builtin_bit_cast(uint32_t, pr) & 0x7FFF7FFFu;
    return __builtin_bit_cast(B2s, u);
  };

  for (int h = head_in_wave; h < heads; h += 4) {
    const int b8_idx = h * 16 + lane16;
    const int64_t off = row_b8 + b8_idx;
    const B8 a = x[off];
    const B8 g = gate[off];
    const B8 w = kPerHeadWeight ? weight[b8_idx] : w_shared;

    float v[8], sq[8], gv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf_to_f32(a[j]);
      sq[j] = v[j] * v[j];
      gv[j] = apply_gate<kUseSilu>(bf_to_f32(g[j]));
    }
    float s = ((sq[0] + sq[2]) + (sq[4] + sq[6])) +
              ((sq[1] + sq[3]) + (sq[5] + sq[7]));
    s = dpp_sum16(s);
    const float var = s * (1.f / 128.f) + eps;
    const float inv = kRoundAway ? __builtin_amdgcn_rsqf(var)
                                 : (1.f / __builtin_amdgcn_sqrtf(var));

    B8 out_vec;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t u = pk_bf16_u32(
          v[2 * j] * inv * bf_to_f32(w[2 * j]) * gv[2 * j],
          v[2 * j + 1] * inv * bf_to_f32(w[2 * j + 1]) * gv[2 * j + 1]);
      const B2 z = __builtin_bit_cast(B2, u);
      out_vec[2 * j] = z[0];
      out_vec[2 * j + 1] = z[1];
      peak_b2 = __builtin_hcu_pk_max_bf16(peak_b2, abs_b2(__builtin_bit_cast(B2s, u)), 0, 3);
    }
    my_lds[h * 17 + lane16] = out_vec;
  }

  const uint32_t pu = __builtin_bit_cast(uint32_t, peak_b2);
  int peak = max(static_cast<int>(pu & 0x7fffu), static_cast<int>((pu >> 16) & 0x7fffu));
  peak = dpp_max64_int(peak);
  const float mx = fmaxf(bf_to_f32(static_cast<BF>(peak)), scale_floor);
  const float fac = 127.f / mx;
  if (wlane == 0) out_scale[row] = mx / 127.f;

  for (int h = head_in_wave; h < heads; h += 4) {
    const B8 yv = my_lds[h * 17 + lane16];
    out_q8[row_b8 + h * 16 + lane16] = pack_q8_from_bf16<kRoundAway>(yv, fac);
  }
#else
  (void)x; (void)gate; (void)weight; (void)out_q8; (void)out_scale;
  (void)num_tokens; (void)heads; (void)eps; (void)scale_floor;
#endif
  return;
}

// gfx946 Zero-LDS, Zero-Barrier 8-Lane/Head U4 (16B) Per-Token INT8 Packers & Kernels:
//   - 2wpt (2 tokens/wave, permlane16_swap_b32 32-lane half-wave max reduction): H in {12, 16, 24}
//   - 1wpt (1 token/wave, permlane16+32_swap 64-lane max reduction): H in {32, 48}
//   - cta_u4 (1 token/CTA, 8-lane/head U4): H=96
template <bool kRoundAway>
__device__ __forceinline__ U4 pack_q16_from_b2s_946(const B2s (&y_pk)[8], float fac) {
  uint32_t out_w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t u0 = __builtin_bit_cast(uint32_t, y_pk[2 * k + 0]);
    const uint32_t u1 = __builtin_bit_cast(uint32_t, y_pk[2 * k + 1]);
    float v0 = bf_lo_u32(u0) * fac, v1 = bf_hi_u32(u0) * fac;
    float v2 = bf_lo_u32(u1) * fac, v3 = bf_hi_u32(u1) * fac;
    float r0, r1, r2, r3;
    if constexpr (kRoundAway) {
      r0 = copysignf(floorf(fabsf(v0) + 0.5f), v0);
      r1 = copysignf(floorf(fabsf(v1) + 0.5f), v1);
      r2 = copysignf(floorf(fabsf(v2) + 0.5f), v2);
      r3 = copysignf(floorf(fabsf(v3) + 0.5f), v3);
    } else {
      r0 = rintf(v0); r1 = rintf(v1); r2 = rintf(v2); r3 = rintf(v3);
    }
    const uint32_t p01 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pk_i16(r0, r1));
    const uint32_t p23 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pk_i16(r2, r3));
    out_w[k] = __builtin_amdgcn_perm(p23, p01, 0x06040200u);
  }
  return {out_w[0], out_w[1], out_w[2], out_w[3]};
}

template <int kThreads, int kPasses, bool kUseSilu, bool kPerHeadWeight, bool kRoundAway>
__global__ __launch_bounds__(kThreads) void kda_rms_norm_gated_int8_2wpt_946_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, U4* __restrict__ out_q16,
    float* __restrict__ out_scale, int64_t num_tokens, float eps, float scale_floor) {
#if defined(__gfx946__)
  constexpr int kTokPerCta = (kThreads / 64) * 2;
  constexpr int H = kPasses * 4;
  const int w = (kThreads == 64) ? 0 : get_wave_id_uniform();
  const int wlane = static_cast<int>(threadIdx.x) & 63;
  const int tok_in_w = wlane >> 5;
  const int h_in_w = (wlane >> 3) & 3;
  const int lane8 = wlane & 7;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kTokPerCta + w * 2 + tok_in_w;
  if (row >= num_tokens) return;

  const int64_t row_b8 = row * static_cast<int64_t>(H) * 16;
  const int64_t row_u4 = row * static_cast<int64_t>(H) * 8;
  B8 w0_sh{}, w1_sh{};
  if constexpr (!kPerHeadWeight) {
    w0_sh = weight[lane8 * 2 + 0];
    w1_sh = weight[lane8 * 2 + 1];
  }
  auto abs_b2 = [](B2s pr) -> B2s {
    return __builtin_bit_cast(B2s, __builtin_bit_cast(uint32_t, pr) & 0x7FFF7FFFu);
  };

  B2s y_store[kPasses][8];
  B2s peak_b2 = {0, 0};
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int h = p * 4 + h_in_w;
    const int64_t h_b8 = static_cast<int64_t>(h) * 16 + lane8 * 2;
    const B8 a0 = x[row_b8 + h_b8 + 0], a1 = x[row_b8 + h_b8 + 1];
    const B8 g0 = gate[row_b8 + h_b8 + 0], g1 = gate[row_b8 + h_b8 + 1];
    const B8 w0 = kPerHeadWeight ? weight[h_b8 + 0] : w0_sh;
    const B8 w1 = kPerHeadWeight ? weight[h_b8 + 1] : w1_sh;
    float v[16], gv[16];
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf_to_f32(a0[j]); v[j + 8] = bf_to_f32(a1[j]);
      s0 = fmaf(v[j], v[j], s0); s1 = fmaf(v[j + 8], v[j + 8], s1);
      gv[j] = apply_gate<kUseSilu>(bf_to_f32(g0[j]));
      gv[j + 8] = apply_gate<kUseSilu>(bf_to_f32(g1[j]));
    }
    float s = s0 + s1;
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0xb1, 15, 15, true));
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0x4e, 15, 15, true));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x101F));
    const float var = s * (1.f / 128.f) + eps;
    const float inv = kRoundAway ? __builtin_amdgcn_rsqf(var) : (1.f / __builtin_amdgcn_sqrtf(var));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t u0 = pk_bf16_u32(v[2 * j] * inv * bf_to_f32(w0[2 * j]) * gv[2 * j],
                                      v[2 * j + 1] * inv * bf_to_f32(w0[2 * j + 1]) * gv[2 * j + 1]);
      const uint32_t u1 = pk_bf16_u32(v[8 + 2 * j] * inv * bf_to_f32(w1[2 * j]) * gv[8 + 2 * j],
                                      v[8 + 2 * j + 1] * inv * bf_to_f32(w1[2 * j + 1]) * gv[8 + 2 * j + 1]);
      y_store[p][j]     = __builtin_bit_cast(B2s, u0);
      y_store[p][4 + j] = __builtin_bit_cast(B2s, u1);
      peak_b2 = __builtin_hcu_pk_max_bf16(peak_b2, abs_b2(y_store[p][j]), 0, 3);
      peak_b2 = __builtin_hcu_pk_max_bf16(peak_b2, abs_b2(y_store[p][4 + j]), 0, 3);
    }
  }
  const uint32_t pu = __builtin_bit_cast(uint32_t, peak_b2);
  int pk = max(static_cast<int>(pu & 0x7fffu), static_cast<int>((pu >> 16) & 0x7fffu));
  pk = max(pk, __builtin_amdgcn_mov_dpp(pk, 0xb1, 15, 15, true));
  pk = max(pk, __builtin_amdgcn_mov_dpp(pk, 0x4e, 15, 15, true));
  pk = max(pk, __builtin_amdgcn_mov_dpp(pk, 0x124, 15, 15, true));
  pk = max(pk, __builtin_amdgcn_mov_dpp(pk, 0x128, 15, 15, true));
  const U2 r16 = __builtin_hcu_permlane16_swap_b32(static_cast<uint32_t>(pk), static_cast<uint32_t>(pk), false, false);
  pk = max(static_cast<int>(r16[0]), static_cast<int>(r16[1]));

  const float mx = fmaxf(bf_to_f32(static_cast<BF>(pk)), scale_floor);
  const float fac = 127.f / mx;
  if ((wlane & 31) == 0) out_scale[row] = mx / 127.f;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int h = p * 4 + h_in_w;
    out_q16[row_u4 + static_cast<int64_t>(h) * 8 + lane8] = pack_q16_from_b2s_946<kRoundAway>(y_store[p], fac);
  }
#else
  (void)x; (void)gate; (void)weight; (void)out_q16; (void)out_scale;
  (void)num_tokens; (void)eps; (void)scale_floor;
#endif
  return;
}

template <int kThreads, int kPasses, bool kUseSilu, bool kPerHeadWeight, bool kRoundAway>
__global__ __launch_bounds__(kThreads) void kda_rms_norm_gated_int8_1wpt_946_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, U4* __restrict__ out_q16,
    float* __restrict__ out_scale, int64_t num_tokens, float eps, float scale_floor) {
#if defined(__gfx946__)
  constexpr int kWaves = kThreads / 64;
  constexpr int H = kPasses * 8;
  const int w = (kThreads == 64) ? 0 : get_wave_id_uniform();
  const int wlane = static_cast<int>(threadIdx.x) & 63;
  const int h_in_w = wlane >> 3;
  const int lane8 = wlane & 7;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWaves + w;
  if (row >= num_tokens) return;

  const int64_t row_b8 = row * static_cast<int64_t>(H) * 16;
  const int64_t row_u4 = row * static_cast<int64_t>(H) * 8;
  B8 w0_sh{}, w1_sh{};
  if constexpr (!kPerHeadWeight) {
    w0_sh = weight[lane8 * 2 + 0];
    w1_sh = weight[lane8 * 2 + 1];
  }
  auto abs_b2 = [](B2s pr) -> B2s {
    return __builtin_bit_cast(B2s, __builtin_bit_cast(uint32_t, pr) & 0x7FFF7FFFu);
  };

  B2s y_store[kPasses][8];
  B2s peak_b2 = {0, 0};
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int h = p * 8 + h_in_w;
    const int64_t h_b8 = static_cast<int64_t>(h) * 16 + lane8 * 2;
    const B8 a0 = x[row_b8 + h_b8 + 0], a1 = x[row_b8 + h_b8 + 1];
    const B8 g0 = gate[row_b8 + h_b8 + 0], g1 = gate[row_b8 + h_b8 + 1];
    const B8 w0 = kPerHeadWeight ? weight[h_b8 + 0] : w0_sh;
    const B8 w1 = kPerHeadWeight ? weight[h_b8 + 1] : w1_sh;
    float v[16], gv[16];
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf_to_f32(a0[j]); v[j + 8] = bf_to_f32(a1[j]);
      s0 = fmaf(v[j], v[j], s0); s1 = fmaf(v[j + 8], v[j + 8], s1);
      gv[j] = apply_gate<kUseSilu>(bf_to_f32(g0[j]));
      gv[j + 8] = apply_gate<kUseSilu>(bf_to_f32(g1[j]));
    }
    float s = s0 + s1;
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0xb1, 15, 15, true));
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0x4e, 15, 15, true));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x101F));
    const float var = s * (1.f / 128.f) + eps;
    const float inv = kRoundAway ? __builtin_amdgcn_rsqf(var) : (1.f / __builtin_amdgcn_sqrtf(var));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t u0 = pk_bf16_u32(v[2 * j] * inv * bf_to_f32(w0[2 * j]) * gv[2 * j],
                                      v[2 * j + 1] * inv * bf_to_f32(w0[2 * j + 1]) * gv[2 * j + 1]);
      const uint32_t u1 = pk_bf16_u32(v[8 + 2 * j] * inv * bf_to_f32(w1[2 * j]) * gv[8 + 2 * j],
                                      v[8 + 2 * j + 1] * inv * bf_to_f32(w1[2 * j + 1]) * gv[8 + 2 * j + 1]);
      y_store[p][j]     = __builtin_bit_cast(B2s, u0);
      y_store[p][4 + j] = __builtin_bit_cast(B2s, u1);
      peak_b2 = __builtin_hcu_pk_max_bf16(peak_b2, abs_b2(y_store[p][j]), 0, 3);
      peak_b2 = __builtin_hcu_pk_max_bf16(peak_b2, abs_b2(y_store[p][4 + j]), 0, 3);
    }
  }
  const uint32_t pu = __builtin_bit_cast(uint32_t, peak_b2);
  int pk = max(static_cast<int>(pu & 0x7fffu), static_cast<int>((pu >> 16) & 0x7fffu));
  pk = dpp_max64_int(pk);
  const float mx = fmaxf(bf_to_f32(static_cast<BF>(pk)), scale_floor);
  const float fac = 127.f / mx;
  if (wlane == 0) out_scale[row] = mx / 127.f;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int h = p * 8 + h_in_w;
    out_q16[row_u4 + static_cast<int64_t>(h) * 8 + lane8] = pack_q16_from_b2s_946<kRoundAway>(y_store[p], fac);
  }
#else
  (void)x; (void)gate; (void)weight; (void)out_q16; (void)out_scale;
  (void)num_tokens; (void)eps; (void)scale_floor;
#endif
  return;
}

template <int kThreads, int kPasses, bool kUseSilu, bool kPerHeadWeight, bool kRoundAway>
__global__ __launch_bounds__(kThreads) void kda_rms_norm_gated_int8_cta_u4_946_kernel(
    const B8* __restrict__ x, const B8* __restrict__ gate,
    const B8* __restrict__ weight, U4* __restrict__ out_q16,
    float* __restrict__ out_scale, int64_t num_tokens, float eps, float scale_floor) {
#if defined(__gfx946__)
  __shared__ int wmax[kThreads / 64];
  const int tid = static_cast<int>(threadIdx.x);
  const int w = get_wave_id_uniform();
  const int wlane = tid & 63;
  const int lane8 = tid & 7;
  const int h_base = tid >> 3;
  const int64_t row = blockIdx.x;
  if (row >= num_tokens) return;
  constexpr int kHeadsPerPass = kThreads / 8;
  constexpr int H = kHeadsPerPass * kPasses;
  const int64_t row_b8 = row * static_cast<int64_t>(H) * 16;
  const int64_t row_u4 = row * static_cast<int64_t>(H) * 8;
  B8 w0_sh{}, w1_sh{};
  if constexpr (!kPerHeadWeight) {
    w0_sh = weight[lane8 * 2 + 0];
    w1_sh = weight[lane8 * 2 + 1];
  }
  auto abs_b2 = [](B2s pr) -> B2s {
    return __builtin_bit_cast(B2s, __builtin_bit_cast(uint32_t, pr) & 0x7FFF7FFFu);
  };
  B2s y_store[kPasses][8];
  B2s peak_b2 = {0, 0};
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int h = p * kHeadsPerPass + h_base;
    const int64_t h_b8 = static_cast<int64_t>(h) * 16 + lane8 * 2;
    const B8 a0 = x[row_b8 + h_b8 + 0], a1 = x[row_b8 + h_b8 + 1];
    const B8 g0 = gate[row_b8 + h_b8 + 0], g1 = gate[row_b8 + h_b8 + 1];
    const B8 w0 = kPerHeadWeight ? weight[h_b8 + 0] : w0_sh;
    const B8 w1 = kPerHeadWeight ? weight[h_b8 + 1] : w1_sh;
    float v[16], gv[16];
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf_to_f32(a0[j]); v[j + 8] = bf_to_f32(a1[j]);
      s0 = fmaf(v[j], v[j], s0); s1 = fmaf(v[j + 8], v[j + 8], s1);
      gv[j] = apply_gate<kUseSilu>(bf_to_f32(g0[j]));
      gv[j + 8] = apply_gate<kUseSilu>(bf_to_f32(g1[j]));
    }
    float s = s0 + s1;
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0xb1, 15, 15, true));
    s += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(s), 0x4e, 15, 15, true));
    s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 0x101F));
    const float var = s * (1.f / 128.f) + eps;
    const float inv = kRoundAway ? __builtin_amdgcn_rsqf(var) : (1.f / __builtin_amdgcn_sqrtf(var));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t u0 = pk_bf16_u32(v[2 * j] * inv * bf_to_f32(w0[2 * j]) * gv[2 * j],
                                      v[2 * j + 1] * inv * bf_to_f32(w0[2 * j + 1]) * gv[2 * j + 1]);
      const uint32_t u1 = pk_bf16_u32(v[8 + 2 * j] * inv * bf_to_f32(w1[2 * j]) * gv[8 + 2 * j],
                                      v[8 + 2 * j + 1] * inv * bf_to_f32(w1[2 * j + 1]) * gv[8 + 2 * j + 1]);
      y_store[p][j]     = __builtin_bit_cast(B2s, u0);
      y_store[p][4 + j] = __builtin_bit_cast(B2s, u1);
      peak_b2 = __builtin_hcu_pk_max_bf16(peak_b2, abs_b2(y_store[p][j]), 0, 3);
      peak_b2 = __builtin_hcu_pk_max_bf16(peak_b2, abs_b2(y_store[p][4 + j]), 0, 3);
    }
  }
  const uint32_t pu = __builtin_bit_cast(uint32_t, peak_b2);
  int pk = max(static_cast<int>(pu & 0x7fffu), static_cast<int>((pu >> 16) & 0x7fffu));
  pk = dpp_max64_int(pk);
  if (wlane == 0) wmax[w] = pk;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kThreads / 64; ++i) pk = max(pk, wmax[i]);
  const float mx = fmaxf(bf_to_f32(static_cast<BF>(pk)), scale_floor);
  const float fac = 127.f / mx;
  if (tid == 0) out_scale[row] = mx / 127.f;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int h = p * kHeadsPerPass + h_base;
    out_q16[row_u4 + static_cast<int64_t>(h) * 8 + lane8] = pack_q16_from_b2s_946<kRoundAway>(y_store[p], fac);
  }
#else
  (void)x; (void)gate; (void)weight; (void)out_q16; (void)out_scale;
  (void)num_tokens; (void)eps; (void)scale_floor;
#endif
  return;
}

template <bool kQuantInt8, bool kUseSilu, bool kPerHeadWeight, bool kRoundAway>
hipError_t dispatch_epilogue(const B8* x, const B8* gate, const B8* weight,
                             BF* out_bf16, Q8* out_q8, float* out_scale,
                             int64_t num_tokens, int heads, float eps,
                             float scale_floor, hipStream_t stream) {
  if (num_tokens <= 0) return hipSuccess;
  const bool is946 = is_device_gfx946();

  // gfx946 8-lane/head BF16 (2x B8 dwordx4 coalesced R+W) for large-T (T >= 2048: 1,800-1,914 GB/s!)
  // Small-T (< 2048) uses exact single-CTA-per-token kernels (7.5-8.5 us HIP Graph, at launch floor!).
  if constexpr (!kQuantInt8) {
    if (is946 && (heads & 3) == 0 && num_tokens >= 2048) {
      B8* out_b8 = reinterpret_cast<B8*>(out_bf16);
      dim3 grid(static_cast<unsigned int>((num_tokens + 7) / 8), 1, 1);
      kda_rms_norm_gated_bf16_946_kernel<256, kUseSilu, kPerHeadWeight, kRoundAway>
          <<<grid, 256, 0, stream>>>(x, gate, weight, out_b8, num_tokens, heads, heads, eps);
      return hipGetLastError();
    }
  }

  // gfx946 Zero-LDS Zero-Barrier 8-lane/head U4 (16B) INT8 + permlane16_swap_b32 for T >= 512 (1.24-1.27x win!)
  // Small-T (< 512) or unaligned out_q8 falls through to LDS / wave_tok / exact kernels.
  if constexpr (kQuantInt8) {
    if (is946 && (heads & 3) == 0 && num_tokens >= 512 &&
        ((reinterpret_cast<uintptr_t>(out_q8) & 15u) == 0)) {
      U4* out_q16 = reinterpret_cast<U4*>(out_q8);
      if (heads == 12) {
        kda_rms_norm_gated_int8_2wpt_946_kernel<256, 3, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<static_cast<unsigned int>((num_tokens + 7) / 8), 256, 0, stream>>>(
                x, gate, weight, out_q16, out_scale, num_tokens, eps, scale_floor);
        return hipGetLastError();
      } else if (heads == 24) {
        kda_rms_norm_gated_int8_2wpt_946_kernel<256, 6, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<static_cast<unsigned int>((num_tokens + 7) / 8), 256, 0, stream>>>(
                x, gate, weight, out_q16, out_scale, num_tokens, eps, scale_floor);
        return hipGetLastError();
      } else if (heads == 48) {
        kda_rms_norm_gated_int8_1wpt_946_kernel<256, 6, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<static_cast<unsigned int>((num_tokens + 3) / 4), 256, 0, stream>>>(
                x, gate, weight, out_q16, out_scale, num_tokens, eps, scale_floor);
        return hipGetLastError();
      } else if (heads == 96) {
        kda_rms_norm_gated_int8_cta_u4_946_kernel<384, 2, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
                x, gate, weight, out_q16, out_scale, num_tokens, eps, scale_floor);
        return hipGetLastError();
      } else if (heads == 16) {
        kda_rms_norm_gated_int8_2wpt_946_kernel<256, 4, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<static_cast<unsigned int>((num_tokens + 7) / 8), 256, 0, stream>>>(
                x, gate, weight, out_q16, out_scale, num_tokens, eps, scale_floor);
        return hipGetLastError();
      } else if (heads == 32) {
        kda_rms_norm_gated_int8_1wpt_946_kernel<256, 4, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<static_cast<unsigned int>((num_tokens + 3) / 4), 256, 0, stream>>>(
                x, gate, weight, out_q16, out_scale, num_tokens, eps, scale_floor);
        return hipGetLastError();
      }
    }
    if (is946 && num_tokens >= 256 && heads > 12 && heads <= 24) {
      const unsigned int grid_x = static_cast<unsigned int>((num_tokens + 3) / 4);
      kda_rms_norm_gated_int8_lds_946_kernel<24, kUseSilu, kPerHeadWeight, kRoundAway>
          <<<grid_x, 256, 0, stream>>>(x, gate, weight, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
      return hipGetLastError();
    }
  }

  const bool use_wave_tok = is946
      ? (num_tokens >= 256 && heads <= 24)
      : ((heads <= 16 && num_tokens >= 512) || (heads > 16 && heads <= 24 && num_tokens >= 4096));
  if (use_wave_tok) {
    const unsigned int grid_x = static_cast<unsigned int>((num_tokens + 3) / 4);
    const int passes = (heads + 3) / 4;
    switch (passes) {
      case 1:
        kda_rms_norm_gated_wave_token_kernel<1, kQuantInt8, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<grid_x, 256, 0, stream>>>(x, gate, weight, out_bf16, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
        return hipGetLastError();
      case 2:
        kda_rms_norm_gated_wave_token_kernel<2, kQuantInt8, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<grid_x, 256, 0, stream>>>(x, gate, weight, out_bf16, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
        return hipGetLastError();
      case 3:
        kda_rms_norm_gated_wave_token_kernel<3, kQuantInt8, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<grid_x, 256, 0, stream>>>(x, gate, weight, out_bf16, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
        return hipGetLastError();
      case 4:
        kda_rms_norm_gated_wave_token_kernel<4, kQuantInt8, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<grid_x, 256, 0, stream>>>(x, gate, weight, out_bf16, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
        return hipGetLastError();
      case 5:
        kda_rms_norm_gated_wave_token_kernel<5, kQuantInt8, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<grid_x, 256, 0, stream>>>(x, gate, weight, out_bf16, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
        return hipGetLastError();
      case 6:
        kda_rms_norm_gated_wave_token_kernel<6, kQuantInt8, kUseSilu, kPerHeadWeight, kRoundAway>
            <<<grid_x, 256, 0, stream>>>(x, gate, weight, out_bf16, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
        return hipGetLastError();
    }
  }

  // Tiny Decode/Verify Epilogue: plain launch avoids MultiDie host overhead (~2-3 us)
  auto launch_exact = [&](auto th_c, auto hpg_c) -> hipError_t {
    constexpr int kTh = decltype(th_c)::value;
    constexpr int kHpg = decltype(hpg_c)::value;
    kda_rms_norm_gated_exact_kernel<kTh, kHpg, kQuantInt8, kUseSilu, kPerHeadWeight, kRoundAway>
        <<<static_cast<unsigned int>(num_tokens), kTh, 0, stream>>>(
            x, gate, weight, out_bf16, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
    return hipGetLastError();
  };

  if (heads == 12)      return launch_exact(std::integral_constant<int, 192>{}, std::integral_constant<int, 1>{});
  else if (heads == 24) return launch_exact(std::integral_constant<int, 192>{}, std::integral_constant<int, 2>{});
  else if (heads == 48) return launch_exact(std::integral_constant<int, 384>{}, std::integral_constant<int, 2>{});
  else if (heads == 96) return launch_exact(std::integral_constant<int, 768>{}, std::integral_constant<int, 2>{});
  else if (heads == 16) return launch_exact(std::integral_constant<int, 256>{}, std::integral_constant<int, 1>{});
  else if (heads == 32) return launch_exact(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{});
  else if (heads == 64) return launch_exact(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{});
  else {
    kda_rms_norm_gated_generic_kernel<256, 4, kQuantInt8, kUseSilu, kPerHeadWeight, kRoundAway>
        <<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            x, gate, weight, out_bf16, out_q8, out_scale, num_tokens, heads, eps, scale_floor);
    return hipGetLastError();
  }
}

}  // namespace

hipError_t launch_kda_rms_norm_gated(const void* x, const void* gate,
                                     const void* weight, void* out_bf16,
                                     void* out_q8, float* out_scale,
                                     int64_t num_tokens, int heads, float eps,
                                     float scale_floor, bool quant_int8,
                                     bool use_silu, bool per_head_weight,
                                     bool round_away, hipStream_t stream) {
  const auto* xb = static_cast<const B8*>(x);
  const auto* gb = static_cast<const B8*>(gate);
  const auto* wb = static_cast<const B8*>(weight);
  auto* ob = static_cast<BF*>(out_bf16);
  auto* oq = static_cast<Q8*>(out_q8);

  int mode = (quant_int8 ? 1 : 0) | (use_silu ? 2 : 0) |
             (per_head_weight ? 4 : 0) | (round_away ? 8 : 0);
  switch (mode) {
    case 0:  return dispatch_epilogue<false, false, false, false>(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 1:  return dispatch_epilogue<true,  false, false, false>(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 2:  return dispatch_epilogue<false, true,  false, false>(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 3:  return dispatch_epilogue<true,  true,  false, false>(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 4:  return dispatch_epilogue<false, false, true,  false>(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 5:  return dispatch_epilogue<true,  false, true,  false>(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 6:  return dispatch_epilogue<false, true,  true,  false>(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 7:  return dispatch_epilogue<true,  true,  true,  false>(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 8:  return dispatch_epilogue<false, false, false, true >(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 9:  return dispatch_epilogue<true,  false, false, true >(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 10: return dispatch_epilogue<false, true,  false, true >(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 11: return dispatch_epilogue<true,  true,  false, true >(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 12: return dispatch_epilogue<false, false, true,  true >(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 13: return dispatch_epilogue<true,  false, true,  true >(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 14: return dispatch_epilogue<false, true,  true,  true >(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    case 15: return dispatch_epilogue<true,  true,  true,  true >(xb, gb, wb, ob, oq, out_scale, num_tokens, heads, eps, scale_floor, stream);
    default: return hipErrorInvalidValue;
  }
}

hipError_t launch_kda_rms_norm_gated_mxfp8(
    const void* x, const void* gate, const void* weight,
    void* out_fp8, void* out_scale_e8m0,
    int64_t num_tokens, int heads, float eps,
    bool use_silu, bool per_head_weight, bool scale_k_major,
    hipStream_t stream) {
  const auto* xb = static_cast<const B8*>(x);
  const auto* gb = static_cast<const B8*>(gate);
  const auto* wb = static_cast<const B8*>(weight);
  auto* of = static_cast<U2*>(out_fp8);
  auto* os = static_cast<uint32_t*>(out_scale_e8m0);
  int mode = (use_silu ? 1 : 0) | (per_head_weight ? 2 : 0) | (scale_k_major ? 4 : 0);
  switch (mode) {
    case 0: return dispatch_epilogue_mxfp8<false, false, false>(xb, gb, wb, of, os, num_tokens, heads, eps, stream);
    case 1: return dispatch_epilogue_mxfp8<true,  false, false>(xb, gb, wb, of, os, num_tokens, heads, eps, stream);
    case 2: return dispatch_epilogue_mxfp8<false, true,  false>(xb, gb, wb, of, os, num_tokens, heads, eps, stream);
    case 3: return dispatch_epilogue_mxfp8<true,  true,  false>(xb, gb, wb, of, os, num_tokens, heads, eps, stream);
    case 4: return dispatch_epilogue_mxfp8<false, false, true >(xb, gb, wb, of, os, num_tokens, heads, eps, stream);
    case 5: return dispatch_epilogue_mxfp8<true,  false, true >(xb, gb, wb, of, os, num_tokens, heads, eps, stream);
    case 6: return dispatch_epilogue_mxfp8<false, true,  true >(xb, gb, wb, of, os, num_tokens, heads, eps, stream);
    case 7: return dispatch_epilogue_mxfp8<true,  true,  true >(xb, gb, wb, of, os, num_tokens, heads, eps, stream);
    default: return hipErrorInvalidValue;
  }
}

}  // namespace kda
}  // namespace lightop
