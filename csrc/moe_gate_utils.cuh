// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "hcu_mmac.h"
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <cstdint>
#include <type_traits>

#if defined(__gfx938__) || defined(__gfx946__)
constexpr float LOG2_E_VAL = 1.44269504089f;
__device__ inline float exp_func(float x) {
  return __builtin_amdgcn_exp2f(x * LOG2_E_VAL);
}
#else
__device__ inline float exp_func(float x) { return __expf(x); }
#endif

namespace at {
namespace native {

// Helpers used by the BF16 mega-gate implementation.
// Keep the standalone sqrtsoftplus gate kernel in its original source file.
// BF16/FP16 matrix instructions are shared with GEMM.
using half2_t = __attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16;
using half4_t = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;
using v4bh = __attribute__((__vector_size__(4 * sizeof(short)))) short;
using float4_t = __attribute__((__vector_size__(4 * sizeof(float)))) float;
struct half4x2 {
  half4_t data[2];
};

struct half2x4 {
  half2_t data[4];
};

template <bool is_half = true>
inline __device__ void builtin_amdgcn_mmac(const half4_t& reg_a,
                                           const half4_t& reg_b,
                                           float4_t& reg_c) {
#if defined(__gfx936__) || (defined(__gfx928__) || defined(__gfx92a__))
  if constexpr (is_half)
    reg_c = HCU_MMAC_F32_F16(reg_a, reg_b, reg_c);
  else
    reg_c = HCU_MMAC_F32_BF16(*(v4bh*)&reg_a,
                                                   *(v4bh*)&reg_b, reg_c);
#elif defined(__gfx938__) || defined(__gfx946__)
  if constexpr (is_half)
    reg_c = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(reg_a, reg_b, reg_c,
                                                        false, false);
  else
    reg_c = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        *(v4bh*)&reg_a, *(v4bh*)&reg_b, reg_c, false, false);
#endif
}

#ifndef USE_ROCM
#define LIGHTOP_SHFL_XOR_WIDTH(var, lane_mask, width) \
  __shfl_xor_sync(uint32_t(-1), var, lane_mask, width)
#define LIGHTOP_SHFL_BCAST_WIDTH(var, src_lane, width) \
  __shfl_sync(uint32_t(-1), var, src_lane, width)
#else
#define LIGHTOP_SHFL_XOR_WIDTH(var, lane_mask, width) \
  __shfl_xor(var, lane_mask, width)
#define LIGHTOP_SHFL_BCAST_WIDTH(var, src_lane, width) \
  __shfl(var, src_lane, width)
#endif

}  // namespace native
}  // namespace at

namespace at::native::moe_gate {

// Four-element sorting network with a packed permutation. The algorithm is
// adapted to HCU wave widths and LightOp's NaN, tie and normalization contract.
__device__ __forceinline__ void order_pair(float& a, int& ia, float& b,
                                           int& ib) {
  const bool swap = b > a || (b == a && ib < ia);
  const float old_a = a;
  const int old_ia = ia;
  a = swap ? b : a;
  ia = swap ? ib : ia;
  b = swap ? old_a : b;
  ib = swap ? old_ia : ib;
}

__device__ __forceinline__ unsigned sort_four(float4& v) {
  int a = 0, b = 1, c = 2, d = 3;
  order_pair(v.x, a, v.y, b);
  order_pair(v.z, c, v.w, d);
  order_pair(v.x, a, v.z, c);
  order_pair(v.y, b, v.w, d);
  order_pair(v.y, b, v.z, c);
  return unsigned(a | b << 2 | c << 4 | d << 6);
}

template <int EXPERT_CAPACITY, int TOP_K, bool PADDED>
__device__ __forceinline__ void topk_row(
    const float* __restrict__ input, const float* __restrict__ bias,
    const float* __restrict__ logits, const bool* __restrict__ mask,
    float* __restrict__ output, int64_t* __restrict__ ids, int row, int rows,
    int num_experts, bool renormalize, float scale, bool apply_scale, const int64_t* physical_map = nullptr) {
  constexpr int WIDTH = 32;
  static_assert(TOP_K > 0 && TOP_K <= WIDTH);
  static_assert(EXPERT_CAPACITY % (WIDTH * 4) == 0 && EXPERT_CAPACITY <= 512);
  const int experts = PADDED ? num_experts : EXPERT_CAPACITY;
  if (row >= rows) return;
  constexpr int GROUPS = EXPERT_CAPACITY / (WIDTH * 4);
  const int lane = threadIdx.x % WIDTH;
  float4 ranked[GROUPS];
  unsigned permutations[GROUPS];
#pragma unroll
  for (int group = 0; group < GROUPS; ++group) {
    const int first = group * WIDTH * 4 + lane * 4;
    float v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float4 b = {0, 0, 0, 0};
    if (first < experts) {
      // Without a bias, rank raw logits as DeepGEMM does. The activation is
      // monotonic, but rounding its output can otherwise introduce new ties.
      const float* ranking = bias != nullptr ? input : logits;
      const float4 r =
          *reinterpret_cast<const float4*>(ranking + row * experts + first);
      v[0] = r.x;
      v[1] = r.y;
      v[2] = r.z;
      v[3] = r.w;
      if (bias != nullptr) b = *reinterpret_cast<const float4*>(bias + first);
    }
    const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] += bv[i];
      if (v[i] != v[i]) v[i] = INFINITY;
    }
    ranked[group] = {v[0], v[1], v[2], v[3]};
    permutations[group] = sort_four(ranked[group]);
  }
  unsigned cursors = 0;
  int selected = 0;
#pragma unroll
  for (int rank = 0; rank < TOP_K; ++rank) {
    float best = -INFINITY;
    int expert = EXPERT_CAPACITY, local_group = 0;
#pragma unroll
    for (int group = 0; group < GROUPS; ++group) {
      const unsigned cursor = (cursors >> (3 * group)) & 7;
      const int first = group * WIDTH * 4 + lane * 4;
      const float4 v = ranked[group];
      const float value = (cursor & 2) ? ((cursor & 1) ? v.w : v.z)
                                       : ((cursor & 1) ? v.y : v.x);
      const int candidate = first + ((permutations[group] >> (2 * cursor)) & 3);
      if (cursor < 4 && first < experts &&
          (value > best || (value == best && candidate < expert))) {
        best = value;
        expert = candidate;
        local_group = group;
      }
    }
    const int local_expert = expert;
    {
      // Canonicalize signed zero so the integer order preserves float ties.
      // NaNs have already become +Inf, matching the existing gate contract.
      unsigned bits = __float_as_uint(best == 0.0f ? 0.0f : best);
      const unsigned ordered =
          (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
      unsigned long long key =
          (static_cast<unsigned long long>(ordered) << 32) |
          (0xffffffffu - static_cast<unsigned>(expert));
#pragma unroll
      for (int delta = WIDTH / 2; delta > 0; delta /= 2) {
        const auto other = LIGHTOP_SHFL_XOR_WIDTH(key, delta, WIDTH);
        key = other > key ? other : key;
      }
      expert = int(0xffffffffu - static_cast<unsigned>(key));
    }
    if (local_expert == expert) cursors += 1u << (3 * local_group);
    if (lane == rank) selected = expert;
  }
  // Re-read only the selected values. Retain the baseline's serial sum
  // order instead of changing it to a tree reduction or adding an epsilon.
  float value = 0.0f;
  if (lane < TOP_K) {
    value = input[row * experts + selected];
  }
  float sum = 0.0f;
#pragma unroll
  for (int rank = 0; rank < TOP_K; ++rank)
    sum += LIGHTOP_SHFL_BCAST_WIDTH(value, rank, WIDTH);
  if (lane < TOP_K) {
    const float norm = renormalize && sum > 0.0f ? sum : 1.0f;
    const bool valid = mask == nullptr || mask[row];
    output[row * TOP_K + lane] =
        valid ? value / norm * (apply_scale ? scale : 1.0f) : 0.0f;
    ids[row * TOP_K + lane] = valid ? (physical_map ? physical_map[selected] : selected) : -1;
  }
}

// Fast log1pf for non-negative ex = exp(x): avoids OCML's ~140-instruction
// software polynomial expansion while keeping sqrtsoftplus within ~5e-7 rel
// error (and exact on 0, +-inf, NaN).
__device__ __forceinline__ float fast_log1pf(float ex) {
#if defined(__gfx938__) || defined(__gfx946__)
  constexpr float kLn2 = 0.69314718056f;
  const float poly =
      ex * fmaf(ex, fmaf(ex, fmaf(ex, fmaf(ex, 0.2f, -0.25f), 0.333333343f),
                         -0.5f),
                1.0f);
  const float hw = __builtin_amdgcn_logf(1.0f + ex) * kLn2;
  return ex < 0.0625f ? poly : hw;
#else
  return log1pf(ex);
#endif
}

// Keep the scoring operation identical to the producer epilogue.  This is
// used by the standalone Top-K path, where logits are materialized once and
// routes are not needed as a second [M,E] scratch tensor.
__device__ __forceinline__ float sqrtsoftplus_score(float x) {
  const float ex = exp_func(x);
  const float sp = fast_log1pf(ex);
  return sqrtf(x > 20.0f ? x : sp);
}

struct alignas(8) bf16x4_t {
  BFloat16 x, y, z, w;
};

template <typename InT>
__device__ __forceinline__ float4 load_logits4(const InT* ptr) {
  if constexpr (std::is_same_v<InT, float>) {
    return *reinterpret_cast<const float4*>(ptr);
  } else {
    const bf16x4_t r = *reinterpret_cast<const bf16x4_t*>(ptr);
    return {float(r.x), float(r.y), float(r.z), float(r.w)};
  }
}

template <typename InT>
__device__ __forceinline__ float load_logit1(const InT* ptr) {
  if constexpr (std::is_same_v<InT, float>) {
    return *ptr;
  } else {
    return float(*ptr);
  }
}

// Standalone Top-K over an already materialized logits matrix.  With bias,
// ranking follows sqrtsoftplus(logits)+bias exactly as the fused producer;
// without bias, ranking remains on raw logits to preserve the existing tie
// contract.  Only selected values are activated for the normalization pass.
template <int EXPERT_CAPACITY, int TOP_K_STATIC, bool PADDED,
          typename InT = float, bool WRITE_FP32_LOGITS = false>
__device__ __forceinline__ void topk_row_from_logits(
    const InT* __restrict__ logits_in,
    float* __restrict__ logits_fp32_out,
    const float* __restrict__ bias,
    const bool* __restrict__ mask,
    float* __restrict__ output,
    int64_t* __restrict__ ids,
    int row, int rows, int num_experts, int runtime_topk,
    bool renormalize, float scale, bool apply_scale,
    const int64_t* __restrict__ physical_map = nullptr) {
  constexpr int WIDTH = 32;
  static_assert(TOP_K_STATIC >= 0 && TOP_K_STATIC <= WIDTH);
  static_assert(EXPERT_CAPACITY % (WIDTH * 4) == 0 && EXPERT_CAPACITY <= 512);
  const int experts = PADDED ? num_experts : EXPERT_CAPACITY;
  const int topk = TOP_K_STATIC > 0 ? TOP_K_STATIC : runtime_topk;
  if (row >= rows) return;
  constexpr int GROUPS = EXPERT_CAPACITY / (WIDTH * 4);
  const int lane = threadIdx.x % WIDTH;
  const int row_offset = row * experts;
  float4 ranked[GROUPS];
  unsigned permutations[GROUPS];

#pragma unroll
  for (int group = 0; group < GROUPS; ++group) {
    const int first = group * WIDTH * 4 + lane * 4;
    float v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    if (first < experts) {
      const float4 r = load_logits4(logits_in + row_offset + first);
      if constexpr (WRITE_FP32_LOGITS) {
        *reinterpret_cast<float4*>(logits_fp32_out + row_offset + first) = r;
      }
      if (bias != nullptr) {
        const float4 b = *reinterpret_cast<const float4*>(bias + first);
        const float lv[4] = {r.x, r.y, r.z, r.w};
        const float bv[4] = {b.x, b.y, b.z, b.w};
        float ex[4], sp[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) ex[i] = exp_func(lv[i]);
#pragma unroll
        for (int i = 0; i < 4; ++i) sp[i] = fast_log1pf(ex[i]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          v[i] = sqrtf(lv[i] > 20.0f ? lv[i] : sp[i]) + bv[i];
          if (v[i] != v[i]) v[i] = INFINITY;
        }
      } else {
        v[0] = r.x;
        v[1] = r.y;
        v[2] = r.z;
        v[3] = r.w;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (v[i] != v[i]) v[i] = INFINITY;
      }
    }
    ranked[group] = {v[0], v[1], v[2], v[3]};
    permutations[group] = sort_four(ranked[group]);
  }

  unsigned cursors = 0;
  int selected = 0;
  const auto select_rank = [&](int rank) {
    float best = -INFINITY;
    int expert = EXPERT_CAPACITY, local_group = 0;
#pragma unroll
    for (int group = 0; group < GROUPS; ++group) {
      const unsigned cursor = (cursors >> (3 * group)) & 7;
      const int first = group * WIDTH * 4 + lane * 4;
      const float4 v = ranked[group];
      const float value = (cursor & 2) ? ((cursor & 1) ? v.w : v.z)
                                       : ((cursor & 1) ? v.y : v.x);
      const int candidate = first + ((permutations[group] >> (2 * cursor)) & 3);
      if (cursor < 4 && first < experts &&
          (value > best || (value == best && candidate < expert))) {
        best = value;
        expert = candidate;
        local_group = group;
      }
    }
    const int local_expert = expert;
    unsigned bits = __float_as_uint(best == 0.0f ? 0.0f : best);
    const unsigned ordered =
        (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    unsigned long long key =
        (static_cast<unsigned long long>(ordered) << 32) |
        (0xffffffffu - static_cast<unsigned>(expert));
#pragma unroll
    for (int delta = WIDTH / 2; delta > 0; delta /= 2) {
      const auto other = LIGHTOP_SHFL_XOR_WIDTH(key, delta, WIDTH);
      key = other > key ? other : key;
    }
    expert = int(0xffffffffu - static_cast<unsigned>(key));
    if (local_expert == expert) cursors += 1u << (3 * local_group);
    if (lane == rank) selected = expert;
  };

  if constexpr (TOP_K_STATIC > 0) {
#pragma unroll
    for (int rank = 0; rank < TOP_K_STATIC; ++rank) select_rank(rank);
  } else {
    for (int rank = 0; rank < topk; ++rank) select_rank(rank);
  }

  float value = 0.0f;
  if (lane < topk)
    value = sqrtsoftplus_score(load_logit1(logits_in + row_offset + selected));
  float sum = 0.0f;
  if constexpr (TOP_K_STATIC > 0) {
#pragma unroll
    for (int rank = 0; rank < TOP_K_STATIC; ++rank)
      sum += LIGHTOP_SHFL_BCAST_WIDTH(value, rank, WIDTH);
  } else {
    for (int rank = 0; rank < topk; ++rank)
      sum += LIGHTOP_SHFL_BCAST_WIDTH(value, rank, WIDTH);
  }
  if (lane < topk) {
    const float norm = renormalize && sum > 0.0f ? sum : 1.0f;
    const bool valid = mask == nullptr || mask[row];
    output[row * topk + lane] =
        valid ? value / norm * (apply_scale ? scale : 1.0f) : 0.0f;
    ids[row * topk + lane] =
        valid ? (physical_map ? physical_map[selected] : selected) : -1;
  }
}
}  // namespace at::native::moe_gate
