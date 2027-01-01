// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#include "../../include/reduce.h"

namespace at {
namespace native {

namespace {
// Two waves per row for every M, with one vector4 per active lane.
// Parallelize the full 384-wide activation without splitting its output scale.
__global__ __launch_bounds__(128) void shared_gateup_int8_epilogue_kernel(
    const void* input, const float* xscale, const float* wscale, int8_t* output,
    float* scales, int rows, int router_tiles, float limit, bool split_k) {
#pragma clang fp contract(off)
  const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, row = blockIdx.x,
            col = tid * 4;
  const int num_m = (rows + 31) / 32, tiles = (router_tiles + 6) * num_m;
  using IVec = at::native::memory::aligned_vector<int32_t, 4>;
  using FVec = at::native::memory::aligned_vector<float, 4>;
  using QVec = at::native::memory::aligned_vector<int8_t, 4>;
  using BVec = at::native::memory::aligned_vector<c10::BFloat16, 4>;
  __shared__ float maxima[2];
  float values[4]{}, maximum = 0.f;
  if (col < 384) {
    FVec gate, up;
    if (split_k) {
      const auto* partials = static_cast<const int32_t*>(input);
      const int pid = (router_tiles + col / 64) * num_m + row / 32;
      const int base = pid * 4096 + (row % 32) * 64 + col % 64;
      IVec g{}, u{};
#pragma unroll
      for (int split = 0; split < 4; ++split) {
        const IVec gp =
            *reinterpret_cast<const IVec*>(partials + split * tiles * 4096 + base);
        const IVec upart = *reinterpret_cast<const IVec*>(
            partials + split * tiles * 4096 + base + 2048);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          g.val[j] += gp.val[j];
          u.val[j] += upart.val[j];
        }
      }
      const float xs = xscale[row];
      const FVec gw = *reinterpret_cast<const FVec*>(wscale + col);
      const FVec uw = *reinterpret_cast<const FVec*>(wscale + 384 + col);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        gate.val[j] = float(c10::BFloat16(float(g.val[j]) * (xs * gw.val[j])));
        up.val[j] = float(c10::BFloat16(float(u.val[j]) * (xs * uw.val[j])));
      }
    } else {
      const auto* gateup =
          static_cast<const c10::BFloat16*>(input) + int64_t(row) * 768;
      const BVec g = *reinterpret_cast<const BVec*>(gateup + col);
      const BVec u = *reinterpret_cast<const BVec*>(gateup + 384 + col);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        gate.val[j] = float(g.val[j]);
        up.val[j] = float(u.val[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float gf = gate.val[j], uf = up.val[j];
      const float activated = gf * (1.f / (1.f + __expf(-gf)));
      const float y = float(
          c10::BFloat16(fminf(activated, limit) * fminf(fmaxf(uf, -limit), limit)));
      values[j] = y;
      maximum = fmaxf(maximum, fabsf(y));
    }
  }
#pragma unroll
  for (int d = 32; d; d >>= 1) maximum = fmaxf(maximum, __shfl_xor(maximum, d, 64));
  if (lane == 0) maxima[wave] = maximum;
  __syncthreads();
  const float scale = fmaxf(fmaxf(maxima[0], maxima[1]), 1.e-10f) * (1.f / 127.f);
  if (tid == 0) scales[row] = scale;
  if (col < 384) {
    QVec quant;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float q = nearbyintf(__fdiv_rn(values[j], scale));
      quant.val[j] = static_cast<int8_t>(fminf(127.f, fmaxf(-127.f, q)));
    }
    *reinterpret_cast<QVec*>(output + int64_t(row) * 384 + col) = quant;
  }
}
}  // namespace

std::vector<torch::Tensor> shared_gateup_int8_epilogue(
    const torch::Tensor& input, std::optional<torch::Tensor> xscale,
    std::optional<torch::Tensor> wscale, int64_t router_columns, double limit,
    std::optional<torch::Tensor> output, std::optional<torch::Tensor> output_scales) {
  TORCH_CHECK(
      input.is_cuda() && input.is_contiguous() &&
          (input.scalar_type() == at::kInt || input.scalar_type() == at::kBFloat16),
      "expected contiguous INT32 split-K workspace or BF16 gate/up[M,768]");
  TORCH_CHECK(
      router_columns > 0 && router_columns <= 4096 && std::isfinite(limit) && limit > 0,
      "invalid router width or activation limit");
  const bool split_k = input.scalar_type() == at::kInt;
  const int router_tiles = (router_columns + 63) / 64;
  int64_t rows;
  if (split_k) {
    TORCH_CHECK(xscale.has_value() && wscale.has_value(),
                "INT32 workspace requires token and channel scales");
    TORCH_CHECK(xscale->scalar_type() == at::kFloat && xscale->dim() == 2 &&
                    xscale->size(1) == 1 && xscale->is_contiguous(),
                "expected FP32 token scales[M,1]");
    TORCH_CHECK(wscale->scalar_type() == at::kFloat && wscale->numel() == 768 &&
                    wscale->is_contiguous(),
                "expected 768 FP32 gate/up channel scales");
    TORCH_CHECK(
        xscale->device() == input.device() && wscale->device() == input.device(),
        "all inputs must share a CUDA device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(wscale->data_ptr()) % 16 == 0,
                "expected 16-byte-aligned channel scales");
    rows = xscale->size(0);
    const int64_t required = 4 * ((rows + 31) / 32) * (router_tiles + 6) * 4096;
    TORCH_CHECK(required <= std::numeric_limits<int32_t>::max(),
                "split-K workspace exceeds INT32 indexing");
    TORCH_CHECK(input.numel() >= required, "insufficient split-K workspace");
  } else {
    TORCH_CHECK(input.dim() == 2 && input.size(1) == 768,
                "expected BF16 gate/up[M,768]");
    TORCH_CHECK(!xscale.has_value() && !wscale.has_value(),
                "BF16 gate/up is already scaled");
    rows = input.size(0);
  }
  TORCH_CHECK(rows <= 65536 && reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0,
              "expected at most 65536 aligned input rows");
  const c10::cuda::CUDAGuard guard(input.device());
  auto q = output.has_value()
               ? *output
               : torch::empty({rows, 384}, input.options().dtype(at::kChar));
  auto s = output_scales.has_value()
               ? *output_scales
               : torch::empty({rows, 1}, input.options().dtype(at::kFloat));
  TORCH_CHECK(q.device() == input.device() && q.scalar_type() == at::kChar &&
                  q.is_contiguous() && q.dim() == 2 && q.size(0) == rows &&
                  q.size(1) == 384,
              "invalid INT8 output");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 4 == 0,
              "expected 4-byte-aligned INT8 output");
  TORCH_CHECK(s.device() == input.device() && s.scalar_type() == at::kFloat &&
                  s.is_contiguous() && s.dim() == 2 && s.size(0) == rows &&
                  s.size(1) == 1,
              "invalid scale output");
  at::assert_no_overlap(input, q);
  at::assert_no_overlap(input, s);
  at::assert_no_overlap(q, s);
  if (split_k) {
    at::assert_no_overlap(*xscale, q);
    at::assert_no_overlap(*xscale, s);
    at::assert_no_overlap(*wscale, q);
    at::assert_no_overlap(*wscale, s);
  }
  if (rows) {
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 64,
                "wave64 device required");
    shared_gateup_int8_epilogue_kernel<<<rows, 128, 0,
                                         at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr(), split_k ? xscale->data_ptr<float>() : nullptr,
        split_k ? wscale->data_ptr<float>() : nullptr, q.data_ptr<int8_t>(),
        s.data_ptr<float>(), rows, router_tiles, limit, split_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {q, s};
}

#define LIGHTOP_DISPATCH_CASE_FLOATING_TYPES(...)       \
  AT_DISPATCH_CASE(at::ScalarType::Float, __VA_ARGS__)  \
  AT_DISPATCH_CASE(at::ScalarType::Half, __VA_ARGS__)   \
  AT_DISPATCH_CASE(at::ScalarType::BFloat16, __VA_ARGS__)

#define LIGHTOP_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(                                    \
      TYPE, NAME, LIGHTOP_DISPATCH_CASE_FLOATING_TYPES(__VA_ARGS__))

#ifndef USE_ROCM
#define LIGHTOP_LDG(arg) __ldg(arg)
#else
#define LIGHTOP_LDG(arg) *(arg)
#endif

static inline __device__ int8_t swiglu_clamp_float_to_int8_rn(float x) {
#ifdef USE_ROCM
  constexpr float i8_min =
      static_cast<float>(std::numeric_limits<int8_t>::min());
  constexpr float i8_max =
      static_cast<float>(std::numeric_limits<int8_t>::max());
  float dst = std::nearbyint(x);
  dst = (dst < i8_min) ? i8_min : (dst > i8_max) ? i8_max : dst;
  return static_cast<int8_t>(dst);
#else
  uint32_t dst;
  asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(x));
  return reinterpret_cast<const int8_t&>(dst);
#endif
}

template <typename scalar_t, bool native_bf16>
__device__ __forceinline__ scalar_t swiglu_clamp_cast(float value) {
#if defined(__gfx938__) && __has_builtin(__builtin_hcu_cvt_bf16_f32)
  if constexpr (native_bf16 && std::is_same_v<scalar_t, c10::BFloat16>) {
    scalar_t result;
    const uint16_t bits = static_cast<uint16_t>(
        __builtin_hcu_cvt_bf16_f32(value, false, false));
    // C10 canonicalizes every NaN; the instruction preserves its payload.
    result.x = value != value ? uint16_t(0x7fc0) : bits;
    return result;
  }
#endif
  return static_cast<scalar_t>(value);
}

template <typename scalar_t, bool round_silu, bool native_bf16>
__device__ __forceinline__ scalar_t swiglu_clamped_silu_product(
    scalar_t gate_clamped, scalar_t up_clamped) {
  constexpr float log2e = 1.44269504088896340736f;
#ifdef USE_ROCM
  const float exp_value =
      __builtin_amdgcn_exp2f(-static_cast<float>(gate_clamped) * log2e);
#else
  const float exp_value = __expf(-static_cast<float>(gate_clamped));
#endif
  const float activated_fp32 =
      __fdividef(static_cast<float>(gate_clamped), 1.0f + exp_value);
  if constexpr (round_silu) {
    const scalar_t activated = swiglu_clamp_cast<scalar_t, native_bf16>(activated_fp32);
    return swiglu_clamp_cast<scalar_t, native_bf16>(
        static_cast<float>(activated) * static_cast<float>(up_clamped));
  } else {
    return swiglu_clamp_cast<scalar_t, native_bf16>(
        activated_fp32 * static_cast<float>(up_clamped));
  }
}

template <typename scalar_t, bool use_gelu, bool round_silu, bool native_bf16 = false>
__device__ __forceinline__ scalar_t swiglu_clamp_value(
    scalar_t gate, scalar_t up, float limit) {
  float gate_f = static_cast<float>(gate);
  float up_f = static_cast<float>(up);

  if constexpr (use_gelu) {
    // GELU(BF16) -> multiply(BF16) -> clamp(BF16) -> dynamic INT8 quant.
    const scalar_t gate_value = static_cast<scalar_t>(gate_f);
    const scalar_t up_value = static_cast<scalar_t>(up_f);
    const float f = static_cast<float>(gate_value);
    constexpr float ALPHA = M_SQRT1_2;
    const scalar_t activated =
        static_cast<scalar_t>(f * 0.5f * (1.0f + std::erf(f * ALPHA)));
    const scalar_t multiplied =
        static_cast<scalar_t>(activated * up_value);
    float value = static_cast<float>(multiplied);
    value = value < -limit ? -limit : (value > limit ? limit : value);
    return static_cast<scalar_t>(value);
  }
  // Preserve either a materialized SiLU or a single SiLU/multiply output rounding.
  gate_f = fminf(gate_f, limit);
  up_f = fminf(fmaxf(up_f, -limit), limit);
  const scalar_t gate_clamped = swiglu_clamp_cast<scalar_t, native_bf16>(gate_f);
  const scalar_t up_clamped = swiglu_clamp_cast<scalar_t, native_bf16>(up_f);
  return swiglu_clamped_silu_product<scalar_t, round_silu, native_bf16>(
      gate_clamped, up_clamped);
}

template <typename scalar_t, bool apply_smooth>
__device__ __forceinline__ scalar_t swiglu_apply_smooth(
    scalar_t value, const float* __restrict__ smooth_scale, int idx) {
  if constexpr (apply_smooth) {
    const scalar_t scale_value = static_cast<scalar_t>(smooth_scale[idx]);
    return static_cast<scalar_t>(
        static_cast<float>(value) * static_cast<float>(scale_value));
  }
  return value;
}

#ifdef USE_ROCM
// Immutable per device. Clamp at lookup so all limits and streams can share it.
__device__ uint16_t silu_bf16_table_bits[65536];

template <int kWavesPerRow, int kHidden = 2304, bool kUseLut = false>
__global__ void swiglu_compact_rows(
    const c10::BFloat16* __restrict__ input, int8_t* __restrict__ output,
    float* __restrict__ scales, const int32_t* __restrict__ masked_m,
    int experts, int capacity, float limit) {
  using BF16 = c10::BFloat16;
  static_assert(kWavesPerRow == 1 || kWavesPerRow == 2 || kWavesPerRow == 4);
  static_assert(kHidden % 4 == 0);
  constexpr int kVec = 4;
  constexpr int kWorkers = kWavesPerRow * 64;
  constexpr int kChunks = (kHidden + kWorkers * kVec - 1) / (kWorkers * kVec);
  struct alignas(8) InputVec {
    BF16 v[kVec];
  };
  struct alignas(4) OutputVec {
    int8_t v[kVec];
  };

  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x / 64;
  // Flatten the valid expert rows using one prefix sum per wave.
  // With multiple waves per row the whole block must own one row.
  int prefix =
      lane < experts ? ::max(0, ::min(masked_m[lane], capacity)) : 0;
#pragma unroll
  for (int delta = 1; delta < 64; delta *= 2) {
    const int add = __shfl_up(prefix, delta, 64);
    if (lane >= delta)
      prefix += add;
  }
  const int total = __shfl(prefix, 63, 64);
  const int rows_per_block = blockDim.x / kWorkers;
  const int worker = threadIdx.x % kWorkers;
  const BF16 upper = static_cast<BF16>(limit);
  const BF16 lower = static_cast<BF16>(-limit);
  __shared__ float wave_max[kWavesPerRow];
  for (int task = blockIdx.x * rows_per_block + threadIdx.x / kWorkers;
       task < total; task += gridDim.x * rows_per_block) {
    const int expert = __popcll(__ballot(prefix <= task));
    const int previous = __shfl(prefix, ::max(expert - 1, 0), 64);
    // Keep the original expert-major layout for W2.
    const int row = expert * capacity + task - (expert ? previous : 0);
    const int64_t offset = static_cast<int64_t>(row) * kHidden;
    BF16 values[kChunks][kVec];
    float row_max = 0.0f;
#pragma unroll
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      const int col = (chunk * kWorkers + worker) * kVec;
      if (col < kHidden) {
        const auto g =
            *reinterpret_cast<const InputVec*>(input + 2 * offset + col);
        const auto u = *reinterpret_cast<const InputVec*>(
            input + 2 * offset + kHidden + col);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          BF16 v;
          if constexpr (kUseLut) {
            // Select BF16 operands directly. Round only the limits and the
            // product, since the table already contains rounded SiLU values.
            const BF16 gate =
                static_cast<float>(g.v[j]) <= limit ? g.v[j] : upper;
            const float value = static_cast<float>(u.v[j]);
            const BF16 up = !(value >= -limit) ? lower
                            : value > limit    ? upper
                                               : u.v[j];
            BF16 activated;
            activated.x = silu_bf16_table_bits[gate.x];
            v = activated * up;
          } else {
            v = swiglu_clamp_value<BF16, false, true>(g.v[j], u.v[j], limit);
          }
          values[chunk][j] = v;
          row_max = fmaxf(row_max, fabsf(static_cast<float>(v)));
        }
      }
    }
#pragma unroll
    for (int delta = 32; delta > 0; delta /= 2)
      row_max = fmaxf(row_max, __shfl_xor(row_max, delta, 64));
    if constexpr (kWavesPerRow > 1) {
      if (lane == 0)
        wave_max[wave] = row_max;
      __syncthreads();
      row_max = fmaxf(wave_max[0], wave_max[1]);
      if constexpr (kWavesPerRow == 4)
        row_max = fmaxf(row_max, fmaxf(wave_max[2], wave_max[3]));
    }
    row_max = fmaxf(row_max, 1.0e-10f);
    if (worker == 0)
      scales[row] = row_max / 127.0f;
    float inv_scale;
    if constexpr (kUseLut) {
      inv_scale = lane == 0 ? 127.0f / row_max : 0.0f;
      inv_scale = __shfl(inv_scale, 0, 64);
    } else {
      inv_scale = 127.0f / row_max;
    }
#pragma unroll
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      const int col = (chunk * kWorkers + worker) * kVec;
      if (col < kHidden) {
        OutputVec q;
#pragma unroll
        for (int j = 0; j < kVec; ++j)
          q.v[j] = swiglu_clamp_float_to_int8_rn(
              static_cast<float>(values[chunk][j]) * inv_scale);
        *reinterpret_cast<OutputVec*>(output + offset + col) = q;
      }
    }
    // All waves must finish reading wave_max before any wave reuses it
    // for the next grid-stride task. Keep this barrier inside the loop.
    if constexpr (kWavesPerRow > 1)
      __syncthreads();
  }
}
#endif

template <typename scalar_t,
          int vec,
          int block_size,
          bool ep,
          bool use_gelu,
          bool apply_smooth,
          bool round_silu>
__global__ void swiglu_clamp_quant_kernel(
    const scalar_t* __restrict__ input,
    const float* __restrict__ smooth_scale,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int d,
    float limit,
    int64_t tokens_per_expert,
    const int32_t* __restrict__ mask_m) {
  int64_t token_idx = blockIdx.x;
  int64_t token_end = token_idx + 1;
  int64_t token_stride = 1;
  if constexpr (ep) {
    const int64_t expert_idx = blockIdx.x;
    int64_t valid_m = mask_m[expert_idx];
    valid_m =
        valid_m < 0 ? 0 : (valid_m > tokens_per_expert ? tokens_per_expert
                                                        : valid_m);
    token_idx = expert_idx * tokens_per_expert + blockIdx.y;
    token_end = expert_idx * tokens_per_expert + valid_m;
    token_stride = gridDim.y;
  } else if (mask_m != nullptr) {
    // 2D path with a device-side row count: the grid is launched at a
    // host-side upper bound; each block clamps itself to the real total.
    int64_t valid = mask_m[0];
    valid = valid < 0 ? 0 : valid;
    token_end = valid;
    token_stride = gridDim.x;
  }

  using InputVec = at::native::memory::aligned_vector<scalar_t, vec>;
  using OutputVec = at::native::memory::aligned_vector<int8_t, vec>;

  constexpr int shared_size = block_size / C10_WARP_SIZE;
  __shared__ float reduce_scratch[shared_size];
  __shared__ float row_absmax;

  for (; token_idx < token_end; token_idx += token_stride) {
    const int idx = threadIdx.x * vec;
    const int64_t input_offset = token_idx * 2 * d + idx;
    const int64_t output_offset = token_idx * d + idx;
    InputVec gate_values;
    InputVec up_values;
    scalar_t activated[vec];
    float row_max = 0.0f;

    if (idx < d) {
      gate_values =
          *reinterpret_cast<const InputVec*>(input + input_offset);
      up_values =
          *reinterpret_cast<const InputVec*>(input + input_offset + d);
#pragma unroll
      for (int i = 0; i < vec; ++i) {
        activated[i] = swiglu_apply_smooth<scalar_t, apply_smooth>(
            swiglu_clamp_value<scalar_t, use_gelu, round_silu>(
                gate_values.val[i], up_values.val[i], limit),
            smooth_scale,
            idx + i);
        row_max = fmaxf(row_max, fabsf(static_cast<float>(activated[i])));
      }
    }

    row_max = BlockReduceMax_ROW<float, block_size>(row_max, reduce_scratch);

    if (threadIdx.x == 0) {
      // Match per_token_quant_int8's non-zero minimum scale for an all-zero
      // row.
      row_absmax = fmaxf(row_max, 1.0e-10f);
      scales[token_idx] = row_absmax / 127.0f;
    }
    __syncthreads();

    if (idx < d) {
      OutputVec quantized;
      const float inv_scale = 127.0f / row_absmax;
#pragma unroll
      for (int i = 0; i < vec; ++i) {
        quantized.val[i] = swiglu_clamp_float_to_int8_rn(
            static_cast<float>(activated[i]) * inv_scale);
      }
      *reinterpret_cast<OutputVec*>(output + output_offset) =
          quantized;
    }
    if constexpr (ep) {
      __syncthreads();
    } else if (mask_m != nullptr) {
      // grid-stride reuse of reduce_scratch/row_absmax requires a barrier
      __syncthreads();
    }
  }
}

template <typename scalar_t,
          int block_size,
          bool ep,
          bool use_gelu,
          bool apply_smooth,
          bool round_silu>
__global__ void swiglu_clamp_quant_scalar_kernel(
    const scalar_t* __restrict__ input,
    const float* __restrict__ smooth_scale,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int d,
    float limit,
    int64_t tokens_per_expert,
    const int32_t* __restrict__ mask_m) {
  int64_t token_idx = blockIdx.x;
  int64_t token_end = token_idx + 1;
  int64_t token_stride = 1;
  if constexpr (ep) {
    const int64_t expert_idx = blockIdx.x;
    int64_t valid_m = mask_m[expert_idx];
    valid_m =
        valid_m < 0 ? 0 : (valid_m > tokens_per_expert ? tokens_per_expert
                                                        : valid_m);
    token_idx = expert_idx * tokens_per_expert + blockIdx.y;
    token_end = expert_idx * tokens_per_expert + valid_m;
    token_stride = gridDim.y;
  } else if (mask_m != nullptr) {
    // 2D path with a device-side row count: the grid is launched at a
    // host-side upper bound; each block clamps itself to the real total.
    int64_t valid = mask_m[0];
    valid = valid < 0 ? 0 : valid;
    token_end = valid;
    token_stride = gridDim.x;
  }

  constexpr int shared_size = block_size / C10_WARP_SIZE;
  __shared__ float reduce_scratch[shared_size];
  __shared__ float row_absmax;

  for (; token_idx < token_end; token_idx += token_stride) {
    const int64_t input_offset = token_idx * 2 * d;
    const int64_t output_offset = token_idx * d;
    float row_max = 0.0f;
    for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
      const scalar_t value = swiglu_apply_smooth<scalar_t, apply_smooth>(
          swiglu_clamp_value<scalar_t, use_gelu, round_silu>(
              LIGHTOP_LDG(input + input_offset + idx),
              LIGHTOP_LDG(input + input_offset + d + idx),
              limit),
          smooth_scale,
          idx);
      row_max = fmaxf(row_max, fabsf(static_cast<float>(value)));
    }

    row_max = BlockReduceMax_ROW<float, block_size>(row_max, reduce_scratch);

    if (threadIdx.x == 0) {
      row_absmax = fmaxf(row_max, 1.0e-10f);
      scales[token_idx] = row_absmax / 127.0f;
    }
    __syncthreads();

    const float inv_scale = 127.0f / row_absmax;
    for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
      const scalar_t value = swiglu_apply_smooth<scalar_t, apply_smooth>(
          swiglu_clamp_value<scalar_t, use_gelu, round_silu>(
              LIGHTOP_LDG(input + input_offset + idx),
              LIGHTOP_LDG(input + input_offset + d + idx),
              limit),
          smooth_scale,
          idx);
      output[output_offset + idx] = swiglu_clamp_float_to_int8_rn(
          static_cast<float>(value) * inv_scale);
    }
    if constexpr (ep) {
      __syncthreads();
    } else if (mask_m != nullptr) {
      // grid-stride reuse of reduce_scratch/row_absmax requires a barrier
      __syncthreads();
    }
  }
}

#ifdef USE_ROCM
__device__ uint16_t gelu_bf16_table_bits[65536];

template <bool UseGelu>
__global__ void initialize_activation_bf16_table() {
  const uint32_t bits = blockIdx.x * blockDim.x + threadIdx.x;
  c10::BFloat16 value;
  value.x = bits;
  if constexpr (UseGelu) {
    const float x = static_cast<float>(value);
    constexpr float kAlpha = M_SQRT1_2;
    const c10::BFloat16 activated = static_cast<c10::BFloat16>(
        x * 0.5f * (1.0f + std::erf(x * kAlpha)));
    gelu_bf16_table_bits[bits] = activated.x;
  } else {
    silu_bf16_table_bits[bits] =
        swiglu_clamp_value<c10::BFloat16, false, true>(
            value, c10::BFloat16(1.0f), INFINITY).x;
  }
}

// Flat EP workspaces have one valid-row count. A wave handles a whole row,
// keeping the rounded products in registers until the scale is available.
__global__ void swiglu_clamp_quant_flat_lut_kernel(
    const c10::BFloat16* __restrict__ input, int8_t* __restrict__ output,
    float* __restrict__ scales, const int32_t* __restrict__ valid_rows,
    int64_t capacity, float limit) {
  using BF16 = c10::BFloat16;
  constexpr int kHidden = 2304;
  constexpr int kWave = 64;
  constexpr int kVec = 4;
  constexpr int kTile = kWave * kVec;
  constexpr int kTiles = kHidden / kTile;
  using InputVec = at::native::memory::aligned_vector<BF16, kVec>;
  using OutputVec = at::native::memory::aligned_vector<int8_t, kVec>;
  const int lane = threadIdx.x % kWave;
  const int rows_per_block = blockDim.x / kWave;
  const int64_t count = *valid_rows;
  const int64_t rows = count < capacity ? count : capacity;
  const BF16 upper = static_cast<BF16>(limit);
  const BF16 lower = static_cast<BF16>(-limit);
  for (int64_t row = blockIdx.x * rows_per_block + threadIdx.x / kWave;
       row < rows; row += gridDim.x * rows_per_block) {
    const int64_t offset = row * kHidden;
    BF16 values[kTiles][kVec];
    float maximum = 0.0f;
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
      const int col = tile * kTile + lane * kVec;
      const auto gate =
          *reinterpret_cast<const InputVec*>(input + 2 * offset + col);
      const auto up = *reinterpret_cast<const InputVec*>(
          input + 2 * offset + kHidden + col);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const BF16 g = static_cast<float>(gate.val[i]) > limit
                           ? upper : gate.val[i];
        const float u = static_cast<float>(up.val[i]);
        const BF16 clamped = u < -limit ? lower : (u > limit ? upper : up.val[i]);
        BF16 activated;
        activated.x = silu_bf16_table_bits[g.x];
        const BF16 product = activated * clamped;
        values[tile][i] = product;
        maximum = fmaxf(maximum, fabsf(static_cast<float>(product)));
      }
    }
#pragma unroll
    for (int delta = kWave / 2; delta > 0; delta /= 2) {
      maximum = fmaxf(maximum, __shfl_xor(maximum, delta, kWave));
    }
    maximum = fmaxf(maximum, 1.0e-10f);
    if (lane == 0) {
      scales[row] = maximum / 127.0f;
    }
    const float inverse = 127.0f / maximum;
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
      OutputVec result;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        result.val[i] = swiglu_clamp_float_to_int8_rn(
            static_cast<float>(values[tile][i]) * inverse);
      }
      const int col = tile * kTile + lane * kVec;
      *reinterpret_cast<OutputVec*>(output + offset + col) = result;
    }
  }
}

// The LUT consumes a full row per wave, twice the ordinary block's vector width.
struct GeluLutLayout {
  static constexpr int kHidden = 1024;
  static constexpr int kWave = 64;
  static constexpr int kVector = kHidden / kWave;
  using InputVector = at::native::memory::aligned_vector<c10::BFloat16, kVector>;
  using OutputVector = at::native::memory::aligned_vector<int8_t, kVector>;
};

template <int Waves, bool ApplySmooth>
__global__ void gelu_clamp_quant_large_m_lut_kernel(
    const c10::BFloat16* __restrict__ input,
    const float* __restrict__ smooth_scale,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    float limit,
    int64_t capacity,
    const int32_t* __restrict__ valid_rows) {
  const auto* table = reinterpret_cast<const c10::BFloat16*>(gelu_bf16_table_bits);
  constexpr int kHidden = GeluLutLayout::kHidden;
  constexpr int kWave = GeluLutLayout::kWave;
  constexpr int kVector = GeluLutLayout::kVector;
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int expert = blockIdx.x;
  const int64_t raw_count = valid_rows[expert];
  const int64_t count = raw_count < 0 ? 0 : (raw_count > capacity ? capacity : raw_count);
  using InputVector = GeluLutLayout::InputVector;
  using OutputVector = GeluLutLayout::OutputVector;
  for (int64_t row = int64_t(blockIdx.y) * Waves + wave; row < count;
       row += int64_t(gridDim.y) * Waves) {
    const int column = lane * kVector;
    const int64_t index = int64_t(expert) * capacity + row;
    InputVector gate = *reinterpret_cast<const InputVector*>(input + index * 2 * kHidden + column);
    InputVector up = *reinterpret_cast<const InputVector*>(input + index * 2 * kHidden + kHidden + column);
    c10::BFloat16 activated[kVector];
    float absmax = 0.0f;
#pragma unroll
    for (int i = 0; i < kVector; ++i) {
      const c10::BFloat16 multiplied = static_cast<c10::BFloat16>(table[gate.val[i].x] * up.val[i]);
      float value = static_cast<float>(multiplied);
      value = value < -limit ? -limit : (value > limit ? limit : value);
      activated[i] = swiglu_apply_smooth<c10::BFloat16, ApplySmooth>(
          static_cast<c10::BFloat16>(value), smooth_scale, column + i);
      absmax = fmaxf(absmax, fabsf(static_cast<float>(activated[i])));
    }
#pragma unroll
    for (int offset = kWave / 2; offset > 0; offset /= 2) {
      absmax = fmaxf(absmax, __shfl_xor(absmax, offset, kWave));
    }
    absmax = fmaxf(absmax, 1.0e-10f);
    if (lane == 0) {
      scales[index] = absmax / 127.0f;
    }
    const float inverse_scale = 127.0f / absmax;
    OutputVector result;
#pragma unroll
    for (int i = 0; i < kVector; ++i) {
      result.val[i] = swiglu_clamp_float_to_int8_rn(
          static_cast<float>(activated[i]) * inverse_scale);
    }
    *reinterpret_cast<OutputVector*>(output + index * kHidden + column) = result;
  }
}

// Initialization stays asynchronous. The event orders first use on other streams;
// a first call during capture falls back to the original kernel without allocating.
template <bool UseGelu>
static bool prepare_activation_bf16_table(cudaStream_t stream) {
  static std::mutex mutex;
  static std::unordered_map<int, cudaEvent_t> ready_events;
  const std::lock_guard<std::mutex> lock(mutex);
  int device;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  auto found = ready_events.find(device);
  if (found == ready_events.end()) {
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      return false;
    }
    initialize_activation_bf16_table<UseGelu><<<256, 256, 0, stream>>>();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    cudaEvent_t ready;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventRecord(ready, stream));
    found = ready_events.emplace(device, ready).first;
  }
  C10_CUDA_CHECK(cudaStreamWaitEvent(stream, found->second, 0));
  return true;
}

// The 2304 specialization always honors round_silu, even when
// LIGHTOP_SWIGLU_CLAMP_QUANT_EXACT is unset.
constexpr int kSwigluWave = 64;
enum class SwigluFastMode { kRoundSilu = 0, kRoundProduct = 1 };

// Preserve the V3 FP32 expression and the two rounding points. The
// clamped operands also round to scalar_t for non-representable limits.
template <typename scalar_t, SwigluFastMode mode>
static inline __device__ float swiglu_clamp_silu_mul_f(
    float gate, float up, float limit) {
  gate = fminf(gate, limit);
  up = fminf(fmaxf(up, -limit), limit);
  constexpr float log2e = 1.44269504088896340736f;
  gate = static_cast<float>(static_cast<scalar_t>(gate));
  up = static_cast<float>(static_cast<scalar_t>(up));
  const float exp_value = __builtin_amdgcn_exp2f(-gate * log2e);
  float activated = gate / (1.0f + exp_value);
  if constexpr (mode == SwigluFastMode::kRoundSilu) {
    activated = static_cast<float>(static_cast<scalar_t>(activated));
  }
  return static_cast<float>(static_cast<scalar_t>(activated * up));
}

static inline __device__ uint32_t swiglu_clamp_float4_to_int8x4_rn(
    float a, float b, float c, float d) {
  const int32_t qa = static_cast<int32_t>(fminf(fmaxf(rintf(a), -128.0f), 127.0f));
  const int32_t qb = static_cast<int32_t>(fminf(fmaxf(rintf(b), -128.0f), 127.0f));
  const int32_t qc = static_cast<int32_t>(fminf(fmaxf(rintf(c), -128.0f), 127.0f));
  const int32_t qd = static_cast<int32_t>(fminf(fmaxf(rintf(d), -128.0f), 127.0f));
  return (static_cast<uint32_t>(qa) & 0xffu) |
         ((static_cast<uint32_t>(qb) & 0xffu) << 8) |
         ((static_cast<uint32_t>(qc) & 0xffu) << 16) |
         (static_cast<uint32_t>(qd) << 24);
}

// At d=2304, one Wave64 would process 36 values per lane. Use nine
// waves for small dense batches and three per row for the larger EP grid.
template <bool ep>
constexpr int kSwiglu2304Threads = ep ? 192 : 576;

template <typename scalar_t, bool ep, bool device_count, SwigluFastMode mode>
__global__ void __launch_bounds__(kSwiglu2304Threads<ep>)
swiglu_clamp_quant_multiwave_2304_kernel(
    const scalar_t* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    const int32_t* __restrict__ mask_m,
    int experts,
    int capacity,
    float limit) {
  constexpr int kHidden = 2304;
  constexpr int kVec = 4;
  constexpr int kThreads = kSwiglu2304Threads<ep>;
  constexpr int kWaves = kThreads / kSwigluWave;
  constexpr int kChunkSize = kThreads * kVec;
  constexpr int kChunks = (kHidden + kChunkSize - 1) / kChunkSize;
  static_assert(kThreads % kSwigluWave == 0 && kHidden % kVec == 0);
  static_assert(!(ep && device_count));
  using InputVec = at::native::memory::aligned_vector<scalar_t, kVec>;
  using OutputVec = at::native::memory::aligned_vector<uint32_t, 1>;
  const int tid = threadIdx.x;
  const int lane = tid & (kSwigluWave - 1);

  int prefix = 0, total = 1, start = 0, stride = 1;
  if constexpr (ep) {
    // All waves in a block independently compute the same inclusive scan.
    // This keeps the grid fixed for graph replay, even if routing changes.
    prefix = lane < experts ? ::min(capacity, ::max(0, mask_m[lane])) : 0;
#pragma unroll
    for (int i = 1; i < kSwigluWave; i *= 2) {
      const int add = __shfl_up(prefix, i, kSwigluWave);
      if (lane >= i) prefix += add;
    }
    total = __shfl(prefix, kSwigluWave - 1, kSwigluWave);
    start = blockIdx.x;
    stride = gridDim.x;
  } else if constexpr (device_count) {
    total = ::min(capacity, ::max(0, mask_m[0]));
    start = blockIdx.x;
    stride = gridDim.x;
  }

  __shared__ float partial[kWaves];
  for (int task = start; task < total; task += stride) {
    int row = blockIdx.x;
    if constexpr (ep) {
      // Skip empty experts, then map back to the expert-major output.
      const int expert = __popcll(__ballot(prefix <= task));
      const int prev = __shfl(prefix, ::max(0, expert - 1), kSwigluWave);
      row = expert * capacity + task - (expert ? prev : 0);
    } else if constexpr (device_count) {
      row = task;
    }
    const auto* base = input + int64_t(row) * (2 * kHidden);
    float values[kChunks][kVec];
    float m = 0.0f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const int col = (tid + c * kThreads) * kVec;
      if (col < kHidden) {
        const auto g = *reinterpret_cast<const InputVec*>(base + col);
        const auto u = *reinterpret_cast<const InputVec*>(base + kHidden + col);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          values[c][j] = swiglu_clamp_silu_mul_f<scalar_t, mode>(
              float(g.val[j]), float(u.val[j]), limit);
          m = fmaxf(m, fabsf(values[c][j]));
        }
      }
    }
#pragma unroll
    for (int i = kSwigluWave / 2; i > 0; i /= 2)
      m = fmaxf(m, __shfl_xor(m, i, kSwigluWave));
    if (lane == 0) partial[tid / kSwigluWave] = m;
    __syncthreads();
    m = partial[0];
#pragma unroll
    for (int j = 1; j < kWaves; ++j) m = fmaxf(m, partial[j]);
    m = fmaxf(m, 1.0e-10f);
    if (tid == 0) scales[row] = m / 127.0f;
    const float inv = 127.0f / m;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const int col = (tid + c * kThreads) * kVec;
      if (col < kHidden) {
        const auto* v = values[c];
        OutputVec q;
        q.val[0] = swiglu_clamp_float4_to_int8x4_rn(
            v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
        *reinterpret_cast<OutputVec*>(output + int64_t(row) * kHidden + col) = q;
      }
    }
    // All waves must finish reading partial before the next row reuses it.
    if constexpr (ep || device_count) __syncthreads();
  }
}

template <typename scalar_t, bool ep, bool round_silu>
static bool try_launch_swiglu_clamp_quant_2304(
    const torch::Tensor& input,
    torch::Tensor& output,
    torch::Tensor& scales,
    float limit,
    int64_t tokens_per_expert,
    const int32_t* mask_m,
    dim3 grid,
    cudaStream_t stream) {
  const char* legacy = std::getenv("LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY");
  if ((legacy && std::atoi(legacy) != 0) ||
      at::cuda::warp_size() != kSwigluWave ||
      std::strncmp(at::cuda::getDeviceProperties(input.get_device())->gcnArchName,
                   "gfx938", 6) != 0) {
    return false;
  }

  // One lane per expert. Keep prefix sums, row offsets and the final
  // grid-stride increment within the range of a signed int.
  const int64_t rows = output.numel() / 2304;
  const auto* in = input.data_ptr<scalar_t>();
  auto* out = output.data_ptr<int8_t>();
  if ((ep && grid.x > kSwigluWave) ||
      rows > std::numeric_limits<int>::max() / 2 ||
      reinterpret_cast<uintptr_t>(in) % (4 * sizeof(scalar_t)) != 0 ||
      reinterpret_cast<uintptr_t>(out) % 4 != 0) {
    return false;
  }

  constexpr auto rounded = round_silu ? SwigluFastMode::kRoundSilu
                                      : SwigluFastMode::kRoundProduct;
  constexpr int threads = kSwiglu2304Threads<ep>;
  auto* scale = scales.data_ptr<float>();
  if constexpr (ep) {
    // Keep the original grid budget. Routing remains entirely on device.
    swiglu_clamp_quant_multiwave_2304_kernel<scalar_t, true, false, rounded>
        <<<grid.x * grid.y, threads, 0, stream>>>(
            in, out, scale, mask_m, grid.x, tokens_per_expert, limit);
  } else if (mask_m != nullptr) {
    swiglu_clamp_quant_multiwave_2304_kernel<scalar_t, false, true, rounded>
        <<<grid.x, threads, 0, stream>>>(
            in, out, scale, mask_m, 0, rows, limit);
  } else {
    swiglu_clamp_quant_multiwave_2304_kernel<scalar_t, false, false, rounded>
        <<<grid.x, threads, 0, stream>>>(
            in, out, scale, nullptr, 0, rows, limit);
  }
  return true;
}
#endif

// Fast SiLU path, ported from act_and_mul_fp8_quant_kernel_opt1_one_with_
// limit_chunked_exact_e4m3: one wavefront per token with an xor-shuffle
// absmax (no LDS / barrier), wide vector loads and 4-wide packed INT8 stores.
// Reuse the legacy arithmetic so the layout does not change rounding semantics.

// The wave size is a template parameter of the kernel, so the host side needs
// it as a constant expression; C10_WARP_SIZE only is one in device code. The
// dispatch checks the running device against this value.
#ifdef USE_ROCM
constexpr int kSwigluWave = 64;
#else
constexpr int kSwigluWave = 32;
#endif

static inline __device__ uint32_t swiglu_clamp_float4_to_int8x4_rn(
    float a, float b, float c, float d) {
  const int32_t qa = static_cast<int32_t>(fminf(fmaxf(rintf(a), -128.0f), 127.0f));
  const int32_t qb = static_cast<int32_t>(fminf(fmaxf(rintf(b), -128.0f), 127.0f));
  const int32_t qc = static_cast<int32_t>(fminf(fmaxf(rintf(c), -128.0f), 127.0f));
  const int32_t qd = static_cast<int32_t>(fminf(fmaxf(rintf(d), -128.0f), 127.0f));
  return (static_cast<uint32_t>(qa) & 0xffu) |
         ((static_cast<uint32_t>(qb) & 0xffu) << 8) |
         ((static_cast<uint32_t>(qc) & 0xffu) << 16) |
         (static_cast<uint32_t>(qd) << 24);
}

// Exact cover: d == VEC * kSwigluWave * nchunks. One wavefront (= one block)
// per token, so the absmax needs no LDS round-trip or barrier.
template <typename scalar_t, int VEC, int nchunks, bool ep, bool round_silu>
__global__ void __launch_bounds__(kSwigluWave)
swiglu_clamp_quant_wave_kernel(
    const scalar_t* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int64_t num_tokens,
    float limit,
    int64_t tokens_per_expert,
    const int32_t* __restrict__ mask_m) {
  static_assert(VEC >= 4 && (VEC % 4) == 0, "VEC must be multiple of 4");
  constexpr int kWarp = kSwigluWave;
  constexpr int64_t d = static_cast<int64_t>(VEC) * kWarp * nchunks;
  const int lane = threadIdx.x;

  int64_t token_idx;
  int64_t token_end;
  int64_t token_stride;
  if constexpr (ep) {
    const int64_t expert_idx = blockIdx.x;
    int64_t valid_m = mask_m[expert_idx];
    valid_m =
        valid_m < 0 ? 0 : (valid_m > tokens_per_expert ? tokens_per_expert
                                                        : valid_m);
    token_idx = expert_idx * tokens_per_expert + blockIdx.y;
    token_end = expert_idx * tokens_per_expert + valid_m;
    token_stride = gridDim.y;
  } else {
    token_idx = blockIdx.x;
    token_end = num_tokens;
    token_stride = gridDim.x;
    if (mask_m != nullptr) {
      int64_t valid = mask_m[0];
      valid = valid < 0 ? 0 : valid;
      token_end = valid < num_tokens ? valid : num_tokens;
    }
  }

  using InputVec = at::native::memory::aligned_vector<scalar_t, VEC>;
  using OutputVec = at::native::memory::aligned_vector<uint32_t, VEC / 4>;
#if defined(__gfx938__)
  // EP d=4096 regressed in paired timing; keep its V7 arithmetic path.
  constexpr bool kReuseClamp = std::is_same_v<scalar_t, c10::BFloat16> &&
      (!ep || d == 2048);
#else
  constexpr bool kReuseClamp = false;
#endif
  const scalar_t upper_limit = swiglu_clamp_cast<scalar_t, true>(limit);
  const scalar_t lower_limit = swiglu_clamp_cast<scalar_t, true>(-limit);

  for (; token_idx < token_end; token_idx += token_stride) {
    const scalar_t* __restrict__ gate_base = input + token_idx * 2 * d;
    const scalar_t* __restrict__ up_base = gate_base + d;
    float y[nchunks][VEC];
    float row_max = 0.0f;

#pragma unroll
    for (int c = 0; c < nchunks; ++c) {
      const int idx = (c * kWarp + lane) * VEC;
      const InputVec gate_values =
          *reinterpret_cast<const InputVec*>(gate_base + idx);
      const InputVec up_values =
          *reinterpret_cast<const InputVec*>(up_base + idx);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        if constexpr (kReuseClamp) {
          const scalar_t gate = gate_values.val[i];
          const scalar_t up = up_values.val[i];
          const float gate_f = static_cast<float>(gate);
          const float up_f = static_cast<float>(up);
          // Match fminf/fmaxf in the block kernel for unordered inputs too.
          const scalar_t gate_clamped = gate_f <= limit ? gate : upper_limit;
          const scalar_t up_clamped = up_f >= -limit ?
              (up_f > limit ? upper_limit : up) : lower_limit;
          y[c][i] = static_cast<float>(
              swiglu_clamped_silu_product<scalar_t, round_silu, true>(
                  gate_clamped, up_clamped));
        } else {
          y[c][i] = static_cast<float>(
              swiglu_clamp_value<scalar_t, false, round_silu, true>(
                  gate_values.val[i], up_values.val[i], limit));
        }
        row_max = fmaxf(row_max, fabsf(y[c][i]));
      }
    }

#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor(row_max, offset, kWarp));
    }
    // Match per_token_quant_int8's non-zero minimum scale for an all-zero row.
    const float row_absmax = fmaxf(row_max, 1.0e-10f);
    if (lane == 0) {
      scales[token_idx] = row_absmax / 127.0f;
    }
    const float inv_scale = 127.0f / row_absmax;

    int8_t* __restrict__ out_base = output + token_idx * d;
#pragma unroll
    for (int c = 0; c < nchunks; ++c) {
      const int idx = (c * kWarp + lane) * VEC;
      OutputVec packed;
#pragma unroll
      for (int i = 0; i < VEC / 4; ++i) {
        packed.val[i] = swiglu_clamp_float4_to_int8x4_rn(
            y[c][4 * i] * inv_scale,
            y[c][4 * i + 1] * inv_scale,
            y[c][4 * i + 2] * inv_scale,
            y[c][4 * i + 3] * inv_scale);
      }
      *reinterpret_cast<OutputVec*>(out_base + idx) =
          packed;
    }
  }
}

static inline bool swiglu_clamp_quant_env_flag(const char* name) {
  const char* env = std::getenv(name);
  return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

static inline bool swiglu_clamp_quant_force_legacy() {
  return swiglu_clamp_quant_env_flag("LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY");
}

template <typename scalar_t, int VEC, int nchunks, bool ep, bool round_silu>
void launch_swiglu_clamp_quant_wave(
    const torch::Tensor& input,
    torch::Tensor& output,
    torch::Tensor& scales,
    int64_t num_tokens,
    float limit,
    int64_t tokens_per_expert,
    const int32_t* mask_m,
    dim3 grid,
    cudaStream_t stream) {
  swiglu_clamp_quant_wave_kernel<scalar_t, VEC, nchunks, ep, round_silu>
      <<<grid, kSwigluWave, 0, stream>>>(
          input.data_ptr<scalar_t>(), output.data_ptr<int8_t>(),
          scales.data_ptr<float>(), num_tokens, limit, tokens_per_expert,
          mask_m);
}

// Returns false when the shape/alignment is not covered, so the caller falls
// back to the legacy kernel. LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY=1 forces that
// fallback as an escape hatch.
template <typename scalar_t, bool ep, bool round_silu>
bool try_launch_swiglu_clamp_quant_fast(
    const torch::Tensor& input,
    torch::Tensor& output,
    torch::Tensor& scales,
    int d,
    float limit,
    int64_t tokens_per_expert,
    const int32_t* mask_m,
    dim3 grid,
    cudaStream_t stream) {
  if (swiglu_clamp_quant_force_legacy()) {
    return false;
  }
  // A single wave serializes more elements per lane. Keep the block-reduction
  // path for small grids, where that latency outweighs the throughput benefit.
  // EP uses the launch hint, not the allocated capacity or a device-side read.
  const uint64_t blocks = static_cast<uint64_t>(grid.x) * grid.y;
  if (blocks < (ep ? 512 : 256)) {
    return false;
  }
  constexpr int kWarp = kSwigluWave;
  if (at::cuda::warp_size() != kWarp) {
    return false;
  }
  const int vec = (d % (16 * kWarp) == 0) ? 16 : 8;
  const int nchunks = d / (vec * kWarp);
  if (d % (vec * kWarp) != 0 || nchunks < 1 || nchunks > 4) {
    return false;
  }
  const uintptr_t in_addr =
      reinterpret_cast<uintptr_t>(input.data_ptr<scalar_t>());
  const uintptr_t out_addr =
      reinterpret_cast<uintptr_t>(output.data_ptr<int8_t>());
  if (in_addr % (vec * sizeof(scalar_t)) != 0 || out_addr % vec != 0) {
    return false;
  }

  const int64_t num_tokens = input.numel() / (2 * static_cast<int64_t>(d));
#define LIGHTOP_SWIGLU_FAST_CASE(V, N)                                      \
  if (vec == V && nchunks == N) {                                           \
    launch_swiglu_clamp_quant_wave<scalar_t, V, N, ep, round_silu>(         \
        input, output, scales, num_tokens, limit, tokens_per_expert,        \
        mask_m, grid, stream);                                              \
    return true;                                                            \
  }
  LIGHTOP_SWIGLU_FAST_CASE(16, 1)  // d = 1024
  LIGHTOP_SWIGLU_FAST_CASE(16, 2)  // d = 2048
  LIGHTOP_SWIGLU_FAST_CASE(16, 3)  // d = 3072
  LIGHTOP_SWIGLU_FAST_CASE(16, 4)  // d = 4096
  LIGHTOP_SWIGLU_FAST_CASE(8, 1)   // d = 512
  LIGHTOP_SWIGLU_FAST_CASE(8, 3)   // d = 1536
#undef LIGHTOP_SWIGLU_FAST_CASE
  return false;
}

template <typename scalar_t, bool ep, bool use_gelu, bool apply_smooth, bool round_silu>
void launch_swiglu_clamp_quant(
    const torch::Tensor& input,
    const float* smooth_scale,
    torch::Tensor& output,
    torch::Tensor& scales,
    int d,
    float limit,
    int64_t tokens_per_expert,
    const int32_t* mask_m,
    dim3 grid,
    cudaStream_t stream) {
  const int legacy_vec =
      d <= 512 && d % 2 == 0 ? 2 :
      d <= 8192 && d % 8 == 0 ? 8 :
      d <= 16384 && d % 16 == 0 ? 16 : 1;
  const uintptr_t in_addr =
      reinterpret_cast<uintptr_t>(input.data_ptr<scalar_t>());
  const uintptr_t out_addr =
      reinterpret_cast<uintptr_t>(output.data_ptr<int8_t>());
  if (in_addr % (legacy_vec * sizeof(scalar_t)) != 0 ||
      out_addr % legacy_vec != 0) {
    swiglu_clamp_quant_scalar_kernel<
        scalar_t, 1024, ep, use_gelu, apply_smooth, round_silu>
        <<<grid, 1024, 0, stream>>>(
            input.data_ptr<scalar_t>(), smooth_scale,
            output.data_ptr<int8_t>(), scales.data_ptr<float>(), d, limit,
            tokens_per_expert, mask_m);
    return;
  }
#ifdef USE_ROCM
  if constexpr (std::is_same_v<scalar_t, c10::BFloat16> && ep && use_gelu) {
    if (d == GeluLutLayout::kHidden && tokens_per_expert >= 8192 &&
        in_addr % alignof(GeluLutLayout::InputVector) == 0 &&
        out_addr % alignof(GeluLutLayout::OutputVector) == 0 &&
        prepare_activation_bf16_table<true>(stream)) {
      constexpr int kWaves = 4;
      const int64_t rows = std::min<int64_t>(tokens_per_expert, 16384);
      const dim3 large_grid(grid.x, static_cast<uint32_t>((rows + kWaves - 1) / kWaves));
      gelu_clamp_quant_large_m_lut_kernel<kWaves, apply_smooth>
          <<<large_grid, kWaves * GeluLutLayout::kWave, 0, stream>>>(
              input.data_ptr<c10::BFloat16>(), smooth_scale,
              output.data_ptr<int8_t>(), scales.data_ptr<float>(),
              limit, tokens_per_expert, mask_m);
      return;
    }
  }
  if constexpr (!use_gelu && !apply_smooth && sizeof(scalar_t) == 2) {
    if (d == 2304 && try_launch_swiglu_clamp_quant_2304<scalar_t, ep, round_silu>(
                         input, output, scales, limit, tokens_per_expert,
                         mask_m, grid, stream)) {
      return;
    }
  }
#endif
  if constexpr (!use_gelu && !apply_smooth && sizeof(scalar_t) == 2) {
    if (try_launch_swiglu_clamp_quant_fast<scalar_t, ep, round_silu>(
            input, output, scales, d, limit, tokens_per_expert, mask_m,
            grid, stream)) {
      return;
    }
  }
  if (d <= 512 && d % 2 == 0) {
    swiglu_clamp_quant_kernel<scalar_t, 2, 256, ep, use_gelu, apply_smooth, round_silu>
        <<<grid, 256, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            smooth_scale,
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            d,
            limit,
            tokens_per_expert,
            mask_m);
  } else if (d <= 1024 && d % 8 == 0) {
    swiglu_clamp_quant_kernel<scalar_t, 8, 128, ep, use_gelu, apply_smooth, round_silu>
        <<<grid, 128, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            smooth_scale,
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            d,
            limit,
            tokens_per_expert,
            mask_m);
  } else if (d <= 2048 && d % 8 == 0) {
    swiglu_clamp_quant_kernel<scalar_t, 8, 256, ep, use_gelu, apply_smooth, round_silu>
        <<<grid, 256, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            smooth_scale,
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            d,
            limit,
            tokens_per_expert,
            mask_m);
  } else if (d <= 4096 && d % 8 == 0) {
    swiglu_clamp_quant_kernel<scalar_t, 8, 512, ep, use_gelu, apply_smooth, round_silu>
        <<<grid, 512, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            smooth_scale,
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            d,
            limit,
            tokens_per_expert,
            mask_m);
  } else if (d <= 8192 && d % 8 == 0) {
    swiglu_clamp_quant_kernel<scalar_t, 8, 1024, ep, use_gelu, apply_smooth, round_silu>
        <<<grid, 1024, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            smooth_scale,
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            d,
            limit,
            tokens_per_expert,
            mask_m);
  } else if (d <= 16384 && d % 16 == 0) {
    swiglu_clamp_quant_kernel<scalar_t, 16, 1024, ep, use_gelu, apply_smooth, round_silu>
        <<<grid, 1024, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            smooth_scale,
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            d,
            limit,
            tokens_per_expert,
            mask_m);
  } else {
    swiglu_clamp_quant_scalar_kernel<
        scalar_t, 1024, ep, use_gelu, apply_smooth, round_silu>
        <<<grid, 1024, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            smooth_scale,
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            d,
            limit,
            tokens_per_expert,
            mask_m);
  }
}

template <bool round_silu>
static void fuse_silu_mul_clamp_quant_impl(
    torch::Tensor& input,
    torch::Tensor& output,
    torch::Tensor& scales,
    double limit,
    const torch::Tensor* mask_m,
    int expect_m,
    bool use_ep,
    bool use_gelu,
    const c10::optional<torch::Tensor>& smooth_scale,
    bool prefill_fast = false) {
  TORCH_CHECK(
      input.dim() == (use_ep ? 3 : 2),
      use_ep ? "EP input must have shape [experts, tokens, 2 * hidden]"
             : "input must have shape [tokens, 2 * hidden]");
  TORCH_CHECK(input.is_cuda(), "input must be on a CUDA/HIP device");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(input.size(-1) % 2 == 0,
              "input's last dimension must be even");
  TORCH_CHECK(limit > 0.0, "limit must be positive");

  const int64_t num_tokens =
      use_ep ? input.size(0) * input.size(1) : input.size(0);
  const int d = input.size(-1) / 2;
  TORCH_CHECK(output.scalar_type() == at::ScalarType::Char,
              "output must be INT8");
  TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Float,
              "scales must be FP32");
  TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
  TORCH_CHECK(input.device() == output.device() &&
                  input.device() == scales.device(),
              "input, output, and scales must be on the same device");

  const float* smooth_scale_ptr = nullptr;
  if (smooth_scale.has_value()) {
    const torch::Tensor& smooth = smooth_scale.value();
    TORCH_CHECK(smooth.is_cuda(),
                "smooth_scale must be on a CUDA/HIP device");
    TORCH_CHECK(smooth.device() == input.device(),
                "input and smooth_scale must be on the same device");
    TORCH_CHECK(smooth.is_contiguous(),
                "smooth_scale must be contiguous");
    TORCH_CHECK(smooth.scalar_type() == at::ScalarType::Float,
                "smooth_scale must have torch.float32 dtype");
    TORCH_CHECK(smooth.dim() == 1 && smooth.numel() == d,
                "smooth_scale must have shape [hidden]");
    smooth_scale_ptr = smooth.data_ptr<float>();
  }

  int64_t tokens_per_expert = 0;
  const int32_t* mask_ptr = nullptr;
  dim3 grid;
  if (use_ep) {
    const int64_t num_experts = input.size(0);
    tokens_per_expert = input.size(1);
    TORCH_CHECK(
        output.dim() == 3 && output.size(0) == num_experts &&
            output.size(1) == tokens_per_expert && output.size(2) == d,
        "EP output must have shape [experts, tokens, hidden]");
    TORCH_CHECK(
        scales.dim() == 3 && scales.size(0) == num_experts &&
            scales.size(1) == tokens_per_expert && scales.size(2) == 1,
        "EP scales must have shape [experts, tokens, 1]");
    TORCH_CHECK(mask_m != nullptr, "mask_m is required for the EP path");
    const torch::Tensor& mask = *mask_m;
    TORCH_CHECK(mask.is_cuda(), "mask_m must be on a CUDA/HIP device");
    TORCH_CHECK(mask.device() == input.device(),
                "input and mask_m must be on the same device");
    TORCH_CHECK(mask.is_contiguous(), "mask_m must be contiguous");
    TORCH_CHECK(mask.scalar_type() == at::ScalarType::Int,
                "mask_m must have torch.int32 dtype");
    TORCH_CHECK(mask.dim() == 1 && mask.numel() == num_experts,
                "mask_m must have shape [experts]");
    mask_ptr = mask.data_ptr<int32_t>();

    if (num_experts != 0 && tokens_per_expert != 0) {
      int64_t expected_blocks =
          expect_m >= 0 ? int64_t(expect_m) : tokens_per_expert;
#ifdef USE_ROCM
      if constexpr (round_silu) {
        // EP8 with 192 rows per rank. A single wave owns a live row and
        // scans current counts on each replay. The hint only sizes the grid.
        const bool use_compact_lut =
            tokens_per_expert == 1536 && d == 2304 &&
            ((num_experts == 48 && expect_m == 25) ||
             (num_experts == 16 && expect_m == 31));
        if (use_compact_lut && input.scalar_type() == at::kBFloat16 &&
            !use_gelu && !smooth_scale_ptr && std::isfinite(limit) &&
            reinterpret_cast<uintptr_t>(input.data_ptr()) % 8 == 0 &&
            reinterpret_cast<uintptr_t>(output.data_ptr()) % 4 == 0 &&
            at::cuda::getDeviceProperties(input.get_device())->warpSize == 64) {
          const at::cuda::OptionalCUDAGuard guard(device_of(input));
          const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
          // A first call during capture must not initialize a device table.
          if (prepare_activation_bf16_table<false>(stream)) {
            const int blocks = num_experts == 48 ? 1920 : 960;
            swiglu_compact_rows<1, 2304, true><<<blocks, 64, 0, stream>>>(
                input.data_ptr<c10::BFloat16>(), output.data_ptr<int8_t>(),
                scales.data_ptr<float>(), mask_ptr, num_experts,
                tokens_per_expert, static_cast<float>(limit));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
          }
        }
        // EP8 decode can promote the launch hint to 64. The device-side
        // per-expert counts still determine all work, including hot experts.
        if (num_experts == 64 && tokens_per_expert == 1024 && d == 2048 &&
            ((expect_m >= 1 && expect_m <= 8) || expect_m == 64) &&
            input.scalar_type() == at::kBFloat16 && !use_gelu &&
            !smooth_scale_ptr && std::isfinite(limit) &&
            reinterpret_cast<uintptr_t>(input.data_ptr()) % 8 == 0 &&
            reinterpret_cast<uintptr_t>(output.data_ptr()) % 4 == 0 &&
            at::cuda::getDeviceProperties(input.get_device())->warpSize == 64) {
          const at::cuda::OptionalCUDAGuard guard(device_of(input));
          const auto stream = at::cuda::getCurrentCUDAStream();
          swiglu_compact_rows<4, 2048><<<320, 256, 0, stream>>>(
              input.data_ptr<c10::BFloat16>(), output.data_ptr<int8_t>(),
              scales.data_ptr<float>(), mask_ptr, num_experts,
              tokens_per_expert, static_cast<float>(limit));
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return;
        }
        if (prefill_fast && num_experts == 1 && d == 2304 && !use_gelu &&
            !smooth_scale_ptr && input.scalar_type() == at::kBFloat16 &&
            std::isfinite(limit) &&
            reinterpret_cast<uintptr_t>(input.data_ptr()) % 8 == 0 &&
            reinterpret_cast<uintptr_t>(output.data_ptr()) % 4 == 0 &&
            std::strncmp(
                at::cuda::getDeviceProperties(input.get_device())->gcnArchName,
                "gfx936", 6) == 0) {
          const at::cuda::OptionalCUDAGuard guard(device_of(input));
          const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
          if (prepare_activation_bf16_table<false>(stream)) {
            constexpr int kThreads = 256;
            constexpr int kRowsPerBlock = kThreads / 64;
            const int blocks = std::min<int64_t>(
                5120, (tokens_per_expert + kRowsPerBlock - 1) / kRowsPerBlock);
            swiglu_clamp_quant_flat_lut_kernel<<<blocks, kThreads, 0, stream>>>(
                input.data_ptr<c10::BFloat16>(), output.data_ptr<int8_t>(),
                scales.data_ptr<float>(), mask_ptr, tokens_per_expert,
                static_cast<float>(limit));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
          }
        }
      }
      // Local experts for 384-expert Verify and 128-expert Draft at
      // EP8/EP16/EP32. All fit the compact kernel's 64-lane expert scan.
      const bool verify_layout =
          num_experts == 48 || num_experts == 24 || num_experts == 12;
      const bool draft_layout =
          num_experts == 16 || num_experts == 8 || num_experts == 4;
      if (input.scalar_type() == at::ScalarType::BFloat16 && d == 2304 &&
          reinterpret_cast<uintptr_t>(input.data_ptr()) % 8 == 0 &&
          reinterpret_cast<uintptr_t>(output.data_ptr()) % 4 == 0 &&
          !use_gelu && smooth_scale_ptr == nullptr &&
          (verify_layout || draft_layout) &&
          std::strncmp(
              at::cuda::getDeviceProperties(input.get_device())->gcnArchName,
              "gfx936", 6) == 0) {
        // Bound the fast path by operator dimensions, not a single batch.
        // Cover Decode through C256 and capacities produced by 128/256-row
        // DeepEP buffers across EP8/EP16/EP32. Expected expert load is global;
        // do not multiply its limit by EP size. Draft retains rounding headroom.
        const int max_compact_expect_m = verify_layout ? 25 : 33;
        const bool compact_shape =
            (tokens_per_expert == 1024 || tokens_per_expert == 2048 ||
             tokens_per_expert == 4096 || tokens_per_expert == 8192) &&
            expect_m >= 1 && expect_m <= max_compact_expect_m;
        if constexpr (round_silu) {
          if (compact_shape) {
            const at::cuda::OptionalCUDAGuard guard(device_of(input));
            const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
            const bool two_waves = expect_m <= (verify_layout ? 3 : 6);
            constexpr int blocks = 480;
            const auto* in = input.data_ptr<c10::BFloat16>();
            auto* out = output.data_ptr<int8_t>();
            auto* scale = scales.data_ptr<float>();
            const float limit_f = static_cast<float>(limit);
            if (two_waves) {
              swiglu_compact_rows<2><<<blocks, 128, 0, stream>>>(
                  in, out, scale, mask_ptr, num_experts, tokens_per_expert,
                  limit_f);
            } else {
              swiglu_compact_rows<1><<<blocks, 256, 0, stream>>>(
                  in, out, scale, mask_ptr, num_experts, tokens_per_expert,
                  limit_f);
            }
            return;
          }
        }
        // Preserve the pre-compact launch grid for every non-target signature.
        if (num_experts == 16 || num_experts == 48) {
          expected_blocks = std::max<int64_t>(expected_blocks, 16);
        }
      }
#endif
      const int grid_y = static_cast<int>(std::max<int64_t>(
          1, std::min(tokens_per_expert, expected_blocks)));
      grid = dim3(static_cast<uint32_t>(num_experts),
                  static_cast<uint32_t>(grid_y));
    }
  } else {
    TORCH_CHECK(output.dim() == 2 && output.size(0) == num_tokens &&
                    output.size(1) == d,
                "output must have shape [tokens, hidden]");
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == num_tokens &&
                    scales.size(1) == 1,
                "scales must have shape [tokens, 1]");
    if (mask_m != nullptr) {
      // Optional device-side valid-row count: allocate/launch at a host-side
      // upper bound, no D2H sync.
      const torch::Tensor& mask = *mask_m;
      TORCH_CHECK(mask.is_cuda(),
                  "num_local_tokens_tensor must be on a CUDA/HIP device");
      TORCH_CHECK(
          mask.device() == input.device(),
          "input and num_local_tokens_tensor must be on the same device");
      TORCH_CHECK(mask.is_contiguous(),
                  "num_local_tokens_tensor must be contiguous");
      TORCH_CHECK(mask.scalar_type() == at::ScalarType::Int,
                  "num_local_tokens_tensor must have torch.int32 dtype");
      TORCH_CHECK(mask.numel() >= 1,
                  "num_local_tokens_tensor must have at least one element");
      mask_ptr = mask.data_ptr<int32_t>();
    }
    if (num_tokens != 0) {
      // With a device-side row count the kernel is grid-stride: cap the grid
      // (expect_m overrides the 4096 default). Otherwise one block per row.
      int64_t blocks = num_tokens;
      if (mask_ptr != nullptr) {
        const int64_t cap = expect_m > 0 ? static_cast<int64_t>(expect_m) : 4096;
        blocks = std::min<int64_t>(num_tokens, cap);
      }
      grid = dim3(static_cast<uint32_t>(std::max<int64_t>(1, blocks)));
    }
  }

  if (num_tokens == 0 || d == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float limit_f = static_cast<float>(limit);

  LIGHTOP_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "fuse_silu_mul_clamp_quant", [&] {
        if (use_ep && use_gelu && smooth_scale_ptr != nullptr) {
          launch_swiglu_clamp_quant<scalar_t, true, true, true, round_silu>(
              input,
              smooth_scale_ptr,
              output,
              scales,
              d,
              limit_f,
              tokens_per_expert,
              mask_ptr,
              grid,
              stream);
        } else if (use_ep && use_gelu) {
          launch_swiglu_clamp_quant<scalar_t, true, true, false, round_silu>(
              input,
              smooth_scale_ptr,
              output,
              scales,
              d,
              limit_f,
              tokens_per_expert,
              mask_ptr,
              grid,
              stream);
        } else if (use_ep && smooth_scale_ptr != nullptr) {
          launch_swiglu_clamp_quant<scalar_t, true, false, true, round_silu>(
              input,
              smooth_scale_ptr,
              output,
              scales,
              d,
              limit_f,
              tokens_per_expert,
              mask_ptr,
              grid,
              stream);
        } else if (use_ep) {
          launch_swiglu_clamp_quant<scalar_t, true, false, false, round_silu>(
              input,
              smooth_scale_ptr,
              output,
              scales,
              d,
              limit_f,
              tokens_per_expert,
              mask_ptr,
              grid,
              stream);
        } else if (use_gelu && smooth_scale_ptr != nullptr) {
          launch_swiglu_clamp_quant<scalar_t, false, true, true, round_silu>(
              input,
              smooth_scale_ptr,
              output,
              scales,
              d,
              limit_f,
              0,
              mask_ptr,
              grid,
              stream);
        } else if (use_gelu) {
          launch_swiglu_clamp_quant<scalar_t, false, true, false, round_silu>(
              input,
              smooth_scale_ptr,
              output,
              scales,
              d,
              limit_f,
              0,
              mask_ptr,
              grid,
              stream);
        } else if (smooth_scale_ptr != nullptr) {
          launch_swiglu_clamp_quant<scalar_t, false, false, true, round_silu>(
              input,
              smooth_scale_ptr,
              output,
              scales,
              d,
              limit_f,
              0,
              mask_ptr,
              grid,
              stream);
        } else {
          launch_swiglu_clamp_quant<scalar_t, false, false, false, round_silu>(
              input,
              smooth_scale_ptr,
              output,
              scales,
              d,
              limit_f,
              0,
              mask_ptr,
              grid,
              stream);
        }
      });
}

void fuse_silu_mul_clamp_quant(torch::Tensor& input,
                               torch::Tensor& output,
                               torch::Tensor& scales,
                               double limit,
                               bool use_gelu,
                               const c10::optional<torch::Tensor>& smooth_scale,
                               const c10::optional<torch::Tensor>& num_local_tokens_tensor,
                               int expect_m,
                               bool round_silu) {
  const torch::Tensor* mask = num_local_tokens_tensor.has_value()
                                  ? &num_local_tokens_tensor.value()
                                  : nullptr;
  if (round_silu) {
    fuse_silu_mul_clamp_quant_impl<true>(
        input, output, scales, limit, mask, expect_m, false, use_gelu, smooth_scale);
  } else {
    fuse_silu_mul_clamp_quant_impl<false>(
        input, output, scales, limit, mask, expect_m, false, use_gelu, smooth_scale);
  }
}

void fuse_silu_mul_clamp_quant_ep(torch::Tensor& input,
                                  torch::Tensor& output,
                                  torch::Tensor& scales,
                                  double limit,
                                  const torch::Tensor& mask_m,
                                  int expect_m,
                                  bool use_gelu,
                                  const c10::optional<torch::Tensor>& smooth_scale,
                                  bool round_silu,
                                  bool prefill_fast) {
  if (round_silu) {
    fuse_silu_mul_clamp_quant_impl<true>(
        input, output, scales, limit, &mask_m, expect_m, true, use_gelu,
        smooth_scale, prefill_fast);
  } else {
    fuse_silu_mul_clamp_quant_impl<false>(
        input, output, scales, limit, &mask_m, expect_m, true, use_gelu, smooth_scale);
  }
}

}  // namespace native
}  // namespace at

#ifdef USE_ROCM
namespace {
static __device__ __forceinline__ float _act2048_to_fp32(uint16_t b) {
  return __uint_as_float(static_cast<unsigned>(b) << 16);
}
static __device__ __forceinline__ uint16_t _act2048_to_bf16(float f) {
  unsigned x = __float_as_uint(f);
  return static_cast<uint16_t>((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}
struct alignas(16) _act2048_in8 { uint16_t x[8]; };
struct alignas(8) _act2048_out8 { int8_t x[8]; };

template <int waves, bool round_gate>
__global__ void active_swiglu_2048_kernel(
    const _act2048_in8* __restrict__ in,
    _act2048_out8* __restrict__ out,
    float* __restrict__ scales,
    const int* __restrict__ active,
    int capacity,
    float limit) {
  constexpr int rows = 4 / waves;
  constexpr int workers = 64 * waves;
  constexpr int nreg = 256 / workers;
  const int warp = threadIdx.x / 64;
  const int lane = threadIdx.x % 64;
  const int id = warp / waves;
  const int sub = warp % waves;
  const int col = sub * 64 + lane;
  __shared__ float wave_max[4];
  const int count = min(*active, capacity);
  for (int base = blockIdx.x * rows; base < count; base += gridDim.x * rows) {
    const int row = base + id;
    const bool valid = row < count;
    uint16_t act[nreg][8];
    float m = 0.0f;
    if (valid) {
#pragma unroll
      for (int j = 0; j < nreg; ++j) {
        const int c = col + j * workers;
        const _act2048_in8 gates = in[static_cast<long>(row) * 512 + c];
        const _act2048_in8 ups = in[static_cast<long>(row) * 512 + 256 + c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float g = _act2048_to_fp32(gates.x[i]);
          float u = _act2048_to_fp32(ups.x[i]);
          g = fminf(g, limit);
          u = fminf(fmaxf(u, -limit), limit);
          g = _act2048_to_fp32(_act2048_to_bf16(g));
          u = _act2048_to_fp32(_act2048_to_bf16(u));
          float h = __fdividef(
              g, 1.0f + __builtin_amdgcn_exp2f(-g * 1.44269504088896340736f));
          if constexpr (round_gate) h = _act2048_to_fp32(_act2048_to_bf16(h));
          act[j][i] = _act2048_to_bf16(h * u);
          m = fmaxf(m, fabsf(_act2048_to_fp32(act[j][i])));
        }
      }
    }
#pragma unroll
    for (int d = 32; d; d /= 2) m = fmaxf(m, __shfl_xor(m, d, 64));
    if constexpr (waves > 1) {
      if (lane == 0) wave_max[warp] = m;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < waves; ++j) m = fmaxf(m, wave_max[id * waves + j]);
      __syncthreads();
    }
    if (valid) {
      m = fmaxf(m, 1.e-10f);
      if (col == 0) scales[row] = m * (1.0f / 127.0f);
      float inv = __fdividef(127.0f, m);
#pragma unroll
      for (int j = 0; j < nreg; ++j) {
        _act2048_out8 v;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          v.x[i] = static_cast<int8_t>(__float2int_rn(_act2048_to_fp32(act[j][i]) * inv));
        }
        out[static_cast<long>(row) * 256 + col + j * workers] = v;
      }
    }
  }
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int lightop_active_swiglu_2048(
    const void* x, void* o, float* s, const int* a, int cap, float lim,
    int waves, int blocks, int rg, void* stream_ptr) {
  auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
  auto xi = reinterpret_cast<const _act2048_in8*>(x);
  auto oi = reinterpret_cast<_act2048_out8*>(o);
#define LIGHTOP_ACT2048_DISPATCH(w, r)   hipLaunchKernelGGL((active_swiglu_2048_kernel<w, r>), dim3(blocks), dim3(256), 0, stream, xi, oi, s, a, cap, lim)
  if (waves == 1) { if (rg) { LIGHTOP_ACT2048_DISPATCH(1, true); } else { LIGHTOP_ACT2048_DISPATCH(1, false); } }
  else if (waves == 2) { if (rg) { LIGHTOP_ACT2048_DISPATCH(2, true); } else { LIGHTOP_ACT2048_DISPATCH(2, false); } }
  else if (waves == 4) { if (rg) { LIGHTOP_ACT2048_DISPATCH(4, true); } else { LIGHTOP_ACT2048_DISPATCH(4, false); } }
  else return 1;
#undef LIGHTOP_ACT2048_DISPATCH
  return static_cast<int>(hipGetLastError());
}
#endif
