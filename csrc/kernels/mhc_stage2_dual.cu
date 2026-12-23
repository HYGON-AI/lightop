// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Dual-CTA mHC Stage-2 kernel for gfx938 (H=5120):
// - task == 0: exact hipcub::BlockReduce<float, Threads> RMSNorm + BF16 + symmetric INT8
// - task == 1: parallel partial-slice reduction + pure-register DPP4 / wave64 __shfl Sinkhorn

#include "../include/mhc_stage2_dual.h"

#include <ATen/ATen.h>
#if defined(USE_ROCM) && USE_ROCM
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <tuple>
#include <type_traits>

namespace lightop::mhc {
namespace {

constexpr int kHiddenSize = 5120;
constexpr int kVectorBytes = 16;

#if defined(USE_ROCM) && USE_ROCM
using BF16 = c10::BFloat16;
struct alignas(16) BF16x8 {
  BF16 value[8];
};

#if defined(__gfx938__)
__device__ __forceinline__ float fast_rcp_nr(float x) {
  float r = __builtin_amdgcn_rcpf(x);
  r = r * (2.0f - x * r);
  return r;
}

__device__ __forceinline__ float fast_sigmoid(float v) {
  if (v >= 0.0f) {
    return fast_rcp_nr(1.0f + expf(-v));
  }
  const float e = expf(v);
  return e * fast_rcp_nr(1.0f + e);
}

__device__ __forceinline__ float dpp_xor1(float v) {
  return __int_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
}

__device__ __forceinline__ float dpp_xor2(float v) {
  return __int_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
}

__device__ __forceinline__ float dpp_sum4(float v) {
  v += dpp_xor1(v);
  v += dpp_xor2(v);
  return v;
}

__device__ __forceinline__ float dpp_max4(float v) {
  v = fmaxf(v, dpp_xor1(v));
  v = fmaxf(v, dpp_xor2(v));
  return v;
}
#endif

template <int Threads, int SLICES, bool HAS_NORM, bool EMIT_INT8>
__global__ __launch_bounds__(Threads) void mhc_stage2_dual_kernel(
    const float* __restrict__ part_mix,   // [SLICES, M, 24]
    const float* __restrict__ part_sq,    // [SLICES, M]
    const float* __restrict__ scale_ptr,  // [3]
    const float* __restrict__ base_ptr,   // [24]
    const BF16* __restrict__ layer_in,    // [M, 5120] or nullptr
    const BF16* __restrict__ norm_w,      // [5120] or nullptr
    float* __restrict__ pre_out,          // [M, 4]
    float* __restrict__ post_out,         // [M, 4]
    float* __restrict__ comb_out,         // [M, 16]
    BF16* __restrict__ y_out,             // [M, 5120] or nullptr
    int8_t* __restrict__ q_out,           // [M, 5120] or nullptr
    float* __restrict__ q_scales,         // [M, 1] or nullptr
    int M, float rms_eps, float hc_eps, float post_mult, float norm_eps,
    int iters) {
#if defined(__gfx938__)
  const int row = static_cast<int>(blockIdx.x);
  const int task = HAS_NORM ? static_cast<int>(blockIdx.y) : 1;
  const int tid = static_cast<int>(threadIdx.x);

  if (task == 0) {
    // Exact match to exact_rms_int8_kernel<Threads> (hipcub::BlockReduce<float, Threads>).
    const int64_t offset = static_cast<int64_t>(row) * kHiddenSize;
    constexpr int Chunks = (kHiddenSize / 8 + Threads - 1) / Threads;
    BF16x8 src[Chunks], weight[Chunks], rounded[Chunks];
    float sum = 0.f;
#pragma unroll
    for (int part = 0; part < Chunks; ++part) {
      const int col = (tid + part * Threads) * 8;
      if (col < kHiddenSize) {
        src[part] = *reinterpret_cast<const BF16x8*>(layer_in + offset + col);
        weight[part] = *reinterpret_cast<const BF16x8*>(norm_w + col);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float v = static_cast<float>(src[part].value[j]);
          sum += v * v;
        }
      }
    }
    using Reduce = hipcub::BlockReduce<float, Threads>;
    __shared__ typename Reduce::TempStorage sum_temp;
    __shared__ typename Reduce::TempStorage max_temp;
    __shared__ float inverse_rms;
    __shared__ float absmax;
    sum = Reduce(sum_temp).Reduce(sum, hipcub::Sum{}, Threads);
    if (tid == 0) inverse_rms = rsqrtf(sum / kHiddenSize + norm_eps);
    __syncthreads();

    float local_max = 0.f;
#pragma unroll
    for (int part = 0; part < Chunks; ++part) {
      const int col = (tid + part * Threads) * 8;
      if (col < kHiddenSize) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float normalized =
              static_cast<float>(src[part].value[j]) * inverse_rms *
              static_cast<float>(weight[part].value[j]);
          rounded[part].value[j].x =
              __bfloat16_as_ushort(__float2bfloat16(normalized));
          if constexpr (EMIT_INT8) {
            local_max = fmaxf(
                local_max, fabsf(static_cast<float>(rounded[part].value[j])));
          }
        }
        *reinterpret_cast<BF16x8*>(y_out + offset + col) = rounded[part];
      }
    }
    if constexpr (EMIT_INT8) {
      const float maximum =
          Reduce(max_temp).Reduce(local_max, hipcub::Max{}, Threads);
      if (tid == 0) {
        absmax = maximum;
        q_scales[row] = maximum / 127.f;
      }
      __syncthreads();
      const float inv_scale = absmax == 0.f ? 0.f : 127.f / absmax;
#pragma unroll
      for (int part = 0; part < Chunks; ++part) {
        const int col = (tid + part * Threads) * 8;
        if (col < kHiddenSize) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            float v = std::nearbyint(
                static_cast<float>(rounded[part].value[j]) * inv_scale);
            v = (v < -128.f) ? -128.f : ((v > 127.f) ? 127.f : v);
            q_out[offset + col + j] = static_cast<int8_t>(v);
          }
        }
      }
    }
    return;
  }

  // task == 1: parallel partial reduction across NGRP groups of 32 lanes
  // + register-only 4-lane AMD DPP / wave64 shuffle Sinkhorn.
  constexpr int NGRP = Threads / 32;
  const int grp = tid >> 5;
  const int col = tid & 31;
  __shared__ float s_part[NGRP][25];

  float acc = 0.0f;
  if (col < 24) {
#pragma unroll
    for (int s = grp; s < SLICES; s += NGRP) {
      acc += part_mix[(static_cast<int64_t>(s) * M + row) * 24 + col];
    }
    s_part[grp][col] = acc;
  } else if (col == 24) {
#pragma unroll
    for (int s = grp; s < SLICES; s += NGRP) {
      acc += part_sq[static_cast<int64_t>(s) * M + row];
    }
    s_part[grp][24] = acc;
  }
  __syncthreads();

  __shared__ float s_mix[25];
  if (tid < 25) {
    float tot = 0.0f;
#pragma unroll
    for (int g = 0; g < NGRP; ++g) tot += s_part[g][tid];
    s_mix[tid] = tot;
  }
  __syncthreads();

  // Lanes 0..15 of wave 0 run Sinkhorn entirely in VGPRs (wave64 lockstep).
  if (tid < 16) {
    const float rsqrt_v = rsqrtf(s_mix[24] * (1.0f / 20480.0f) + rms_eps);
    const float s0 = scale_ptr[0];
    const float s1 = scale_ptr[1];
    const float s2 = scale_ptr[2];

    if (tid < 4) {
      const float v_pre = s_mix[tid] * rsqrt_v * s0 + base_ptr[tid];
      pre_out[row * 4 + tid] = fast_sigmoid(v_pre) + hc_eps;
      const float v_post = s_mix[4 + tid] * rsqrt_v * s1 + base_ptr[4 + tid];
      post_out[row * 4 + tid] = post_mult * fast_sigmoid(v_post);
    }

    const int r = tid >> 2;
    const int c = tid & 3;
    const int tlane = c * 4 + r;  // 4x4 transpose lane index within wave0

    float val = s_mix[8 + tid] * rsqrt_v * s2 + base_ptr[8 + tid];
    const float rmax = dpp_max4(val);
    val = expf(val - rmax);
    const float rsum = dpp_sum4(val);
    val = val * fast_rcp_nr(rsum) + hc_eps;

    // Column normalization via register transpose + 1-cycle DPP4 sum.
    float tv = __shfl(val, tlane, 64);
    const float csum = dpp_sum4(tv);
    tv = tv * fast_rcp_nr(csum + hc_eps);
    val = __shfl(tv, tlane, 64);

    for (int it = 1; it < iters; ++it) {
      const float rs = dpp_sum4(val);
      val = val * fast_rcp_nr(rs + hc_eps);
      float tv2 = __shfl(val, tlane, 64);
      const float cs2 = dpp_sum4(tv2);
      tv2 = tv2 * fast_rcp_nr(cs2 + hc_eps);
      val = __shfl(tv2, tlane, 64);
    }
    comb_out[row * 16 + tid] = val;
  }
#endif
}

bool is_gfx938_arch(const char* gcn_arch_name) {
  if (gcn_arch_name == nullptr) return false;
  std::string_view arch(gcn_arch_name);
  arch = arch.substr(0, arch.find(':'));
  return arch == "gfx938";
}
#endif  // defined(USE_ROCM) && USE_ROCM

}  // namespace

bool supports_mhc_stage2_dual(int64_t device_index) {
#if !defined(USE_ROCM) || !USE_ROCM
  (void)device_index;
  return false;
#else
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
    return false;
  }
  int idx = static_cast<int>(device_index);
  if (idx < 0) {
    if (hipGetDevice(&idx) != hipSuccess) {
      return false;
    }
  }
  if (idx < 0 || idx >= count) {
    return false;
  }
  hipDeviceProp_t props{};
  if (hipGetDeviceProperties(&props, idx) != hipSuccess) {
    return false;
  }
  return is_gfx938_arch(props.gcnArchName);
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor,
           c10::optional<at::Tensor>, c10::optional<at::Tensor>,
           c10::optional<at::Tensor>>
mhc_stage2_dual(
    const at::Tensor& part_mix,
    const at::Tensor& part_sq,
    const at::Tensor& scale,
    const at::Tensor& base,
    const c10::optional<at::Tensor>& layer_in,
    const c10::optional<at::Tensor>& norm_w,
    double rms_eps,
    double hc_eps,
    double post_mult,
    double norm_eps,
    int64_t iters,
    bool emit_int8) {
#if !defined(USE_ROCM) || !USE_ROCM
  TORCH_CHECK(false, "mhc_stage2_dual requires ROCm/HIP on gfx938");
#else
  TORCH_CHECK(part_mix.is_cuda() && part_sq.is_cuda() && scale.is_cuda() &&
                  base.is_cuda(),
              "mhc_stage2_dual: all core inputs must be CUDA/HIP tensors");
  TORCH_CHECK(part_sq.device() == part_mix.device() &&
                  scale.device() == part_mix.device() &&
                  base.device() == part_mix.device(),
              "mhc_stage2_dual: input tensors must reside on the same device");
  TORCH_CHECK(part_mix.scalar_type() == at::kFloat &&
                  part_sq.scalar_type() == at::kFloat &&
                  scale.scalar_type() == at::kFloat &&
                  base.scalar_type() == at::kFloat,
              "mhc_stage2_dual: part_mix, part_sq, scale, and base must be float32");
  TORCH_CHECK(!part_mix.is_neg() && !part_mix.is_conj() &&
                  !part_sq.is_neg() && !part_sq.is_conj() &&
                  !scale.is_neg() && !scale.is_conj() &&
                  !base.is_neg() && !base.is_conj(),
              "mhc_stage2_dual: negative/conjugate views are unsupported");
  TORCH_CHECK(part_mix.dim() == 3 && part_mix.size(2) == 24 &&
                  part_mix.is_contiguous(),
              "mhc_stage2_dual: part_mix must be contiguous [slices, M, 24]");
  TORCH_CHECK(part_sq.dim() == 2 && part_sq.is_contiguous(),
              "mhc_stage2_dual: part_sq must be contiguous [slices, M]");
  TORCH_CHECK(scale.dim() == 1 && scale.size(0) == 3 && scale.is_contiguous(),
              "mhc_stage2_dual: scale must be contiguous [3]");
  TORCH_CHECK(base.dim() == 1 && base.size(0) == 24 && base.is_contiguous(),
              "mhc_stage2_dual: base must be contiguous [24]");

  const int64_t slices64 = part_mix.size(0);
  const int64_t m64 = part_mix.size(1);
  TORCH_CHECK(slices64 == 80 || slices64 == 160,
              "mhc_stage2_dual: slices must be 80 or 160, got ", slices64);
  TORCH_CHECK(m64 > 0 && part_sq.size(0) == slices64 && part_sq.size(1) == m64,
              "mhc_stage2_dual: invalid M or part_sq shape mismatch");
  TORCH_CHECK(iters >= 1 && iters <= std::numeric_limits<int>::max(),
              "mhc_stage2_dual: iters must be positive int32");
  TORCH_CHECK(std::isfinite(rms_eps) && rms_eps >= 0.0 &&
                  std::isfinite(hc_eps) && hc_eps > 0.0 &&
                  std::isfinite(post_mult) &&
                  std::isfinite(norm_eps) && norm_eps >= 0.0,
              "mhc_stage2_dual: non-finite or invalid scalar eps/mult parameter");

  const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(part_mix.device());
  hipDeviceProp_t props{};
  TORCH_CHECK(hipGetDeviceProperties(&props, part_mix.get_device()) == hipSuccess,
              "mhc_stage2_dual: failed to query HIP device properties");
  TORCH_CHECK(is_gfx938_arch(props.gcnArchName),
              "mhc_stage2_dual requires gfx938, got ", props.gcnArchName);
  TORCH_CHECK(m64 <= props.maxGridSize[0],
              "mhc_stage2_dual: M exceeds device maxGridSize[0]");

  const int slices = static_cast<int>(slices64);
  const int M = static_cast<int>(m64);
  const bool has_norm = norm_w.has_value();
  TORCH_CHECK(!emit_int8 || has_norm,
              "mhc_stage2_dual: emit_int8=true requires norm_w");

  auto opts_f = part_mix.options().dtype(at::kFloat);
  auto pre = at::empty({M, 4}, opts_f);
  auto post = at::empty({M, 4, 1}, opts_f);
  auto comb = at::empty({M, 4, 4}, opts_f);

  c10::optional<at::Tensor> y_out, q_out, q_scales;
  BF16* y_ptr = nullptr;
  int8_t* q_ptr = nullptr;
  float* qs_ptr = nullptr;
  const BF16* lin_ptr = nullptr;
  const BF16* nw_ptr = nullptr;
  if (has_norm) {
    TORCH_CHECK(layer_in.has_value(),
                "mhc_stage2_dual: layer_in required when norm_w is provided");
    const auto& li = layer_in.value();
    const auto& nw = norm_w.value();
    TORCH_CHECK(li.is_cuda() && nw.is_cuda() &&
                    li.device() == part_mix.device() &&
                    nw.device() == part_mix.device(),
                "mhc_stage2_dual: layer_in and norm_w must match part_mix device");
    TORCH_CHECK(li.scalar_type() == at::kBFloat16 &&
                    nw.scalar_type() == at::kBFloat16,
                "mhc_stage2_dual: layer_in and norm_w must be bfloat16");
    TORCH_CHECK(!li.is_neg() && !li.is_conj() && !nw.is_neg() && !nw.is_conj(),
                "mhc_stage2_dual: negative/conjugate norm tensors unsupported");
    TORCH_CHECK(li.dim() == 2 && li.size(0) == M && li.size(1) == kHiddenSize &&
                    li.is_contiguous(),
                "mhc_stage2_dual: layer_in must be contiguous [M, 5120]");
    TORCH_CHECK(nw.dim() == 1 && nw.size(0) == kHiddenSize && nw.is_contiguous(),
                "mhc_stage2_dual: norm_w must be contiguous [5120]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(li.data_ptr()) % kVectorBytes == 0,
                "mhc_stage2_dual: layer_in must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(nw.data_ptr()) % kVectorBytes == 0,
                "mhc_stage2_dual: norm_w must be 16-byte aligned");
    y_out = at::empty_like(li);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(y_out->data_ptr()) % kVectorBytes == 0,
                "mhc_stage2_dual: y_out must be 16-byte aligned");
    y_ptr = y_out->data_ptr<BF16>();
    lin_ptr = li.data_ptr<BF16>();
    nw_ptr = nw.data_ptr<BF16>();
    if (emit_int8) {
      q_out = at::empty_like(li, li.options().dtype(at::kChar));
      q_scales = at::empty({M, 1}, opts_f);
      q_ptr = q_out->data_ptr<int8_t>();
      qs_ptr = q_scales->data_ptr<float>();
    }
  }

  hipStream_t stream = at::hip::getCurrentHIPStream();
  dim3 grid(M, has_norm ? 2 : 1);

  auto launch = [&](auto threads_tag, auto slices_tag) {
    constexpr int T = decltype(threads_tag)::value;
    constexpr int S = decltype(slices_tag)::value;
    if (has_norm && emit_int8) {
      mhc_stage2_dual_kernel<T, S, true, true><<<grid, T, 0, stream>>>(
          part_mix.data_ptr<float>(), part_sq.data_ptr<float>(),
          scale.data_ptr<float>(), base.data_ptr<float>(), lin_ptr, nw_ptr,
          pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
          y_ptr, q_ptr, qs_ptr, M, static_cast<float>(rms_eps),
          static_cast<float>(hc_eps), static_cast<float>(post_mult),
          static_cast<float>(norm_eps), static_cast<int>(iters));
    } else if (has_norm) {
      mhc_stage2_dual_kernel<T, S, true, false><<<grid, T, 0, stream>>>(
          part_mix.data_ptr<float>(), part_sq.data_ptr<float>(),
          scale.data_ptr<float>(), base.data_ptr<float>(), lin_ptr, nw_ptr,
          pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
          y_ptr, q_ptr, qs_ptr, M, static_cast<float>(rms_eps),
          static_cast<float>(hc_eps), static_cast<float>(post_mult),
          static_cast<float>(norm_eps), static_cast<int>(iters));
    } else {
      mhc_stage2_dual_kernel<T, S, false, false><<<grid, T, 0, stream>>>(
          part_mix.data_ptr<float>(), part_sq.data_ptr<float>(),
          scale.data_ptr<float>(), base.data_ptr<float>(), lin_ptr, nw_ptr,
          pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
          y_ptr, q_ptr, qs_ptr, M, static_cast<float>(rms_eps),
          static_cast<float>(hc_eps), static_cast<float>(post_mult),
          static_cast<float>(norm_eps), static_cast<int>(iters));
    }
  };

  if (M < 256) {
    if (slices == 160) {
      launch(std::integral_constant<int, 640>{},
             std::integral_constant<int, 160>{});
    } else {
      launch(std::integral_constant<int, 640>{},
             std::integral_constant<int, 80>{});
    }
  } else {
    if (slices == 160) {
      launch(std::integral_constant<int, 256>{},
             std::integral_constant<int, 160>{});
    } else {
      launch(std::integral_constant<int, 256>{},
             std::integral_constant<int, 80>{});
    }
  }
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "mhc_stage2_dual: kernel launch failed: ",
              hipGetErrorString(err));
  return {pre, post, comb, y_out, q_out, q_scales};
#endif
}

}  // namespace lightop::mhc
