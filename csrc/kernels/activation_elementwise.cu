// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>

namespace at::native {
namespace {
#ifdef USE_ROCM
constexpr int block_size = 256;
constexpr int vector_bytes = 16;

template <bool Gelu>
__device__ float activate(float value) {
  if constexpr (Gelu) {
    return value * (0.5f * (1.0f + erff(value * 0.7071067811865475f)));
  } else {
    return value / (1.0f + expf(-value));
  }
}

template <typename T, bool Gelu>
__global__ void activation_vectors(const T* input, T* output, int64_t count) {
  constexpr int lanes = vector_bytes / sizeof(T);
  using Vector = at::native::memory::aligned_vector<T, lanes>;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x * lanes;
  for (int64_t start = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * lanes;
       start < count; start += step) {
    if (start + lanes <= count) {
      Vector values = *reinterpret_cast<const Vector*>(input + start);
      #pragma unroll
      for (int j = 0; j < lanes; ++j) values.val[j] = static_cast<T>(activate<Gelu>(values.val[j]));
      *reinterpret_cast<Vector*>(output + start) = values;
    } else {
      for (int64_t j = start; j < count; ++j) output[j] = static_cast<T>(activate<Gelu>(input[j]));
    }
  }
}

Tensor try_activation_vectors(const Tensor& input, const std::optional<Tensor>& out, bool gelu) {
  if (!out || !input.is_cuda() || !input.is_contiguous() || input.requires_grad() ||
      input.numel() < 8192 || input.numel() > 131072 ||
      (input.scalar_type() != at::kFloat && input.scalar_type() != at::kHalf &&
       input.scalar_type() != at::kBFloat16) ||
      reinterpret_cast<uintptr_t>(input.data_ptr()) % vector_bytes != 0 ||
      std::strncmp(at::cuda::getDeviceProperties(input.get_device())->gcnArchName,
                   "gfx936", 6) != 0) {
    return {};
  }
  if (out && (out->device() != input.device() || out->scalar_type() != input.scalar_type() ||
              out->sizes() != input.sizes() || !out->is_contiguous() || out->requires_grad() ||
              reinterpret_cast<uintptr_t>(out->data_ptr()) % vector_bytes != 0 ||
              (!c10::InferenceMode::is_enabled() && out->is_inference()))) {
    return {};
  }
  const c10::cuda::CUDAGuard guard(input.device());
  Tensor output = out ? *out : at::empty_like(input);
  if (out) at::assert_no_partial_overlap(input, output);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t count = input.numel();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input.scalar_type(), "activation_vectors", [&] {
    constexpr int elements_per_block = block_size * (vector_bytes / sizeof(scalar_t));
    const int blocks = std::min<int64_t>((count - 1) / elements_per_block + 1, 65535);
    auto* source = input.data_ptr<scalar_t>();
    auto* target = output.data_ptr<scalar_t>();
    if (gelu) {
      activation_vectors<scalar_t, true><<<blocks, block_size, 0, stream>>>(source, target, count);
    } else {
      activation_vectors<scalar_t, false><<<blocks, block_size, 0, stream>>>(source, target, count);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (out) output.unsafeGetTensorImpl()->bump_version();
  return output;
}
#endif
} // namespace

Tensor activation_gelu(const Tensor& input, c10::string_view approximate, const std::optional<Tensor>& out) {
#ifdef USE_ROCM
  if (approximate == "none") {
    auto result = try_activation_vectors(input, out, true);
    if (result.defined()) return result;
  }
#endif
  if (!out) return at::gelu(input, approximate);
  Tensor output = *out;
  return at::gelu_out(output, input, approximate);
}

Tensor activation_silu(const Tensor& input, const std::optional<Tensor>& out) {
#ifdef USE_ROCM
  auto result = try_activation_vectors(input, out, false);
  if (result.defined()) return result;
#endif
  if (!out) return at::silu(input);
  Tensor output = *out;
  return at::silu_out(output, input);
}
} // namespace at::native
