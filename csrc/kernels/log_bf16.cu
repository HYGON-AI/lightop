// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <cstring>
#include <optional>

namespace at::native {
namespace {
#ifdef USE_ROCM
constexpr int block_size = 256;
constexpr int vector_size = 8;
using LogVector = at::native::memory::aligned_vector<at::BFloat16, vector_size>;

__device__ at::BFloat16 log_bf16(at::BFloat16 value) {
  const float x = static_cast<float>(value);
  // Use the accurate device function for zero and subnormal input.
  const float result = (value.x & 0x7f80u) == 0 ? logf(x) : __logf(x);
  return static_cast<at::BFloat16>(result);
}

// One vector per lane keeps more blocks available for small BF16 tensors.
__global__ void log_bf16_vector(const at::BFloat16* input, at::BFloat16* output, int size) {
  const int begin = (blockIdx.x * blockDim.x + threadIdx.x) * vector_size;
  if (begin + vector_size <= size) {
    LogVector values = *reinterpret_cast<const LogVector*>(input + begin);
    #pragma unroll
    for (int i = 0; i < vector_size; ++i) values.val[i] = log_bf16(values.val[i]);
    *reinterpret_cast<LogVector*>(output + begin) = values;
  } else {
    for (int j = begin; j < size; ++j) output[j] = log_bf16(input[j]);
  }
}
#endif
} // namespace

Tensor tensor_log(const Tensor& input, const std::optional<Tensor>& out) {
  auto fallback = [&] {
    if (!out) return at::log(input);
    Tensor output = *out;
    return at::log_out(output, input);
  };
#ifdef USE_ROCM
  if (!input.is_cuda() || input.scalar_type() != at::kBFloat16 ||
      !input.is_contiguous() || input.requires_grad() || input.numel() < 8192 ||
      input.numel() > 524288 || reinterpret_cast<uintptr_t>(input.data_ptr()) % alignof(LogVector) != 0 ||
      std::strncmp(at::cuda::getDeviceProperties(input.get_device())->gcnArchName,
                   "gfx936", 6) != 0) {
    return fallback();
  }
  if (out && (out->device() != input.device() || out->scalar_type() != input.scalar_type() ||
      !out->is_contiguous() || out->requires_grad() || out->sizes() != input.sizes() ||
      reinterpret_cast<uintptr_t>(out->data_ptr()) % alignof(LogVector) != 0 ||
      (!c10::InferenceMode::is_enabled() && out->is_inference()))) {
    return fallback();
  }
  const c10::cuda::CUDAGuard guard(input.device());
  Tensor output = out ? *out : at::empty_like(input);
  if (out) at::assert_no_partial_overlap(input, output);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int size = static_cast<int>(input.numel());
  constexpr int block_elements = block_size * vector_size;
  const int blocks = (size + block_elements - 1) / block_elements;
  log_bf16_vector<<<blocks, block_size, 0, stream>>>(
      input.data_ptr<at::BFloat16>(), output.data_ptr<at::BFloat16>(), size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (out) output.unsafeGetTensorImpl()->bump_version();
  return output;
#else
  return fallback();
#endif
}
} // namespace at::native
