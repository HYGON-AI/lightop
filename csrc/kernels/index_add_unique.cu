// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <cstring>

namespace at::native {
namespace {
#ifdef USE_ROCM
constexpr int block_size = 128;
constexpr int row_width = 1024;
constexpr int vector_bytes = 16;

template <typename T>
__global__ void index_add_unique_rows(T* dst, const int64_t* indices, const T* src,
                                      int64_t dest_rows, int64_t index_stride) {
  constexpr int lanes = vector_bytes / sizeof(T);
  using Vector = at::native::memory::aligned_vector<T, lanes>;
  const int64_t target = indices[blockIdx.x * index_stride];
  if (target < 0 || target >= dest_rows) return;
  auto* output = reinterpret_cast<Vector*>(dst + target * row_width);
  const auto* input = reinterpret_cast<const Vector*>(src + static_cast<int64_t>(blockIdx.x) * row_width);
  for (int col = threadIdx.x; col < row_width / lanes; col += blockDim.x) {
    Vector values = output[col];
    const Vector addend = input[col];
    #pragma unroll
    for (int i = 0; i < lanes; ++i) {
      values.val[i] = static_cast<T>(static_cast<float>(values.val[i]) + static_cast<float>(addend.val[i]));
    }
    output[col] = values;
  }
}
#endif
} // namespace

bool try_index_add_unique_gfx936(Tensor& dst, const Tensor& index, const Tensor& src) {
#ifdef USE_ROCM
  if (!dst.is_cuda() || src.device() != dst.device() || index.device() != dst.device() ||
      dst.dim() != 2 || src.dim() != 2 || dst.size(1) != row_width || src.size(1) != row_width ||
      index.dim() != 1 || index.scalar_type() != at::kLong || index.numel() != src.size(0) ||
      src.size(0) == 0 || src.size(0) > 65535 || dst.size(0) < src.size(0) ||
      !dst.is_contiguous() || !src.is_contiguous() || dst.scalar_type() != src.scalar_type() ||
      (src.scalar_type() != at::kFloat && src.scalar_type() != at::kHalf && src.scalar_type() != at::kBFloat16) ||
      dst.requires_grad() || src.requires_grad() || at::globalContext().deterministicAlgorithms() ||
      (!c10::InferenceMode::is_enabled() && dst.is_inference()) ||
      reinterpret_cast<uintptr_t>(dst.data_ptr()) % vector_bytes != 0 ||
      reinterpret_cast<uintptr_t>(src.data_ptr()) % vector_bytes != 0 ||
      std::strncmp(at::cuda::getDeviceProperties(dst.get_device())->gcnArchName,
                   "gfx936", 6) != 0) {
    return false;
  }
  at::assert_no_overlap(dst, src);
  at::assert_no_overlap(dst, index);
  const c10::cuda::CUDAGuard guard(dst.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, src.scalar_type(), "index_add_unique_rows", [&] {
    index_add_unique_rows<scalar_t><<<src.size(0), block_size, 0, stream>>>(
        dst.data_ptr<scalar_t>(), index.data_ptr<int64_t>(), src.data_ptr<scalar_t>(),
        dst.size(0), index.stride(0));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  dst.unsafeGetTensorImpl()->bump_version();
  return true;
#else
  return false;
#endif
}
} // namespace at::native
