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
#include <algorithm>
#include <cstdint>

namespace at::native {
namespace {
constexpr int block_size = 256;
constexpr int vector_bytes = 16;

template <typename T>
__global__ void scatter_row_chunks(T* dst, const int64_t* index, const T* src,
                                   int64_t src_rows, int64_t dst_rows, int64_t cols,
                                   int64_t index_stride, int64_t chunks) {
  constexpr int lanes_per_vec = vector_bytes / sizeof(T);
  using Vector = at::native::memory::aligned_vector<T, lanes_per_vec>;
  const int64_t chunk_size = cols / chunks / lanes_per_vec * lanes_per_vec;
  for (int64_t block = blockIdx.x; block < src_rows * chunks; block += gridDim.x) {
    const int64_t row = block / chunks;
    const int64_t chunk = block % chunks;
    const int64_t dst_row = index[row * index_stride];
    if (dst_row < 0 || dst_row >= dst_rows) continue;

    const int64_t offset = chunk * chunk_size;
    const int64_t count = chunk == chunks - 1 ? cols - offset : chunk_size;
    const T* from = src + row * cols + offset;
    T* to = dst + dst_row * cols + offset;
    int64_t vector_end = 0;
    if (reinterpret_cast<uintptr_t>(from) % alignof(Vector) == 0 &&
        reinterpret_cast<uintptr_t>(to) % alignof(Vector) == 0) {
      const auto* from_vec = reinterpret_cast<const Vector*>(from);
      auto* to_vec = reinterpret_cast<Vector*>(to);
      const int64_t vector_count = count / lanes_per_vec;
      for (int64_t i = threadIdx.x; i < vector_count; i += blockDim.x) to_vec[i] = from_vec[i];
      vector_end = vector_count * lanes_per_vec;
    }
    for (int64_t i = vector_end + threadIdx.x; i < count; i += blockDim.x) to[i] = from[i];
  }
}

} // namespace

Tensor tensor_scatter_rows(Tensor& dst, const Tensor& index, const Tensor& src) {
  TORCH_CHECK(dst.is_cuda() && index.device() == dst.device() && src.device() == dst.device(),
              "scatter_rows requires tensors on the same GPU");
  TORCH_CHECK(dst.dim() == 2 && src.dim() == 2 && index.dim() == 1 && index.size(0) == src.size(0),
              "scatter_rows requires 2D dst/src and one index per source row");
  TORCH_CHECK(dst.is_contiguous() && src.is_contiguous() && dst.size(1) == src.size(1),
              "scatter_rows requires contiguous dst/src with matching widths");
  TORCH_CHECK(index.scalar_type() == at::kLong && dst.scalar_type() == src.scalar_type(),
              "scatter_rows requires int64 indices and matching value dtypes");
  TORCH_CHECK(!dst.requires_grad() && !src.requires_grad(), "scatter_rows is an inference operation");
  TORCH_CHECK(c10::InferenceMode::is_enabled() || !dst.is_inference(),
              "scatter_rows requires inference mode to write to an inference tensor");
  if (src.numel() == 0 || dst.numel() == 0) return dst;
  at::globalContext().alertNotDeterministic("lightop::tensor_scatter_rows");
  at::assert_no_overlap(dst, src);
  at::assert_no_overlap(dst, index);
  const c10::cuda::CUDAGuard guard(dst.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t cols = src.size(1);
  const int64_t src_rows = src.size(0);
  const int64_t dst_rows = dst.size(0);
  const auto* index_data = index.data_ptr<int64_t>();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, src.scalar_type(), "tensor_scatter_rows", [&] {
    auto* out = dst.data_ptr<scalar_t>();
    const auto* in = src.data_ptr<scalar_t>();
    constexpr int64_t elements_per_chunk = 4096 / sizeof(scalar_t);
    const int64_t chunks = std::max<int64_t>(1, cols / elements_per_chunk);
    const int blocks = std::min<int64_t>(src_rows * chunks, 65535);
    scatter_row_chunks<<<blocks, block_size, 0, stream>>>(
        out, index_data, in, src_rows, dst_rows, cols, index.stride(0), chunks);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  dst.unsafeGetTensorImpl()->bump_version();
  return dst;
}
} // namespace at::native
