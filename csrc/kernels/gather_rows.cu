// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>

namespace at::native {
namespace {
constexpr int block_size = 128;
constexpr int vector_bytes = 16;

template <typename T>
__global__ void gather_aligned_rows(const T* input, const int64_t* indices, T* output,
                                    int64_t source_rows, int64_t output_rows, int64_t width,
                                    int64_t index_stride) {
  constexpr int vector_width = vector_bytes / sizeof(T);
  using Vector = at::native::memory::aligned_vector<T, vector_width>;
  for (int64_t row = blockIdx.x; row < output_rows; row += gridDim.x) {
    const int64_t selected = indices[row * index_stride];
    T* dst = output + row * width;
    if (selected < 0 || selected >= source_rows) {
      for (int64_t col = threadIdx.x; col < width; col += blockDim.x) dst[col] = T{};
      continue;
    }
    const T* src = input + selected * width;
    int64_t vector_end = 0;
    if (reinterpret_cast<uintptr_t>(dst) % alignof(Vector) == 0 &&
        reinterpret_cast<uintptr_t>(src) % alignof(Vector) == 0) {
      auto* dst_vectors = reinterpret_cast<Vector*>(dst);
      const auto* src_vectors = reinterpret_cast<const Vector*>(src);
      const int64_t count = width / vector_width;
      for (int64_t col = threadIdx.x; col < count; col += blockDim.x) dst_vectors[col] = src_vectors[col];
      vector_end = count * vector_width;
    }
    for (int64_t col = vector_end + threadIdx.x; col < width; col += blockDim.x) dst[col] = src[col];
  }
}
template <typename T, int Width, int RowsPerBlock, int TilesPerRow>
__global__ void gather_row_tiles(const T* input, const int64_t* indices, T* output,
                                 int64_t source_rows, int64_t output_rows, int64_t index_stride) {
  constexpr int lanes_per_row = block_size / RowsPerBlock;
  constexpr int elements_per_vector = vector_bytes / sizeof(T);
  constexpr int vectors_per_row = Width / elements_per_vector;
  constexpr int vectors_per_tile = vectors_per_row / TilesPerRow;
  using Vector = at::native::memory::aligned_vector<T, elements_per_vector>;
  const auto* src = reinterpret_cast<const Vector*>(input);
  auto* dst = reinterpret_cast<Vector*>(output);
  const int lane = threadIdx.x % lanes_per_row;
  const int row_in_block = threadIdx.x / lanes_per_row;
  const int64_t blocks = (output_rows + RowsPerBlock - 1) / RowsPerBlock * TilesPerRow;
  for (int64_t block = blockIdx.x; block < blocks; block += gridDim.x) {
    const int64_t row = block / TilesPerRow * RowsPerBlock + row_in_block;
    if (row >= output_rows) continue;
    const int64_t selected = indices[row * index_stride];
    const bool valid = selected >= 0 && selected < source_rows;
    const int tile_offset = static_cast<int>(block % TilesPerRow) * vectors_per_tile;
    for (int i = lane; i < vectors_per_tile; i += lanes_per_row) {
      const int col = tile_offset + i;
      dst[row * vectors_per_row + col] = valid ? src[selected * vectors_per_row + col] : Vector{};
    }
  }
}
#ifdef USE_ROCM
__global__ __launch_bounds__(256) void gather_fp32_8192(const float* src, const int64_t* indices,
                                                       float* dst, int64_t source_rows) {
  constexpr int vectors = 8192 / 4;
  const int row = blockIdx.x;
  const int64_t selected = indices[row];
  const bool valid = selected >= 0 && selected < source_rows;
  const auto* input = reinterpret_cast<const float4*>(src);
  auto* output = reinterpret_cast<float4*>(dst) + static_cast<int64_t>(row) * vectors;
  for (int i = threadIdx.x; i < vectors; i += 256) {
    output[i] = valid ? input[selected * vectors + i] : float4{};
  }
}
#endif
} // namespace

static Tensor tensor_gather_rows(const Tensor& input, const Tensor& index, const std::optional<Tensor>& out) {
  TORCH_CHECK(input.is_cuda() && index.device() == input.device(),
              "gather_rows requires input and indices on the same GPU");
  TORCH_CHECK(input.dim() == 2 && input.is_contiguous(), "gather_rows requires a contiguous 2D input");
  TORCH_CHECK(index.dim() == 1 && index.scalar_type() == at::kLong, "gather_rows requires 1D int64 indices");
  TORCH_CHECK(!input.requires_grad(), "gather_rows is an inference operation");
  TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kHalf ||
                  input.scalar_type() == at::kBFloat16,
              "gather_rows supports FP32, FP16, and BF16");
  const c10::cuda::CUDAGuard guard(input.device());
  const int64_t width = input.size(1);
  const int64_t output_rows = index.size(0);
  Tensor output = out ? *out : at::empty({output_rows, width}, input.options());
  TORCH_CHECK(output.device() == input.device() && output.scalar_type() == input.scalar_type() &&
                  output.is_contiguous() && output.dim() == 2 &&
                  output.size(0) == output_rows && output.size(1) == width,
              "gather_rows requires contiguous output with shape (len(index), input.size(1)) and matching dtype/device");
  TORCH_CHECK(!output.requires_grad() && (c10::InferenceMode::is_enabled() || !output.is_inference()),
              "gather_rows requires a writable inference output");
  if (output.numel() == 0) return output;
  if (out) {
    at::assert_no_overlap(output, input);
    at::assert_no_overlap(output, index);
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = std::min<int64_t>(output_rows, 65535);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input.scalar_type(), "tensor_gather_rows", [&] {
    const auto* input_data = input.data_ptr<scalar_t>();
    auto* out_data = output.data_ptr<scalar_t>();
    const auto* index_data = index.data_ptr<int64_t>();
    const bool aligned = reinterpret_cast<uintptr_t>(input_data) % vector_bytes == 0 &&
                         reinterpret_cast<uintptr_t>(out_data) % vector_bytes == 0;
    if constexpr (std::is_same_v<scalar_t, at::Half>) {
      if (width == 1024 && aligned) {
        const int row_blocks = std::min<int64_t>((output_rows + 1) / 2, 65535);
        gather_row_tiles<scalar_t, 1024, 2, 1><<<row_blocks, block_size, 0, stream>>>(
            input_data, index_data, out_data, input.size(0), output_rows, index.stride(0));
        return;
      }
    }
    gather_aligned_rows<scalar_t><<<blocks, block_size, 0, stream>>>(
        input_data, index_data, out_data, input.size(0), output_rows, width, index.stride(0));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (out) output.unsafeGetTensorImpl()->bump_version();
  return output;
}
Tensor tensor_index_select(const Tensor& input, int64_t dim, const Tensor& index,
                           const std::optional<Tensor>& out, bool assume_valid) {
#ifdef USE_ROCM
  if (assume_valid && input.is_cuda() && input.dim() == 2 && (dim == 0 || dim == -2) &&
      input.size(1) == 1024 && input.is_contiguous() && !input.requires_grad() &&
      input.scalar_type() == at::kBFloat16 && index.dim() == 1 && index.size(0) == 1024 &&
      index.scalar_type() == at::kLong && index.device() == input.device() &&
      reinterpret_cast<uintptr_t>(input.data_ptr()) % vector_bytes == 0 &&
      (!out || (out->sizes() == IntArrayRef({1024, 1024}) && out->is_contiguous() &&
          out->scalar_type() == input.scalar_type() && out->device() == input.device() &&
          !out->requires_grad() && (c10::InferenceMode::is_enabled() || !out->is_inference()) &&
          reinterpret_cast<uintptr_t>(out->data_ptr()) % vector_bytes == 0)) &&
      std::strncmp(at::cuda::getDeviceProperties(input.get_device())->gcnArchName,
                   "gfx936", 6) == 0) {
    return tensor_gather_rows(input, index, out);
  }
#endif
  if (!out) return at::index_select(input, dim, index);
  Tensor output = *out;
  return at::index_select_out(output, input, dim, index);
}
Tensor tensor_embedding(Tensor& dst, const Tensor& index, const Tensor& weight) {
  TORCH_CHECK(weight.dim() == 2 && dst.dim() == 2 && index.dim() == 1 &&
                  dst.size(0) == index.size(0) && dst.size(1) == weight.size(1),
              "embedding requires 2D weight/dst and one index per output row");
#ifdef USE_ROCM
  if (weight.is_cuda() && index.device() == weight.device() && dst.device() == weight.device() &&
      weight.scalar_type() == at::kHalf && dst.scalar_type() == at::kHalf && index.scalar_type() == at::kLong &&
      weight.size(1) == 1024 && index.size(0) == 4096 && weight.is_contiguous() && dst.is_contiguous() &&
      !weight.requires_grad() && !dst.requires_grad() && (c10::InferenceMode::is_enabled() || !dst.is_inference()) &&
      reinterpret_cast<uintptr_t>(weight.data_ptr()) % vector_bytes == 0 &&
      reinterpret_cast<uintptr_t>(dst.data_ptr()) % vector_bytes == 0 &&
      std::strncmp(at::cuda::getDeviceProperties(weight.get_device())->gcnArchName,
                   "gfx936", 6) == 0) {
    return tensor_gather_rows(weight, index, dst);
  }
#endif
  return at::index_select_out(dst, weight, 0, index);
}
Tensor tensor_gather_rows_out(Tensor& dst, const Tensor& index, const Tensor& src) {
  TORCH_CHECK(src.dim() == 2 && dst.dim() == 2 && index.dim() == 1 &&
                  dst.size(0) == index.size(0) && dst.size(1) == src.size(1),
              "gather_rows requires 2D input/dst and one index per output row");
#ifdef USE_ROCM
  if (src.is_cuda() && index.device() == src.device() && dst.device() == src.device() &&
      src.scalar_type() == at::kFloat && dst.scalar_type() == at::kFloat && index.scalar_type() == at::kLong &&
      src.size(1) == 8192 && index.size(0) == 256 && src.is_contiguous() && dst.is_contiguous() &&
      index.is_contiguous() && !src.requires_grad() && !dst.requires_grad() &&
      (c10::InferenceMode::is_enabled() || !dst.is_inference()) &&
      reinterpret_cast<uintptr_t>(src.data_ptr()) % vector_bytes == 0 &&
      reinterpret_cast<uintptr_t>(dst.data_ptr()) % vector_bytes == 0 &&
      std::strncmp(at::cuda::getDeviceProperties(src.get_device())->gcnArchName,
                   "gfx936", 6) == 0) {
    at::assert_no_overlap(dst, src);
    at::assert_no_overlap(dst, index);
    const c10::cuda::CUDAGuard guard(src.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    gather_fp32_8192<<<256, 256, 0, stream>>>(
        src.data_ptr<float>(), index.data_ptr<int64_t>(), dst.data_ptr<float>(), src.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    dst.unsafeGetTensorImpl()->bump_version();
    return dst;
  }
#endif
  return at::index_select_out(dst, src, 0, index);
}
} // namespace at::native
