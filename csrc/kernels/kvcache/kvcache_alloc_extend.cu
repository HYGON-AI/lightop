// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/macros/Macros.h>
#include <torch/extension.h>

#include <cstdint>

namespace at {
namespace native {
namespace {

__device__ __forceinline__ int64_t ceil_div_i64(int64_t x, int64_t y) {
  return (x + y - 1) / y;
}

template <bool PowerOfTwo>
__device__ __forceinline__ int64_t page_divide(
    int64_t value, int64_t page_size, int page_shift) {
  if constexpr (PowerOfTwo) {
    return value >> page_shift;
  } else {
    return value / page_size;
  }
}

template <bool PowerOfTwo>
__device__ __forceinline__ int64_t page_ceil_divide(
    int64_t value, int64_t page_size, int page_shift) {
  if constexpr (PowerOfTwo) {
    return (value + page_size - 1) >> page_shift;
  } else {
    return ceil_div_i64(value, page_size);
  }
}

template <bool PowerOfTwo>
__device__ __forceinline__ int64_t page_base(
    int64_t page, int64_t page_size, int page_shift) {
  if constexpr (PowerOfTwo) {
    return page << page_shift;
  } else {
    return page * page_size;
  }
}

template <bool PowerOfTwo, bool ParallelPrefix, bool RotateBlocks = false>
__global__ void lightop_alloc_extend_kernel(
    const int64_t* __restrict__ pre_lens_ptr,
    const int64_t* __restrict__ seq_lens_ptr,
    const int64_t* __restrict__ last_loc_ptr,
    const int64_t* __restrict__ free_page_ptr,
    int64_t* __restrict__ out_indices,
    int64_t bs,
    int64_t page_size,
    int page_shift) {
  const int64_t pid = blockIdx.x;
  if (pid >= bs) {
    return;
  }

  __shared__ int64_t seq_len;
  __shared__ int64_t pre_len;
  __shared__ int64_t extend_len;
  __shared__ int64_t output_start_loc;
  __shared__ int64_t new_page_start_loc;
  __shared__ int64_t ceil_pre_pages;
  __shared__ int64_t last_loc;

  if constexpr (ParallelPrefix) {
    // Large batches must not serialize preceding request metadata on one
    // lane. Integer sums preserve the original allocation order exactly.
    __shared__ int64_t prefix_tokens[256];
    __shared__ int64_t prefix_pages[256];
    int64_t tokens = 0;
    int64_t pages = 0;
    for (int64_t i = threadIdx.x; i < pid; i += blockDim.x) {
      const int64_t other_seq_len = seq_lens_ptr[i];
      const int64_t other_pre_len = pre_lens_ptr[i];
      tokens += other_seq_len - other_pre_len;
      pages +=
          page_ceil_divide<PowerOfTwo>(other_seq_len, page_size, page_shift) -
          page_ceil_divide<PowerOfTwo>(other_pre_len, page_size, page_shift);
    }
    prefix_tokens[threadIdx.x] = tokens;
    prefix_pages[threadIdx.x] = pages;
    __syncthreads();
    for (unsigned int step = blockDim.x / 2; step > 0; step >>= 1) {
      if (threadIdx.x < step) {
        prefix_tokens[threadIdx.x] += prefix_tokens[threadIdx.x + step];
        prefix_pages[threadIdx.x] += prefix_pages[threadIdx.x + step];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      output_start_loc = prefix_tokens[0];
      new_page_start_loc = prefix_pages[0];
    }
  }

  if (threadIdx.x == 0) {
    seq_len = seq_lens_ptr[pid];
    pre_len = pre_lens_ptr[pid];
    extend_len = seq_len - pre_len;

    if constexpr (!ParallelPrefix) {
      int64_t sum_extend_lens = 0;
      int64_t sum_num_new_pages = 0;
      for (int64_t i = 0; i <= pid; ++i) {
        const int64_t other_seq_len = seq_lens_ptr[i];
        const int64_t other_pre_len = pre_lens_ptr[i];
        sum_extend_lens += other_seq_len - other_pre_len;
        sum_num_new_pages +=
            page_ceil_divide<PowerOfTwo>(other_seq_len, page_size, page_shift) -
            page_ceil_divide<PowerOfTwo>(other_pre_len, page_size, page_shift);
      }
      const int64_t num_page_start_loc_self =
          page_ceil_divide<PowerOfTwo>(seq_len, page_size, page_shift) -
          page_ceil_divide<PowerOfTwo>(pre_len, page_size, page_shift);
      output_start_loc = sum_extend_lens - extend_len;
      new_page_start_loc = sum_num_new_pages - num_page_start_loc_self;
    }
    ceil_pre_pages = page_ceil_divide<PowerOfTwo>(pre_len, page_size, page_shift);
    last_loc = last_loc_ptr[pid];
  }

  __syncthreads();

  if (extend_len <= 0) {
    return;
  }

  const int64_t old_partial_end =
      page_base<PowerOfTwo>(ceil_pre_pages, page_size, page_shift);
  int64_t first_offset =
      static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;
  int64_t loop_end = extend_len;
  if constexpr (RotateBlocks) {
    // Shift the first tile of each request for large aligned working sets.
    // Every output tile is still visited exactly once, including a tail.
    const int64_t tiles = ceil_div_i64(extend_len, blockDim.x);
    loop_end = tiles * blockDim.x;
    first_offset += (pid % tiles) * blockDim.x;
  }
  for (int64_t cursor = RotateBlocks ? threadIdx.x : first_offset;
       cursor < loop_end; cursor += stride) {
    int64_t offset = cursor;
    if constexpr (RotateBlocks) {
      offset += first_offset - threadIdx.x;
      if (offset >= loop_end) {
        offset -= loop_end;
      }
      if (offset >= extend_len) {
        continue;
      }
    }
    const int64_t token_pos = pre_len + offset;
    int64_t loc;
    if (token_pos < old_partial_end) {
      loc = last_loc + 1 + offset;
    } else {
      const int64_t page_idx =
          new_page_start_loc +
          page_divide<PowerOfTwo>(token_pos, page_size, page_shift) -
          ceil_pre_pages;
      const int64_t page_start = free_page_ptr[page_idx];
      const int64_t page_offset = PowerOfTwo
          ? (token_pos & (page_size - 1))
          : token_pos % page_size;
      loc = page_base<PowerOfTwo>(page_start, page_size, page_shift) + page_offset;
    }
    out_indices[output_start_loc + offset] = loc;
  }
}

template <bool PowerOfTwo>
void launch_alloc_extend(
    const at::Tensor& pre_lens_ptr, const at::Tensor& seq_lens_ptr,
    const at::Tensor& last_loc_ptr, const at::Tensor& free_page_ptr,
    at::Tensor& out_indices, int64_t bs, int64_t page_size, int page_shift,
    dim3 grid, dim3 block, cudaStream_t stream) {
  constexpr int64_t large_output_tokens = 4 * 1024 * 1024;
  if (bs >= 64 && grid.y == 1 && out_indices.numel() >= large_output_tokens) {
    lightop_alloc_extend_kernel<PowerOfTwo, true, true>
        <<<grid, block, 0, stream>>>(
            pre_lens_ptr.data_ptr<int64_t>(), seq_lens_ptr.data_ptr<int64_t>(),
            last_loc_ptr.data_ptr<int64_t>(), free_page_ptr.data_ptr<int64_t>(),
            out_indices.data_ptr<int64_t>(), bs, page_size, page_shift);
  } else if (bs >= 32) {
    lightop_alloc_extend_kernel<PowerOfTwo, true><<<grid, block, 0, stream>>>(
        pre_lens_ptr.data_ptr<int64_t>(), seq_lens_ptr.data_ptr<int64_t>(),
        last_loc_ptr.data_ptr<int64_t>(), free_page_ptr.data_ptr<int64_t>(),
        out_indices.data_ptr<int64_t>(), bs, page_size, page_shift);
  } else {
    lightop_alloc_extend_kernel<PowerOfTwo, false><<<grid, block, 0, stream>>>(
        pre_lens_ptr.data_ptr<int64_t>(), seq_lens_ptr.data_ptr<int64_t>(),
        last_loc_ptr.data_ptr<int64_t>(), free_page_ptr.data_ptr<int64_t>(),
        out_indices.data_ptr<int64_t>(), bs, page_size, page_shift);
  }
}

}  // namespace

void lightop_hcu_alloc_extend_kernel(
    const at::Tensor pre_lens_ptr,
    const at::Tensor seq_lens_ptr,
    const at::Tensor last_loc_ptr,
    const at::Tensor free_page_ptr,
    at::Tensor out_indices,
    int64_t bs,
    int64_t page_size) {
  TORCH_CHECK(pre_lens_ptr.scalar_type() == at::kLong);
  TORCH_CHECK(seq_lens_ptr.scalar_type() == at::kLong);
  TORCH_CHECK(last_loc_ptr.scalar_type() == at::kLong);
  TORCH_CHECK(free_page_ptr.scalar_type() == at::kLong);
  TORCH_CHECK(out_indices.scalar_type() == at::kLong);
  for (const auto& tensor :
       {pre_lens_ptr, seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices}) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == out_indices.device(),
                "Extend tensors must be on the same GPU");
    TORCH_CHECK(tensor.is_contiguous(), "Extend tensors must be contiguous");
  }
  TORCH_CHECK(page_size > 0);
  TORCH_CHECK(bs >= 0);
  TORCH_CHECK(
      pre_lens_ptr.numel() >= bs && seq_lens_ptr.numel() >= bs &&
          last_loc_ptr.numel() >= bs,
      "Extend metadata tensors must each contain at least bs elements");

  if (bs == 0 || out_indices.numel() == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(out_indices));
  constexpr int threads = 256;
  constexpr int64_t tokens_per_block = 4096;
  const int64_t compute_units =
      at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  // Token counts stay dynamic. Split long requests across available CUs,
  // while retaining one block per request once the batch fills the device.
  const int64_t blocks_by_tokens =
      1 + (out_indices.numel() - 1) / (bs * tokens_per_block);
  const int64_t blocks_by_device = compute_units > bs ? compute_units / bs : 1;
  const int64_t blocks_per_request =
      blocks_by_tokens < blocks_by_device ? blocks_by_tokens : blocks_by_device;
  const dim3 grid(
      static_cast<unsigned int>(bs),
      static_cast<unsigned int>(blocks_per_request));
  const dim3 block(threads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const bool power_of_two = (page_size & (page_size - 1)) == 0;
  int page_shift = 0;
  if (power_of_two) {
    for (int64_t value = page_size; value > 1; value >>= 1) {
      ++page_shift;
    }
    launch_alloc_extend<true>(
        pre_lens_ptr, seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices,
        bs, page_size, page_shift, grid, block, stream);
  } else {
    launch_alloc_extend<false>(
        pre_lens_ptr, seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices,
        bs, page_size, page_shift, grid, block, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace native
}  // namespace at
