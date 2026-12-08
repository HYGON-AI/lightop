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

#if defined(__HIP_PLATFORM_AMD__)
constexpr int kAllocWave = 64;
#else
constexpr int kAllocWave = 32;
#endif

template <typename Seq, typename Last, int Threads, bool PowerOfTwo>
__global__ void lightop_alloc_decode_kernel(
    const Seq* __restrict__ seq_lens,
    const Last* __restrict__ last_locs,
    const int64_t* __restrict__ free_pages,
    int64_t* __restrict__ output,
    int64_t bs, int64_t page_size, int page_shift) {
  constexpr int Waves = Threads / kAllocWave;
  const int lane = threadIdx.x % kAllocWave;
  const int wave = threadIdx.x / kAllocWave;
  __shared__ int wave_pages[Waves];
  int64_t carry = 0;
  for (int64_t base = 0; base < bs; base += Threads) {
    const int64_t row = base + threadIdx.x;
    const int64_t seq = row < bs ? static_cast<int64_t>(seq_lens[row]) : 1;
    const int64_t position = seq - 1;
    const bool needs_page = row < bs && (PowerOfTwo
        ? (position & (page_size - 1)) == 0
        : position % page_size == 0);
#if defined(__HIP_PLATFORM_AMD__)
    const uint64_t votes = __ballot(needs_page);
#else
    const uint64_t votes = __ballot_sync(0xffffffffu, needs_page);
#endif
    const int total = __popcll(votes);
    int preceding = __popcll(votes & ((uint64_t(1) << lane) - 1));
    int block_pages = total;
    if constexpr (Waves > 1) {
      if (lane == 0) wave_pages[wave] = total;
      __syncthreads();
      block_pages = 0;
      for (int w = 0; w < Waves; ++w) {
        const int count = wave_pages[w];
        if (w < wave) preceding += count;
        block_pages += count;
      }
    }
    if (row < bs) {
      int64_t location;
      if (needs_page) {
        const int64_t page = free_pages[carry + preceding];
        location = PowerOfTwo ? page << page_shift : page * page_size;
      } else {
        location = static_cast<int64_t>(last_locs[row]) + 1;
      }
      output[row] = location;
    }
    carry += block_pages;
    if constexpr (Waves > 1) __syncthreads();
  }
}

template <typename Seq, typename Last>
void launch_decode(
    const Tensor& seq, const Tensor& last, const Tensor& pages, Tensor& output,
    int64_t bs, int64_t page_size, cudaStream_t stream) {
  const bool power_of_two = (page_size & (page_size - 1)) == 0;
  int shift = 0;
  if (power_of_two) {
    for (int64_t value = page_size; value > 1; value >>= 1) ++shift;
  }
#define LIGHTOP_LAUNCH_DECODE(threads, power) \
  lightop_alloc_decode_kernel<Seq, Last, threads, power><<<1, threads, 0, stream>>>( \
      seq.data_ptr<Seq>(), last.data_ptr<Last>(), pages.data_ptr<int64_t>(), \
      output.data_ptr<int64_t>(), bs, page_size, shift)
  if (bs <= kAllocWave) {
    if (power_of_two) { LIGHTOP_LAUNCH_DECODE(kAllocWave, true); }
    else { LIGHTOP_LAUNCH_DECODE(kAllocWave, false); }
  } else {
    if (power_of_two) { LIGHTOP_LAUNCH_DECODE(256, true); }
    else { LIGHTOP_LAUNCH_DECODE(256, false); }
  }
#undef LIGHTOP_LAUNCH_DECODE
}

}  // namespace

void lightop_hcu_alloc_decode_kernel(
    const Tensor seq_lens_ptr, const Tensor last_loc_ptr,
    const Tensor free_page_ptr, Tensor out_indices,
    int64_t bs, int64_t page_size) {
  TORCH_CHECK(bs >= 0 && page_size > 0, "invalid batch or page size");
  TORCH_CHECK(seq_lens_ptr.scalar_type() == kInt || seq_lens_ptr.scalar_type() == kLong);
  TORCH_CHECK(last_loc_ptr.scalar_type() == kInt || last_loc_ptr.scalar_type() == kLong);
  TORCH_CHECK(free_page_ptr.scalar_type() == kLong && out_indices.scalar_type() == kLong);
  for (const Tensor& tensor : {seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices}) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == out_indices.device());
    TORCH_CHECK(tensor.is_contiguous() && tensor.dim() == 1);
  }
  TORCH_CHECK(seq_lens_ptr.numel() >= bs && last_loc_ptr.numel() >= bs);
  TORCH_CHECK(out_indices.numel() >= bs);
  if (bs == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(out_indices));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (seq_lens_ptr.scalar_type() == kLong) {
    if (last_loc_ptr.scalar_type() == kLong)
      launch_decode<int64_t, int64_t>(seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices, bs, page_size, stream);
    else
      launch_decode<int64_t, int32_t>(seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices, bs, page_size, stream);
  } else {
    if (last_loc_ptr.scalar_type() == kLong)
      launch_decode<int32_t, int64_t>(seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices, bs, page_size, stream);
    else
      launch_decode<int32_t, int32_t>(seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices, bs, page_size, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace native
}  // namespace at
