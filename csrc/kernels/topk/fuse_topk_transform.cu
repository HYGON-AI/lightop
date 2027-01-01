// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

/**
 * @NOTE: Unified Fast TopK Implementation
 * Merges the highly optimized CUB-based 11-11-10 bit filtering Top-K (Code 2)
 * with the memory layout transformations (Page Table / Ragged Tensor) of TileLang (Code 1).
 */
#include <ATen/core/TensorBase.h>
#include <ATen/core/TensorBody.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/macros/Macros.h>
#include <c10/util/Exception.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <ATen/AccumulateType.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>

#ifndef USE_ROCM
  #include <cub/cub.cuh>
  #define WARP_SIZE 32
#else
#include "adaptive_topk.h"
#include "topk2048.h"
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <iterator>
#define WARP_SIZE 64
#endif

namespace at {
namespace native {
#ifdef USE_ROCM
int64_t topk2048_workspace_size(int64_t rows, int64_t width) {
  TORCH_CHECK(rows >= 0 && rows <= INT_MAX && width >= 0 && width <= INT_MAX,
              "TopK dimensions must fit signed int32");
  // Candidate pairs double as bitmap storage. Counts follow at an aligned
  // offset, so independent graphs only have to reserve one buffer each.
  int64_t pairs = std::max<int64_t>(lightop::topk2048::CAP, (width + 63) / 64);
  using namespace lightop::topk2048;
  // A large graph may replay smaller batches on the segmented path.
  const auto peak_rows =
      width >= LONG_WIDTH ? rows : std::min<int64_t>(rows, MID_ROWS);
  auto bytes = rows * (pairs * 8 + 4);
  if (segmented(peak_rows, width))
    bytes = std::max<int64_t>(
        bytes, peak_rows * (pairs * 8 + 4 + 2 * sizeof(RadixState)));
  return (bytes + 127) & ~int64_t{127};
}

void topk_transform_v2_interface(
    const Tensor &scores, const Tensor &lengths, const Tensor &out,
    std::optional<Tensor> starts, std::optional<Tensor> offsets,
    std::optional<Tensor> pages, int64_t page_size,
    std::optional<Tensor> requests, std::optional<Tensor> cu,
    std::optional<Tensor> raw, std::optional<Tensor> workspace,
    std::optional<Tensor> counts, bool ordered) {
  using namespace lightop::topk2048;
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == kFloat &&
                  scores.dim() == 2 && scores.stride(1) == 1 &&
                  scores.stride(0) >= scores.size(1),
              "TopK scores must be row-contiguous FP32 on a HIP device");
  const auto rows = scores.size(0), width = scores.size(1);
  const auto bytes = topk2048_workspace_size(rows, width);
  auto check_int = [&](const Tensor &t) {
    TORCH_CHECK(t.device() == scores.device() && t.scalar_type() == kInt,
                "TopK metadata/output must be int32 on the score device");
  };
  auto vector = [&](const Tensor &t, int64_t n) {
    check_int(t);
    TORCH_CHECK(t.dim() == 1 && t.numel() == n && t.is_contiguous(),
                "TopK metadata must be contiguous with ", n, " entries");
  };
  vector(lengths, rows);
  if (starts)
    vector(*starts, rows);
  if (offsets)
    vector(*offsets, rows);
  if (requests)
    vector(*requests, rows);
  if (counts)
    vector(*counts, rows);
  check_int(out);
  TORCH_CHECK(out.dim() == 2 && out.size(0) == rows && out.is_contiguous(),
              "TopK output must be contiguous [rows, k]");
  const auto k = out.size(1);
  TORCH_CHECK(k == 512 || k == 1024 || k == 2048,
              "TopK requires k=512, 1024 or 2048");
  if (raw) {
    check_int(*raw);
    TORCH_CHECK(raw->is_contiguous() && raw->sizes() == out.sizes(),
                "TopK raw output must match the mapped output");
  }
  TORCH_CHECK(page_size > 0 && page_size <= INT_MAX &&
                  !(page_size & (page_size - 1)),
              "TopK page size must be a positive int32 power of two");
  TORCH_CHECK(!(pages && offsets) && !(cu && requests) &&
                  (pages || (!requests && !cu && page_size == 1)),
              "Incompatible TopK index mappings");
  if (pages) {
    check_int(*pages);
    TORCH_CHECK(pages->dim() == 2 && pages->stride(1) == 1 &&
                    pages->size(0) <= INT_MAX && pages->size(1) <= INT_MAX &&
                    (requests || cu || pages->size(0) == rows),
                "TopK requires row-contiguous [requests, pages] page tables");
    if (cu)
      vector(*cu, pages->size(0) + 1);
  }
  if (workspace) {
    TORCH_CHECK(workspace->device() == scores.device() &&
                    workspace->scalar_type() == kByte &&
                    workspace->dim() == 1 && workspace->is_contiguous() &&
                    workspace->numel() >= bytes &&
                    !(reinterpret_cast<uintptr_t>(workspace->data_ptr()) & 7),
                "TopK workspace requires ", bytes,
                " aligned contiguous uint8 bytes on score device");
  }

  // Check address ranges, including row padding and views with storage offsets.
  // Read-only metadata may overlap, e.g. lengths and offsets in a shared slab.
  struct Span {
    uintptr_t lo, hi;
  };
  auto span = [](const Tensor &t) -> Span {
    if (!t.numel())
      return {0, 0};
    auto lo = reinterpret_cast<uintptr_t>(t.data_ptr());
    auto size =
        t.dim() == 2 ? (t.size(0) - 1) * t.stride(0) + t.size(1) : t.numel();
    return {lo, lo + size * t.element_size()};
  };
  auto opt_span = [&](const std::optional<Tensor> &t) {
    return t ? span(*t) : Span{0, 0};
  };
  const Span spans[] = {
      span(out),          opt_span(raw),     opt_span(workspace),
      opt_span(counts),   span(scores),      span(lengths),
      opt_span(starts),   opt_span(offsets), opt_span(pages),
      opt_span(requests), opt_span(cu)};
  for (size_t i = 0; i < 4; ++i) {
    for (size_t j = i + 1; j < std::size(spans); ++j) {
      TORCH_CHECK(spans[i].hi <= spans[j].lo || spans[j].hi <= spans[i].lo,
                  "TopK workspace, counts and outputs must not overlap any "
                  "other buffer");
    }
  }

  if (!rows)
    return;
  const c10::cuda::CUDAGuard guard(scores.device());
  const auto *props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->warpSize == 64, "TopK requires a wave64 HIP device");
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto ptr = [](const std::optional<Tensor> &t) {
    return t ? t->data_ptr<int>() : nullptr;
  };
  // hipify can rewrite std::max to a signed overload in host code.
  const u32 bitmap_pairs = (u32(width) + 63) / 64;
  Rows p{scores.data_ptr<float>(),
         lengths.data_ptr<int>(),
         ptr(starts),
         ptr(offsets),
         ptr(requests),
         ptr(pages),
         ptr(cu),
         out.data_ptr<int>(),
         ptr(raw),
         reinterpret_cast<u32 *>(ptr(counts)),
         nullptr,
         scores.stride(0),
         pages ? pages->stride(0) : 0,
         u32(width),
         pages ? u32(pages->size(0)) : 0,
         pages ? u32(pages->size(1)) : 0,
         pages ? u32(__builtin_ctzll(page_size)) : UINT_MAX,
         u32(k),
         1,
         (bitmap_pairs > CAP ? bitmap_pairs : CAP) * 2,
         ordered,
         nullptr};
  const bool direct = width <= CAP || k != 2048;
  if (!direct && !workspace) {
    hipStreamCaptureStatus status;
    C10_CUDA_CHECK(hipStreamIsCapturing(stream, &status));
    TORCH_CHECK(status == hipStreamCaptureStatusNone,
                "Long TopK-2048 graph capture requires explicit workspace. "
                "Allocate topk2048_workspace_size(rows, width) bytes before "
                "capture and pass workspace.");
    workspace = at::empty({bytes}, scores.options().dtype(kByte));
  }
  if (direct) {
    topk2048_collect<true><<<rows, 512, 0, stream>>>(p);
  } else {
    p.scratch = reinterpret_cast<u32 *>(workspace->data_ptr());
    if (!p.count)
      p.count = p.scratch + rows * p.pitch;
    while (rows * p.split < props->multiProcessorCount &&
           width / p.split >= 32768)
      p.split *= 2;
    if (p.split > 1)
      C10_CUDA_CHECK(hipMemsetAsync(p.count, 0, rows * sizeof(u32), stream));
    if (segmented(rows, width)) {
      p.states =
          reinterpret_cast<RadixState *>(p.scratch + rows * (p.pitch + 1));
    }
    const auto shared_bytes = p.states && p.split > 1 ? CAP * sizeof(u32) : 0;
    topk2048_filter<<<rows * p.split, 256, shared_bytes, stream>>>(p);
    C10_CUDA_CHECK(hipGetLastError());
    if (p.states) {
      const u32 target = (2 * props->multiProcessorCount + rows - 1) / rows;
      const u32 minimum = (width + HIST_TILE - 1) / HIST_TILE;
      const u32 parts =
          std::min<u32>(RADIX_PARTS, std::max<u32>(target, minimum));
      for (u32 pass = 0; pass <= 5; ++pass) {
        topk2048_radix<<<rows * parts, 256, 0, stream>>>(p, parts, pass);
        C10_CUDA_CHECK(hipGetLastError());
      }
    }
    topk2048_collect<false><<<rows, 512, 0, stream>>>(p);
  }
  C10_CUDA_CHECK(hipGetLastError());
}
#endif

namespace {

constexpr int kThreadsPerBlock = 1024;
constexpr int kKPool4VgprItemsPerThread = 22;
constexpr int kKPool4VgprMaxLength =
    kThreadsPerBlock * kKPool4VgprItemsPerThread;
constexpr int kKPool4VgprCandidateCapacity = 2048;
constexpr size_t kKPool4VgprSmemBytes =
    kKPool4VgprCandidateCapacity * sizeof(uint32_t);

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, TopK]
  int32_t* __restrict__ lengths;           // [B]
  int64_t input_stride;
};

auto get_params(
    const at::Tensor& score,
    const at::Tensor& lengths,
    std::optional<at::Tensor> row_starts_opt = std::nullopt,
    std::optional<at::Tensor> indices_opt = std::nullopt) -> FastTopKParams {
  const auto B = score.size(0);
  TORCH_CHECK(score.dim() == 2 && score.stride(1) == 1);
  if (row_starts_opt.has_value()) {
    const auto& row_starts = row_starts_opt.value();
    TORCH_CHECK(row_starts.dim() == 1);
    TORCH_CHECK(row_starts.size(0) == B);
  }
  TORCH_CHECK(lengths.dim() == 1 && lengths.is_contiguous());
  TORCH_CHECK(lengths.size(0) == B);
  int32_t* indices_data_ptr = nullptr;
  if (indices_opt.has_value()) {
    const auto& indices = indices_opt.value();
    TORCH_CHECK(indices.dim() == 2 && indices.is_contiguous());
    TORCH_CHECK(indices.size(0) == B);
    indices_data_ptr = indices.data_ptr<int32_t>();
  }

  return FastTopKParams{
      .input = score.data_ptr<float>(),
      .row_starts = row_starts_opt.has_value() ? row_starts_opt->data_ptr<int32_t>() : nullptr,
      .indices = indices_data_ptr,
      .lengths = lengths.data_ptr<int32_t>(),
      .input_stride = score.stride(0),
  };
}

template <auto* f>
void setup_kernel_smem_once(size_t max_dynamic_smem) {
  [[maybe_unused]]
  static const auto result = [&] {
#ifdef USE_ROCM
    return ::hipFuncSetAttribute(
        reinterpret_cast<const void*>(f), ::hipFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_smem);
#else
    return ::cudaFuncSetAttribute(f, ::cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_smem);
#endif
  }();
  TORCH_CHECK(result == cudaSuccess, "set_up_kernel_once failed:", ::cudaGetErrorString(result));
}


__device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;
}

__device__ __forceinline__ uint32_t kpool_descending_key(float value) {
  return ~convert_to_uint32(value);
}

template <int kItems>
__device__ __forceinline__ void kpool_radix_count_2bit(
    const uint32_t (&keys)[kItems],
    uint32_t desired,
    uint32_t mask,
    int bit_pos,
    int* __restrict__ histogram,
    int (&counts)[4]) {
  const int tid = threadIdx.x;
  const int lane = tid % WARP_SIZE;
  if (tid < 4) histogram[tid] = 0;
  __syncthreads();

  int wave_counts[4] = {0, 0, 0, 0};
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const uint32_t key = keys[item];
    const bool matches = (key & mask) == desired;
    const int digit = (key >> bit_pos) & 0x3;
#pragma unroll
    for (int candidate_digit = 0; candidate_digit < 4;
         ++candidate_digit) {
#ifdef USE_ROCM
      const uint64_t votes =
          __ballot(matches && digit == candidate_digit);
#else
      const uint64_t votes =
          __ballot_sync(0xffffffff, matches && digit == candidate_digit);
#endif
      if (lane == 0) {
        wave_counts[candidate_digit] += __popcll(votes);
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int digit = 0; digit < 4; ++digit) {
      atomicAdd(&histogram[digit], wave_counts[digit]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int digit = 0; digit < 4; ++digit) {
    counts[digit] = histogram[digit];
  }
  __syncthreads();
}

template <int kItems>
__device__ __forceinline__ uint32_t kpool_radix_select_descending(
    const uint32_t (&keys)[kItems],
    int rank,
    int* __restrict__ histogram) {
  uint32_t desired = 0;
  uint32_t mask = 0;

#pragma unroll
  for (int bit_pos = 30; bit_pos >= 0; bit_pos -= 2) {
    int counts[4];
    kpool_radix_count_2bit<kItems>(
        keys, desired, mask, bit_pos, histogram, counts);
#pragma unroll
    for (int digit = 3; digit >= 0; --digit) {
      if (counts[digit] >= rank) {
        desired |= static_cast<uint32_t>(digit) << bit_pos;
        mask |= uint32_t{0x3} << bit_pos;
        break;
      }
      rank -= counts[digit];
    }
  }
  return desired;
}

template <int kItems>
__device__ __forceinline__ uint32_t kpool_radix_select_descending_4bit(
    const uint32_t (&keys)[kItems],
    int rank,
    int* __restrict__ histogram,
    int* __restrict__ wave_histogram) {
  constexpr int kRadix = 16;
  constexpr int kNumWaves = kThreadsPerBlock / WARP_SIZE;
  const int tid = threadIdx.x;
  const int lane = tid % WARP_SIZE;
  const int wave = tid / WARP_SIZE;
  uint32_t desired = 0;
  uint32_t mask = 0;

#pragma unroll
  for (int bit_pos = 28; bit_pos >= 0; bit_pos -= 4) {
    int wave_count = 0;
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
      const uint32_t key = keys[item];
      const bool matches = (key & mask) == desired;
      const int digit = (key >> bit_pos) & 0xf;
#ifdef USE_ROCM
      const uint64_t active = __ballot(matches);
      const uint64_t bit0 = __ballot(matches && (digit & 0x1));
      const uint64_t bit1 = __ballot(matches && (digit & 0x2));
      const uint64_t bit2 = __ballot(matches && (digit & 0x4));
      const uint64_t bit3 = __ballot(matches && (digit & 0x8));
#else
      const uint64_t active = __ballot_sync(0xffffffff, matches);
      const uint64_t bit0 =
          __ballot_sync(0xffffffff, matches && (digit & 0x1));
      const uint64_t bit1 =
          __ballot_sync(0xffffffff, matches && (digit & 0x2));
      const uint64_t bit2 =
          __ballot_sync(0xffffffff, matches && (digit & 0x4));
      const uint64_t bit3 =
          __ballot_sync(0xffffffff, matches && (digit & 0x8));
#endif
      if (lane < kRadix) {
        uint64_t votes = active;
        votes &= (lane & 0x1) ? bit0 : ~bit0;
        votes &= (lane & 0x2) ? bit1 : ~bit1;
        votes &= (lane & 0x4) ? bit2 : ~bit2;
        votes &= (lane & 0x8) ? bit3 : ~bit3;
        wave_count += __popcll(votes);
      }
    }

    if (lane < kRadix) {
      wave_histogram[wave * kRadix + lane] = wave_count;
    }
    __syncthreads();

    if (tid < kRadix) {
      int total = 0;
#pragma unroll
      for (int wave_idx = 0; wave_idx < kNumWaves; ++wave_idx) {
        total += wave_histogram[wave_idx * kRadix + tid];
      }
      histogram[tid] = total;
    }
    __syncthreads();

#pragma unroll
    for (int digit = kRadix - 1; digit >= 0; --digit) {
      const int count = histogram[digit];
      if (count >= rank) {
        desired |= static_cast<uint32_t>(digit) << bit_pos;
        mask |= uint32_t{0xf} << bit_pos;
        break;
      }
      rank -= count;
    }
  }
  return desired;
}

template <int K, int kItems = kKPool4VgprItemsPerThread>
__device__ void select_kpool_topk_vgpr(
    const float* __restrict__ input,
    int* __restrict__ indices,
    int row_start,
    int length,
    uint32_t* __restrict__ candidate_workspace) {
  static_assert(K == 512);
  static_assert(kItems >= 4);
  constexpr int kSampleItems = 4;
  constexpr int kCompactItems = 2;
  constexpr int kSampleRank =
      (K / 2) * kKPool4VgprItemsPerThread / kItems;
  constexpr int kSampleStride = kItems / kSampleItems;

  __shared__ int radix_histogram[16];
  __shared__ int radix_wave_histogram[
      (kThreadsPerBlock / WARP_SIZE) * 16];
  __shared__ int candidate_count;
  __shared__ int sample_equal_count;
  __shared__ int write_count;
  __shared__ int tie_count;

  const int tid = threadIdx.x;
  uint32_t keys[kItems];
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int idx = tid + item * kThreadsPerBlock;
    keys[item] = idx < length
        ? kpool_descending_key(input[row_start + idx])
        : uint32_t{0};
  }
  uint32_t sample_keys[kSampleItems] = {
      keys[0],
      keys[kSampleStride],
      keys[2 * kSampleStride],
      keys[3 * kSampleStride]};
  const uint32_t sample_threshold =
      kpool_radix_select_descending_4bit<kSampleItems>(
          sample_keys,
          kSampleRank,
          radix_histogram,
          radix_wave_histogram);

  if (tid == 0) {
    candidate_count = 0;
    sample_equal_count = 0;
  }
  __syncthreads();
  int local_sample_equals = 0;
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int idx = tid + item * kThreadsPerBlock;
    if (idx < length && keys[item] > sample_threshold) {
      const int pos = atomicAdd(&candidate_count, 1);
      if (pos < kKPool4VgprCandidateCapacity) {
        candidate_workspace[pos] = keys[item];
      }
    } else if (idx < length && keys[item] == sample_threshold) {
      ++local_sample_equals;
    }
  }
  if (local_sample_equals != 0) {
    atomicAdd(&sample_equal_count, local_sample_equals);
  }
  __syncthreads();

  uint32_t kth_key;
  const int compact_count = candidate_count;
  if (compact_count >= K &&
      compact_count <= kKPool4VgprCandidateCapacity) {
    uint32_t compact_keys[kCompactItems];
#pragma unroll
    for (int item = 0; item < kCompactItems; ++item) {
      const int pos = tid + item * kThreadsPerBlock;
      compact_keys[item] =
          pos < compact_count ? candidate_workspace[pos] : uint32_t{0};
    }
    kth_key = kpool_radix_select_descending_4bit<kCompactItems>(
        compact_keys, K, radix_histogram, radix_wave_histogram);
  } else if (
      compact_count < K &&
      compact_count + sample_equal_count >= K) {
    kth_key = sample_threshold;
  } else {
    kth_key = kpool_radix_select_descending<kItems>(
        keys, K, radix_histogram);
  }

  if (tid == 0) write_count = 0;
  __syncthreads();
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int idx = tid + item * kThreadsPerBlock;
    if (idx < length && keys[item] > kth_key) {
      indices[atomicAdd(&write_count, 1)] = idx;
    }
  }
  __syncthreads();

  const int better_count = write_count;
  const int ties_needed = K - better_count;
  if (tid == 0) tie_count = 0;
  __syncthreads();
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int idx = tid + item * kThreadsPerBlock;
    if (idx < length && keys[item] == kth_key) {
      const int tie_rank = atomicAdd(&tie_count, 1);
      if (tie_rank < ties_needed) {
        indices[better_count + tie_rank] = idx;
      }
    }
  }
  __syncthreads();
}

template <int step>
static inline __device__ uint32_t extractBinIdx(float x) {
  if constexpr (step == 0) {
    __half hx = __float2half(x);
    uint16_t bits = __half_as_ushort(hx);
    bits = (bits & 0x8000) ? bits : ~bits & 0x7fff;
    return bits >> 5;
  } else {
    uint32_t bits = __float_as_uint(x);
    bits = (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;

    if constexpr (step == 1) {
      return bits >> 21;
    } else if constexpr (step == 2) {
      return (bits >> 10) & 0x7ff;
    } else if constexpr (step == 3) {
      return bits & 0x3ff;
    }
  }
}

template <int shift>
static inline __device__ bool isPartialMatch(float x, uint32_t pattern) {
  if constexpr (shift == 0) {
    return true;
  }
  uint32_t bits = __float_as_uint(x);
  bits = (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;
  return (bits ^ pattern) >> shift == 0;
}

template <typename T, typename idxT, typename Func>
__device__ void vectorized_process(size_t thread_rank, size_t num_threads,
                                   const T* in, idxT len, Func f) {
  constexpr int kWarpSize = WARP_SIZE;
  using WideT = float4;
  if constexpr (sizeof(T) >= sizeof(WideT)) {
    for (idxT i = thread_rank; i < len; i += num_threads) {
      f(in[i], i);
    }
  } else {
    constexpr int items_per_scalar = sizeof(WideT) / sizeof(T);
    union {
      WideT scalar;
      T array[items_per_scalar];
    } wide;

    int skip_cnt =
        (reinterpret_cast<size_t>(in) % sizeof(WideT))
            ? ((sizeof(WideT) - reinterpret_cast<size_t>(in) % sizeof(WideT)) / sizeof(T))
            : 0;
    if (skip_cnt > len) skip_cnt = len;
    
    const WideT* in_cast = reinterpret_cast<decltype(in_cast)>(in + skip_cnt);
    const idxT len_cast = (len - skip_cnt) / items_per_scalar;

    for (idxT i = thread_rank; i < len_cast; i += num_threads) {
      wide.scalar = in_cast[i];
      const idxT real_i = skip_cnt + i * items_per_scalar;
#pragma unroll
      for (int j = 0; j < items_per_scalar; ++j) {
        f(wide.array[j], real_i + j);
      }
    }

    if (thread_rank < skip_cnt) f(in[thread_rank], thread_rank);
    const idxT remain_i = skip_cnt + len_cast * items_per_scalar + thread_rank;
    if (remain_i < len) f(in[remain_i], remain_i);
  }
}

template <typename T, typename IdxT, typename Func>
__device__ __forceinline__ void vectorized_write(size_t thread_rank, size_t num_threads,
                                                 T* out, IdxT len, Func f) {
  constexpr int kWarpSize = WARP_SIZE;
  using WideT = float4;
  if constexpr (sizeof(T) >= sizeof(WideT)) {
    for (IdxT i = thread_rank; i < len; i += num_threads) out[i] = f(i);
  } else {
    constexpr int items_per_scalar = sizeof(WideT) / sizeof(T);
    union {
      WideT scalar;
      T array[items_per_scalar];
    } wide;

    int skip_cnt =
        (reinterpret_cast<size_t>(out) % sizeof(WideT))
            ? ((sizeof(WideT) - reinterpret_cast<size_t>(out) % sizeof(WideT)) / sizeof(T))
            : 0;
    if (skip_cnt > len) skip_cnt = len;

    if (thread_rank < skip_cnt) out[thread_rank] = f(thread_rank);

    WideT* out_cast = reinterpret_cast<decltype(out_cast)>(out + skip_cnt);
    const IdxT len_cast = (len - skip_cnt) / items_per_scalar;

    for (IdxT i = thread_rank; i < len_cast; i += num_threads) {
      const IdxT real_i = skip_cnt + i * items_per_scalar;
#pragma unroll
      for (int j = 0; j < items_per_scalar; ++j) wide.array[j] = f(real_i + j);
      out_cast[i] = wide.scalar;
    }

    const IdxT remain_i = skip_cnt + len_cast * items_per_scalar + thread_rank;
    if (remain_i < len) out[remain_i] = f(remain_i);
  }
}

template <int step, int kNumThreadsPerBlock, int kNumBins, int kNumFinalItems,
          bool multipleBlocksPerRow, bool mergeBlocks, typename SmemFinalType,
          typename SmemOutputType>
__device__ bool processHistogramStep(
    const int* indices, const float* logits, int rowEnd, uint32_t& logitPattern,
    int& thresholdBinIdx, SmemOutputType& smemOutput, int* smemThresholdBinIdx,
    int* smemFinalDstIdx, int* smemFinalBinSize, int* smemFoundTopKValues,
    SmemFinalType& smemFinal, int stride1, int rowStart, int topK,
    unsigned* smemBinKeyMin, unsigned* smemBinKeyMax) {  // ZP_TIE_EARLY_EXIT
  
#pragma unroll
  for (int idx = threadIdx.x; idx < kNumBins; idx += kNumThreadsPerBlock) {
    smemFinal.histo.data[idx] = 0;
  }
  __syncthreads();

  constexpr auto patternShift = step < 2 ? 0 : step == 2 ? 21 : 10;
  if constexpr (step == 2) {
    logitPattern = static_cast<uint32_t>(thresholdBinIdx & 0x7ff) << patternShift;
  } else if constexpr (step == 3) {
    logitPattern |= static_cast<uint32_t>(thresholdBinIdx & 0x7ff) << patternShift;
  }

  auto distributeToBins = [&](float logit, int /* idx */ = 0) {
    if (isPartialMatch<patternShift>(logit, logitPattern)) {
      uint32_t binIdx = extractBinIdx<step>(logit);
      atomicAdd(&smemFinal.histo.data[binIdx], 1);
    }
  };

  if (stride1 == 1) {
    vectorized_process(threadIdx.x, kNumThreadsPerBlock, logits + rowStart, rowEnd - rowStart, distributeToBins);
  } else {
    for (int idx = rowStart + threadIdx.x; idx < rowEnd; idx += kNumThreadsPerBlock) {
      distributeToBins(logits[idx * stride1], idx);
    }
  }
  __syncthreads();

  int lastValue = smemFoundTopKValues[0];
  constexpr int kItemsPerThread = kNumBins / kNumThreadsPerBlock;
  int binData[kItemsPerThread];

#pragma unroll
  for (int i = 0; i < kItemsPerThread; ++i) {
    binData[i] = smemFinal.histo.data[threadIdx.x * kItemsPerThread + i];
  }

  int prefixSums[kItemsPerThread];
  int totalSum{0};
#ifndef USE_ROCM
  using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
#else
  using Scan = hipcub::BlockScan<int, kNumThreadsPerBlock>;
#endif
  Scan(smemFinal.histo.scan).ExclusiveSum(binData, prefixSums, totalSum);

#pragma unroll
  for (int i = 0; i < kItemsPerThread; ++i) {
    prefixSums[i] += lastValue;
    smemFinal.histo.data[threadIdx.x * kItemsPerThread + i] = prefixSums[i];
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < kItemsPerThread; ++i) {
    int idx = threadIdx.x * kItemsPerThread + i;
    int pSum = prefixSums[i];
    if (pSum < topK) {
      int nextPrefixSum = (idx == kNumBins - 1) ? (totalSum + lastValue) : smemFinal.histo.data[idx + 1];
      if (nextPrefixSum >= topK) {
        smemThresholdBinIdx[0] = idx;
        smemFinalBinSize[0] = nextPrefixSum - pSum;
      }
    }
  }
  __syncthreads();

  thresholdBinIdx = smemThresholdBinIdx[0];

  // Only rows whose threshold bin already overflowed kNumFinalItems can take
  // the tie shortcut; skipping the key-range work keeps the common case free.
  const bool track_keys = smemFinalBinSize[0] > kNumFinalItems;
  uint32_t local_bin_min = 0xffffffffu, local_bin_max = 0u;
  auto processBins = [&](float logit, int idx) {
    if (isPartialMatch<patternShift>(logit, logitPattern)) {
      uint32_t binIdx = extractBinIdx<step>(logit);
      if (track_keys && binIdx == thresholdBinIdx) {
        const uint32_t tie_key = convert_to_uint32(logit);
        local_bin_min = tie_key < local_bin_min ? tie_key : local_bin_min;
        local_bin_max = tie_key > local_bin_max ? tie_key : local_bin_max;
      }
      if (binIdx < thresholdBinIdx) {
        int dstIdx = atomicAdd(&smemFoundTopKValues[0], 1);
        if constexpr (mergeBlocks) {
          smemOutput[dstIdx] = indices[idx];
        } else if constexpr (multipleBlocksPerRow) {
          smemOutput[dstIdx] = idx + rowStart;
          reinterpret_cast<float*>(smemOutput + topK)[dstIdx] = logit;
        } else {
          smemOutput[dstIdx] = idx;
        }
      }
      if constexpr (step < 3) {
        if (binIdx == thresholdBinIdx && smemFinalBinSize[0] <= kNumFinalItems) {
          int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
          smemFinal.items.logits[dstIdx] = logit;
          if constexpr (mergeBlocks) {
            smemFinal.items.indices[dstIdx] = indices[idx];
          } else if constexpr (multipleBlocksPerRow) {
            smemFinal.items.indices[dstIdx] = idx + rowStart;
          } else {
            smemFinal.items.indices[dstIdx] = idx;
          }
        }
      } else {
        if (binIdx == thresholdBinIdx) {
          int dstIdx = atomicAdd(&smemFinal.histo.data[binIdx], 1);
          if (dstIdx < topK) {
            if constexpr (mergeBlocks) {
              smemOutput[dstIdx] = indices[idx];
            } else if constexpr (multipleBlocksPerRow) {
              smemOutput[dstIdx] = idx + rowStart;
              reinterpret_cast<float*>(smemOutput + topK)[dstIdx] = logit;
            } else {
              smemOutput[dstIdx] = idx;
            }
          }
        }
      }
    }
  };

  if (stride1 == 1) {
    vectorized_process(threadIdx.x, kNumThreadsPerBlock, logits + rowStart, rowEnd - rowStart, processBins);
  } else {
    for (int idx = rowStart + threadIdx.x; idx < rowEnd; idx += kNumThreadsPerBlock) {
      processBins(logits[idx * stride1], idx);
    }
  }
  if (track_keys) {
#pragma unroll
  for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
    const uint32_t other_min = __shfl_down(local_bin_min, off);
    const uint32_t other_max = __shfl_down(local_bin_max, off);
    local_bin_min = other_min < local_bin_min ? other_min : local_bin_min;
    local_bin_max = other_max > local_bin_max ? other_max : local_bin_max;
  }
  if ((threadIdx.x % WARP_SIZE) == 0) {
    if (local_bin_min != 0xffffffffu) atomicMin(smemBinKeyMin, local_bin_min);
    if (local_bin_max != 0u) atomicMax(smemBinKeyMax, local_bin_max);
  }
  }
  __syncthreads();

  return smemFinalBinSize[0] > kNumFinalItems;
}

template <int kNumThreadsPerBlock, int kNumBins, bool useRadixSort,
          bool multipleBlocksPerRow = false, bool mergeBlocks = false,
          int kMaxTopK = 2048, bool kDeterministicTies = false,
          bool kFp32Only = false,
          typename TransformFunc>
static __device__ void topKPerRowJob(const int* indices, const float* logits,
                                     int rowStart, int rowEnd, int* outIndices,
                                     float* outLogits, int stride1, int topK,
                                     TransformFunc transform_func,
                                     int* outRawIndices = nullptr,
                                     int* boundaryTieRepair = nullptr) {
  static constexpr int kNumFinalItems = kMaxTopK + 512;
  static constexpr int kNumFinalItemsPerThread = kNumFinalItems / kNumThreadsPerBlock;
  
#ifndef USE_ROCM
  using FinalSort = cub::BlockRadixSort<float, kNumThreadsPerBlock, kNumFinalItemsPerThread, int>;
  using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
#else
  using FinalSort = hipcub::BlockRadixSort<float, kNumThreadsPerBlock, kNumFinalItemsPerThread, int>;
  using Scan = hipcub::BlockScan<int, kNumThreadsPerBlock>;
#endif

  using FinalSortTempStorage = std::conditional_t<useRadixSort, typename FinalSort::TempStorage, int>;
  
  struct FinalItems {
    int indices[kNumFinalItems];
    float logits[kNumFinalItems];
  };

  struct Histogram {
    typename Scan::TempStorage scan;
    int data[kNumBins];
  };

  __shared__ union {
    FinalItems items;
    FinalSortTempStorage finalSort;
    Histogram histo;
  } smemFinal;

  extern __shared__ int32_t smemOutput[];

  __shared__ int smemThresholdBinIdx[1];
  __shared__ int smemFinalDstIdx[1];
  __shared__ int smemFinalBinSize[1];
  __shared__ int smemFoundTopKValues[1];
  // The result of each histogram pass is a block-wide decision. Keep it in
  // shared memory and publish it from lane 0 so every lane takes exactly the
  // same path around the barriers in processHistogramStep().
  __shared__ int smemContinueToNextStep[1];
  __shared__ unsigned smemBinKeyMin[1];
  __shared__ unsigned smemBinKeyMax[1];
  __shared__ int smemTieDone[1];

  int rowLen = rowEnd - rowStart;

  // Shortcut if length <= TopK
  if (rowLen <= topK) {
    vectorized_write<int, int>(threadIdx.x, kNumThreadsPerBlock, outIndices, rowLen, [&](int rowIt) {
      int raw_idx = multipleBlocksPerRow ? rowIt + rowStart : rowIt;
      if (outRawIndices != nullptr) {
        outRawIndices[rowIt] = raw_idx;
      }
      return transform_func(raw_idx);
    });

    if constexpr (multipleBlocksPerRow) {
      vectorized_write<float, int>(threadIdx.x, kNumThreadsPerBlock, outLogits, rowLen, [&](int rowIt) {
        return logits[rowIt + rowStart];
      });
    }

    int fillLen = topK - rowLen;
    if (fillLen > 0) {
      vectorized_write<int, int>(threadIdx.x, kNumThreadsPerBlock, outIndices + rowLen, fillLen, [&](int /*i*/) {
        return -1;
      });
      if (outRawIndices != nullptr) {
        vectorized_write<int, int>(threadIdx.x, kNumThreadsPerBlock, outRawIndices + rowLen, fillLen, [&](int /*i*/) {
          return -1;
        });
      }
      if constexpr (multipleBlocksPerRow) {
        vectorized_write<float, int>(threadIdx.x, kNumThreadsPerBlock, outLogits + rowLen, fillLen, [&](int /*i*/) {
          return -FLT_MAX;
        });
      }
    }
    return;
  }

  // The final transform reads every entry in smemOutput. Keep unwritten slots
  // deterministic so an unexpected ranking gap cannot turn stale shared-memory
  // contents into an arbitrary global-memory address.
  vectorized_write<int, int>(
      threadIdx.x, kNumThreadsPerBlock, smemOutput, topK, [&](int /*i*/) {
        return -1;
      });

  if (threadIdx.x == 0) {
    smemFinalDstIdx[0] = 0;
    smemFoundTopKValues[0] = 0;
    smemTieDone[0] = 0;
    smemBinKeyMin[0] = 0xffffffffu;
    smemBinKeyMax[0] = 0u;
  }
  __syncthreads();
  
  int thresholdBinIdx = -1;
  uint32_t logitPattern = 0;

  if constexpr (kFp32Only) {
    processHistogramStep<1, kNumThreadsPerBlock, kNumBins, kNumFinalItems, multipleBlocksPerRow, mergeBlocks>(
      indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput, smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize, smemFoundTopKValues, smemFinal, stride1, rowStart, topK, smemBinKeyMin, smemBinKeyMax);
  } else {
  processHistogramStep<0, kNumThreadsPerBlock, kNumBins, kNumFinalItems, multipleBlocksPerRow, mergeBlocks>(
      indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput, smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize, smemFoundTopKValues, smemFinal, stride1, rowStart, topK, smemBinKeyMin, smemBinKeyMax);
  }

  // Do not branch on the per-lane return value. Although the pass ends with
  // a barrier, relying on every lane observing the same shared scalar has
  // caused divergent replay paths on HIP. A single lane publishes the
  // decision, followed by a block barrier, making the control flow explicit.
  if (threadIdx.x == 0) {
    const bool over = smemFinalBinSize[0] > kNumFinalItems;
    const bool tie = over && stride1 == 1 && smemBinKeyMin[0] != 0xffffffffu &&
                     smemBinKeyMin[0] == smemBinKeyMax[0];
    smemTieDone[0] = tie ? 1 : 0;
    smemContinueToNextStep[0] = (over && !tie) ? 1 : 0;
  }
  __syncthreads();
  bool continueToNextStep = smemContinueToNextStep[0] != 0;
  const bool tieDone = smemTieDone[0] != 0;

  if (continueToNextStep && !kFp32Only) {
    // Step 0 uses FP16 bins. Step 1 is a full FP32 rescan, so discard the
    // coarse writes; otherwise high-score entries can be selected twice.
    if (threadIdx.x == 0) {
      smemFoundTopKValues[0] = 0;
      smemFinalDstIdx[0] = 0;
    }
    __syncthreads();

    processHistogramStep<1, kNumThreadsPerBlock, kNumBins, kNumFinalItems, multipleBlocksPerRow, mergeBlocks>(
        indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput, smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize, smemFoundTopKValues, smemFinal, stride1, rowStart, topK, smemBinKeyMin, smemBinKeyMax);
  }
  if (threadIdx.x == 0) {
    smemContinueToNextStep[0] =
        continueToNextStep && smemFinalBinSize[0] > kNumFinalItems ? 1 : 0;
  }
  __syncthreads();
  continueToNextStep = smemContinueToNextStep[0] != 0;

  if (continueToNextStep) {
    processHistogramStep<2, kNumThreadsPerBlock, kNumBins, kNumFinalItems, multipleBlocksPerRow, mergeBlocks>(
        indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput, smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize, smemFoundTopKValues, smemFinal, stride1, rowStart, topK, smemBinKeyMin, smemBinKeyMax);
  }
  if (threadIdx.x == 0) {
    smemContinueToNextStep[0] =
        continueToNextStep && smemFinalBinSize[0] > kNumFinalItems ? 1 : 0;
  }
  __syncthreads();
  continueToNextStep = smemContinueToNextStep[0] != 0;

  if (continueToNextStep) {
    processHistogramStep<3, kNumThreadsPerBlock, kNumBins, kNumFinalItems, multipleBlocksPerRow, mergeBlocks>(
        indices, logits, rowEnd, logitPattern, thresholdBinIdx, smemOutput, smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize, smemFoundTopKValues, smemFinal, stride1, rowStart, topK, smemBinKeyMin, smemBinKeyMax);
  }

  if (tieDone) {
    const unsigned tieKey = smemBinKeyMin[0];
    for (int idx = threadIdx.x; idx < rowLen; idx += kNumThreadsPerBlock) {
      if (convert_to_uint32(logits[rowStart + idx]) == tieKey) {
        const int dst = atomicAdd(&smemFoundTopKValues[0], 1);
        if (dst < topK) smemOutput[dst] = idx;
      }
    }
    __syncthreads();
  }

  if (!continueToNextStep && !tieDone) {
    if constexpr (useRadixSort) {
      float finalLogits[kNumFinalItemsPerThread];
      int finalIndices[kNumFinalItemsPerThread];

#pragma unroll
      for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) finalLogits[ii] = -FLT_MAX;

#pragma unroll
      for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
        int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
        if (srcIdx < smemFinalDstIdx[0]) {
          finalLogits[ii] = smemFinal.items.logits[srcIdx];
          finalIndices[ii] = smemFinal.items.indices[srcIdx];
        }
      }
      __syncthreads();

      FinalSort(smemFinal.finalSort).SortDescendingBlockedToStriped(finalLogits, finalIndices);

      int baseIdx = smemFoundTopKValues[0];
#pragma unroll
      for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
        int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
        int dstIdx = baseIdx + srcIdx;
        if (dstIdx < topK) {
          smemOutput[dstIdx] = finalIndices[ii];
          if constexpr (multipleBlocksPerRow) {
            reinterpret_cast<float*>(smemOutput + topK)[dstIdx] = finalLogits[ii];
          }
        }
      }
    } else {
      auto baseIdx = smemFoundTopKValues[0];
      for (int i = threadIdx.x; i < smemFinalDstIdx[0]; i += kNumThreadsPerBlock) {
        int outIndex = 0;
        auto logit = smemFinal.items.logits[i];
        auto logitKey = convert_to_uint32(logit);
        for (int j = 0; j < smemFinalDstIdx[0]; j++) {
          auto otherLogit = smemFinal.items.logits[j];
          auto otherLogitKey = convert_to_uint32(otherLogit);
          // Compare total-order integer keys instead of floats. Floating-point
          // comparisons do not order NaNs, which can assign several candidates
          // the same outIndex and leave holes in smemOutput.
          const bool tie_after = kDeterministicTies
              ? smemFinal.items.indices[i] > smemFinal.items.indices[j]
              : i > j;
          if (logitKey > otherLogitKey ||
              (logitKey == otherLogitKey && tie_after)) outIndex++;
        }
        if (outIndex + baseIdx < topK) {
          smemOutput[outIndex + baseIdx] = smemFinal.items.indices[i];
          if constexpr (multipleBlocksPerRow) {
            reinterpret_cast<float*>(smemOutput + topK)[outIndex + baseIdx] = smemFinal.items.logits[i];
          }
        }
      }
    }
    __syncthreads();
  }

  if constexpr (kDeterministicTies) {
    if (threadIdx.x == 0 && boundaryTieRepair != nullptr) {
      // The normal exact final-bin ranking now breaks ties by logical ID.
      // Only the all-equal shortcut or final radix scatter needs a rescan.
      *boundaryTieRepair = (tieDone || continueToNextStep) ? 1 : 0;
    }
  }

  vectorized_write<int, int>(threadIdx.x, kNumThreadsPerBlock, outIndices, topK, [&](int i) {
    if constexpr (multipleBlocksPerRow) {
      return smemOutput[i]; 
    } else {
      int raw_idx = (stride1 == 1) ? smemOutput[i] : smemOutput[i] - rowStart;
      if (raw_idx < 0 || raw_idx >= rowLen) {
        if (outRawIndices != nullptr) {
          outRawIndices[i] = -1;
        }
        return -1;
      }
      if (outRawIndices != nullptr) {
        outRawIndices[i] = raw_idx;
      }
      return transform_func(raw_idx); 
    }
  });

  if constexpr (multipleBlocksPerRow) {
    vectorized_write<float, int>(threadIdx.x, kNumThreadsPerBlock, outLogits, topK, [&](int i) {
      return reinterpret_cast<float*>(smemOutput + topK)[i];
    });
  }
}

template <int kNumThreadsPerBlock, bool useRadixSort>
__global__ __launch_bounds__(kNumThreadsPerBlock) 
void fused_topk_kernel(FastTopKParams params, int topK) {
  int bid = blockIdx.x;
  int length = params.lengths[bid];
  int rowStart = params.row_starts ? params.row_starts[bid] : 0;
  int rowEnd = rowStart + length;
  int* outIndices = params.indices + bid * topK;
  const float* logits = params.input + bid * params.input_stride;

  auto transform_func = [&](int raw_idx) { return raw_idx; };
  topKPerRowJob<kNumThreadsPerBlock, 2048, useRadixSort>(
      nullptr, logits, rowStart, rowEnd, outIndices, nullptr, 1, topK, transform_func);
}

template <int kNumThreadsPerBlock, bool useRadixSort>
__global__ __launch_bounds__(kNumThreadsPerBlock) 
void fused_topk_transform_decode_kernel(
    FastTopKParams params, int32_t* __restrict__ dst_page_table,
    const int32_t* __restrict__ src_page_table, const int64_t src_stride, int topK) {
  int bid = blockIdx.x;
  int length = params.lengths[bid];
  int rowStart = params.row_starts ? params.row_starts[bid] : 0;
  int rowEnd = rowStart + length;
  int* outIndices = dst_page_table + bid * topK;
  const float* logits = params.input + bid * params.input_stride;
  const int32_t* src_page_entry = src_page_table + bid * src_stride;

  auto transform_func = [&](int raw_idx) { return src_page_entry[raw_idx]; };
  topKPerRowJob<kNumThreadsPerBlock, 2048, useRadixSort>(
      nullptr, logits, rowStart, rowEnd, outIndices, nullptr, 1, topK, transform_func);
}

template <int kNumThreadsPerBlock, bool useRadixSort>
__global__ __launch_bounds__(kNumThreadsPerBlock) 
void fused_topk_transform_prefill_kernel(
    FastTopKParams params, int32_t* __restrict__ dst_page_table,
    const int32_t* __restrict__ src_page_table, const int64_t src_stride,
    const int32_t* __restrict__ cu_seqlens_q, const int64_t prefill_bs, int topK) {
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int length = params.lengths[bid];
  int rowStart = params.row_starts ? params.row_starts[bid] : 0;
  int rowEnd = rowStart + length;
  int* outIndices = dst_page_table + bid * topK;
  const float* logits = params.input + bid * params.input_stride;

  __shared__ const int32_t* s_src_page_entry;
  if (C10_LIKELY(prefill_bs <= kNumThreadsPerBlock)) {
    if (tid < prefill_bs) {
      if (bid >= cu_seqlens_q[tid] && bid < cu_seqlens_q[tid + 1]) {
        s_src_page_entry = src_page_table + tid * src_stride;
      }
    }
  } else {
    for (int64_t i = tid; i < prefill_bs; i += kNumThreadsPerBlock) {
      if (bid >= cu_seqlens_q[i] && bid < cu_seqlens_q[i + 1]) {
        s_src_page_entry = src_page_table + i * src_stride;
      }
    }
  }
  __syncthreads();
  const int32_t* src_page_entry = s_src_page_entry;

  auto transform_func = [&](int raw_idx) { return src_page_entry[raw_idx]; };
  topKPerRowJob<kNumThreadsPerBlock, 2048, useRadixSort>(
      nullptr, logits, rowStart, rowEnd, outIndices, nullptr, 1, topK, transform_func);
}

template <int kNumThreadsPerBlock, bool useRadixSort>
__global__ __launch_bounds__(kNumThreadsPerBlock) 
void fused_topk_transform_ragged_kernel(
    FastTopKParams params, int32_t* __restrict__ topk_indices_ragged,
    const int32_t* __restrict__ topk_indices_offset, int topK) {
  int bid = blockIdx.x;
  int length = params.lengths[bid];
  int rowStart = params.row_starts ? params.row_starts[bid] : 0;
  int rowEnd = rowStart + length;
  int* outIndices = topk_indices_ragged + bid * topK;
  const float* logits = params.input + bid * params.input_stride;
  int offset = topk_indices_offset[bid];

  auto transform_func = [&](int raw_idx) { return raw_idx + offset; };
  topKPerRowJob<kNumThreadsPerBlock, 2048, useRadixSort>(
      nullptr, logits, rowStart, rowEnd, outIndices, nullptr, 1, topK, transform_func);
}

constexpr int kTopK2048 = 2048;

#ifdef USE_ROCM
#ifdef SGL_TOPK_DYNAMIC_SMEM_BYTES
constexpr size_t kRadixSelect8BitSmemBytes =
    static_cast<size_t>(SGL_TOPK_DYNAMIC_SMEM_BYTES);
#else
constexpr size_t kRadixSelect8BitSmemBytes = 48 * 1024;
#endif
#else
constexpr size_t kRadixSelect8BitSmemBytes =
    8 * 1024 * sizeof(uint32_t);
#endif

#ifdef USE_ROCM
__global__ __launch_bounds__(1024) void topk_compact_proposal(const float* dense,int width,const int* lengths,uint32_t* pivots,int* counts) {
  using namespace adaptive_topk_detail;
  __shared__ Shared<2048> s;
  const int row=blockIdx.x,tid=threadIdx.x,n=lengths[row];
  if(tid==0){counts[row]=0;pivots[row]=UINT_MAX;}
  if(n<32768 || n>width || n>131072)return;
  uint32_t sampled[SampleItems];
  for(int j=0;j<SampleItems;++j){const int id=tid*SampleItems+j;sampled[j]=key(dense[int64_t(row)*width+int64_t(id)*n/Samples]);}
  const int proposed=int((int64_t(3072)*Samples+n-1)/n);
  const int rank=proposed < 1 ? 1 : (proposed > Samples ? Samples : proposed);
  sample_select(sampled,rank,s);
  if(tid==0)pivots[row]=s.pivot;
}
__global__ __launch_bounds__(256) void topk_parallel_compact(const float* dense,int width,const int* lengths,const uint32_t* pivots,uint32_t* keys,int* ids,int* counts) {
  using namespace adaptive_topk_detail;
  using LocalScan=hipcub::BlockScan<int,256>;
  __shared__ LocalScan::TempStorage temporary;
  __shared__ int global_offset;
  const int row=blockIdx.y,part=blockIdx.x,tid=threadIdx.x,n=lengths[row];
  if(n<32768 || n>width || n>131072)return;
  const int segment=((n+16*256-1)/(16*256))*256;
  const int start=part*segment,end=n < start+segment ? n : start+segment;
  const uint32_t pivot=pivots[row];
  uint32_t values[32],keep_bits=0;
  int count=0;
  #pragma unroll
  for(int i=0;i<32;++i) {
    const int at=start+i*256+tid;
    values[i]=at<end?key(dense[int64_t(row)*width+at]):0;
    const bool keep=at<end && values[i]>pivot;
    keep_bits|=uint32_t(keep)<<i;count+=keep;
  }
  int prefix=0,total=0;
  LocalScan(temporary).ExclusiveSum(count,prefix,total);
  __syncthreads();
  if(tid==0)global_offset=atomicAdd(counts+row,total);
  __syncthreads();
  int out=global_offset+prefix;
  #pragma unroll
  for(int i=0;i<32;++i) {
    if((keep_bits>>i)&1) {
      if(out<4096){keys[int64_t(row)*4096+out]=values[i];ids[int64_t(row)*4096+out]=start+i*256+tid;}
      ++out;
    }
  }
}
__global__ __launch_bounds__(1024) void topk_long_compact_proposal(const float* dense,int width,const int* lengths,uint32_t* pivots,int* counts) {
  using namespace adaptive_topk_detail;
  __shared__ Shared<2048> s;
  const int row=blockIdx.x,tid=threadIdx.x,n=lengths[row];
  if(tid==0){counts[row]=0;pivots[row]=UINT_MAX;}
  if(n<=131072 || n>width || n>1048576)return;
  constexpr int LongSamples=32768,LongItems=LongSamples/Threads;
  uint32_t sampled[LongItems];
  for(int j=0;j<LongItems;++j){const int id=tid*LongItems+j;sampled[j]=key(dense[int64_t(row)*width+int64_t(id)*n/LongSamples]);}
  const int proposed=int((int64_t(3072)*LongSamples+n-1)/n);
  const int rank=proposed < 1 ? 1 : (proposed > LongSamples ? LongSamples : proposed);
  sample_select(sampled,rank,s);
  if(tid==0)pivots[row]=s.pivot;
}
__global__ __launch_bounds__(256) void topk_long_parallel_compact(const float* dense,int width,const int* lengths,const uint32_t* pivots,uint32_t* keys,int* ids,int* counts) {
  using namespace adaptive_topk_detail;
  using LocalScan=hipcub::BlockScan<int,256>;
  __shared__ LocalScan::TempStorage temporary;
  __shared__ int global_offset;
  const int row=blockIdx.y,part=blockIdx.x,tid=threadIdx.x,n=lengths[row];
  if(n<=131072 || n>width || n>1048576)return;
  const int segment=((n+128*256-1)/(128*256))*256;
  const int start=part*segment,end=n < start+segment ? n : start+segment;
  const uint32_t pivot=pivots[row];
  #pragma unroll 1
  for(int batch=0;batch<32;batch+=8) {
    uint32_t values[8],keep_bits=0;
    int count=0;
    #pragma unroll
    for(int i=0;i<8;++i) {
      const int at=start+(batch+i)*256+tid;
      values[i]=at<end?key(dense[int64_t(row)*width+at]):0;
      const bool keep=at<end && values[i]>pivot;
      keep_bits|=uint32_t(keep)<<i;count+=keep;
    }
    int prefix=0,total=0;
    LocalScan(temporary).ExclusiveSum(count,prefix,total);
    __syncthreads();
    if(tid==0)global_offset=atomicAdd(counts+row,total);
    __syncthreads();
    int out=global_offset+prefix;
    #pragma unroll
    for(int i=0;i<8;++i) {
      if((keep_bits>>i)&1) {
        if(out<4096){keys[int64_t(row)*4096+out]=values[i];ids[int64_t(row)*4096+out]=start+(batch+i)*256+tid;}
        ++out;
      }
    }
    __syncthreads();
  }
}
#endif

#ifdef USE_ROCM
__global__ __launch_bounds__(1024) void paged_mqa_sample_proposal(
    const float* samples,const int* lengths,int width,uint32_t* pivots,
    int* counts,int* flags,uint32_t* candidate_keys,int* candidate_ids) {
    using namespace at::native::adaptive_topk_detail;
    const int row=blockIdx.x,tid=threadIdx.x,n=lengths[row];
    if(tid==0){counts[row]=0;pivots[row]=UINT_MAX;flags[row]=n<=262144 || n>1048576 || n>width?2:0;}
    if(n<=262144 || n>1048576 || n>width)return;
    constexpr int sampled=8192,valid_samples=8192;
    uint32_t keys[8];
    for(int j=0;j<8;++j)keys[j]=tid*8+j<sampled?key(samples[row*8192+tid*8+j]):key(-INFINITY);
    __shared__ Shared<2048> shared;
    const int rank=::min(sampled,::max(1,int((int64_t(4096)*valid_samples+n-1)/n)));
    sample_select(keys,rank,shared);
    if(tid==0)pivots[row]=shared.pivot;
}


__device__ void repair_candidate_ties(const float* scores,const int* ids,int n,
    at::native::adaptive_topk_detail::Shared<2048>& s) {
    namespace topk=at::native::adaptive_topk_detail;
    using U32Reduce=hipcub::BlockReduce<uint32_t,1024>;
    __shared__ U32Reduce::TempStorage temporary;
    const int tid=threadIdx.x;
    uint32_t minimum=0xffffffffu;
    for(int j=0;j<2;++j)minimum=::min(minimum,topk::key(scores[s.selected[tid*2+j]]));
    const uint32_t boundary=U32Reduce(temporary).Reduce(minimum,hipcub::Min());
    if(tid==0)s.pivot=boundary;
    __syncthreads();
    const uint32_t pivot=s.pivot;
    topk::Counts local{0,0,0};
    for(int at=tid;at<n;at+=1024){const uint32_t key=topk::key(scores[at]);local.positive+=key>pivot;local.zero+=key==pivot;}
    const auto all=topk::CountReduce(s.temp.counts).Reduce(local,topk::AddCounts{});
    if(tid==0){s.rank=2048-all.positive;s.active=all.zero;s.prefix=0;s.mask=0;}
    __syncthreads();
    if(s.active<=s.rank)return;
    for(int shift=24;shift>=0;shift-=8){
        if(tid<256)s.hist[tid]=0;
        __syncthreads();
        const uint32_t prefix=s.prefix,mask=s.mask;
        for(int base=0;base<n;base+=1024){
            const int at=base+tid;
            const uint32_t key=at<n?~uint32_t(ids[at]):0;
            const bool valid=at<n && topk::key(scores[at])==pivot && (key&mask)==prefix;
            topk::histogram_add(s.hist,valid,(key>>shift)&255);
        }
        __syncthreads();
        int cumulative=0,total=0;const int count=tid<256?s.hist[tid]:0;
        topk::Scan(s.temp.scan).InclusiveSum(count,cumulative,total);
        __syncthreads();
        const int above=total-cumulative;
        if(tid<256 && above<s.rank && above+count>=s.rank){s.active=count;s.hist[0]=s.rank-above;s.hist[1]=tid;}
        __syncthreads();
        if(tid==0){s.rank=s.hist[0];s.prefix|=uint32_t(s.hist[1])<<shift;s.mask|=0xffu<<shift;}
        __syncthreads();
        if(s.active==s.rank)break;
    }
    const uint32_t min_id_key=s.prefix;
    __syncthreads();
    if(tid==0)s.emitted=0;
    __syncthreads();
    for(int base=0;base<n;base+=1024){
        const int at=base+tid;const uint32_t key=at<n?topk::key(scores[at]):0;
        const bool keep=at<n && (key>pivot || (key==pivot && ~uint32_t(ids[at])>=min_id_key));
        const int dest=topk::reserve_wave(keep,&s.emitted);
        if(keep && dest<2048)s.selected[dest]=at;
    }
    __syncthreads();
}

__global__ __launch_bounds__(1024) void paged_wide_candidate_topk(
    const float* scores,int64_t stride,int width,const int* lengths,
    const float* candidates,const int* ids,const int* counts,const int* flags,
    const int* pages,int64_t page_stride,int page_width,const int* cu,int batches,
    int* raw,int* mapped,int* stats) {
    using namespace at::native::adaptive_topk_detail;
    const int row=blockIdx.x,tid=threadIdx.x,n=lengths[row],count=counts[row];
    __shared__ Shared<2048> s;
    if(n<0 || n>width) {
        for(int i=tid;i<2048;i+=1024){raw[row*2048+i]=-1;mapped[row*2048+i]=-1;}
        if(tid==0)stats[row*4]=-1;
        return;
    }
    const bool candidate=n>262144 && n<=1048576 && flags[row]==0 && count>=2048 && count<=16384;
    const float* input=candidate?candidates+int64_t(row)*16384:scores+int64_t(row)*stride;
    if(candidate){coarse_select(input,count,s);repair_candidate_ties(input,ids+int64_t(row)*16384,count,s);}
    else if(n>2048)coarse_select(input,n,s);
    else{for(int i=tid;i<2048;i+=1024)s.selected[i]=i<n?i:INT_MAX;__syncthreads();}
    if(tid==0){
        int low=0,high=batches;
        while(low<high){const int mid=(low+high)/2;if(cu[mid+1]<=row)low=mid+1;else high=mid;}
        s.eq_used=low;
        if(stats){stats[row*4]=candidate?3:n<=2048?1:6;stats[row*4+1]=count;stats[row*4+2]=0;stats[row*4+3]=n;}
    }
    __syncthreads();
    const int batch=s.eq_used;
    for(int i=tid;i<2048;i+=1024){
        const int selected=s.selected[i];
        const int id=candidate?ids[int64_t(row)*16384+selected]:selected;
        const bool valid=id>=0 && id<n;
        raw[row*2048+i]=valid?id:-1;
        int result=-1;
        if(valid && batch<batches && uint32_t(id)<uint32_t(page_width))result=pages[int64_t(batch)*page_stride+id];
        mapped[row*2048+i]=result;
    }
}

#endif

#ifdef USE_ROCM
template <bool PhysicalPages>
void launch_fast_topk512_impl(
    const at::Tensor& score, const int32_t* lengths_ptr,
    const int32_t* row_starts_ptr,
    const int32_t* pages_ptr, int64_t page_stride, int page_width, uint32_t page_bits,
    const int32_t* offsets_ptr,
    int32_t* raw_ptr, int32_t* mapped_ptr, hipStream_t stream) {
  const int64_t rows = score.size(0);
  const int width = static_cast<int>(score.size(1));
  if (rows == 0) return;
  auto cand_keys = at::empty({rows, fast_topk512_detail::kFastCandCap}, score.options().dtype(at::kInt));
  auto cand_ids = at::empty({rows, fast_topk512_detail::kFastCandCap}, score.options().dtype(at::kInt));
  auto meta = at::empty({3, rows}, score.options().dtype(at::kInt));
  auto* ck_ptr = reinterpret_cast<uint32_t*>(cand_keys.data_ptr<int32_t>());
  auto* ci_ptr = cand_ids.data_ptr<int32_t>();
  auto* pv_ptr = reinterpret_cast<uint32_t*>(meta.data_ptr<int32_t>());
  auto* gt_ptr = meta.data_ptr<int32_t>() + rows;
  auto* eq_ptr = meta.data_ptr<int32_t>() + 2 * rows;

  const int cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int target_ctas = std::max(cus * 4, 256);
  const int max_splits = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>(32, (static_cast<int64_t>(width) + 4095) / 4096)));
  const int num_splits = std::min(max_splits, std::max(2, static_cast<int>((target_ctas + rows - 1) / rows)));

  fast_topk512_proposal_kernel<PhysicalPages>
      <<<static_cast<uint32_t>(rows), fast_topk512_detail::kFastProposalThreads, 0, stream>>>(
          score.data_ptr<float>(), score.stride(0), width,
          lengths_ptr, row_starts_ptr, page_width, page_bits,
          pv_ptr, gt_ptr, eq_ptr);
  fast_topk512_compact_kernel<PhysicalPages>
      <<<dim3(static_cast<uint32_t>(num_splits), static_cast<uint32_t>(rows)),
         fast_topk512_detail::kFastCompactThreads, 0, stream>>>(
          score.data_ptr<float>(), score.stride(0), width,
          lengths_ptr, row_starts_ptr, page_width, page_bits,
          pv_ptr, ck_ptr, ci_ptr, gt_ptr, eq_ptr);
  fast_topk512_finalize_kernel<PhysicalPages>
      <<<static_cast<uint32_t>(rows), fast_topk512_detail::kFastFinalizeThreads, 0, stream>>>(
          score.data_ptr<float>(), score.stride(0), width,
          lengths_ptr, row_starts_ptr,
          pages_ptr, page_stride, page_width, page_bits,
          offsets_ptr,
          pv_ptr, ck_ptr, ci_ptr, gt_ptr, eq_ptr,
          raw_ptr, mapped_ptr);
  const auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "Fast TopK512 failed: ", ::cudaGetErrorString(err));
}
#endif

template <int K, bool PhysicalPages = false>
void launch_adaptive_topk(
    const at::Tensor& score, const at::Tensor& lengths, at::Tensor& output,
    const at::Tensor* pages, const at::Tensor* cu, const at::Tensor* starts,
    uint32_t page_bits = 0, const at::Tensor* raw = nullptr,
    const at::Tensor* offsets = nullptr, bool parallel_candidates = false,
    bool long_parallel_candidates = false) {
#ifdef USE_ROCM
  TORCH_CHECK(
      score.size(0) <= std::numeric_limits<int32_t>::max() / K &&
      score.size(1) <= std::numeric_limits<int32_t>::max() &&
      (!pages || pages->size(1) <= std::numeric_limits<int32_t>::max()) &&
      page_bits < 31,
      "Adaptive TopK dimensions/page size exceed int32 indexing");
  auto check_metadata = [&](const at::Tensor* tensor) {
    if (!tensor) return;
    TORCH_CHECK(
        tensor->scalar_type() == at::kInt && tensor->device() == score.device(),
        "Adaptive TopK metadata/output must be int32 on the score device");
  };
  for (const auto* tensor : {&lengths, static_cast<const at::Tensor*>(&output),
                             pages, cu, starts, raw, offsets}) check_metadata(tensor);
  TORCH_CHECK(!starts || starts->is_contiguous(), "row_starts must be contiguous");
  TORCH_CHECK(!offsets || offsets->is_contiguous(), "offsets must be contiguous");
  TORCH_CHECK(!raw || raw->data_ptr() != output.data_ptr(),
              "raw and mapped TopK outputs must not alias");
  const c10::cuda::CUDAGuard device_guard(score.device());
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 64,
              "Adaptive TopK requires a wave64 HIP device");
  if (score.size(0) == 0) return;
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  if constexpr (K == 2048 && !PhysicalPages) {
    if (long_parallel_candidates) {
      auto keys=at::empty({18,4096},score.options().dtype(at::kInt));
      auto ids=at::empty_like(keys);
      auto pivots=at::empty({18},score.options().dtype(at::kInt));
      auto counts=at::empty_like(pivots);
      auto* kp=reinterpret_cast<uint32_t*>(keys.data_ptr<int32_t>());
      auto* pp=reinterpret_cast<uint32_t*>(pivots.data_ptr<int32_t>());
      topk_long_compact_proposal<<<18,1024,0,stream>>>(score.data_ptr<float>(),score.size(1),lengths.data_ptr<int32_t>(),pp,counts.data_ptr<int32_t>());
      topk_long_parallel_compact<<<dim3(128,18),256,0,stream>>>(score.data_ptr<float>(),score.size(1),lengths.data_ptr<int32_t>(),pp,kp,ids.data_ptr<int32_t>(),counts.data_ptr<int32_t>());
      adaptive_topk_kernel<2048,false,false,true><<<18,1024,0,stream>>>(
        score.data_ptr<float>(),score.stride(0),score.size(1),lengths.data_ptr<int32_t>(),nullptr,pages->data_ptr<int32_t>(),pages->stride(0),pages->size(1),cu->data_ptr<int32_t>(),18,
        nullptr,output.data_ptr<int32_t>(),nullptr,false,0,nullptr,nullptr,nullptr,kp,ids.data_ptr<int32_t>(),counts.data_ptr<int32_t>());
      const auto error = cudaGetLastError();
      TORCH_CHECK(error == cudaSuccess, "Long compact TopK failed: ", cudaGetErrorString(error));
      return;
    }
    if (parallel_candidates) {
      auto keys = at::empty({18, 4096}, score.options().dtype(at::kInt));
      auto ids = at::empty_like(keys);
      auto pivots = at::empty({18}, score.options().dtype(at::kInt));
      auto counts = at::empty_like(pivots);
      auto* key_ptr = reinterpret_cast<uint32_t*>(keys.data_ptr<int32_t>());
      auto* pivot_ptr = reinterpret_cast<uint32_t*>(pivots.data_ptr<int32_t>());
      topk_compact_proposal<<<18, 1024, 0, stream>>>(
          score.data_ptr<float>(), score.size(1), lengths.data_ptr<int32_t>(),
          pivot_ptr, counts.data_ptr<int32_t>());
      topk_parallel_compact<<<dim3(16, 18), 256, 0, stream>>>(
          score.data_ptr<float>(), score.size(1), lengths.data_ptr<int32_t>(),
          pivot_ptr, key_ptr, ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>());
      adaptive_topk_kernel<2048, false, false, true><<<18, 1024, 0, stream>>>(
          score.data_ptr<float>(), score.stride(0), score.size(1),
          lengths.data_ptr<int32_t>(), nullptr, pages->data_ptr<int32_t>(),
          pages->stride(0), pages->size(1), cu->data_ptr<int32_t>(), 18,
          nullptr, output.data_ptr<int32_t>(), nullptr, false, 0, nullptr,
          nullptr, nullptr, key_ptr, ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>());
      const auto error = cudaGetLastError();
      TORCH_CHECK(error == cudaSuccess, "Compact TopK failed: ", ::cudaGetErrorString(error));
      return;
    }
  }
  if constexpr (K == 512) {
    // Keep short rows on the single-kernel implementation. The compact
    // stage uses grid.y for the row and needs one physical page table per row.
    if (cu == nullptr && score.size(1) >= 32768 &&
        score.size(0) <= at::cuda::getCurrentDeviceProperties()->maxGridSize[1] &&
        (!PhysicalPages || (pages != nullptr && pages->size(0) == score.size(0)))) {
      launch_fast_topk512_impl<PhysicalPages>(
          score, lengths.data_ptr<int32_t>(),
          starts ? starts->data_ptr<int32_t>() : nullptr,
          pages ? pages->data_ptr<int32_t>() : nullptr,
          pages ? pages->stride(0) : 0,
          pages ? static_cast<int>(pages->size(1)) : 0,
          page_bits,
          offsets ? offsets->data_ptr<int32_t>() : nullptr,
          raw ? raw->data_ptr<int32_t>() : nullptr,
          output.data_ptr<int32_t>(), stream);
      return;
    }
  }
  adaptive_topk_kernel<K, PhysicalPages>
      <<<static_cast<uint32_t>(score.size(0)), adaptive_topk_detail::Threads, 0, stream>>>(
          score.data_ptr<float>(), score.stride(0), static_cast<int>(score.size(1)),
          lengths.data_ptr<int32_t>(), starts ? starts->data_ptr<int32_t>() : nullptr,
          pages ? pages->data_ptr<int32_t>() : nullptr, pages ? pages->stride(0) : 0,
          pages ? static_cast<int>(pages->size(1)) : 0,
          cu ? cu->data_ptr<int32_t>() : nullptr,
          static_cast<int>(pages ? pages->size(0) : score.size(0)),
          raw ? raw->data_ptr<int32_t>() : nullptr, output.data_ptr<int32_t>(),
          nullptr, K != 256, page_bits, offsets ? offsets->data_ptr<int32_t>() : nullptr);
  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "Adaptive TopK failed: ",
              ::cudaGetErrorString(result));
#else
  TORCH_CHECK(false, "Adaptive TopK requires a HIP build");
#endif
}

int get_lightop_topk_backend() {
  static const int backend = [] {
    const char* value = std::getenv("SGL_USE_LIGHTOP_TOPK_BACKAND");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
      return 0;
    }
    if (std::strcmp(value, "1") == 0) {
      return 1;
    }
    if (std::strcmp(value, "2") == 0) {
      return 2;
    }
    TORCH_CHECK(
        false,
        "SGL_USE_LIGHTOP_TOPK_BACKAND must be 0, 1, or 2, but got ",
        value);
    return 0;
  }();
  return backend;
}

bool use_adaptive_topk() {
#ifdef USE_ROCM
  return get_lightop_topk_backend() == 0;
#else
  // The adaptive kernel is HIP-only; preserve CUDA's existing backend 0.
  return false;
#endif
}

__device__ void radix_select_8bit_naive_topk_transform(
    const float* __restrict__ score,
    int32_t length,
    int32_t* __restrict__ dst_page_table,
    const int32_t* __restrict__ src_page_table) {
  const auto tid = threadIdx.x;
  for (auto i = tid; i < kTopK2048; i += kThreadsPerBlock) {
    dst_page_table[i] = (i < length) ? src_page_table[i] : -1;
  }
}

__device__ void radix_select_8bit_naive_topk_transform_ragged(
    const float* __restrict__ score,
    int32_t length,
    int32_t* __restrict__ topk_indices_ragged,
    int32_t offset) {
  const auto tid = threadIdx.x;
  for (auto i = tid; i < kTopK2048; i += kThreadsPerBlock) {
    topk_indices_ragged[i] =
        (i < length) ? static_cast<int32_t>(i) + offset : -1;
  }
}

__device__ __forceinline__ auto radix_select_8bit_convert_to_uint8(float x)
    -> uint8_t {
  __half h = __float2half_rn(x);
  uint16_t bits = __half_as_ushort(h);
  uint16_t key = (bits & 0x8000)
      ? static_cast<uint16_t>(~bits)
      : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ auto radix_select_8bit_convert_to_uint32(float x)
    -> uint32_t {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

template <int kTopK>
__device__ void radix_select_8bit_topk(
    const float* __restrict__ input,
    int* __restrict__ index,
    int row_start,
    int length) {
  static_assert(kTopK > 0 && kTopK <= kTopK2048);
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = 1024;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE =
      kRadixSelect8BitSmemBytes / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = radix_select_8bit_convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (C10_LIKELY(tx < RADIX)) {
        const auto j = 1 << i;
        const auto k = i & 1;
        auto value = s_histogram_buf[k][tx];
        if (tx < RADIX - j) {
          value += s_histogram_buf[k][tx + j];
        }
        s_histogram_buf[k ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };

  run_cumsum();
  if (tx < RADIX && s_histogram[tx] > topk &&
      s_histogram[tx + 1] <= topk) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  __syncthreads();

  const auto threshold_bin = s_threshold_bin_id;
  topk -= s_histogram[threshold_bin + 1];

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(
          radix_select_8bit_convert_to_uint8(input[idx + row_start]));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  } else {
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>(
          radix_select_8bit_convert_to_uint8(raw_input));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        if (C10_LIKELY(pos < SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = idx;
          const auto bin = radix_select_8bit_convert_to_uint32(raw_input);
          const auto sub_bin = (bin >> 24) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    const auto _raw_num_input = s_num_input[r_idx];
    const auto num_input = (_raw_num_input < int(SMEM_INPUT_SIZE))
        ? _raw_num_input
        : int(SMEM_INPUT_SIZE);

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk &&
        s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk - s_histogram[tx + 1];
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    if (topk == 0) {
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto offset = 24 - round * 8;
        const auto bin =
            (radix_select_8bit_convert_to_uint32(input[idx + row_start]) >>
             offset) &
            0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    } else {
      __syncthreads();
      if (tx < RADIX + 1) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto raw_input = input[idx + row_start];
        const auto offset = 24 - round * 8;
        const auto bin =
            (radix_select_8bit_convert_to_uint32(raw_input) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        } else if (bin == threshold_bin) {
          if (round == 3) {
            const auto pos = ::atomicAdd(&s_last_remain, -1);
            if (pos > 0) {
              index[kTopK - pos] = idx;
            }
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (C10_LIKELY(pos < SMEM_INPUT_SIZE)) {
              s_input_idx[r_idx ^ 1][pos] = idx;
              const auto bin = radix_select_8bit_convert_to_uint32(raw_input);
              const auto sub_bin = (bin >> (offset - 8)) & 0xFF;
              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(kThreadsPerBlock)
void topk_transform_decode_kernel_radix_select_8bit(
    const FastTopKParams params,
    int32_t* __restrict__ dst_page_table,
    const int32_t* __restrict__ src_page_table,
    const int64_t src_stride) {
  const auto& [input, _1, _2, lengths, input_stride] = params;
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto row_start = 0;
  const auto length = lengths[bid];
  const auto src_page_entry = src_page_table + bid * src_stride;
  const auto dst_page_entry = dst_page_table + bid * kTopK2048;
  const auto score = input + bid * input_stride;
  if (length <= kTopK2048) {
    return radix_select_8bit_naive_topk_transform(
        score, length, dst_page_entry, src_page_entry);
  } else {
    __shared__ int s_indices[kTopK2048];
    radix_select_8bit_topk<kTopK2048>(
        score, s_indices, row_start, length);
    static_assert(kTopK2048 % kThreadsPerBlock == 0);
    static_assert(kTopK2048 / kThreadsPerBlock == 2);
    const auto idx_0 = tid;
    const auto pos_0 = s_indices[idx_0];
    dst_page_entry[idx_0] = src_page_entry[pos_0];
    const auto idx_1 = tid + kThreadsPerBlock;
    const auto pos_1 = s_indices[idx_1];
    dst_page_entry[idx_1] = src_page_entry[pos_1];
  }
}

__global__ __launch_bounds__(kThreadsPerBlock)
void topk_transform_prefill_kernel_radix_select_8bit(
    const FastTopKParams params,
    int32_t* __restrict__ dst_page_table,
    const int32_t* __restrict__ src_page_table,
    const int64_t src_stride,
    const int32_t* __restrict__ cu_seqlens_q,
    const int64_t prefill_bs) {
  const auto& [input, row_starts, _, lengths, input_stride] = params;
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto length = lengths[bid];
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto dst_page_entry = dst_page_table + bid * kTopK2048;
  const auto score = input + bid * input_stride;

  __shared__ const int32_t* s_src_page_entry;
  if (C10_LIKELY(prefill_bs <= kThreadsPerBlock)) {
    if (tid < prefill_bs) {
      if (bid >= cu_seqlens_q[tid] && bid < cu_seqlens_q[tid + 1]) {
        s_src_page_entry = src_page_table + tid * src_stride;
      }
    }
  } else {
    for (int64_t i = tid; i < prefill_bs; i += kThreadsPerBlock) {
      if (bid >= cu_seqlens_q[i] && bid < cu_seqlens_q[i + 1]) {
        s_src_page_entry = src_page_table + i * src_stride;
      }
    }
  }
  __syncthreads();
  const auto src_page_entry = s_src_page_entry;

  if (length <= kTopK2048) {
    return radix_select_8bit_naive_topk_transform(
        score, length, dst_page_entry, src_page_entry);
  } else {
    __shared__ int s_indices[kTopK2048];
    radix_select_8bit_topk<kTopK2048>(
        score, s_indices, row_start, length);
    static_assert(kTopK2048 % kThreadsPerBlock == 0);
    static_assert(kTopK2048 / kThreadsPerBlock == 2);
    const auto idx_0 = tid;
    const auto pos_0 = s_indices[idx_0];
    dst_page_entry[idx_0] = src_page_entry[pos_0];
    const auto idx_1 = tid + kThreadsPerBlock;
    const auto pos_1 = s_indices[idx_1];
    dst_page_entry[idx_1] = src_page_entry[pos_1];
  }
}

__global__ __launch_bounds__(kThreadsPerBlock)
void topk_transform_ragged_kernel_radix_select_8bit(
    const FastTopKParams params,
    int32_t* __restrict__ topk_indices_ragged,
    const int32_t* __restrict__ topk_indices_offset) {
  const auto& [input, row_starts, _, lengths, input_stride] = params;
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto length = lengths[bid];
  const auto dst_indices_entry = topk_indices_ragged + bid * kTopK2048;
  const auto score = input + bid * input_stride;
  const auto offset = topk_indices_offset[bid];
  if (length <= kTopK2048) {
    return radix_select_8bit_naive_topk_transform_ragged(
        score, length, dst_indices_entry, offset);
  } else {
    __shared__ int s_indices[kTopK2048];
    radix_select_8bit_topk<kTopK2048>(
        score, s_indices, row_start, length);
    static_assert(kTopK2048 % kThreadsPerBlock == 0);
    static_assert(kTopK2048 / kThreadsPerBlock == 2);
    const auto idx_0 = tid;
    const auto pos_0 = s_indices[idx_0];
    dst_indices_entry[idx_0] = pos_0 + offset;
    const auto idx_1 = tid + kThreadsPerBlock;
    const auto pos_1 = s_indices[idx_1];
    dst_indices_entry[idx_1] = pos_1 + offset;
  }
}

template <int kTopK>
__global__ __launch_bounds__(kThreadsPerBlock)
void topk_transform_kernel_radix_select_8bit(
    const FastTopKParams params,
    const int32_t* __restrict__ page_table,
    int32_t* __restrict__ page_indices,
    int32_t* __restrict__ raw_indices,
    int64_t page_table_stride,
    int64_t page_table_size,
    int64_t score_width,
    uint32_t page_bits) {
  static_assert(kTopK == 512 || kTopK == 1024);
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t page_capacity =
      page_table_size * (int64_t{1} << page_bits);
  const int64_t max_length =
      score_width < page_capacity ? score_width : page_capacity;
  const int raw_length = params.lengths[row];
  const int length = raw_length <= 0
      ? 0
      : static_cast<int>(
            raw_length < max_length ? raw_length : max_length);
  const float* scores = params.input + row * params.input_stride;
  const int32_t* page_table_row = page_table + row * page_table_stride;
  int32_t* out_page_indices = page_indices + row * kTopK;
  int32_t* out_raw_indices =
      raw_indices == nullptr ? nullptr : raw_indices + row * kTopK;
  const uint32_t page_mask = (uint32_t{1} << page_bits) - 1u;

  __shared__ int selected_indices[kTopK];
  if (length > kTopK) {
    radix_select_8bit_topk<kTopK>(scores, selected_indices, 0, length);
  }

  for (int output_idx = tid; output_idx < kTopK;
       output_idx += kThreadsPerBlock) {
    const int raw_idx = length <= kTopK
        ? (output_idx < length ? output_idx : -1)
        : selected_indices[output_idx];
    if (out_raw_indices != nullptr) {
      out_raw_indices[output_idx] = raw_idx;
    }
    if (raw_idx < 0 || raw_idx >= length) {
      out_page_indices[output_idx] = -1;
      continue;
    }

    const uint32_t page_idx =
        static_cast<uint32_t>(raw_idx) >> page_bits;
    if (page_idx >= static_cast<uint64_t>(page_table_size)) {
      out_page_indices[output_idx] = -1;
      continue;
    }
    const int32_t physical_page = page_table_row[page_idx];
    if (physical_page < 0) {
      out_page_indices[output_idx] = -1;
      continue;
    }
    out_page_indices[output_idx] =
        (static_cast<uint32_t>(physical_page) << page_bits) |
        (static_cast<uint32_t>(raw_idx) & page_mask);
  }
}

__global__ __launch_bounds__(kThreadsPerBlock)
void topk_transform_kernel_vgpr_select_512(
    const FastTopKParams params,
    const int32_t* __restrict__ page_table,
    int32_t* __restrict__ page_indices,
    int32_t* __restrict__ raw_indices,
    int64_t page_table_stride,
    int64_t page_table_size,
    int64_t score_width,
    uint32_t page_bits) {
  constexpr int kTopK = 512;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t page_capacity =
      page_table_size * (int64_t{1} << page_bits);
  const int64_t max_length =
      score_width < page_capacity ? score_width : page_capacity;
  const int raw_length = params.lengths[row];
  const int length = raw_length <= 0
      ? 0
      : static_cast<int>(
            raw_length < max_length ? raw_length : max_length);
  const float* scores = params.input + row * params.input_stride;

  __shared__ int selected_indices[kTopK];
  extern __shared__ uint32_t candidate_workspace[];
  if (length > kTopK) {
    if (length <= 4 * kThreadsPerBlock) {
      select_kpool_topk_vgpr<kTopK, 4>(
          scores, selected_indices, 0, length, candidate_workspace);
    } else if (length <= 8 * kThreadsPerBlock) {
      select_kpool_topk_vgpr<kTopK, 8>(
          scores, selected_indices, 0, length, candidate_workspace);
    } else if (length <= 16 * kThreadsPerBlock) {
      select_kpool_topk_vgpr<kTopK, 16>(
          scores, selected_indices, 0, length, candidate_workspace);
    } else if (length <= kKPool4VgprMaxLength) {
      select_kpool_topk_vgpr<kTopK, kKPool4VgprItemsPerThread>(
          scores, selected_indices, 0, length, candidate_workspace);
    } else {
      auto identity = [] __device__(int raw_idx) { return raw_idx; };
      topKPerRowJob<
          kThreadsPerBlock,
          2048,
          false,
          false,
          false,
          512>(
          nullptr,
          scores,
          0,
          length,
          selected_indices,
          nullptr,
          1,
          kTopK,
          identity);
    }
  }
  __syncthreads();

  const int32_t* page_table_row = page_table + row * page_table_stride;
  int32_t* out_page_indices = page_indices + row * kTopK;
  int32_t* out_raw_indices =
      raw_indices == nullptr ? nullptr : raw_indices + row * kTopK;
  const uint32_t page_mask = (uint32_t{1} << page_bits) - 1u;

  for (int output_idx = tid; output_idx < kTopK;
       output_idx += kThreadsPerBlock) {
    const int raw_idx = length <= kTopK
        ? (output_idx < length ? output_idx : -1)
        : selected_indices[output_idx];
    if (out_raw_indices != nullptr) {
      out_raw_indices[output_idx] = raw_idx;
    }
    if (raw_idx < 0 || raw_idx >= length) {
      out_page_indices[output_idx] = -1;
      continue;
    }

    const uint32_t page_idx =
        static_cast<uint32_t>(raw_idx) >> page_bits;
    if (page_idx >= static_cast<uint64_t>(page_table_size)) {
      out_page_indices[output_idx] = -1;
      continue;
    }
    const int32_t physical_page = page_table_row[page_idx];
    if (physical_page < 0) {
      out_page_indices[output_idx] = -1;
      continue;
    }
    out_page_indices[output_idx] =
        (static_cast<uint32_t>(physical_page) << page_bits) |
        (static_cast<uint32_t>(raw_idx) & page_mask);
  }
}

constexpr int kSparseMaskTile = 16;

__device__ __forceinline__ uint32_t sparse_mask_valid_bits(
    int valid_count) {
  return valid_count >= kSparseMaskTile
      ? 0xffffu
      : ((uint32_t{1} << valid_count) - 1u);
}

__device__ void sparse_mask_exact_topk(
    const float* __restrict__ values,
    const int16_t* __restrict__ nonzero_mask,
    int length,
    int* __restrict__ selected_indices) {
  constexpr int kRadix = 256;
  constexpr uint32_t kZeroKey = 0x80000000u;

  alignas(128) __shared__ int histogram_buf[2][kRadix + 1];
  alignas(128) __shared__ int remaining;
  alignas(128) __shared__ int threshold_digit;
  alignas(128) __shared__ int higher_count;
  alignas(128) __shared__ uint32_t prefix;
  alignas(128) __shared__ uint32_t prefix_mask;
  // Use a deterministic per-thread prefix assignment for the final emit.
  // Atomically reserving output slots lets equal-score tokens race across
  // waves, so CUDA Graph replay can select a different subset of a large
  // zero tie.  These scans preserve the exact threshold while making both
  // the selected tie subset and output layout replay-stable.
  alignas(128) __shared__ int above_prefix[kThreadsPerBlock + 1];
  alignas(128) __shared__ int tie_prefix[kThreadsPerBlock + 1];
  alignas(128) __shared__ int sparse_fast_path;
  alignas(128) __shared__ int sparse_fast_positive_count;

  const int tid = threadIdx.x;

  // Production MQA logits are overwhelmingly +0.  If every strictly
  // positive value fits in TopK and +0 supplies the remaining slots, the
  // exact threshold is known without four full radix passes.  Negative values
  // cannot enter the result in this case.  All other distributions continue
  // through the generic exact selector below.
  const int fast_num_mask_tiles =
      (length + kSparseMaskTile - 1) / kSparseMaskTile;
  int local_positive = 0;
  int local_zero = 0;
  for (int tile = tid; tile < fast_num_mask_tiles;
       tile += kThreadsPerBlock) {
    const int tile_start = tile * kSparseMaskTile;
    const int remaining_in_row = length - tile_start;
    const int valid_count = remaining_in_row < kSparseMaskTile
        ? remaining_in_row
        : kSparseMaskTile;
    const uint32_t valid_bits = sparse_mask_valid_bits(valid_count);
    uint32_t stored_bits =
        static_cast<uint16_t>(nonzero_mask[tile]) & valid_bits;
    local_zero += valid_count - __popc(stored_bits);
    while (stored_bits != 0u) {
      const int bit = __ffs(stored_bits) - 1;
      stored_bits &= stored_bits - 1u;
      const uint32_t key = radix_select_8bit_convert_to_uint32(
          values[tile_start + bit]);
      local_positive += key > kZeroKey;
    }
  }

  if (tid == 0) {
    above_prefix[0] = 0;
    tie_prefix[0] = 0;
  }
  above_prefix[tid + 1] = local_positive;
  tie_prefix[tid + 1] = local_zero;
  __syncthreads();

#pragma unroll 10
  for (int offset = 1; offset <= kThreadsPerBlock; offset <<= 1) {
    const int positive_value = above_prefix[tid + 1];
    const int zero_value = tie_prefix[tid + 1];
    const int positive_add =
        tid + 1 >= offset ? above_prefix[tid + 1 - offset] : 0;
    const int zero_add =
        tid + 1 >= offset ? tie_prefix[tid + 1 - offset] : 0;
    __syncthreads();
    above_prefix[tid + 1] = positive_value + positive_add;
    tie_prefix[tid + 1] = zero_value + zero_add;
    __syncthreads();
  }

  if (tid == 0) {
    const int positive_count = above_prefix[kThreadsPerBlock];
    const int zero_count = tie_prefix[kThreadsPerBlock];
    sparse_fast_positive_count = positive_count;
    sparse_fast_path =
        positive_count <= kTopK2048 &&
        positive_count + zero_count >= kTopK2048;
  }
  __syncthreads();

  if (sparse_fast_path != 0) {
    int positive_pos = above_prefix[tid];
    int zero_pos = tie_prefix[tid];
    const int zero_needed = kTopK2048 - sparse_fast_positive_count;
    for (int tile = tid; tile < fast_num_mask_tiles;
         tile += kThreadsPerBlock) {
      const int tile_start = tile * kSparseMaskTile;
      const int remaining_in_row = length - tile_start;
      const int valid_count = remaining_in_row < kSparseMaskTile
          ? remaining_in_row
          : kSparseMaskTile;
      const uint32_t valid_bits = sparse_mask_valid_bits(valid_count);
      uint32_t stored_bits =
          static_cast<uint16_t>(nonzero_mask[tile]) & valid_bits;
      uint32_t zero_bits = valid_bits & ~stored_bits;

      while (stored_bits != 0u) {
        const int bit = __ffs(stored_bits) - 1;
        stored_bits &= stored_bits - 1u;
        const int raw_index = tile_start + bit;
        const uint32_t key = radix_select_8bit_convert_to_uint32(
            values[raw_index]);
        if (key > kZeroKey) {
          selected_indices[positive_pos++] = raw_index;
        }
      }
      while (zero_bits != 0u) {
        const int bit = __ffs(zero_bits) - 1;
        zero_bits &= zero_bits - 1u;
        if (zero_pos < zero_needed) {
          selected_indices[
              sparse_fast_positive_count + zero_pos] = tile_start + bit;
        }
        ++zero_pos;
      }
    }
    __syncthreads();
    return;
  }

  if (tid == 0) {
    remaining = kTopK2048;
    prefix = 0u;
    prefix_mask = 0u;
  }
  __syncthreads();

#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    auto& histogram = histogram_buf[0];
    if (tid < kRadix + 1) histogram[tid] = 0;
    __syncthreads();

    const int shift = 24 - round * 8;
    const uint32_t current_prefix = prefix;
    const uint32_t current_prefix_mask = prefix_mask;
    const int num_mask_tiles =
        (length + kSparseMaskTile - 1) / kSparseMaskTile;

    for (int tile = tid; tile < num_mask_tiles;
         tile += kThreadsPerBlock) {
      const int tile_start = tile * kSparseMaskTile;
      const int remaining_in_row = length - tile_start;
      const int valid_count = remaining_in_row < kSparseMaskTile
          ? remaining_in_row
          : kSparseMaskTile;
      const uint32_t valid_bits = sparse_mask_valid_bits(valid_count);
      uint32_t stored_bits =
          static_cast<uint16_t>(nonzero_mask[tile]) & valid_bits;
      const int implicit_zero_count =
          valid_count - __popc(stored_bits);

      if (implicit_zero_count > 0 &&
          (kZeroKey & current_prefix_mask) == current_prefix) {
        atomicAdd(
            &histogram[(kZeroKey >> shift) & 0xffu],
            implicit_zero_count);
      }

      while (stored_bits != 0u) {
        const int bit = __ffs(stored_bits) - 1;
        stored_bits &= stored_bits - 1u;
        const uint32_t key = radix_select_8bit_convert_to_uint32(
            values[tile_start + bit]);
        if ((key & current_prefix_mask) == current_prefix) {
          atomicAdd(&histogram[(key >> shift) & 0xffu], 1);
        }
      }
    }
    __syncthreads();

#pragma unroll 8
    for (int step = 0; step < 8; ++step) {
      if (tid < kRadix) {
        const int offset = 1 << step;
        const int src = step & 1;
        int value = histogram_buf[src][tid];
        if (tid + offset < kRadix) {
          value += histogram_buf[src][tid + offset];
        }
        histogram_buf[src ^ 1][tid] = value;
      }
      __syncthreads();
    }

    if (tid < kRadix && histogram_buf[0][tid] >= remaining &&
        histogram_buf[0][tid + 1] < remaining) {
      threshold_digit = tid;
      higher_count = histogram_buf[0][tid + 1];
    }
    __syncthreads();

    if (tid == 0) {
      remaining -= higher_count;
      prefix |= static_cast<uint32_t>(threshold_digit) << shift;
      prefix_mask |= 0xffu << shift;
    }
    __syncthreads();
  }

  const uint32_t threshold_key = prefix;
  const int tie_base = kTopK2048 - remaining;
  const int num_mask_tiles =
      (length + kSparseMaskTile - 1) / kSparseMaskTile;

  int local_above = 0;
  int local_ties = 0;
  for (int tile = tid; tile < num_mask_tiles;
       tile += kThreadsPerBlock) {
    const int tile_start = tile * kSparseMaskTile;
    const int remaining_in_row = length - tile_start;
    const int valid_count = remaining_in_row < kSparseMaskTile
        ? remaining_in_row
        : kSparseMaskTile;
    const uint32_t valid_bits = sparse_mask_valid_bits(valid_count);
    uint32_t stored_bits =
        static_cast<uint16_t>(nonzero_mask[tile]) & valid_bits;
    const uint32_t zero_bits = valid_bits & ~stored_bits;
    if (kZeroKey > threshold_key) {
      local_above += __popc(zero_bits);
    } else if (kZeroKey == threshold_key) {
      local_ties += __popc(zero_bits);
    }

    while (stored_bits != 0u) {
      const int bit = __ffs(stored_bits) - 1;
      stored_bits &= stored_bits - 1u;
      const int raw_index = tile_start + bit;
      const uint32_t key =
          radix_select_8bit_convert_to_uint32(values[raw_index]);
      if (key > threshold_key) {
        ++local_above;
      } else if (key == threshold_key) {
        ++local_ties;
      }
    }
  }

  if (tid == 0) {
    above_prefix[0] = 0;
    tie_prefix[0] = 0;
  }
  above_prefix[tid + 1] = local_above;
  tie_prefix[tid + 1] = local_ties;
  __syncthreads();

#pragma unroll 10
  for (int offset = 1; offset <= kThreadsPerBlock; offset <<= 1) {
    const int above_value = above_prefix[tid + 1];
    const int tie_value = tie_prefix[tid + 1];
    const int above_add =
        tid + 1 >= offset ? above_prefix[tid + 1 - offset] : 0;
    const int tie_add =
        tid + 1 >= offset ? tie_prefix[tid + 1 - offset] : 0;
    __syncthreads();
    above_prefix[tid + 1] = above_value + above_add;
    tie_prefix[tid + 1] = tie_value + tie_add;
    __syncthreads();
  }

  int above_pos = above_prefix[tid];
  int tie_pos = tie_prefix[tid];
  for (int tile = tid; tile < num_mask_tiles;
       tile += kThreadsPerBlock) {
    const int tile_start = tile * kSparseMaskTile;
    const int remaining_in_row = length - tile_start;
    const int valid_count = remaining_in_row < kSparseMaskTile
        ? remaining_in_row
        : kSparseMaskTile;
    const uint32_t valid_bits = sparse_mask_valid_bits(valid_count);
    uint32_t stored_bits =
        static_cast<uint16_t>(nonzero_mask[tile]) & valid_bits;
    uint32_t zero_bits = valid_bits & ~stored_bits;

    if (kZeroKey > threshold_key) {
      while (zero_bits != 0u) {
        const int bit = __ffs(zero_bits) - 1;
        zero_bits &= zero_bits - 1u;
        if (above_pos < tie_base) {
          selected_indices[above_pos] = tile_start + bit;
        }
        ++above_pos;
      }
    } else if (kZeroKey == threshold_key) {
      while (zero_bits != 0u) {
        const int bit = __ffs(zero_bits) - 1;
        zero_bits &= zero_bits - 1u;
        if (tie_pos < remaining) {
          selected_indices[tie_base + tie_pos] = tile_start + bit;
        }
        ++tie_pos;
      }
    }

    while (stored_bits != 0u) {
      const int bit = __ffs(stored_bits) - 1;
      stored_bits &= stored_bits - 1u;
      const int raw_index = tile_start + bit;
      const uint32_t key =
          radix_select_8bit_convert_to_uint32(values[raw_index]);
      if (key > threshold_key) {
        if (above_pos < tie_base) {
          selected_indices[above_pos] = raw_index;
        }
        ++above_pos;
      } else if (key == threshold_key) {
        if (tie_pos < remaining) {
          selected_indices[tie_base + tie_pos] = raw_index;
        }
        ++tie_pos;
      }
    }
  }
  __syncthreads();
}

__global__ __launch_bounds__(kThreadsPerBlock)
void topk_transform_decode_kernel_sparse_mask(
    const FastTopKParams params,
    const int16_t* __restrict__ nonzero_mask,
    int64_t mask_stride,
    int32_t* __restrict__ dst_page_table,
    const int32_t* __restrict__ src_page_table,
    int64_t src_stride) {
  const auto& [input, _1, _2, lengths, input_stride] = params;
  const int64_t row = blockIdx.x;
  const int length = lengths[row];
  const float* values = input + row * input_stride;
  const int16_t* mask = nonzero_mask + row * mask_stride;
  int32_t* dst = dst_page_table + row * kTopK2048;
  const int32_t* src = src_page_table + row * src_stride;

  if (length <= kTopK2048) {
    return radix_select_8bit_naive_topk_transform(
        values, length, dst, src);
  }

  __shared__ int selected_indices[kTopK2048];
  sparse_mask_exact_topk(values, mask, length, selected_indices);
  const int tid = threadIdx.x;
  dst[tid] = src[selected_indices[tid]];
  dst[tid + kThreadsPerBlock] =
      src[selected_indices[tid + kThreadsPerBlock]];
}

__global__ __launch_bounds__(kThreadsPerBlock)
void topk_transform_prefill_kernel_sparse_mask(
    const FastTopKParams params,
    const int16_t* __restrict__ nonzero_mask,
    int64_t mask_stride,
    int32_t* __restrict__ dst_page_table,
    const int32_t* __restrict__ src_page_table,
    int64_t src_stride,
    const int32_t* __restrict__ cu_seqlens_q,
    int64_t prefill_bs) {
  const auto& [input, _1, _2, lengths, input_stride] = params;
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int length = lengths[row];
  const float* values = input + row * input_stride;
  const int16_t* mask = nonzero_mask + row * mask_stride;
  int32_t* dst = dst_page_table + row * kTopK2048;

  __shared__ const int32_t* src;
  if (prefill_bs <= kThreadsPerBlock) {
    if (tid < prefill_bs && row >= cu_seqlens_q[tid] &&
        row < cu_seqlens_q[tid + 1]) {
      src = src_page_table + tid * src_stride;
    }
  } else {
    for (int64_t i = tid; i < prefill_bs; i += kThreadsPerBlock) {
      if (row >= cu_seqlens_q[i] && row < cu_seqlens_q[i + 1]) {
        src = src_page_table + i * src_stride;
      }
    }
  }
  __syncthreads();

  if (length <= kTopK2048) {
    return radix_select_8bit_naive_topk_transform(
        values, length, dst, src);
  }

  __shared__ int selected_indices[kTopK2048];
  sparse_mask_exact_topk(values, mask, length, selected_indices);
  dst[tid] = src[selected_indices[tid]];
  dst[tid + kThreadsPerBlock] =
      src[selected_indices[tid + kThreadsPerBlock]];
}

template <int kTopK, int kFinalSortTopK, int kNumThreadsPerBlock, bool useRadixSort>
__global__ __launch_bounds__(kNumThreadsPerBlock)
void topk_transform_kernel_lightop(
    FastTopKParams params,
    const int32_t* __restrict__ page_table,
    int32_t* __restrict__ page_indices,
    int32_t* __restrict__ raw_indices,
    int64_t page_table_stride,
    int64_t page_table_size,
    int64_t score_width,
    uint32_t page_bits) {
  const int bid = blockIdx.x;
  const int64_t page_capacity = page_table_size * (int64_t{1} << page_bits);
  const int64_t max_length = score_width < page_capacity ? score_width : page_capacity;
  const int raw_length = params.lengths[bid];
  const int length =
      raw_length <= 0 ? 0 : static_cast<int>(raw_length < max_length ? raw_length : max_length);
  int32_t* out_page_indices = page_indices + bid * kTopK;
  int32_t* out_raw_indices =
      raw_indices == nullptr ? nullptr : raw_indices + bid * kTopK;
  const float* logits = params.input + bid * params.input_stride;
  const int32_t* page_table_row = page_table + bid * page_table_stride;
  const uint32_t page_mask = (1u << page_bits) - 1u;

  auto transform_func = [&](int raw_idx) {
    const uint32_t page_idx = static_cast<uint32_t>(raw_idx) >> page_bits;
    if (page_idx >= static_cast<uint64_t>(page_table_size)) {
      return -1;
    }
    const int32_t physical_page = page_table_row[page_idx];
    if (physical_page < 0) {
      return -1;
    }
    const uint32_t transformed =
        (static_cast<uint32_t>(physical_page) << page_bits) |
        (static_cast<uint32_t>(raw_idx) & page_mask);
    return static_cast<int32_t>(transformed);
  };
  topKPerRowJob<
      kNumThreadsPerBlock, 2048, useRadixSort, false, false, kFinalSortTopK>(
      nullptr,
      logits,
      0,
      length,
      out_page_indices,
      nullptr,
      1,
      kTopK,
      transform_func,
      out_raw_indices);
}

constexpr int kKPoolTokenTopK = 2048;

__device__ __forceinline__ int32_t transform_kpool_token_index(
    int raw_idx,
    const int32_t* page_table,
    int64_t page_table_stride,
    int64_t page_table_rows,
    int64_t page_table_cols,
    int page_row,
    int32_t ragged_offset) {
  if (raw_idx < 0) return -1;
  if (page_table) {
    if (page_row < 0 || page_row >= page_table_rows ||
        raw_idx >= page_table_cols) return -1;
    return page_table[
        static_cast<int64_t>(page_row) * page_table_stride + raw_idx];
  }
  return static_cast<int32_t>(raw_idx + ragged_offset);
}

struct KPoolMinimumKey {
  __device__ __forceinline__ uint32_t operator()(uint32_t a, uint32_t b) const {
    return a < b ? a : b;
  }
};

__device__ __forceinline__ uint64_t kpool_ballot(bool predicate) {
#ifdef USE_ROCM
  return __ballot(predicate);
#else
  return __ballot_sync(0xffffffffu, predicate);
#endif
}

__device__ __forceinline__ uint32_t kpool_shuffle_xor(uint32_t value, int distance) {
#ifdef USE_ROCM
  // Fixed exchanges avoid general lane-addressed LDS permutations.
  switch (distance) {
    case 1: return __builtin_amdgcn_mov_dpp(value, 0xb1, 0xf, 0xf, false);
    case 2: return __builtin_amdgcn_mov_dpp(value, 0x4e, 0xf, 0xf, false);
    case 4: return __builtin_amdgcn_mov_dpp(
        __builtin_amdgcn_mov_dpp(value, 0x141, 0xf, 0xf, false), 0x1b, 0xf, 0xf, false);
    case 8: return __builtin_amdgcn_mov_dpp(
        __builtin_amdgcn_mov_dpp(value, 0x140, 0xf, 0xf, false), 0x141, 0xf, 0xf, false);
    case 16: return __builtin_amdgcn_ds_swizzle(value, 0x401f);
    default: return __shfl_xor(value, distance);
  }
#else
  return __shfl_xor_sync(0xffffffffu, value, distance);
#endif
}

constexpr int kKPoolThreads = 1024;

template <int N>
__device__ __forceinline__ void sort_kpool_keys(
    uint64_t (&keys)[(N + kKPoolThreads - 1) / kKPoolThreads],
    uint64_t* workspace) {
  constexpr int Items = (N + kKPoolThreads - 1) / kKPoolThreads;
  const int tid = threadIdx.x;
#pragma unroll
  for (int size = 2; size <= N; size <<= 1) {
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      uint64_t next[Items];
      if (stride >= WARP_SIZE && stride < kKPoolThreads) {
#pragma unroll
        for (int item = 0; item < Items; ++item) {
          const int index = tid + item * kKPoolThreads;
          if (index < N) workspace[index] = keys[item];
        }
        __syncthreads();
      }
#pragma unroll
      for (int item = 0; item < Items; ++item) {
        const int index = tid + item * kKPoolThreads;
        uint64_t peer;
        if (stride >= kKPoolThreads) {
          peer = keys[item ^ (stride / kKPoolThreads)];
        } else if (stride >= WARP_SIZE) {
          peer = index < N ? workspace[index ^ stride] : uint64_t{0};
        } else {
          const uint32_t lo = kpool_shuffle_xor(static_cast<uint32_t>(keys[item]), stride);
          const uint32_t hi = kpool_shuffle_xor(static_cast<uint32_t>(keys[item] >> 32), stride);
          peer = (static_cast<uint64_t>(hi) << 32) | lo;
        }
        const bool take_max = ((index & size) == 0) == ((index & stride) == 0);
        next[item] = take_max ? (keys[item] > peer ? keys[item] : peer)
                              : (keys[item] < peer ? keys[item] : peer);
      }
      if (stride >= WARP_SIZE && stride < kKPoolThreads) __syncthreads();
#pragma unroll
      for (int item = 0; item < Items; ++item) keys[item] = next[item];
    }
  }
}

template <int K>
__device__ void canonicalize_kpool_topk(
    const float* input, int32_t* selected_groups,
    int row_start, int length, bool repair_boundary_ties) {
  if (length <= 1) return;
  constexpr int Items = (K + kKPoolThreads - 1) / kKPoolThreads;
#ifndef USE_ROCM
  using Reduce = cub::BlockReduce<uint32_t, kKPoolThreads>;
#else
  using Reduce = hipcub::BlockReduce<uint32_t, kKPoolThreads>;
#endif
  __shared__ typename Reduce::TempStorage reduce_storage;
  __shared__ uint32_t threshold_key;
  __shared__ int better_count;
  constexpr int Waves = kKPoolThreads / WARP_SIZE;
  __shared__ int tie_offsets[Waves];
  const int tid = threadIdx.x;
  if (length > K && repair_boundary_ties) {
    // Save all old IDs before the intermediate shared compaction overwrites them.
    int groups[Items];
    uint32_t keys[Items];
    uint32_t minimum = 0xffffffffu;
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      const int index = tid + item * kKPoolThreads;
      const int group = index < K ? selected_groups[index] : -1;
      groups[item] = group;
      keys[item] = group >= 0 && group < length
          ? kpool_descending_key(input[row_start + group]) : 0xffffffffu;
      minimum = keys[item] < minimum ? keys[item] : minimum;
    }
    minimum = Reduce(reduce_storage).Reduce(minimum, KPoolMinimumKey{});
    if (tid == 0) { threshold_key = minimum; better_count = 0; }
    __syncthreads();
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      if (groups[item] >= 0 && groups[item] < length && keys[item] > threshold_key)
        selected_groups[atomicAdd(&better_count, 1)] = groups[item];
    }
    __syncthreads();
    const int wave = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    const int range_size = (length + Waves - 1) / Waves;
    const int begin = wave * range_size;
    const int end = begin + range_size < length ? begin + range_size : length;
    int equal_count = 0;
    for (int base = begin; base < end; base += WARP_SIZE) {
      const int id = base + lane;
      equal_count += __popcll(kpool_ballot(id < end &&
          kpool_descending_key(input[row_start + id]) == threshold_key));
    }
    if (lane == 0) tie_offsets[wave] = equal_count;
    __syncthreads();
    if (tid == 0) {
      int prefix = 0;
      for (int w = 0; w < Waves; ++w) {
        const int count = tie_offsets[w]; tie_offsets[w] = prefix; prefix += count;
      }
    }
    __syncthreads();
    const int ties_needed = K - better_count;
    const uint64_t lower_lanes = lane ? (uint64_t{1} << lane) - 1 : 0;
    int tie_pos = tie_offsets[wave];
    for (int base = begin; base < end && tie_pos < ties_needed; base += WARP_SIZE) {
      const int id = base + lane;
      const bool equal = id < end && kpool_descending_key(input[row_start + id]) == threshold_key;
      const uint64_t votes = kpool_ballot(equal);
      const int rank = tie_pos + __popcll(votes & lower_lanes);
      if (equal && rank < ties_needed) selected_groups[better_count + rank] = id;
      tie_pos += __popcll(votes);
    }
    __syncthreads();
  }
  __shared__ uint64_t workspace[K];
  uint64_t keys[Items];
#pragma unroll
  for (int item = 0; item < Items; ++item) {
    const int index = tid + item * kKPoolThreads;
    const int group = index < K ? selected_groups[index] : -1;
    keys[item] = group >= 0 && group < length
        ? (static_cast<uint64_t>(kpool_descending_key(input[row_start + group])) << 32) |
              static_cast<uint32_t>(~static_cast<uint32_t>(group)) : uint64_t{0};
  }
  sort_kpool_keys<K>(keys, workspace);
#pragma unroll
  for (int item = 0; item < Items; ++item) {
    const int index = tid + item * kKPoolThreads;
    if (index < K) selected_groups[index] = keys[item]
        ? static_cast<int32_t>(~static_cast<uint32_t>(keys[item])) : -1;
  }
  __syncthreads();
}

__device__ __forceinline__ int kpool_coarse_bin(float value) {
  uint16_t bits = __half_as_ushort(__float2half(value));
  bits = (bits & 0x8000u) ? bits : static_cast<uint16_t>(~bits & 0x7fffu);
  return bits >> 4;
}

// Whole coarse buckets are compacted in score order. Exact comparisons only
// rank within each small bucket, avoiding a full-block sort in long rows.
// Candidate and bucket sizes are certified before any bounded-buffer write.
template <int K>
__device__ bool select_sorted_kpool_topk(
    const float* input, int length, int32_t* selected_groups) {
  constexpr int Capacity = 2 * K;
  constexpr int Bins = 4096;
#ifndef USE_ROCM
  using Scan = cub::BlockScan<int, kKPoolThreads>;
#else
  using Scan = hipcub::BlockScan<int, kKPoolThreads>;
#endif
  __shared__ union {
    struct { int starts[Bins + 1]; int cursors[Bins]; } bins;
    typename Scan::TempStorage scan;
  } hist;
  __shared__ uint64_t candidates[Capacity];
  __shared__ int boundary_bin, candidate_count, has_special;
  const int tid = threadIdx.x;
  if (length <= Capacity) {
    if (tid == 0) candidate_count = length;
    for (int index = tid; index < Capacity; index += kKPoolThreads) {
      candidates[index] = index < length
          ? (static_cast<uint64_t>(kpool_descending_key(input[index])) << 32) |
                static_cast<uint32_t>(~static_cast<uint32_t>(index)) : uint64_t{0};
    }
    __syncthreads();
    constexpr int Items = (Capacity + kKPoolThreads - 1) / kKPoolThreads;
    uint64_t keys[Items];
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      const int index = tid + item * kKPoolThreads;
      keys[item] = index < Capacity ? candidates[index] : uint64_t{0};
    }
    sort_kpool_keys<Capacity>(keys, candidates);
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      const int index = tid + item * kKPoolThreads;
      if (index < K) selected_groups[index] = keys[item]
          ? static_cast<int32_t>(~static_cast<uint32_t>(keys[item])) : -1;
    }
    __syncthreads();
    return true;
  }

  if (tid == 0) has_special = 0;
  for (int i = tid; i < Bins; i += kKPoolThreads) hist.bins.cursors[i] = 0;
  __syncthreads();
  vectorized_process(tid, kKPoolThreads, input, length, [&](float value, int) {
    const int bin = kpool_coarse_bin(value);
#ifdef USE_ROCM
    // Aggregate the dominant +0 plateau; ordinary nonzero bins stay direct.
    constexpr int ZeroBin = 0x7fff >> 4;
    const uint64_t zeros = kpool_ballot(bin == ZeroBin);
    if (bin == ZeroBin) {
      const int leader = __ffsll(static_cast<unsigned long long>(zeros)) - 1;
      if (tid % WARP_SIZE == leader) atomicAdd(&hist.bins.cursors[bin], __popcll(zeros));
    } else {
      atomicAdd(&hist.bins.cursors[bin], 1);
    }
#else
    atomicAdd(&hist.bins.cursors[bin], 1);
#endif
  });
  __syncthreads();
  constexpr int BinItems = Bins / kKPoolThreads;
  int counts[BinItems], prefixes[BinItems], total;
#pragma unroll
  for (int i = 0; i < BinItems; ++i) {
    const int bin = tid * BinItems + i;
    counts[i] = hist.bins.cursors[bin];
    // Infinity bins also contain rounded overflow and NaN payloads. Route
    // these rare rows to full-FP32 selection without per-value NaN checks.
    if ((bin < Bins / 64 || bin >= Bins - Bins / 64) && counts[i])
      atomicExch(&has_special, 1);
  }
  __syncthreads();
  if (has_special) return false;
  Scan(hist.scan).ExclusiveSum(counts, prefixes, total);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < BinItems; ++i) {
    const int bin = tid * BinItems + i;
    hist.bins.starts[bin] = prefixes[i];
    hist.bins.cursors[bin] = prefixes[i];
    if (prefixes[i] < K && prefixes[i] + counts[i] >= K) {
      boundary_bin = bin;
      candidate_count = prefixes[i] + counts[i];
    }
  }
  if (tid == 0) hist.bins.starts[Bins] = length;
  __syncthreads();
  const int cutoff = boundary_bin;
  if (candidate_count > Capacity ||
      hist.bins.starts[cutoff + 1] - hist.bins.starts[cutoff] > 512) return false;

  vectorized_process(tid, kKPoolThreads, input, length, [&](float value, int id) {
    const int bin = kpool_coarse_bin(value);
    if (bin <= cutoff) {
      const int pos = atomicAdd(&hist.bins.cursors[bin], 1);
      candidates[pos] = (static_cast<uint64_t>(kpool_descending_key(value)) << 32) |
          static_cast<uint32_t>(~static_cast<uint32_t>(id));
    }
  });
  __syncthreads();
  // Candidates already occupy score-ordered coarse buckets. Exact rank
  // comparisons stay inside each small bucket; the immutable composite keys
  // make both ties and output positions independent of atomic arrival order.
  for (int pos = tid; pos < candidate_count; pos += kKPoolThreads) {
    const uint64_t key = candidates[pos];
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u)
        ? ordered & 0x7fffffffu : ~ordered;
    const int bin = kpool_coarse_bin(__uint_as_float(bits));
    const int begin = hist.bins.starts[bin], end = hist.bins.starts[bin + 1];
    int rank = begin;
    #pragma unroll 4
    for (int other = begin; other < end; ++other) rank += candidates[other] > key;
    if (rank < K) selected_groups[rank] = static_cast<int32_t>(~static_cast<uint32_t>(key));
  }
  __syncthreads();
  return true;
}

template <int kKPoolSize>
__global__ __launch_bounds__(kKPoolThreads)
void fused_kpool_topk_transform_kernel(
    FastTopKParams params,
    int32_t* __restrict__ output,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ topk_indices_offset,
    const int32_t* __restrict__ page_table_row_index,
    int64_t output_stride,
    int64_t page_table_stride,
    int64_t page_table_rows,
    int64_t page_table_cols,
    int score_cols,
    int rows) {
  static_assert(kKPoolSize == 4 || kKPoolSize == 16);
  constexpr int kKPoolGroupTopK = kKPoolTokenTopK / kKPoolSize;
  constexpr int kKPoolOutputCols = kKPoolTokenTopK + kKPoolSize - 1;
  const int bid = blockIdx.x;
  int32_t* out_row = output + static_cast<int64_t>(bid) * output_stride;

  if (bid >= rows) {
    vectorized_write<int32_t, int>(
        threadIdx.x,
        kKPoolThreads,
        out_row,
        kKPoolOutputCols,
        [] __device__(int) { return -1; });
    return;
  }

  int row_start = params.row_starts ? params.row_starts[bid] : 0;
  row_start = row_start < 0 ? 0 : row_start;
  const int max_length = score_cols > row_start ? score_cols - row_start : 0;
  int length = params.lengths[bid];
  length = length < 0 ? 0 : (length < max_length ? length : max_length);
  const int row_end = row_start + length;
  const float* logits =
      params.input + static_cast<int64_t>(bid) * params.input_stride;

  __shared__ int32_t selected_groups[kKPoolGroupTopK];
  __shared__ int boundary_tie_repair;
  if (threadIdx.x == 0) boundary_tie_repair = 0;
  const bool sorted = select_sorted_kpool_topk<kKPoolGroupTopK>(
      logits + row_start, length, selected_groups);
  if (!sorted) {
    auto identity = [] __device__(int raw_idx) { return raw_idx; };
    topKPerRowJob<kKPoolThreads, 2048, false, false, false, 512, true, true>(
        nullptr, logits, row_start, row_end, selected_groups, nullptr, 1,
        kKPoolGroupTopK, identity, nullptr, &boundary_tie_repair);
    __syncthreads();
    canonicalize_kpool_topk<kKPoolGroupTopK>(
        logits, selected_groups, row_start, length, boundary_tie_repair != 0);
  }

  const int history_groups =
      length < kKPoolGroupTopK ? length : kKPoolGroupTopK;
  const int history_len = history_groups * kKPoolSize;
  const int tail_count = seq_lens[bid] % kKPoolSize;
  const int tail_start = length * kKPoolSize;
  const int page_row = page_table_row_index ? page_table_row_index[bid] : bid;
  const int32_t ragged_offset =
      topk_indices_offset ? topk_indices_offset[bid] : 0;
  const int32_t* selected_groups_ptr = selected_groups;

  vectorized_write<int32_t, int>(
      threadIdx.x,
      kKPoolThreads,
      out_row,
      kKPoolOutputCols,
      [=] __device__(int col) {
        int raw_idx = -1;
        if (col < history_len) {
          const int group_rank = col / kKPoolSize;
          const int group_offset = col % kKPoolSize;
          raw_idx =
              selected_groups_ptr[group_rank] * kKPoolSize + group_offset;
        } else {
          const int tail_offset = col - history_len;
          if (tail_offset >= 0 && tail_offset < tail_count) {
            raw_idx = tail_start + tail_offset;
          }
        }
        return transform_kpool_token_index(
            raw_idx,
            page_table,
            page_table_stride,
            page_table_rows,
            page_table_cols,
            page_row,
            ragged_offset);
      });
}
} // namespace

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")

void fast_topk_interface(
    const at::Tensor& score, at::Tensor& indices, const at::Tensor& lengths, std::optional<at::Tensor> row_starts_opt) {
  CHECK_CUDA(score);
  CHECK_CUDA(indices);
  if (row_starts_opt.has_value()) CHECK_CUDA(row_starts_opt.value());
  CHECK_CUDA(lengths);
  
  const auto params = get_params(score, lengths, row_starts_opt, indices);
  const auto B = score.size(0);
  const int topK = indices.size(1);
  const size_t dynamic_smem = topK * sizeof(int);
  
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};

  bool use_radix = score.size(1) > 200000;

  if (use_radix) {
    setup_kernel_smem_once<fused_topk_kernel<kThreadsPerBlock, true>>(dynamic_smem);
    fused_topk_kernel<kThreadsPerBlock, true><<<grid, block, dynamic_smem, stream>>>(params, topK);
  } else {
    setup_kernel_smem_once<fused_topk_kernel<kThreadsPerBlock, false>>(dynamic_smem);
    fused_topk_kernel<kThreadsPerBlock, false><<<grid, block, dynamic_smem, stream>>>(params, topK);
  }

  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

void fast_topk_transform_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& dst_page_table,
    const at::Tensor& src_page_table,
    const at::Tensor& cu_seqlens_q,
    std::optional<at::Tensor> row_starts_opt,
    bool parallel_candidates,
    bool long_parallel_candidates) {
  CHECK_CUDA(score);
  CHECK_CUDA(lengths);
  CHECK_CUDA(dst_page_table);
  CHECK_CUDA(src_page_table);
  CHECK_CUDA(cu_seqlens_q);
  if (row_starts_opt.has_value()) CHECK_CUDA(row_starts_opt.value());
  
  const auto params = get_params(score, lengths, row_starts_opt);
  const auto B = score.size(0);
  const int topK = dst_page_table.size(1);
  const size_t dynamic_smem = topK * sizeof(int);

  TORCH_CHECK(dst_page_table.dim() == 2 && dst_page_table.is_contiguous());
  TORCH_CHECK(src_page_table.dim() == 2 && src_page_table.stride(1) == 1);
  TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous());
  const auto prefill_bs = cu_seqlens_q.size(0) - 1;
  TORCH_CHECK(dst_page_table.size(0) == B);
  TORCH_CHECK(src_page_table.size(0) == prefill_bs);
  TORCH_CHECK(prefill_bs <= B);

  if (use_adaptive_topk()) {
    TORCH_CHECK(topK == 2048, "Adaptive paged TopK requires K=2048");
    const bool compact = parallel_candidates && !row_starts_opt.has_value() &&
        score.is_contiguous() && B == 18 && score.size(1) <= 262272 &&
        lengths.is_contiguous() && lengths.numel() == 18 &&
        src_page_table.is_contiguous() && src_page_table.size(0) == 18 &&
        src_page_table.size(1) > 0 && src_page_table.size(1) <= score.size(1) &&
        cu_seqlens_q.numel() == 19;
    const bool long_compact = (long_parallel_candidates || parallel_candidates) && !row_starts_opt.has_value() &&
        score.is_contiguous() && B == 18 && score.size(1) > 262272 &&
        score.size(1) <= 1052672 && lengths.is_contiguous() && lengths.numel() == 18 &&
        src_page_table.is_contiguous() && src_page_table.size(0) == 18 &&
        src_page_table.size(1) > 0 && src_page_table.size(1) <= score.size(1) &&
        cu_seqlens_q.numel() == 19;
    launch_adaptive_topk<2048>(score, lengths, dst_page_table, &src_page_table,
        &cu_seqlens_q, row_starts_opt ? &row_starts_opt.value() : nullptr,
        0, nullptr, nullptr, compact, long_compact);
    return;
  }

  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};
  const auto src_stride = src_page_table.stride(0);
  const auto is_decode = !row_starts_opt.has_value() && prefill_bs == B;
  const int backend = get_lightop_topk_backend();

  TORCH_CHECK(
      backend != 2,
      "LightOp TopK backend 2 is only supported by the non-KPool fixed "
      "TopK512 interface");
  if (backend == 0) {
    TORCH_CHECK(
        topK == kTopK2048,
        "LightOp TopK backend ",
        backend,
        " requires topK=",
        kTopK2048,
        ", but got ",
        topK);
    if (is_decode) {
      setup_kernel_smem_once<topk_transform_decode_kernel_radix_select_8bit>(
          kRadixSelect8BitSmemBytes);
      topk_transform_decode_kernel_radix_select_8bit
          <<<grid, block, kRadixSelect8BitSmemBytes, stream>>>(
              params,
              dst_page_table.data_ptr<int32_t>(),
              src_page_table.data_ptr<int32_t>(),
              src_stride);
    } else {
      setup_kernel_smem_once<topk_transform_prefill_kernel_radix_select_8bit>(
          kRadixSelect8BitSmemBytes);
      topk_transform_prefill_kernel_radix_select_8bit
          <<<grid, block, kRadixSelect8BitSmemBytes, stream>>>(
              params,
              dst_page_table.data_ptr<int32_t>(),
              src_page_table.data_ptr<int32_t>(),
              src_stride,
              cu_seqlens_q.data_ptr<int32_t>(),
              prefill_bs);
    }

    const auto result = cudaGetLastError();
    TORCH_CHECK(
        result == cudaSuccess,
        "topk backend ",
        backend,
        " kernel failed:",
        ::cudaGetErrorString(result));
    return;
  }

  bool use_radix = score.size(1) > 2000000;

  if (is_decode) {
    if (use_radix) {
      setup_kernel_smem_once<fused_topk_transform_decode_kernel<kThreadsPerBlock, true>>(dynamic_smem);
      fused_topk_transform_decode_kernel<kThreadsPerBlock, true><<<grid, block, dynamic_smem, stream>>>(
          params, dst_page_table.data_ptr<int32_t>(), src_page_table.data_ptr<int32_t>(), src_stride, topK);
    } else {
      setup_kernel_smem_once<fused_topk_transform_decode_kernel<kThreadsPerBlock, false>>(dynamic_smem);
      fused_topk_transform_decode_kernel<kThreadsPerBlock, false><<<grid, block, dynamic_smem, stream>>>(
          params, dst_page_table.data_ptr<int32_t>(), src_page_table.data_ptr<int32_t>(), src_stride, topK);
    }
  } else {
    if (use_radix) {
      setup_kernel_smem_once<fused_topk_transform_prefill_kernel<kThreadsPerBlock, true>>(dynamic_smem);
      fused_topk_transform_prefill_kernel<kThreadsPerBlock, true><<<grid, block, dynamic_smem, stream>>>(
          params, dst_page_table.data_ptr<int32_t>(), src_page_table.data_ptr<int32_t>(), src_stride, cu_seqlens_q.data_ptr<int32_t>(), prefill_bs, topK);
    } else {
      setup_kernel_smem_once<fused_topk_transform_prefill_kernel<kThreadsPerBlock, false>>(dynamic_smem);
      fused_topk_transform_prefill_kernel<kThreadsPerBlock, false><<<grid, block, dynamic_smem, stream>>>(
          params, dst_page_table.data_ptr<int32_t>(), src_page_table.data_ptr<int32_t>(), src_stride, cu_seqlens_q.data_ptr<int32_t>(), prefill_bs, topK);
    }
  }

  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

void fast_topk_transform_sparse_mask_interface(
    const at::Tensor& score,
    const at::Tensor& nonzero_mask,
    const at::Tensor& lengths,
    at::Tensor& dst_page_table,
    const at::Tensor& src_page_table,
    const at::Tensor& cu_seqlens_q) {
  CHECK_CUDA(score);
  CHECK_CUDA(nonzero_mask);
  CHECK_CUDA(lengths);
  CHECK_CUDA(dst_page_table);
  CHECK_CUDA(src_page_table);
  CHECK_CUDA(cu_seqlens_q);

  const auto batch_size = score.size(0);
  TORCH_CHECK(
      score.scalar_type() == at::kFloat && score.dim() == 2 &&
          score.stride(1) == 1,
      "score must be row-contiguous float32 [rows, width]");
  TORCH_CHECK(
      nonzero_mask.scalar_type() == at::kShort &&
          nonzero_mask.dim() == 2 && nonzero_mask.stride(1) == 1 &&
          nonzero_mask.size(0) == batch_size &&
          nonzero_mask.size(1) ==
              (score.size(1) + kSparseMaskTile - 1) / kSparseMaskTile,
      "nonzero_mask must be row-contiguous int16 [rows, ceil(width/16)]");
  TORCH_CHECK(
      lengths.scalar_type() == at::kInt && lengths.dim() == 1 &&
          lengths.is_contiguous() && lengths.size(0) == batch_size,
      "lengths must be contiguous int32 [rows]");
  TORCH_CHECK(
      dst_page_table.scalar_type() == at::kInt &&
          dst_page_table.dim() == 2 && dst_page_table.is_contiguous() &&
          dst_page_table.size(0) == batch_size &&
          dst_page_table.size(1) == kTopK2048,
      "dst_page_table must be contiguous int32 [rows, 2048]");
  TORCH_CHECK(
      src_page_table.scalar_type() == at::kInt &&
          src_page_table.dim() == 2 && src_page_table.stride(1) == 1,
      "src_page_table must be row-contiguous int32");
  TORCH_CHECK(
      cu_seqlens_q.scalar_type() == at::kInt &&
          cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous(),
      "cu_seqlens_q must be contiguous int32");

  const int64_t prefill_bs = cu_seqlens_q.size(0) - 1;
  TORCH_CHECK(prefill_bs > 0 && prefill_bs <= batch_size);
  TORCH_CHECK(src_page_table.size(0) == prefill_bs);
  TORCH_CHECK(
      score.device() == nonzero_mask.device() &&
          score.device() == lengths.device() &&
          score.device() == dst_page_table.device() &&
          score.device() == src_page_table.device() &&
          score.device() == cu_seqlens_q.device(),
      "all sparse-mask TopK tensors must be on the same device");

  if (batch_size == 0) return;
  const auto params = get_params(score, lengths);
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto grid = dim3{static_cast<uint32_t>(batch_size)};
  const auto block = dim3{kThreadsPerBlock};
  const auto mask_stride = nonzero_mask.stride(0);
  const auto src_stride = src_page_table.stride(0);
  const bool is_decode = prefill_bs == batch_size;

  if (is_decode) {
    topk_transform_decode_kernel_sparse_mask<<<grid, block, 0, stream>>>(
        params,
        nonzero_mask.data_ptr<int16_t>(),
        mask_stride,
        dst_page_table.data_ptr<int32_t>(),
        src_page_table.data_ptr<int32_t>(),
        src_stride);
  } else {
    topk_transform_prefill_kernel_sparse_mask<<<grid, block, 0, stream>>>(
        params,
        nonzero_mask.data_ptr<int16_t>(),
        mask_stride,
        dst_page_table.data_ptr<int32_t>(),
        src_page_table.data_ptr<int32_t>(),
        src_stride,
        cu_seqlens_q.data_ptr<int32_t>(),
        prefill_bs);
  }

  const auto result = cudaGetLastError();
  TORCH_CHECK(
      result == cudaSuccess,
      "sparse-mask topk kernel failed:",
      ::cudaGetErrorString(result));
}

template <int kTopK>
void topk_transform_impl(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_tables,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt,
    const char* op_name) {
  CHECK_CUDA(scores);
  CHECK_CUDA(seq_lens);
  CHECK_CUDA(page_tables);
  CHECK_CUDA(out_page_indices);
  if (out_raw_indices_opt.has_value()) CHECK_CUDA(out_raw_indices_opt.value());

  const auto batch_size = scores.size(0);
  TORCH_CHECK(scores.scalar_type() == at::kFloat, "scores must be float32");
  TORCH_CHECK(seq_lens.scalar_type() == at::kInt, "seq_lens must be int32");
  TORCH_CHECK(page_tables.scalar_type() == at::kInt, "page_tables must be int32");
  TORCH_CHECK(out_page_indices.scalar_type() == at::kInt, "out_page_indices must be int32");
  TORCH_CHECK(scores.dim() == 2 && scores.stride(1) == 1, "scores must be a 2D row-contiguous tensor");
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.is_contiguous(), "seq_lens must be contiguous and 1D");
  TORCH_CHECK(seq_lens.size(0) == batch_size, "seq_lens batch size mismatch");
  TORCH_CHECK(page_tables.dim() == 2 && page_tables.stride(1) == 1, "page_tables must be a 2D row-contiguous tensor");
  TORCH_CHECK(page_tables.size(0) == batch_size, "page_tables batch size mismatch");
  TORCH_CHECK(seq_lens.device() == scores.device(), "seq_lens must be on the same device as scores");
  TORCH_CHECK(page_tables.device() == scores.device(), "page_tables must be on the same device as scores");
  TORCH_CHECK(out_page_indices.device() == scores.device(), "out_page_indices must be on the same device as scores");
  TORCH_CHECK(
      out_page_indices.dim() == 2 && out_page_indices.is_contiguous() &&
          out_page_indices.size(0) == batch_size && out_page_indices.size(1) == kTopK,
      "out_page_indices must be contiguous with shape [batch_size, ", kTopK, "]");
  TORCH_CHECK(page_size > 0 && (page_size & (page_size - 1)) == 0, "page_size must be a positive power of two");

  int32_t* out_raw_indices = nullptr;
  if (out_raw_indices_opt.has_value()) {
    auto& raw_indices = out_raw_indices_opt.value();
    TORCH_CHECK(raw_indices.scalar_type() == at::kInt, "out_raw_indices must be int32");
    TORCH_CHECK(raw_indices.device() == scores.device(), "out_raw_indices must be on the same device as scores");
    TORCH_CHECK(
        raw_indices.dim() == 2 && raw_indices.is_contiguous() &&
            raw_indices.sizes() == out_page_indices.sizes(),
        "out_raw_indices must be contiguous with shape [batch_size, ", kTopK, "]");
    out_raw_indices = raw_indices.data_ptr<int32_t>();
  }

  if (use_adaptive_topk()) {
    const auto page_bits = static_cast<uint32_t>(
        __builtin_ctzll(static_cast<unsigned long long>(page_size)));
    launch_adaptive_topk<kTopK, true>(scores, seq_lens, out_page_indices,
        &page_tables, nullptr, nullptr, page_bits,
        out_raw_indices_opt ? &out_raw_indices_opt.value() : nullptr);
    return;
  }
  if (batch_size == 0) return;

  auto params = get_params(scores, seq_lens);
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto grid = dim3{static_cast<uint32_t>(batch_size)};
  const auto block = dim3{kThreadsPerBlock};
  const auto dynamic_smem = static_cast<size_t>(kTopK) * sizeof(int32_t);
  const auto page_bits = static_cast<uint32_t>(__builtin_ctzll(static_cast<unsigned long long>(page_size)));
  const int backend = get_lightop_topk_backend();

  if (backend == 1) {
    setup_kernel_smem_once<topk_transform_kernel_radix_select_8bit<kTopK>>(
        kRadixSelect8BitSmemBytes);
    topk_transform_kernel_radix_select_8bit<kTopK>
        <<<grid, block, kRadixSelect8BitSmemBytes, stream>>>(
            params,
            page_tables.data_ptr<int32_t>(),
            out_page_indices.data_ptr<int32_t>(),
            out_raw_indices,
            page_tables.stride(0),
            page_tables.size(1),
            scores.size(1),
            page_bits);
    const auto result = cudaGetLastError();
    TORCH_CHECK(
        result == cudaSuccess,
        op_name,
        " backend ",
        backend,
        " kernel failed:",
        ::cudaGetErrorString(result));
    return;
  }

  if (backend == 2) {
    if constexpr (kTopK == 512) {
      setup_kernel_smem_once<topk_transform_kernel_vgpr_select_512>(
          kKPool4VgprSmemBytes);
      topk_transform_kernel_vgpr_select_512
          <<<grid, block, kKPool4VgprSmemBytes, stream>>>(
              params,
              page_tables.data_ptr<int32_t>(),
              out_page_indices.data_ptr<int32_t>(),
              out_raw_indices,
              page_tables.stride(0),
              page_tables.size(1),
              scores.size(1),
              page_bits);
      const auto result = cudaGetLastError();
      TORCH_CHECK(
          result == cudaSuccess,
          op_name,
          " backend 2 kernel failed:",
          ::cudaGetErrorString(result));
      return;
    } else {
      TORCH_CHECK(
          false,
          op_name,
          " backend 2 requires topK=512, but got ",
          kTopK);
    }
  }

  const bool use_radix = scores.size(1) > 2000000;
  constexpr int kFinalSortTopK = kTopK <= 512 ? kTopK : kTopK + 512;

  if (use_radix) {
    setup_kernel_smem_once<topk_transform_kernel_lightop<kTopK, kFinalSortTopK, kThreadsPerBlock, true>>(dynamic_smem);
    topk_transform_kernel_lightop<kTopK, kFinalSortTopK, kThreadsPerBlock, true><<<grid, block, dynamic_smem, stream>>>(
        params,
        page_tables.data_ptr<int32_t>(),
        out_page_indices.data_ptr<int32_t>(),
        out_raw_indices,
        page_tables.stride(0),
        page_tables.size(1),
        scores.size(1),
        page_bits);
  } else {
    setup_kernel_smem_once<topk_transform_kernel_lightop<kTopK, kFinalSortTopK, kThreadsPerBlock, false>>(dynamic_smem);
    topk_transform_kernel_lightop<kTopK, kFinalSortTopK, kThreadsPerBlock, false><<<grid, block, dynamic_smem, stream>>>(
        params,
        page_tables.data_ptr<int32_t>(),
        out_page_indices.data_ptr<int32_t>(),
        out_raw_indices,
        page_tables.stride(0),
        page_tables.size(1),
        scores.size(1),
        page_bits);
  }

  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, op_name, " kernel failed:", ::cudaGetErrorString(result));
}

void topk_transform_512(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_tables,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt) {
  topk_transform_impl<512>(
      scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices_opt, "topk_transform_512");
}

void topk_transform_1024(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_tables,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt) {
  topk_transform_impl<1024>(
      scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices_opt, "topk_transform_1024");
}

void fast_kpool_topk_transform_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& output,
    int64_t pool_size,
    const at::Tensor& seq_lens,
    std::optional<at::Tensor> page_table_opt,
    std::optional<at::Tensor> topk_indices_offset_opt,
    std::optional<at::Tensor> row_starts_opt,
    std::optional<at::Tensor> page_table_row_index_opt) {
  CHECK_CUDA(score);
  CHECK_CUDA(lengths);
  CHECK_CUDA(output);
  CHECK_CUDA(seq_lens);
  if (page_table_opt.has_value()) CHECK_CUDA(page_table_opt.value());
  if (topk_indices_offset_opt.has_value()) {
    CHECK_CUDA(topk_indices_offset_opt.value());
  }
  if (row_starts_opt.has_value()) CHECK_CUDA(row_starts_opt.value());
  if (page_table_row_index_opt.has_value()) {
    CHECK_CUDA(page_table_row_index_opt.value());
  }

  const int64_t rows = score.size(0);
  TORCH_CHECK(
      pool_size == 4 || pool_size == 16,
      "kpool fused topk requires pool_size=4 or 16");
  TORCH_CHECK(score.scalar_type() == at::kFloat, "score must be float32");
  TORCH_CHECK(
      score.dim() == 2 && score.stride(1) == 1,
      "score must be a 2D row-contiguous tensor");
  TORCH_CHECK(
      score.size(1) <= std::numeric_limits<int>::max() / pool_size,
      "score is too wide for the kpool fused topk kernel");
  TORCH_CHECK(
      lengths.scalar_type() == at::kInt && lengths.dim() == 1 &&
          lengths.is_contiguous() && lengths.size(0) == rows,
      "lengths must be contiguous int32 with shape [score.size(0)]");
  TORCH_CHECK(
      seq_lens.scalar_type() == at::kInt && seq_lens.dim() == 1 &&
          seq_lens.is_contiguous() && seq_lens.size(0) == rows,
      "seq_lens must be contiguous int32 with shape [score.size(0)]");
  TORCH_CHECK(
      output.scalar_type() == at::kInt && output.dim() == 2 &&
          output.is_contiguous() && output.size(0) >= rows &&
          output.size(1) == kKPoolTokenTopK + pool_size - 1,
      "output must be contiguous int32 with shape "
      "[out_rows, 2048 + pool_size - 1]");
  TORCH_CHECK(
      output.device() == score.device() && lengths.device() == score.device() &&
          seq_lens.device() == score.device(),
      "score, lengths, seq_lens, and output must be on the same device");
  TORCH_CHECK(
      !(page_table_opt.has_value() && topk_indices_offset_opt.has_value()),
      "page_table and topk_indices_offset are mutually exclusive");

  const int32_t* page_table = nullptr;
  int64_t page_table_stride = 0;
  int64_t page_table_rows = 0;
  int64_t page_table_cols = 0;
  if (page_table_opt.has_value()) {
    const auto& tensor = page_table_opt.value();
    TORCH_CHECK(
        tensor.scalar_type() == at::kInt && tensor.dim() == 2 &&
            tensor.stride(1) == 1,
        "page_table must be row-contiguous int32 and 2D");
    TORCH_CHECK(tensor.device() == score.device(), "page_table device mismatch");
    if (!page_table_row_index_opt.has_value()) {
      TORCH_CHECK(
          tensor.size(0) >= rows,
          "page_table needs one row per score row without page_table_row_index");
    }
    page_table = tensor.data_ptr<int32_t>();
    page_table_stride = tensor.stride(0);
    page_table_rows = tensor.size(0);
    page_table_cols = tensor.size(1);
  }

  const int32_t* topk_indices_offset = nullptr;
  if (topk_indices_offset_opt.has_value()) {
    const auto& tensor = topk_indices_offset_opt.value();
    TORCH_CHECK(
        tensor.scalar_type() == at::kInt && tensor.dim() == 1 &&
            tensor.is_contiguous() && tensor.size(0) == rows,
        "topk_indices_offset must be contiguous int32 with shape [score.size(0)]");
    TORCH_CHECK(
        tensor.device() == score.device(),
        "topk_indices_offset device mismatch");
    topk_indices_offset = tensor.data_ptr<int32_t>();
  }

  const int32_t* page_table_row_index = nullptr;
  if (page_table_row_index_opt.has_value()) {
    const auto& tensor = page_table_row_index_opt.value();
    TORCH_CHECK(page_table != nullptr, "page_table_row_index requires page_table");
    TORCH_CHECK(
        tensor.scalar_type() == at::kInt && tensor.dim() == 1 &&
            tensor.is_contiguous() && tensor.size(0) == rows,
        "page_table_row_index must be contiguous int32 with shape [score.size(0)]");
    TORCH_CHECK(
        tensor.device() == score.device(),
        "page_table_row_index device mismatch");
    page_table_row_index = tensor.data_ptr<int32_t>();
  }

  if (row_starts_opt.has_value()) {
    const auto& tensor = row_starts_opt.value();
    TORCH_CHECK(
        tensor.scalar_type() == at::kInt && tensor.dim() == 1 &&
            tensor.is_contiguous() && tensor.size(0) == rows,
        "row_starts must be contiguous int32 with shape [score.size(0)]");
    TORCH_CHECK(tensor.device() == score.device(), "row_starts device mismatch");
  }

  const int64_t out_rows = output.size(0);
  if (out_rows == 0) return;

  const auto params = get_params(score, lengths, row_starts_opt);
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto grid = dim3{static_cast<uint32_t>(out_rows)};
  const auto block = dim3{kKPoolThreads};
  // The FP32 fallback calls topKPerRowJob(), whose extern __shared__
  // smemOutput needs group_topk int32 slots. Keep this launch allocation
  // even though select_sorted_kpool_topk() uses only static shared memory.
  if (pool_size == 4) {
    constexpr size_t dynamic_smem =
        (kKPoolTokenTopK / 4) * sizeof(int32_t);
    setup_kernel_smem_once<fused_kpool_topk_transform_kernel<4>>(
        dynamic_smem);
    fused_kpool_topk_transform_kernel<4>
        <<<grid, block, dynamic_smem, stream>>>(
            params, output.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
            page_table, topk_indices_offset, page_table_row_index,
            output.stride(0), page_table_stride, page_table_rows,
            page_table_cols, static_cast<int>(score.size(1)),
            static_cast<int>(rows));
  } else {
    constexpr size_t dynamic_smem =
        (kKPoolTokenTopK / 16) * sizeof(int32_t);
    fused_kpool_topk_transform_kernel<16>
        <<<grid, block, dynamic_smem, stream>>>(
            params, output.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
            page_table, topk_indices_offset, page_table_row_index,
            output.stride(0), page_table_stride, page_table_rows,
            page_table_cols, static_cast<int>(score.size(1)),
            static_cast<int>(rows));
  }

  const auto result = cudaGetLastError();
  TORCH_CHECK(
      result == cudaSuccess,
      "fused kpool topk transform kernel failed:",
      ::cudaGetErrorString(result));
}
at::Tensor adaptive_top256_logical_ids(const at::Tensor& scores, const at::Tensor& lengths, bool sort_indices) {
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat && scores.dim() == 2 &&
              scores.stride(1) == 1 && scores.stride(0) >= scores.size(1),
              "adaptive_top256_logical_ids expects a device FP32 matrix with contiguous rows");
  TORCH_CHECK(lengths.device() == scores.device() && lengths.scalar_type() == at::kInt &&
              lengths.dim() == 1 && lengths.size(0) == scores.size(0) && lengths.is_contiguous(),
              "adaptive_top256_logical_ids expects contiguous int32 row lengths");
  TORCH_CHECK(scores.size(0) <= INT_MAX / 256 && scores.size(1) <= INT_MAX - 256 - 1023,
              "adaptive_top256_logical_ids exceeds safe int32 indexing");
#ifdef USE_ROCM
  const c10::cuda::CUDAGuard guard(scores.device());
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 64,
              "adaptive_top256_logical_ids requires wave64");
  auto result = at::empty({scores.size(0), 256}, scores.options().dtype(at::kLong));
  if (scores.size(0) && scores.size(1)) {
    adaptive_topk_kernel<256, false, false, false, true>
        <<<scores.size(0), adaptive_topk_detail::Threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
            scores.data_ptr<float>(), scores.stride(0), scores.size(1), lengths.data_ptr<int>(),
            nullptr, nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, false,
            0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, result.data_ptr<int64_t>(), sort_indices);
    const auto error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "adaptive_top256_logical_ids: ", cudaGetErrorString(error));
  } else if (scores.size(0)) {
    result.fill_(-1);
  }
  return result;
#else
  TORCH_CHECK(false, "adaptive_top256_logical_ids requires a HIP build");
#endif
}

void topk_transform_ragged_v2_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& output,
    const at::Tensor& offsets,
    std::optional<at::Tensor> row_starts_opt) {
  CHECK_CUDA(score);
  TORCH_CHECK(score.dim() == 2 && score.scalar_type() == at::kFloat,
              "ragged TopK scores must be float32 [rows, width]");
  TORCH_CHECK(score.stride(1) == 1 && score.stride(0) >= score.size(1),
              "ragged TopK scores must have contiguous, non-overlapping rows");
  // The selection core advances full-width scans in int32 thread-block steps.
  TORCH_CHECK(score.size(1) <= std::numeric_limits<int32_t>::max() - 1023,
              "ragged TopK width exceeds safe int32 scan indexing");
  const auto rows = score.size(0);
  auto check_vector = [&](const at::Tensor& tensor) {
    TORCH_CHECK(tensor.dim() == 1 && tensor.size(0) == rows &&
                    tensor.scalar_type() == at::kInt && tensor.is_contiguous() &&
                    tensor.device() == score.device(),
                "ragged TopK metadata must be contiguous int32 [rows] "
                "on the score device");
    TORCH_CHECK(!output.is_alias_of(tensor),
                "ragged TopK output must not alias metadata");
  };
  TORCH_CHECK(output.dim() == 2 && output.size(0) == rows &&
                  output.scalar_type() == at::kInt && output.is_contiguous() &&
                  output.device() == score.device(),
              "ragged TopK output must be contiguous int32 [rows, topk] "
              "on the score device");
  TORCH_CHECK(!output.is_alias_of(score),
              "ragged TopK output must not alias scores");
  check_vector(lengths);
  check_vector(offsets);
  if (row_starts_opt) check_vector(row_starts_opt.value());
  const auto* starts = row_starts_opt ? &row_starts_opt.value() : nullptr;
  switch (output.size(1)) {
    case 256:
      return launch_adaptive_topk<256>(
          score, lengths, output, nullptr, nullptr, starts, 0, nullptr, &offsets);
    case 512:
      return launch_adaptive_topk<512>(
          score, lengths, output, nullptr, nullptr, starts, 0, nullptr, &offsets);
    case 1024:
      return launch_adaptive_topk<1024>(
          score, lengths, output, nullptr, nullptr, starts, 0, nullptr, &offsets);
    case 2048:
      return launch_adaptive_topk<2048>(
          score, lengths, output, nullptr, nullptr, starts, 0, nullptr, &offsets);
    default:
      TORCH_CHECK(false, "ragged TopK requires topk=256, 512, 1024, or 2048");
  }
}

void fast_topk_transform_ragged_interface(
    const at::Tensor& score,
    const at::Tensor& lengths,
    at::Tensor& topk_indices_ragged,
    const at::Tensor& topk_indices_offset,
    std::optional<at::Tensor> row_starts_opt) {
  CHECK_CUDA(score);
  CHECK_CUDA(lengths);
  CHECK_CUDA(topk_indices_ragged);
  CHECK_CUDA(topk_indices_offset);
  if (row_starts_opt.has_value()) CHECK_CUDA(row_starts_opt.value());

  const auto params = get_params(score, lengths, row_starts_opt);
  const auto B = score.size(0);
  const int topK = topk_indices_ragged.size(1);
  const size_t dynamic_smem = topK * sizeof(int);

  TORCH_CHECK(topk_indices_ragged.dim() == 2 && topk_indices_ragged.is_contiguous());
  TORCH_CHECK(topk_indices_offset.dim() == 1);
  TORCH_CHECK(topk_indices_ragged.size(0) == B);
  TORCH_CHECK(topk_indices_offset.size(0) == B);

  if (use_adaptive_topk()) {
    TORCH_CHECK(topK == 2048, "Adaptive ragged TopK requires K=2048");
    launch_adaptive_topk<2048>(score, lengths, topk_indices_ragged,
        nullptr, nullptr, row_starts_opt ? &row_starts_opt.value() : nullptr,
        0, nullptr, &topk_indices_offset);
    return;
  }

  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto grid = dim3{static_cast<uint32_t>(B)};
  const auto block = dim3{kThreadsPerBlock};
  const int backend = get_lightop_topk_backend();

  TORCH_CHECK(
      backend != 2,
      "LightOp TopK backend 2 is only supported by the non-KPool fixed "
      "TopK512 interface");
  if (backend == 1) {
    TORCH_CHECK(
        topK == kTopK2048,
        "LightOp TopK backend ",
        backend,
        " requires topK=",
        kTopK2048,
        ", but got ",
        topK);
    setup_kernel_smem_once<topk_transform_ragged_kernel_radix_select_8bit>(
        kRadixSelect8BitSmemBytes);
    topk_transform_ragged_kernel_radix_select_8bit
        <<<grid, block, kRadixSelect8BitSmemBytes, stream>>>(
            params,
            topk_indices_ragged.data_ptr<int32_t>(),
            topk_indices_offset.data_ptr<int32_t>());
    const auto result = cudaGetLastError();
    TORCH_CHECK(
        result == cudaSuccess,
        "topk backend ",
        backend,
        " kernel failed:",
        ::cudaGetErrorString(result));
    return;
  }

  bool use_radix = score.size(1) > 2000000;

  if (use_radix) {
    setup_kernel_smem_once<fused_topk_transform_ragged_kernel<kThreadsPerBlock, true>>(dynamic_smem);
    fused_topk_transform_ragged_kernel<kThreadsPerBlock, true><<<grid, block, dynamic_smem, stream>>>(
        params, topk_indices_ragged.data_ptr<int32_t>(), topk_indices_offset.data_ptr<int32_t>(), topK);
  } else {
    setup_kernel_smem_once<fused_topk_transform_ragged_kernel<kThreadsPerBlock, false>>(dynamic_smem);
    fused_topk_transform_ragged_kernel<kThreadsPerBlock, false><<<grid, block, dynamic_smem, stream>>>(
        params, topk_indices_ragged.data_ptr<int32_t>(), topk_indices_offset.data_ptr<int32_t>(), topK);
  }

  const auto result = cudaGetLastError();
  TORCH_CHECK(result == cudaSuccess, "topk kernel failed:", ::cudaGetErrorString(result));
}

#ifdef USE_ROCM
void launch_paged_sample_proposal(const float* samples, const int* lengths, int width, uint32_t* pivots, int* counts, int* flags, uint32_t* keys, int* ids, int rows, hipStream_t stream) {
    paged_mqa_sample_proposal<<<rows, 1024, 0, stream>>>(samples, lengths, width, pivots, counts, flags, keys, ids);
}
void launch_paged_candidate_topk(const float* scores, int64_t stride, int width, const int* lengths, const float* candidates, const int* ids, const int* counts, const int* flags, const int* pages, int64_t page_stride, int page_width, const int* cu, int* raw, int* mapped, int* stats, int rows, hipStream_t stream) {
    paged_wide_candidate_topk<<<rows, 1024, 0, stream>>>(scores, stride, width, lengths, candidates, ids, counts, flags, pages, page_stride, page_width, cu, rows, raw, mapped, stats);
}
#endif

} // namespace native
} // namespace at
