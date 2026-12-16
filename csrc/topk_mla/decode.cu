// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <rocprim/block/block_sort.hpp>
#include <torch/extension.h>

namespace {
#include "collect.hpp"
#include "selection.hpp"

template <int N>
using Sort = rocprim::block_sort<uint64_t, 1024, N, rocprim::empty_type,
                                 rocprim::block_sort_algorithm::merge_sort>;
union Storage {
  Scratch slow;
  uint64_t dense[4096];
  Sort<1>::storage_type one;
  Sort<2>::storage_type two;
  Sort<4>::storage_type four;
  struct {
    uint64_t keys[2048];
    unsigned bins[512], low, high, overflow;
  } rank;
};

// Rank by the high word first. The exact key includes the complemented
// logical index, so ties are deterministic even with unordered reservations.
__device__ __forceinline__ bool hist_rank(const uint64_t* pool, int count, Storage& storage,
                                          int* out) {
  auto& s = storage.rank;
  unsigned tid = threadIdx.x;
  uint64_t keys[2] = {pool[tid], tid + 1024 < count ? pool[tid + 1024] : 0};
  // The compacted runs and rank workspace share storage.
  __syncthreads();
  if (tid < 512) s.bins[tid] = 0;
  if (!tid) {
    s.high = 0;
    s.low = ~0u;
    s.overflow = 0;
  }
  unsigned a = keys[0] >> 32, b = keys[1] >> 32;
  unsigned lo = b ? min(a, b) : a, hi = max(a, b);
  __syncthreads();
#pragma unroll
  for (int d = 32; d; d /= 2) {
    lo = min(lo, __shfl_down(lo, d, 64));
    hi = max(hi, __shfl_down(hi, d, 64));
  }
  if (!(tid % 64)) {
    atomicMin(&s.low, lo);
    atomicMax(&s.high, hi);
  }
  __syncthreads();
  unsigned shift = max(0, 23 - __clz((s.high - s.low) | 1u));
  unsigned bin[2], pos[2];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    bin[j] = 511 - ((unsigned(keys[j] >> 32) - s.low) >> shift);
    if (keys[j]) {
      pos[j] = atomicAdd(s.bins + bin[j], 1u);
      if (pos[j] >= 48) atomicExch(&s.overflow, 1u);
    }
  }
  __syncthreads();
  if (s.overflow) {
    // Restore all keys before the merge fallback when pool aliases storage.
    __syncthreads();
    storage.dense[tid] = keys[0];
    storage.dense[tid + 1024] = keys[1];
    return false;
  }
  // One wave scans 512 bucket sizes. Reuse bins as exclusive offsets.
  if (tid < 64) {
    unsigned v[8], sum = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      v[j] = sum;
      sum += s.bins[tid * 8 + j];
    }
    unsigned inc = sum;
#pragma unroll
    for (int d = 1; d < 64; d *= 2) {
      unsigned prev = __shfl_up(inc, d, 64);
      if (tid >= d) inc += prev;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) s.bins[tid * 8 + j] = inc - sum + v[j];
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 2; j++)
    if (keys[j]) s.keys[s.bins[bin[j]] + pos[j]] = keys[j];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 2; j++)
    if (keys[j]) {
      unsigned begin = s.bins[bin[j]], end = bin[j] == 511 ? count : s.bins[bin[j] + 1];
      if (begin < 1024) {
        unsigned rank = begin;
        for (unsigned k = begin; k < end; k++) rank += s.keys[k] > keys[j];
        if (rank < 1024) out[rank] = int(~uint32_t(keys[j]));
      }
    }
  return true;
}

template <int N>
__device__ __forceinline__ void merge_keys(const uint64_t* pool, int count,
                                           typename Sort<N>::storage_type& tmp, int* out) {
  uint64_t keys[N];
#pragma unroll
  for (int j = 0; j < N; j++) {
    int i = threadIdx.x + j * 1024;
    keys[j] = i < count ? pool[i] : 0;
  }
  __syncthreads();
  Sort<N>().sort(keys, tmp, rocprim::greater<uint64_t>());
  if (threadIdx.x < 1024 / N)
    for (int j = 0; j < N; j++) out[threadIdx.x * N + j] = int(~uint32_t(keys[j]));
}

template <bool Fast, bool Partition>
__device__ __forceinline__ void rank_row(const float* scores, const int* lengths,
                                         const uint64_t* pool, const int* counts, int* out,
                                         int* totals) {
  __shared__ Storage tmp;
  int r = blockIdx.x, count = 0;
  pool += r * 4096;
  bool overflow = false;
  if constexpr (Partition) {
    __shared__ unsigned offsets[18], over;
    unsigned tid = threadIdx.x;
    if (tid < 64) {
      unsigned n = tid < 17 ? counts[r * 17 + tid] : 0;
      unsigned inc = n;
#pragma unroll
      for (int d = 1; d <= 16; d *= 2) {
        unsigned left = __shfl_up(inc, d, 64);
        if (tid >= d) inc += left;
      }
      auto bad = __ballot(n > 252);
      if (tid == 0) {
        offsets[0] = 0;
        over = bad != 0;
      }
      if (tid < 17) offsets[tid + 1] = inc;
      if (tid == 16) totals[r] = inc;
    }
    __syncthreads();
    count = offsets[17];
    overflow = over;
    if (!overflow && count >= 1024) {
      // Each wave copies one tile. Wave zero handles the 64-column tail.
      for (int t = tid / 64; t < 17; t += 16) {
        int begin = offsets[t], end = offsets[t + 1];
        for (int i = tid % 64; begin + i < end; i += 64) tmp.dense[begin + i] = pool[t * 252 + i];
      }
      __syncthreads();
      pool = tmp.dense;
    }
  } else
    count = counts[r];
  if (overflow || count < 1024 || count > 4096) {
    exact_pool<1024>(scores + r * 65600, min(65600, lengths[r]), tmp.slow);
    merge_keys<1>(tmp.slow.pool, 1024, tmp.one, out);
  } else if (count <= 2048) {
    if constexpr (Fast) {
      if (hist_rank(pool, count, tmp, out)) return;
      __syncthreads();
    }
    merge_keys<2>(pool, count, tmp.two, out);
  } else
    merge_keys<4>(pool, count, tmp.four, out);
}
#include "prepare.hpp"

using T = at::Tensor;
void check(const T& x, const T& ref, at::ScalarType dtype, at::IntArrayRef shape) {
  TORCH_CHECK(x.is_cuda() && x.device() == ref.device() && x.is_contiguous() &&
                  x.scalar_type() == dtype && x.sizes() == shape && !(uintptr_t(x.data_ptr()) & 15),
              "invalid tensor, expected aligned contiguous ", shape, " ", dtype);
}

std::vector<T> prepare(T scores, T lengths, T q, T positions, T origins, int mode) {
  const int64_t batch = q.size(0), rows = batch * 6;
  TORCH_CHECK(batch >= 1 && batch <= 32 && mode >= 0 && mode <= 3, "invalid batch or variant");
  check(scores, q, at::kFloat, {rows, 65600});
  check(lengths, q, at::kInt, {rows});
  check(q, q, at::kBFloat16, {batch, 6, 16, 512});
  check(positions, q, at::kInt, {batch, 6});
  check(origins, q, at::kInt, {batch});
  c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto pivot = at::empty({rows}, scores.options()), counts = at::empty_like(lengths);
  auto tiles = at::empty({rows, 17}, lengths.options());
  auto pool = at::empty({rows, 4096}, lengths.options().dtype(at::kLong));
  auto chosen = at::empty({rows, 1024}, lengths.options());
  auto raw = at::empty({rows, 1027}, lengths.options());
  auto aligned = at::empty({6, 4, batch, 256}, lengths.options());
  auto replicas = at::empty({6, 4, batch, 16, 512}, q.options());
  auto sc = scores.data_ptr<float>();
  auto l = lengths.data_ptr<int>(), c = counts.data_ptr<int>();
  auto p = pivot.data_ptr<float>();
  auto k = reinterpret_cast<uint64_t*>(pool.data_ptr<int64_t>());
  sample_score_histogram<8, 8, 128, false, false><<<rows, 512, 0, stream>>>(sc, l, p, c, 65600, 1472);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (mode & 1) {
    collect_score_tile<true>
        <<<dim3(17, rows), 256, 0, stream>>>(sc, l, p, k, tiles.data_ptr<int>());
  } else {
    collect_score_tile<false><<<dim3(17, rows), 256, 0, stream>>>(sc, l, p, k, c);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  JointArgs data{reinterpret_cast<const chunks8*>(q.data_ptr()),
                 positions.data_ptr<int>(),
                 origins.data_ptr<int>(),
                 reinterpret_cast<chunks8*>(replicas.data_ptr()),
                 raw.data_ptr<int>(),
                 aligned.data_ptr<int>(),
                 c,
                 int(batch)};
  auto finish = [&](auto fast, auto partition) {
    const int* sizes = partition ? tiles.data_ptr<int>() : c;
    finish_and_group<decltype(fast)::value, decltype(partition)::value>
        <<<2 * rows, 1024, 0, stream>>>(sc, l, k, sizes, chosen.data_ptr<int>(), data);
  };
  switch (mode) {
    case 0:
      finish(std::false_type{}, std::false_type{});
      break;
    case 1:
      finish(std::false_type{}, std::true_type{});
      break;
    case 2:
      finish(std::true_type{}, std::false_type{});
      break;
    case 3:
      finish(std::true_type{}, std::true_type{});
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {chosen, raw, aligned, replicas, counts};
}
}  // namespace
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("prepare", &prepare); }
