// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Exact FP32 logical TopK HIP kernel for gfx938 (variable-length ragged rows).
//
// Preserves exact IEEE-754 total bit order (including -0.0, +/-Inf, NaNs) and
// deterministic smallest-logical-ID tie-breaking, padding with -1 when
// ends[row] < k.
//
// Key optimizations over naive 16-bit sampling TopK:
//   - 24-bit (3-digit) register-only radix proposal + larger LDS staging
//     capacity (3584 entries, 28.6 KB LDS -> 2 blocks/CU on gfx938).
//   - Strict greater-than (v > pivot) vs equal (v == pivot) split: when
//     gt < k <= gt + eq (e.g. ReLU'd sparse scores with many zeros or tied
//     plateaus), resolves exact smallest-ID ties in a single ascending chunked
//     scan without ever overflowing LDS into a 5-pass radix fallback.
//   - Vectorized 16B (Quad) loads on aligned rows in both fast and fallback
//     paths, with safe scalar fallback for non-16B-aligned row pointers.

#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using U32 = uint32_t;
using Quad = U32 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 1024;
constexpr int kCapacity = 3584;     // 3584 * 8B = 28.6 KB LDS -> 2 blocks/CU
constexpr int kSamples = 4 * kThreads;

struct Shared {
  U32 hist[256];
  U32 keys[kCapacity];
  U32 ids[kCapacity];
  int gt_count;
  int eq_count;
  int count;
  int rank;
  int tied;
  U32 cut;
};

__device__ __forceinline__ U32 ordered(U32 bits) {
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void clear_hist(Shared &s) {
  __syncthreads();
  if (threadIdx.x < 256) s.hist[threadIdx.x] = 0;
  __syncthreads();
}

__device__ __forceinline__ void choose_digit(Shared &s, int shift) {
  __syncthreads();
  const int tid = threadIdx.x;
  if (tid < 64) {
    const int rank = s.rank;
    const int first = 255 - 4 * tid;
    int freq[4];
    int total = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      freq[i] = static_cast<int>(s.hist[first - i]);
      total += freq[i];
    }
    int scan = total;
#pragma unroll
    for (int delta = 1; delta < 64; delta <<= 1) {
      const int prev = __shfl_up(scan, delta, 64);
      if (tid >= delta) scan += prev;
    }
    int need = rank - (scan - total);
    if (need > 0 && need <= total) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (need > 0 && need <= freq[i]) {
          s.cut |= U32(first - i) << shift;
          s.tied = freq[i];
          s.rank = need;
        }
        need -= freq[i];
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ U32 propose(const U32 *p, int n, int k, Shared &s) {
  constexpr int kGroup = 8;
  const int tid = threadIdx.x;
  const int group = tid / kGroup;
  const int64_t pos =
      (int64_t(group) * (int64_t(n) - 4 * kGroup) / (kThreads / kGroup)) & ~int64_t(3);
  const Quad pack = reinterpret_cast<const Quad *>(p + pos)[tid % kGroup];
  U32 values[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) values[i] = ordered(pack[i]);
  if (!tid) {
    const int target = min(k + max(k / 2, 512), kCapacity - 256);
    int r = 1 + static_cast<int>((int64_t(target) * kSamples - 1) / n);
    if (r < 1) r = 1;
    if (r > kSamples) r = kSamples;
    s.rank = r;
    s.cut = 0;
  }
  for (int shift = 24; shift >= 8; shift -= 8) {
    clear_hist(s);
    const U32 cut = s.cut;
    const U32 mask = (shift == 24) ? 0u : (~(0xffffffffu >> (24 - shift)));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if ((values[i] & mask) == cut) {
        atomicAdd(s.hist + ((values[i] >> shift) & 255u), 1u);
      }
    }
    choose_digit(s, shift);
  }
  return s.cut;
}

template <bool Cached>
__device__ __forceinline__ void finish(const U32 *p, int n, int k, int *out,
                                       Shared &s) {
  const int tid = threadIdx.x;
  const bool aligned = ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u);
  __syncthreads();
  if (!tid) {
    s.cut = 0;
    s.rank = k;
    s.count = 0;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    clear_hist(s);
    const U32 prefix = s.cut;
    const U32 mask = (shift == 24) ? 0u : (~(0xffffffffu >> (24 - shift)));
    if constexpr (Cached) {
      for (int64_t i = tid; i < n; i += kThreads) {
        const U32 x = s.keys[i];
        if ((x & mask) == prefix) atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
      }
    } else if (aligned) {
      const int64_t n4 = static_cast<int64_t>(n) >> 2;
      for (int64_t i = tid; i < n4; i += kThreads) {
        const Quad q = reinterpret_cast<const Quad *>(p)[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const U32 x = ordered(q[j]);
          if ((x & mask) == prefix)
            atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
        }
      }
      if (tid < (n & 3)) {
        const U32 x = ordered(p[(n4 << 2) + tid]);
        if ((x & mask) == prefix) atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
      }
    } else {
      for (int64_t i = tid; i < n; i += kThreads) {
        const U32 x = ordered(p[i]);
        if ((x & mask) == prefix) atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
      }
    }
    choose_digit(s, shift);
  }
  const U32 boundary = s.cut;
  U32 min_inv_id = 0;
  if (s.tied > s.rank) {
    __syncthreads();
    if (!tid) s.cut = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
      clear_hist(s);
      const U32 prefix = s.cut;
      const U32 mask = (shift == 24) ? 0u : (~(0xffffffffu >> (24 - shift)));
      if constexpr (Cached) {
        for (int64_t i = tid; i < n; i += kThreads) {
          const U32 x = ~s.ids[i];
          if (s.keys[i] == boundary && (x & mask) == prefix)
            atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
        }
      } else if (aligned) {
        const int64_t n4 = static_cast<int64_t>(n) >> 2;
        for (int64_t i = tid; i < n4; i += kThreads) {
          const Quad q = reinterpret_cast<const Quad *>(p)[i];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const U32 col = static_cast<U32>((i << 2) + j);
            const U32 x = ~col;
            if (ordered(q[j]) == boundary && (x & mask) == prefix)
              atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
          }
        }
        if (tid < (n & 3)) {
          const U32 col = static_cast<U32>((n4 << 2) + tid);
          const U32 x = ~col;
          if (ordered(p[col]) == boundary && (x & mask) == prefix)
            atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
        }
      } else {
        for (int64_t i = tid; i < n; i += kThreads) {
          const U32 x = ~static_cast<U32>(i);
          if (ordered(p[i]) == boundary && (x & mask) == prefix)
            atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
        }
      }
      choose_digit(s, shift);
    }
    min_inv_id = s.cut;
  }
  if constexpr (Cached) {
    for (int64_t i = tid; i < n; i += kThreads) {
      const U32 x = s.keys[i];
      const U32 col = s.ids[i];
      if (x > boundary || (x == boundary && ~col >= min_inv_id)) {
        out[atomicAdd(&s.count, 1)] = static_cast<int>(col);
      }
    }
  } else if (aligned) {
    const int64_t n4 = static_cast<int64_t>(n) >> 2;
    for (int64_t i = tid; i < n4; i += kThreads) {
      const Quad q = reinterpret_cast<const Quad *>(p)[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const U32 x = ordered(q[j]);
        const U32 col = static_cast<U32>((i << 2) + j);
        if (x > boundary || (x == boundary && ~col >= min_inv_id)) {
          out[atomicAdd(&s.count, 1)] = static_cast<int>(col);
        }
      }
    }
    if (tid < (n & 3)) {
      const U32 col = static_cast<U32>((n4 << 2) + tid);
      const U32 x = ordered(p[col]);
      if (x > boundary || (x == boundary && ~col >= min_inv_id)) {
        out[atomicAdd(&s.count, 1)] = static_cast<int>(col);
      }
    }
  } else {
    for (int64_t i = tid; i < n; i += kThreads) {
      const U32 x = ordered(p[i]);
      const U32 col = static_cast<U32>(i);
      if (x > boundary || (x == boundary && ~col >= min_inv_id)) {
        out[atomicAdd(&s.count, 1)] = static_cast<int>(col);
      }
    }
  }
}

__global__ __launch_bounds__(kThreads) void exact_logical_topk_kernel(
    const U32 *__restrict__ input,
    int stride,
    int width,
    const int *__restrict__ ends,
    int *__restrict__ dest,
    int k) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const U32 *p = input + int64_t(row) * stride;
  const int n = min(max(0, ends[row]), width);
  int *out = dest + int64_t(row) * k;
  if (n <= k) {
    for (int64_t i = tid; i < k; i += kThreads) {
      out[i] = i < n ? static_cast<int>(i) : -1;
    }
    return;
  }

  __shared__ Shared s;
  if (n <= kCapacity) {
    for (int i = tid; i < n; i += kThreads) {
      s.keys[i] = ordered(p[i]);
      s.ids[i] = U32(i);
    }
    __syncthreads();
    finish<true>(p, n, k, out, s);
    return;
  }

  if (n >= kSamples && k <= kCapacity - 256 &&
      (reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    const U32 pivot = propose(p, n, k, s);
    if (!tid) {
      s.gt_count = 0;
      s.eq_count = 0;
    }
    __syncthreads();

    int local_eq = 0;
    auto put = [&](U32 bits, int i) {
      const U32 v = ordered(bits);
      if (v > pivot) {
        const int slot = atomicAdd(&s.gt_count, 1);
        if (slot < kCapacity) {
          s.keys[slot] = v;
          s.ids[slot] = U32(i);
        }
      } else if (v == pivot) {
        ++local_eq;
      }
    };
    const int64_t n4 = static_cast<int64_t>(n) >> 2;
    for (int64_t i = tid; i < n4; i += kThreads) {
      const Quad q = reinterpret_cast<const Quad *>(p)[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) put(q[j], static_cast<int>((i << 2) + j));
    }
    if (tid < (n & 3)) put(p[(n4 << 2) + tid], static_cast<int>((n4 << 2) + tid));

    local_eq += __shfl_xor(local_eq, 32, 64);
    local_eq += __shfl_xor(local_eq, 16, 64);
    local_eq += __shfl_xor(local_eq, 8, 64);
    local_eq += __shfl_xor(local_eq, 4, 64);
    local_eq += __shfl_xor(local_eq, 2, 64);
    local_eq += __shfl_xor(local_eq, 1, 64);
    if ((tid & 63) == 0 && local_eq > 0) atomicAdd(&s.eq_count, local_eq);
    __syncthreads();

    const int gt = s.gt_count;
    const int eq = s.eq_count;
    // Fast path 1: strictly > pivot staged in [k, kCapacity]
    if (gt >= k && gt <= kCapacity) {
      finish<true>(p, gt, k, out, s);
      return;
    }
    // Fast path 2: pivot is the exact boundary (e.g. ReLU zero plateau).
    // All gt (< k <= kCapacity) elements are staged; pick first (k - gt)
    // smallest logical IDs matching pivot in ascending chunk order.
    if (gt < k && gt + eq >= k) {
      for (int i = tid; i < gt; i += kThreads) {
        out[i] = static_cast<int>(s.ids[i]);
      }
      int need = k - gt;
      int out_pos = gt;
      constexpr int64_t kChunk = 4 * kThreads;
      for (int64_t base = 0; base < n && need > 0; base += kChunk) {
        int cnt = 0;
        int matched[4];
        const int64_t qbase = base >> 2;
        if (base + kChunk <= n) {
          const Quad q = reinterpret_cast<const Quad *>(p)[qbase + tid];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (ordered(q[j]) == pivot) {
              matched[cnt++] =
                  static_cast<int>(base + (static_cast<int64_t>(tid) << 2) + j);
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int64_t col = base + (static_cast<int64_t>(tid) << 2) + j;
            if (col < n && ordered(p[col]) == pivot) {
              matched[cnt++] = static_cast<int>(col);
            }
          }
        }
        int w_scan = cnt;
#pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
          const int prev = __shfl_up(w_scan, d, 64);
          if ((tid & 63) >= d) w_scan += prev;
        }
        const int wave = tid >> 6;
        const int lane = tid & 63;
        if (lane == 63) s.hist[wave] = U32(w_scan);
        __syncthreads();
        int wave_off = 0;
        for (int w = 0; w < wave; ++w) wave_off += static_cast<int>(s.hist[w]);
        int chunk_tot = 0;
        for (int w = 0; w < 16; ++w) chunk_tot += static_cast<int>(s.hist[w]);
        const int my_off = wave_off + (w_scan - cnt);
        for (int j = 0; j < cnt; ++j) {
          if (my_off + j < need) out[out_pos + my_off + j] = matched[j];
        }
        out_pos += min(chunk_tot, need);
        need -= chunk_tot;
        __syncthreads();
      }
      return;
    }
  }
  finish<false>(p, n, k, out, s);
}

}  // namespace

extern "C" int launch_exact_logical_topk(
    const void *input,
    int stride,
    int width,
    const void *ends,
    void *out,
    int rows,
    int k,
    hipStream_t stream) {
  if (rows <= 0) return 0;
  if (width <= 0 || stride < width || k <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  exact_logical_topk_kernel<<<rows, kThreads, 0, stream>>>(
      static_cast<const U32 *>(input),
      stride,
      width,
      static_cast<const int *>(ends),
      static_cast<int *>(out),
      k);
  return static_cast<int>(hipGetLastError());
}
