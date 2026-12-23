// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Adapted gfx938 MLS, MMAC and DPP primitives from HYGON-AI/lightop
// dd87c237c448, csrc/mqa_logits/paged/paged_mqa_logits_fp8_impl.hpp.
// Grouped query tiles use a separate valid length for each query.
#include "csa_pair_hist.cuh"
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
// Long rows amortize query loads and histogram traffic over twice as many
// keys per block. Each packed half still counts at most kLongSpan keys.
constexpr int kLongSpan = 2048;
static_assert(kLongSpan % 256 == 0 && kLongSpan <= UINT16_MAX);

using I4 = int __attribute__((ext_vector_type(4)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

struct Args {
  const uint8_t *q;
  const uint8_t *cache;
  const float *weights;
  const int *lengths;
  const int *table;
  float *scores;
  int64_t page_stride;
  int64_t table_stride;
  int columns;
  int table_width;
  int pages;
  int rows;
  int steps;
};

#define WAIT(instr)                                                            \
  do {                                                                         \
    __builtin_amdgcn_sched_barrier(0);                                         \
    asm volatile(instr::: "memory");                                           \
    __builtin_amdgcn_sched_barrier(0);                                         \
  } while (false)

__device__ __forceinline__ int uniform(int x) {
  return __builtin_amdgcn_readfirstlane(x);
}

__device__ __forceinline__ void matrix_copy(uint8_t *lds, const uint8_t *src) {
#if defined(__gfx938__)
  const uintptr_t p = reinterpret_cast<uintptr_t>(src);
  U4 desc = {static_cast<unsigned>(uniform(p)),
             static_cast<unsigned>(uniform((p >> 32) & 0xffff)), 128u, 0u};
  int offset = uniform(reinterpret_cast<uintptr_t>(lds)) | 0x80000000u;
  // Wait five cycles after the last VGPR-to-SGPR write to the descriptor.
  asm volatile("s_nop 4\n\t"
               "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n\t"
               :
               : "s"(desc), "s"(offset)
               : "memory");
#endif
}

__device__ __forceinline__ I4 transposed(uint8_t *lds) {
  I4 value = {};
#if defined(__gfx938__)
  const int off = uniform(reinterpret_cast<uintptr_t>(lds));
  asm volatile("s_add_u32 m0, %1, 0x80000000\n\t"
               "s_nop 0\n\t"
               "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 "
               "row:0x3 col:0x1 alt:0x0\n\t"
               : "=v"(value)
               : "s"(off)
               : "memory");
#endif
  return value;
}

// For FP8 MMAC results use -median(-inf, -0, -dot). On gfx938 the
// median of two numbers and one NaN returns the larger number, -0 here.
// The sign reversal yields +0 for a NaN, matching fmaxf(dot, 0.f).
// Keep the MMAC dependency visible to the compiler and retain strict FMA.
__device__ __forceinline__ float positive_dot(float v) {
#if defined(__gfx938__)
  return -__builtin_amdgcn_fmed3f(-__builtin_inff(), -0.f, -v);
#else
  return fmaxf(v, 0.f);
#endif
}

struct Tile {
  I4 x[2];
};

__device__ __forceinline__ F4 product(const Tile &q, const Tile &k) {
  F4 acc = {};
#if defined(__gfx938__)
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(q.x[i].xy, k.x[i].xy,
                                                          acc, true, false);
    acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(q.x[i].zw, k.x[i].zw,
                                                          acc, true, false);
  }
#endif
  return acc;
}

// Verify: keep two queries in registers and stream 64-key tiles per
// wave. Each tile spans two independent physical 32-slot pages. Reversing
// MMAC operands puts four heads (one key) in each lane's accumulator.
template <int Span>
__global__ __launch_bounds__(256) void csa_pair_scores(Args a, unsigned *hist) {
  const int row = blockIdx.x * 2;
  const int start = blockIdx.y * Span;
  const int len[2] = {a.lengths[row], a.lengths[row + 1]};
  const int upper = min(a.columns, max(len[0], len[1]));
  if (start >= upper)
    return;
  // The query barrier below also makes this initialization visible.
  __shared__ unsigned bins[256];
  bins[threadIdx.x] = 0;
  const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  const int *table = a.table + (row / a.steps) * a.table_stride;
  extern __shared__ __align__(1024) uint8_t scratch[];
  // Each wave handles two adjacent pages per 256-column strip. Gather
  // their IDs once while staging Q, then broadcast from the owning lane.
  constexpr int kParts = Span / 256;
  static_assert(Span % 256 == 0 && 2 * kParts <= 64);
  const int first = start + wave * 64;
  const int page0 = first / 32;
  const int idx = page0 + (lane / 2) * 8 + lane % 2;
  const int page =
      lane < 2 * kParts && idx < a.table_width && idx * 32 < upper
          ? table[idx]
          : -1;
  const int cached = unsigned(page) < unsigned(a.pages) ? page : -1;
  Tile query[2][4];
  F4 gate[2][4];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int offset = r * 8192 + wave * 2048;
    matrix_copy(scratch + offset, a.q + int64_t(row) * 8192 + offset);
  }
  WAIT("s_waitcnt vmcnt(0)");
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      auto src = scratch + r * 8192 + h * 2048;
      query[r][h].x[0] = transposed(src);
      query[r][h].x[1] = transposed(src + 1024);
      const int head = (row + r) * 64 + h * 16 + lane / 16 * 4;
      gate[r][h] = *reinterpret_cast<const F4 *>(a.weights + head);
    }
  }
  WAIT("s_waitcnt lgkmcnt(0)");
  __syncthreads();
  // Stream pages across 64-key groups. The last page of a group
  // prefetches the first page of the next group for this same wave.
  auto local = scratch + wave * 4096;
  auto issue = [&](int id) {
    if (id < 0)
      return 0.f;
    auto kv = a.cache + id * a.page_stride;
    matrix_copy(local, kv);
    matrix_copy(local + 2048, kv + 2048);
    return reinterpret_cast<const float *>(kv + 4096)[lane % 32];
  };
  auto page_id = [&](int t) {
    return __builtin_amdgcn_readlane(cached, t);
  };
  int pending = page_id(0);
  float carried = issue(pending);
#pragma unroll 2
  for (int part = 0; part < kParts; ++part) {
    const int base = first + part * 256;
    if (base >= upper)
      break;
    float sums[2][4] = {};
    float scale = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int id = pending;
      if (lane / 32 == p)
        scale = carried;
      const int next = 2 * part + p + 1;
      pending = next < 2 * kParts ? page_id(next) : -1;
      WAIT("s_waitcnt vmcnt(0)");

      Tile key[2];
      if (id >= 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          auto src = local + j * 2048;
          key[j] = Tile{{transposed(src), transposed(src + 1024)}};
        }
        WAIT("s_waitcnt lgkmcnt(0)");
      }
      // Both halves of this page are in registers. Reuse this wave's
      // LDS slice for the next load while computing the current dots.
      carried = issue(pending);
      if (id < 0)
        continue;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const Tile &k = key[j];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          F4 acc = {};
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            F4 dot = product(k, query[r][h]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
              acc[i] =
                  __builtin_fmaf(positive_dot(dot[i]), gate[r][h][i], acc[i]);
          }
          // Match the adjacent-head FP32 tree used by the reference scorers.
          // Reassociating the adds can change the last selected token.
          sums[r][p * 2 + j] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        }
      }
    }
    // Exchange partial sums across the four head groups. Each lane owns
    // one output column, so no LDS reduction or atomic store is needed.
    const int col = base + lane;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float pair[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float x = sums[r][i * 2], y = sums[r][i * 2 + 1];
        const float peer = __int_as_float(__builtin_amdgcn_ds_swizzle(
            __float_as_int((lane & 16) ? x : y), 0x401f));
        pair[i] = ((lane & 16) ? y : x) + peer;
      }
      const int hi = lane / 32;
      const float other = __int_as_float(__builtin_amdgcn_ds_permute(
          (lane ^ 32) * 4, __float_as_int(pair[1 - hi])));
      if (col < a.columns) {
        const bool valid = col < len[r];
        const float score = (pair[hi] + other) * scale;
        a.scores[(row + r) * a.columns + col] = valid ? score : -INFINITY;
        if (valid)
          atomicAdd(bins + (csa_pair::bucket(score) - 384), 1u << (16 * r));
      }
    }
  }
  __syncthreads();
  hist[(blockIdx.x * gridDim.y + blockIdx.y) * 256 + threadIdx.x] =
      bins[threadIdx.x];
}
#undef WAIT
} // namespace

namespace selector {
constexpr unsigned kBins = 1024;
constexpr unsigned kK = 1024;
constexpr unsigned kCap = 3072;
constexpr unsigned kWave = 64;
__device__ __forceinline__ unsigned key(float score) {
  unsigned u = __float_as_uint(score);
  if ((u << 1) == 0)
    u = 0;
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// One lane submits the votes for its bin. Other bins vote independently.
__device__ __forceinline__ void add_votes(unsigned *bins, unsigned bin) {
  const unsigned first = __builtin_amdgcn_readfirstlane(bin);
  const unsigned long long match = __ballot(bin == first);
  if (threadIdx.x % kWave == static_cast<unsigned>(__ffsll(match) - 1))
    atomicAdd(bins + first, static_cast<unsigned>(__popcll(match)));
  if (bin != first)
    atomicAdd(bins + bin, 1u);
}

struct Args {
  const float *scores;
  const int32_t *counts;
  int32_t *out;
  unsigned *hist;
  int64_t stride;
  int columns;
  unsigned groups;
};

struct Pair {
  unsigned ordered;
  unsigned index;
};

template <unsigned Words, unsigned Capacity = kCap> struct Scratch {
  static constexpr unsigned kWords = Words * kBins;
  static __device__ __forceinline__ unsigned bin(float x) {
    return csa_pair::bucket(x);
  }
  unsigned greater[kWords];
  unsigned equal[kWords];
  Pair candidates[Capacity];
  unsigned hist[kBins];
  unsigned wave[kBins / kWave];
  unsigned bucket;
  unsigned population;
  unsigned need;
  unsigned size;
};

// Inclusive scan within 16 lanes, then broadcast row totals to rows 1/3
// and the first half-wave total to rows 2/3.
__device__ __forceinline__ unsigned scan_wave(unsigned x) {
  x += __builtin_amdgcn_update_dpp(0, x, 0x111, 15, 15, true);
  x += __builtin_amdgcn_update_dpp(0, x, 0x112, 15, 15, true);
  x += __builtin_amdgcn_update_dpp(0, x, 0x114, 15, 15, true);
  x += __builtin_amdgcn_update_dpp(0, x, 0x118, 15, 15, true);
  x += __builtin_amdgcn_update_dpp(0, x, 0x142, 10, 15, true);
  x += __builtin_amdgcn_update_dpp(0, x, 0x143, 12, 15, true);
  return x;
}

// Exclusive prefix by lane, then by wave. Every call has a block barrier
// after the caller has consumed its offsets and before wave[] is reused.
template <typename Storage>
__device__ __forceinline__ unsigned prefix(Storage &sm, unsigned v) {
  const unsigned t = threadIdx.x;
  const unsigned sum = scan_wave(v);
  if (t % kWave == kWave - 1)
    sm.wave[t / kWave] = sum;
  __syncthreads();
  if (t < kWave) {
    const unsigned w = t < kBins / kWave ? sm.wave[t] : 0;
    const unsigned s = scan_wave(w);
    if (t < kBins / kWave)
      sm.wave[t] = s - w;
  }
  __syncthreads();
  return sm.wave[t / kWave] + sum - v;
}

template <typename Storage>
__device__ __forceinline__ void find_cut(Storage &sm, unsigned count,
                                         unsigned need) {
  const unsigned before = prefix(sm, count);
  if (before < need && need <= before + count) {
    sm.bucket = kBins - 1 - threadIdx.x;
    sm.need = need - before;
    sm.population = count;
  }
  __syncthreads();
}

__device__ __forceinline__ void mark(unsigned *bits, unsigned col) {
  atomicOr(bits + (col >> 5), 1u << (col & 31));
}

template <unsigned Words>
__device__ __forceinline__ bool collect(Scratch<Words> &sm, unsigned col,
                                        float x, unsigned cut) {
  const unsigned b = sm.bin(x);
  if (b == cut) {
    const unsigned idx = atomicAdd(&sm.size, 1u);
    if (idx < kCap)
      sm.candidates[idx] = {key(x), col};
  }
  return b > cut;
}

// Each complete wave owns two consecutive words, including a zero-padded
// final word. Overwrite both masks when a provisional pivot misses.
template <unsigned Words, unsigned Capacity>
__device__ __forceinline__ void store_masks(Scratch<Words, Capacity> &sm,
                                            unsigned i, uint64_t higher,
                                            uint64_t tied) {
  const unsigned lane = i % kWave;
  if (lane < 2) {
    const unsigned word = (i / kWave) * 2 + lane;
    sm.greater[word] = higher >> (lane * 32);
    sm.equal[word] = tied >> (lane * 32);
  }
}

struct CutKey {
  unsigned threshold, mask;
};

template <bool Wide, unsigned Words>
__device__ __forceinline__ CutKey refine_key(Scratch<Words> &sm, const float *row,
                                            int n, unsigned cut,
                                            unsigned population) {
  const int t = threadIdx.x;
  const int limit = Wide ? n : population;
  const bool full = csa_pair::tail(cut);
  unsigned threshold = 0;
  unsigned mask = 0;
  for (int shift = full ? 20 : 10; shift >= 0; shift -= 10) {
    sm.hist[t] = 0;
    __syncthreads();
    for (int i = t; i < limit; i += kBins) {
      if (Wide && sm.bin(row[i]) != cut)
        continue;
      const unsigned v = Wide ? key(row[i]) : sm.candidates[i].ordered;
      if ((v & mask) == threshold)
        add_votes(sm.hist, (v >> shift) & 1023u);
    }
    __syncthreads();
    find_cut(sm, sm.hist[kBins - 1 - t], sm.need);
    threshold |= sm.bucket << shift;
    mask |= 1023u << shift;
    __syncthreads();
  }
  return {threshold, mask};
}

template <bool Wide, unsigned Words>
__device__ __forceinline__ void refine(Scratch<Words> &sm, const float *row,
                                       int n, unsigned cut,
                                       unsigned population) {
  const int t = threadIdx.x;
  const auto boundary = refine_key<Wide>(sm, row, n, cut, population);
  const unsigned threshold = boundary.threshold, mask = boundary.mask;
  if constexpr (Wide) {
    const unsigned end = (n + kWave - 1) & ~(kWave - 1);
    for (unsigned i = t; i < end; i += kBins) {
      const float x = i < n ? row[i] : 0.0f;
      const unsigned b = sm.bin(x);
      const unsigned low = key(x) & mask;
      const bool high = b > cut || (b == cut && low > threshold);
      store_masks(sm, i, __ballot(i < n && high),
                  __ballot(i < n && b == cut && low == threshold));
    }
  } else {
    for (int i = t; i < population; i += kBins) {
      const Pair p = sm.candidates[i];
      const unsigned low = p.ordered & mask;
      if (low > threshold)
        mark(sm.greater, p.index);
      else if (low == threshold)
        mark(sm.equal, p.index);
    }
  }
}

template <bool Windowed = false, unsigned Words, unsigned Capacity>
__device__ __forceinline__ void publish(Scratch<Words, Capacity> &sm, int32_t *out,
                                        unsigned base = 0) {
  const unsigned t = threadIdx.x;
  // Each lane owns Words consecutive 32-column bitmaps. Prefix sums on the
  // threshold ties implement the lowest-index tie break before packing.
  unsigned same[Words];
  unsigned keep[Words];
  unsigned votes = 0;
#pragma unroll
  for (int i = 0; i < Words; ++i) {
    same[i] = sm.equal[Words * t + i];
    votes += __popc(same[i]);
    keep[i] = sm.greater[Words * t + i];
  }
  unsigned offset, dst;
  {
    // Exclusive prefixes fit in 16 bits even for 65536 equal scores.
    // Compute the window total after unpacking the final lane's prefix.
    unsigned higher = 0;
#pragma unroll
    for (int i = 0; i < Words; ++i)
      higher += __popc(keep[i]);
    const unsigned pair = prefix(sm, (higher << 16) | votes);
    offset = pair & 65535u;
    dst = (pair >> 16) + min(offset, sm.need);
    if constexpr (Windowed) {
      if (t == kBins - 1) {
        sm.population = offset + votes;
        sm.size = (pair >> 16) + higher + min(offset + votes, sm.need);
      }
    }
  }
  int allow = static_cast<int>(sm.need) - static_cast<int>(offset);
#pragma unroll
  for (int i = 0; i < Words; ++i) {
    const int w = __popc(same[i]);
    if (allow >= w)
      keep[i] |= same[i];
    else if (allow > 0) {
      unsigned x = same[i];
      for (int j = 0; j < allow; ++j)
        x &= x - 1;
      keep[i] |= same[i] ^ x;
    }
    allow -= w;
  }
#pragma unroll
  for (int i = 0; i < Words; ++i) {
    unsigned mask = keep[i];
    while (mask) {
      out[dst++] = base + (Words * t + i) * 32 + __ffs(mask) - 1;
      mask &= mask - 1;
    }
  }
}

template <unsigned Words>
__device__ __forceinline__ void
refine_candidates(Scratch<Words> &sm, const float *row, int n, unsigned cut,
                  unsigned population) {
  for (int j = threadIdx.x * 4; j < n; j += 4 * kBins) {
    if (j + 4 <= n) {
      const float4 s = *reinterpret_cast<const float4 *>(row + j);
      // Four aligned columns always share a bitmap word.
      unsigned bits = collect(sm, j, s.x, cut);
      bits |= collect(sm, j + 1, s.y, cut) << 1;
      bits |= collect(sm, j + 2, s.z, cut) << 2;
      bits |= collect(sm, j + 3, s.w, cut) << 3;
      if (bits)
        atomicOr(sm.greater + (j >> 5), bits << (j & 31));
    } else {
      for (int k = j; k < n; k++)
        if (collect(sm, k, row[k], cut))
          mark(sm.greater, k);
    }
  }
  __syncthreads();
  refine<false>(sm, row, n, cut, population);
}

template <unsigned Words>
__device__ __forceinline__ bool try_pivot(Scratch<Words> &sm, const float *row,
                                          int n, unsigned cut) {
  const unsigned t = threadIdx.x;
  const unsigned lane = t % kWave;
  // Take an actual member of the cutoff bin, even when it is a sparse
  // plateau among signed zeros. A miss is safe and uses full refinement.
  unsigned pivot = key(0.0f);
  if (cut != 512 && sm.bin(row[n / 2]) == cut) {
    pivot = key(row[n / 2]);
  } else if (cut != 512) {
    if (t == 0)
      sm.bucket = kBins;
    __syncthreads();
    const float x = row[t];
    const unsigned long long eligible = __ballot(sm.bin(x) == cut);
    if (lane == 0 && eligible)
      atomicMin(&sm.bucket, t + static_cast<unsigned>(__ffsll(eligible) - 1));
    __syncthreads();
    if (sm.bucket == kBins)
      return false;
    pivot = key(row[sm.bucket]);
  }
  unsigned larger = 0, tied = 0;
  const unsigned end = (n + kWave - 1) & ~(kWave - 1);
  if (cut == 512) {
    // Both signed zeros own a dedicated bin. Its tie quota is already exact.
#pragma unroll 4
    for (unsigned i = t; i < end; i += kBins) {
      const unsigned u = i < n ? __float_as_uint(row[i]) : 0x80000000u;
      const auto eq = __ballot(i < n && (u << 1) == 0);
      const auto hi = __ballot(int(u) > 0);
      store_masks(sm, i, hi, eq);
    }
    __syncthreads();
    return true;
  }
  for (unsigned i = t; i < end; i += kBins) {
    const bool valid = i < n;
    const unsigned v = valid ? key(row[i]) : 0;
    const uint64_t chosen = __ballot(valid && v == pivot);
    const uint64_t higher = __ballot(valid && v > pivot);
    store_masks(sm, i, higher, chosen);
    larger += __popcll(higher);
    tied += __popcll(chosen);
  }
  if (lane == 0) {
    sm.hist[t / kWave] = larger;
    sm.hist[kBins / kWave + t / kWave] = tied;
  }
  __syncthreads();
  if (t < kBins / kWave) {
    unsigned hi = sm.hist[t];
    unsigned eq = sm.hist[kBins / kWave + t];
#pragma unroll
    for (int delta = 8; delta; delta >>= 1) {
      hi += __shfl_xor(hi, delta, kWave);
      eq += __shfl_xor(eq, delta, kWave);
    }
    if (t == 0) {
      sm.size = hi < kK && kK <= hi + eq;
      if (sm.size)
        sm.need = kK - hi;
    }
  }
  __syncthreads();
  return sm.size != 0;
}

// Each aligned vector belongs to a tile that the scorer wrote in full.
// Padding is excluded from all votes and candidate stores.
template <class Visit>
__device__ __forceinline__ void visit_keys(const float *row, int n, Visit visit) {
  // Issue independent vector reads before the divergent LDS updates.
  // Only the last group needs per-column bounds checks.
  constexpr int batch = 4;
  constexpr int step = 4 * kBins;
  const int full = n / (step * batch) * (step * batch);
  for (int j = 4 * threadIdx.x; j < full; j += step * batch) {
    F4 v[batch];
#pragma unroll
    for (int k = 0; k < batch; ++k)
      v[k] = *reinterpret_cast<const F4 *>(row + j + k * step);
#pragma unroll
    for (int k = 0; k < batch; ++k) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        visit(key(v[k][i]), unsigned(j + k * step + i));
    }
  }
#pragma unroll 1
  for (int j = full + 4 * threadIdx.x; j < n; j += step) {
    const F4 v = *reinterpret_cast<const F4 *>(row + j);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (j + i < n)
        visit(key(v[i]), unsigned(j + i));
    }
  }
}

// Unpack each tile before summing. A whole row can overflow either half.
template <bool Staged>
__global__ __launch_bounds__(kBins) void csa_pick_long(Args a) {
  constexpr unsigned words = 2;
  constexpr unsigned capacity = 5 * kBins;
  using Storage = Scratch<words, capacity>;
  static_assert(sizeof(Storage) <= 64 * 1024);
  __shared__ Storage sm;
  const unsigned t = threadIdx.x;
  const int r = blockIdx.x;
  int32_t *out = a.out + r * kK;
  const int n = min(a.columns, max(0, a.counts[r]));
  if (n <= kK) {
    out[t] = int(t) < n ? int(t) : -1;
    return;
  }
  const float *row = a.scores + r * a.stride;
  const unsigned *hist = a.hist + (r / 2) * a.groups * 256 + 255 - (t % 256);
  const unsigned limit = (n + kLongSpan - 1) / kLongSpan;
  unsigned count = 0;
#pragma unroll 8
  for (unsigned g = t / 256; g < limit; g += 4)
    count += (hist[g * 256] >> ((r & 1) * 16)) & 0xffffu;
  sm.hist[t] = count;
  __syncthreads();
  unsigned total = 0;
  if (t >= 384 && t < 640) {
    const unsigned b = t - 384;
    total = sm.hist[b] + sm.hist[b + 256] + sm.hist[b + 512] + sm.hist[b + 768];
  }
  find_cut(sm, total, kK);
  const unsigned cut = sm.bucket;
  if (cut == 512 && sm.population == unsigned(n)) {
    out[t] = t;
    return;
  }

  // Keep all keys in and above the cutoff bucket. If they do not fit,
  // narrow the interval by one radix digit and try again. Each retained
  // column carries its original index, so insertion order is immaterial.
  unsigned lo = csa_pair::lower_bound_key(cut);
  unsigned hi = cut == 639 ? ~0u : csa_pair::lower_bound_key(cut + 1) - 1;
  unsigned kept = 0;
  for (int shift = csa_pair::tail(cut) ? 20 : 10;; shift -= 10) {
    const unsigned eligible = (kK - sm.need) + sm.population;
    if (!kept && eligible <= capacity) {
      kept = eligible;
      if (t == 0)
        sm.size = 0;
      __syncthreads();
      visit_keys(row, n, [&](unsigned v, unsigned col) {
        if (v >= lo) {
          const unsigned pos = atomicAdd(&sm.size, 1u);
          sm.candidates[pos] = {v, col};
        }
      });
      __syncthreads();
    }
    // If the whole bucket wins, its lower bound already selects exactly K.
    if (shift < 0 || lo == hi || sm.need == sm.population)
      break;
    sm.hist[t] = 0;
    __syncthreads();
    auto vote = [&](unsigned v, unsigned) {
      if (lo <= v && v <= hi)
        add_votes(sm.hist, (v >> shift) & 1023u);
    };
    if (kept) {
      for (unsigned j = t; j < kept; j += kBins)
        vote(sm.candidates[j].ordered, 0);
    } else {
      visit_keys(row, n, vote);
    }
    __syncthreads();
    find_cut(sm, sm.hist[kBins - 1 - t], sm.need);
    // Tails share two high bits, interior buckets share twelve. The
    // next digit fixes ten more bits of the ordered FP32 threshold.
    lo = (lo & (~1023u << shift)) | (sm.bucket << shift);
    hi = lo | ((1u << shift) - 1);
    __syncthreads();
  }

  // Rebuild masks in column order. Large tie sets that never fit in
  // LDS keep the full-row bitmap path and the same low-index tie break.
  // find_cut has synchronized the last histogram reads. The window scan
  // uses sm.wave, so reuse the 4 KiB histogram to coalesce uncached writes.
  static_assert(kBins == kK && sizeof(unsigned) == sizeof(int32_t));
  auto *pending = reinterpret_cast<int32_t *>(sm.hist);
  constexpr int span = words * 32 * kBins;
  unsigned written = 0;
  for (int base = 0; base < n; base += span) {
    if (kept) {
#pragma unroll
      for (unsigned j = 0; j < words; ++j)
        sm.greater[t + j * kBins] = sm.equal[t + j * kBins] = 0;
      __syncthreads();
      for (unsigned j = t; j < kept; j += kBins) {
        const Pair p = sm.candidates[j];
        const unsigned offset = p.index - base;
        if (offset < span && p.ordered >= lo)
          mark(p.ordered == lo ? sm.equal : sm.greater, offset);
      }
    } else {
      // The threshold can have more ties than fit in LDS. Keep consecutive
      // lanes in column order for the low-index tie break across windows.
      constexpr unsigned batch = 4;
      const unsigned live = min(unsigned(span), unsigned(n - base));
      const unsigned full = live / (batch * kBins) * (batch * kBins);
      for (unsigned i = t; i < full; i += batch * kBins) {
        unsigned v[batch];
#pragma unroll
        for (unsigned j = 0; j < batch; ++j)
          v[j] = key(row[base + i + j * kBins]);
#pragma unroll
        for (unsigned j = 0; j < batch; ++j)
          store_masks(sm, i + j * kBins, __ballot(v[j] > lo), __ballot(v[j] == lo));
      }
      // Finish the last wave, then clear any unused bitmap words directly.
      const unsigned end = (live + kWave - 1) & ~(kWave - 1);
      for (unsigned i = full + t; i < end; i += kBins) {
        const unsigned v = i < live ? key(row[base + i]) : 0;
        store_masks(sm, i, __ballot(i < live && v > lo),
                    __ballot(i < live && v == lo));
      }
      for (unsigned i = end / 32 + t; i < words * kBins; i += kBins)
        sm.greater[i] = sm.equal[i] = 0;
    }
    __syncthreads();
    publish<true>(sm, (Staged ? pending : out) + written, base);
    __syncthreads();
    written += sm.size;
    if (t == 0)
      sm.need -= min(sm.need, sm.population);
    __syncthreads();
    if (written == kK)
      break;
  }
  if constexpr (Staged)
    out[t] = pending[t];
}

template <unsigned Words>
__global__ __launch_bounds__(kBins) void csa_pick_ascending(Args a) {
  __shared__ Scratch<Words> sm;
  const int t = threadIdx.x;
  const int r = blockIdx.x;
  int32_t *out = a.out + r * kK;
  const int n = min(a.columns, max(0, a.counts[r]));
  if (n <= kK) {
    out[t] = t < n ? t : -1;
    return;
  }
  const float *row = a.scores + r * a.stride;
  unsigned total = 0;
  if constexpr (Words == 1) {
    const unsigned bin = kBins - 1 - t;
    if (bin >= 384 && bin < 640) {
      const unsigned *hist = a.hist + (r / 2) * a.groups * 256 + (bin - 384);
      // Never read an unwritten group beyond the live prefix of this row.
      const unsigned limit = (n + 1023) / 1024;
      // Each half accumulates at most 32 groups of 1024 votes, so the
      // low count cannot carry into the high count. Unpack only once.
      unsigned g = 0;
      for (; g + 8 <= limit; g += 8) {
        unsigned v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          v[j] = hist[(g + j) * 256];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          total += v[j];
      }
      for (; g < limit; ++g)
        total += hist[g * 256];
      total = (total >> ((r % 2) * 16)) & 65535;
    }
  } else if constexpr (Words == 2) {
    // With 33..64 groups, use all four 256-thread stripes for the loads.
    // Each stripe handles a disjoint set of groups for the same bins.
    const unsigned *hist = a.hist + (r / 2) * a.groups * 256 + 255 - (t % 256);
    const unsigned limit = (n + 1023) / 1024;
    unsigned g = t / 256;
    for (; g + 12 < limit; g += 16) {
      unsigned v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        v[j] = hist[(g + 4 * j) * 256];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        total += v[j];
    }
    for (; g < limit; g += 4)
      total += hist[g * 256];
    sm.hist[t] = total;
    __syncthreads();
    total = 0;
    if (t >= 384 && t < 640) {
      const int b = t - 384;
      total =
          sm.hist[b] + sm.hist[b + 256] + sm.hist[b + 512] + sm.hist[b + 768];
      total = (total >> ((r % 2) * 16)) & 65535;
    }
  }
#pragma unroll
  for (int j = 0; j < Words; j++) {
    sm.greater[j * kBins + t] = 0;
    sm.equal[j * kBins + t] = 0;
  }
  if (t == 0)
    sm.size = 0;
  {
    // Bins [384, 640) occupy waves 6..9 in descending order. Their
    // four totals suffice for the initial pivot; refinements use all bins.
    const unsigned sum = scan_wave(total);
    if (t >= 384 && t < 640 && t % kWave == kWave - 1)
      sm.wave[t / kWave - 6] = sum;
    __syncthreads();
    if (t >= 384 && t < 640) {
      unsigned before = sum - total;
#pragma unroll
      for (int i = 0; i < 3; ++i)
        before += t >= 448 + 64 * i ? sm.wave[i] : 0;
      if (before < kK && kK <= before + total) {
        sm.bucket = kBins - 1 - t;
        sm.need = kK - before;
        sm.population = total;
      }
    }
    __syncthreads();
  }
  const unsigned cut = sm.bucket;
  const unsigned population = sm.population;
  if (cut == 512 && population == n) {
    out[t] = t;
    return;
  }
  if (population > kCap) {
    __syncthreads();
    if (!try_pivot(sm, row, n, cut)) {
      refine<true>(sm, row, n, cut, population);
      __syncthreads();
    }
    publish(sm, out);
    return;
  }
  refine_candidates(sm, row, n, cut, population);
  __syncthreads();
  publish(sm, out);
}

} // namespace selector

extern "C" int csa_top1024(const Args *a, unsigned *hist, int32_t *out, int staged,
                           hipStream_t stream) {
  const int n = a->columns;
  const int span = n > UINT16_MAX ? kLongSpan : 1024;
  if (a->rows <= 0 || a->steps <= 0 || a->steps % 2 || a->rows % a->steps ||
      n < 1024 || n > 65535 * span || n % 4 ||
      int64_t(a->rows) * n > INT32_MAX || a->table_width < (n + 31) / 32)
    return hipErrorInvalidValue;
  const unsigned groups = (n + span - 1) / span;
  const dim3 grid(a->rows / 2, groups);
  if (n > UINT16_MAX)
    csa_pair_scores<kLongSpan><<<grid, 256, 16384, stream>>>(*a, hist);
  else
    csa_pair_scores<1024><<<grid, 256, 16384, stream>>>(*a, hist);
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    return status;
  selector::Args pick{a->scores, a->lengths, out, hist, n, n, groups};
  if (n > UINT16_MAX && staged)
    selector::csa_pick_long<true><<<a->rows, 1024, 0, stream>>>(pick);
  else if (n > UINT16_MAX)
    selector::csa_pick_long<false><<<a->rows, 1024, 0, stream>>>(pick);
  else if (n <= 32768)
    selector::csa_pick_ascending<1><<<a->rows, 1024, 0, stream>>>(pick);
  else
    selector::csa_pick_ascending<2><<<a->rows, 1024, 0, stream>>>(pick);
  return hipGetLastError();
}
