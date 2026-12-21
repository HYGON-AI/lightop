// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Exact Top512/1024/2048 over fully materialized FP32 scores, for wave64 HIP.
// Sampling only proposes a cutoff; a complete scan certifies every fast path.
// All decisions remain on device during Graph replay.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipcub/hipcub.hpp>
#include <cstdint>
#include <climits>

namespace at {
namespace native {
namespace adaptive_topk_detail {
constexpr int Threads = 1024;
constexpr int Samples = 2048;
constexpr int SampleItems = Samples / Threads;
using Scan = hipcub::BlockScan<int, Threads>;
using Reduce = hipcub::BlockReduce<int, Threads>;
struct Counts { int positive, zero, nan; };
struct AddCounts {
  __device__ Counts operator()(const Counts& a, const Counts& b) const {
    return {a.positive+b.positive, a.zero+b.zero, a.nan+b.nan};
  }
};
using CountReduce = hipcub::BlockReduce<Counts, Threads>;
struct KeyRange { uint32_t low, high; };
struct MergeRange {
  __device__ KeyRange operator()(const KeyRange& a, const KeyRange& b) const {
    return {::min(a.low,b.low), ::max(a.high,b.high)};
  }
};
using RangeReduce = hipcub::BlockReduce<KeyRange, Threads>;

union Temporary {
  Scan::TempStorage scan;
  Reduce::TempStorage reduce;
  CountReduce::TempStorage counts;
  RangeReduce::TempStorage range;
};

template <int K>
struct Shared {
  uint32_t keys[2*K];
  int ids[2*K];
  int selected[((K+Threads-1)/Threads)*Threads];
  int hist[256];
  Temporary temp;
  uint32_t pivot, prefix, mask;
  uint32_t low, high;
  int count, equal, rank, active, route, emitted, eq_used;
};

// Pad the block sort, never the logical output (K may be below one CTA).
template <int K> constexpr int Items = (K + Threads - 1) / Threads;

template <int K, bool Sorted>
union SelectionStorage { Shared<K> selection; };

template <int K>
union SelectionStorage<K, true> {
  Shared<K> selection;
  typename hipcub::BlockRadixSort<uint32_t, Threads, Items<K>, int>::TempStorage sort;
};

template <int K>
__device__ void sorted_topk_tail(uint32_t (&keys)[Items<K>], int (&ids)[Items<K>],
    SelectionStorage<K, true>& storage, int row, int offset, int* raw, int* mapped,
    float* values, float* thresholds) {
  using Sort = hipcub::BlockRadixSort<uint32_t, Threads, Items<K>, int>;
  __syncthreads();
  Sort(storage.sort).SortDescending(keys, ids);
  for (int j = 0; j < Items<K>; ++j) {
    const int slot = threadIdx.x*Items<K> + j;
    if (slot >= K) continue;
    const int at = row*K + slot;
    const float value = __uint_as_float(keys[j] & 0x80000000u ? keys[j] & 0x7fffffffu : ~keys[j]);
    if (raw) raw[at] = ids[j];
    mapped[at] = ids[j] < 0 ? -1 : ids[j]+offset;
    if (values) values[at] = value;
    if (thresholds && slot == K-1) thresholds[row] = value;
  }
}

// Matches LightOp's ordered FP32 bits, including signed zero / NaN payloads.
__device__ __forceinline__ uint32_t key(float value) {
  uint32_t bits = __float_as_uint(value);
  return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

__device__ __forceinline__ int reserve_wave(bool keep, int* counter) {
  const int lane = threadIdx.x % 64;
  const uint64_t votes = __ballot(keep);
  if (!votes) return 0;
  int base = 0;
  if (lane == 0 && votes) base = atomicAdd(counter, __popcll(votes));
  base = __shfl(base, 0, 64);
  const uint64_t before = lane ? ((uint64_t{1} << lane) - 1) : 0;
  return base + __popcll(votes & before);
}

__device__ __forceinline__ void histogram_add(int* hist, bool valid, int digit) {
  // Concentrated waves issue one atomic, ordinary waves retain direct atomics.
  const int first = __shfl(digit, 0, 64);
  if (__all(valid && digit == first)) {
    if (threadIdx.x % 64 == 0) atomicAdd(hist + first, 64);
  } else if (valid) {
    atomicAdd(hist + digit, 1);
  }
  return;
}

// Select one sample order statistic without sorting the other samples.
// Keep ordered FP32 keys throughout, including signed zero and NaN payloads.
template <int K, int Items = SampleItems>
__device__ void sample_select(const uint32_t (&samples)[Items],
                              int rank, Shared<K>& s) {
  const int tid = threadIdx.x;
  KeyRange local{UINT_MAX, 0};
  for (int j = 0; j < Items; ++j) {
    local.low = ::min(local.low, samples[j]);
    local.high = ::max(local.high, samples[j]);
  }
  const KeyRange range = RangeReduce(s.temp.range).Reduce(local, MergeRange{});
  if (tid == 0) { s.low = range.low; s.high = range.high; }
  __syncthreads();
  if (s.low == s.high) {
    if (tid == 0) s.pivot = s.low;
    __syncthreads();
    return;
  }
  const int first_shift = ((31 - __clz(s.low ^ s.high)) / 8) * 8;
  if (tid == 0) {
    s.mask = first_shift == 24 ? 0 : ~((1u << (first_shift + 8)) - 1);
    s.prefix = s.low & s.mask;
    s.rank = rank;
  }
  __syncthreads();
  for (int shift = first_shift; shift >= 0; shift -= 8) {
    if (tid < 256) s.hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s.prefix, mask = s.mask;
    for (int j = 0; j < Items; ++j)
      histogram_add(s.hist, (samples[j] & mask) == prefix,
                    (samples[j] >> shift) & 255);
    __syncthreads();
    const int count = tid < 256 ? s.hist[tid] : 0;
    int cumulative = 0, total = 0;
    Scan(s.temp.scan).InclusiveSum(count, cumulative, total);
    __syncthreads();
    const int above = total - cumulative;
    if (tid < 256 && above < s.rank && above + count >= s.rank) {
      s.active = count;
      s.hist[0] = s.rank - above;
      s.hist[1] = tid;
    }
    __syncthreads();
    if (tid == 0) {
      s.rank = s.hist[0];
      s.prefix |= static_cast<uint32_t>(s.hist[1]) << shift;
      s.mask |= 0xffu << shift;
    }
    __syncthreads();
    if (s.active == s.rank || shift == 0) break;
  }
  // If the whole boundary bucket is needed, its minimum is the exact pivot.
  local = {UINT_MAX, 0};
  for (int j = 0; j < Items; ++j)
    if ((samples[j] & s.mask) == s.prefix)
      local.low = ::min(local.low, samples[j]);
  const KeyRange boundary = RangeReduce(s.temp.range).Reduce(local, MergeRange{});
  if (tid == 0) s.pivot = boundary.low;
  __syncthreads();
}

// Full-width fallback or exact refinement of a certified, bounded candidate set.
// When selecting_id, select the smallest logical IDs among equal-score ties.
template <bool Cached, bool SelectingID, int K, typename Row>
__device__ uint32_t refine(Row input, int n, Shared<K>& s,
                          int rank, uint32_t score_boundary = 0) {
  const int tid = threadIdx.x;
  if (tid == 0) { s.prefix = 0; s.mask = 0; s.rank = rank; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) s.hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s.prefix, mask = s.mask;
    for (int base = 0; base < n; base += Threads) {
      const int i = base + tid;
      uint32_t score_key = 0, candidate_key = 0;
      bool valid = i < n;
      if (valid) {
        score_key = Cached ? s.keys[i] : key(input[i]);
        const int id = Cached ? s.ids[i] : i;
        candidate_key = SelectingID ? ~static_cast<uint32_t>(id) : score_key;
        if (SelectingID) valid = score_key == score_boundary;
        valid = valid && ((candidate_key & mask) == prefix);
      }
      histogram_add(s.hist, valid, (candidate_key >> shift) & 255);
    }
    __syncthreads();
    int cumulative = 0, total = 0;
    const int count = tid < 256 ? s.hist[tid] : 0;
    Scan(s.temp.scan).InclusiveSum(count, cumulative, total);
    __syncthreads();
    const int above = total - cumulative;
    if (tid < 256 && above < s.rank && above + count >= s.rank) {
      s.active = count;
      s.hist[0] = s.rank - above;
      s.hist[1] = tid;
    }
    __syncthreads();
    if (tid == 0) {
      s.rank = s.hist[0];
      s.prefix |= static_cast<uint32_t>(s.hist[1]) << shift;
      s.mask |= 0xffu << shift;
    }
    __syncthreads();
    // The entire boundary bucket is needed; lower bits cannot affect selection.
    if (s.active == s.rank) break;
  }
  const uint32_t result = s.prefix;
  // A following tie refinement reuses prefix/rank. Every lane must read this
  // result before any lane can initialize the next refinement's shared state.
  __syncthreads();
  return result;
}

template <bool Cached, int K, bool ReturnPositions = false, typename Row>
__device__ void exact_select(Row input, int n, Shared<K>& s,
                             int requested = K, int output_offset = 0) {
  const int tid = threadIdx.x;
  const uint32_t boundary = refine<Cached, false>(input, n, s, requested);
  const int ties_needed = s.rank;
  const int ties_present = s.active;
  __syncthreads();
  uint32_t min_id_key = 0;
  if (ties_present > ties_needed) {
    min_id_key = refine<Cached, true>(input, n, s, ties_needed, boundary);
  }
  if (tid == 0) s.emitted = output_offset;
  __syncthreads();
  for (int base = 0; base < n; base += Threads) {
    const int i = base + tid;
    uint32_t value = 0;
    int id = 0;
    if (i < n) {
      value = Cached ? s.keys[i] : key(input[i]);
      id = Cached ? s.ids[i] : i;
    }
    const bool keep = i < n && (value > boundary ||
        (value == boundary && ~static_cast<uint32_t>(id) >= min_id_key));
    const int out = reserve_wave(keep, &s.emitted);
    if (keep && out < K) s.selected[out] = ReturnPositions ? i : id;
  }
  __syncthreads();
  return;
}

__device__ __forceinline__ int coarse_bin(float value) {
  const uint16_t bits = __half_as_ushort(__float2half_rn(value));
  const uint16_t ordered = bits & 0x8000u ? static_cast<uint16_t>(~bits)
                                        : static_cast<uint16_t>(bits | 0x8000u);
  return ordered >> 8;
}

// Continue an oversized coarse bucket without restarting selection over all
// FP32 bits. Elements above the original bucket are already in selected[].
// Uncompacted rounds still read the row, but only the unresolved range votes.
template <int K, typename Row>
__device__ void range_select(Row input, int n, Shared<K>& s,
                             uint32_t low, uint32_t high, int remaining) {
  const int tid = threadIdx.x;
  const uint32_t original_high = high;
  const int offset = K-remaining;
  int rank = remaining;
  for (;;) {
    if (low == high) {
      // Exact-key plateau: retain higher keys and the earliest required IDs.
      if (tid == 0) { s.emitted = offset; s.eq_used = 0; }
      __syncthreads();
      for (int base=0; base<n; base+=Threads) {
        const int i=base+tid;
        const uint32_t v=i<n ? key(input[i]) : 0;
        const bool greater=i<n && v>low && v<=original_high;
        const int pos=reserve_wave(greater,&s.emitted);
        if (greater) s.selected[pos]=i;
        if (s.eq_used < rank) {
          const int match=i<n && v==low;
          int index=0,total=0;
          Scan(s.temp.scan).ExclusiveSum(match,index,total);
          __syncthreads();
          const int dest=K-rank+s.eq_used+index;
          if (match && dest<K) s.selected[dest]=i;
          __syncthreads();
          if (tid==0) s.eq_used+=total;
          __syncthreads();
        }
      }
      __syncthreads();
      return;
    }
    // Skip the bits shared by the entire certified range. This operates on
    // integer keys, preserving FP32 ordering without arithmetic rounding.
    const int shift=::max(0,32-__clz(low^high)-8);
    if (tid<256) s.hist[tid]=0;
    __syncthreads();
    for (int base=0; base<n; base+=Threads) {
      const int i=base+tid;
      const uint32_t v=i<n ? key(input[i]) : 0;
      histogram_add(s.hist,i<n && v>=low && v<=high,(v>>shift)&255);
    }
    __syncthreads();
    const int count=tid<256 ? s.hist[tid] : 0;
    int cumulative=0,total=0;
    Scan(s.temp.scan).InclusiveSum(count,cumulative,total);
    __syncthreads();
    const int above=total-cumulative;
    if (tid<256 && above<rank && above+count>=rank) {
      s.pivot=tid; s.rank=rank-above; s.active=count;
    }
    __syncthreads();
    const uint64_t digit_low=(static_cast<uint64_t>(low) &
        ~((uint64_t{1}<<(shift+8))-1)) | (static_cast<uint64_t>(s.pivot)<<shift);
    low=::max(low,static_cast<uint32_t>(digit_low));
    high=::min(high,static_cast<uint32_t>(digit_low+((uint64_t{1}<<shift)-1)));
    rank=s.rank;
    const int active=s.active;
    __syncthreads();
    if (active==rank) {
      if (tid==0) s.emitted=offset;
      __syncthreads();
      for (int base=0; base<n; base+=Threads) {
        const int i=base+tid;
        const uint32_t v=i<n ? key(input[i]) : 0;
        const bool keep=i<n && v>=low && v<=original_high;
        const int pos=reserve_wave(keep,&s.emitted);
        if (keep) s.selected[pos]=i;
      }
      __syncthreads();
      return;
    }
    if (active<=2*K) {
      if (tid==0) { s.emitted=offset; s.count=0; }
      __syncthreads();
      for (int base=0; base<n; base+=Threads) {
        const int i=base+tid;
        const uint32_t v=i<n ? key(input[i]) : 0;
        const bool greater=i<n && v>high && v<=original_high;
        const bool boundary=i<n && v>=low && v<=high;
        const int pos=reserve_wave(greater,&s.emitted);
        if (greater) s.selected[pos]=i;
        const int dest=reserve_wave(boundary,&s.count);
        if (boundary) { s.keys[dest]=v; s.ids[dest]=i; }
      }
      __syncthreads();
      exact_select<true>(input,active,s,rank,K-rank);
      return;
    }
  }
}

// Conventional exact path for shorter rows and rejected sampled proposals.
// The coarse FP16 conversion is only a monotone partition of non-NaN inputs;
// winners within the boundary bucket are always refined with full FP32 keys.
template <int K, typename Row>
__device__ void coarse_select(Row input, int n, Shared<K>& s) {
  constexpr int Capacity = 2*K;
  const int tid = threadIdx.x;
  if (tid < 256) s.hist[tid] = 0;
  if (tid == 0) s.count = 0;
  __syncthreads();
  Counts local{0, 0, 0};
  for (int base = 0; base < n; base += Threads) {
    const int i = base + tid;
    const float value = i < n ? input[i] : 0.f;
    const uint32_t bits = __float_as_uint(value);
    const uint32_t ordered = key(value);
    local.positive += i < n && ordered > 0x80000000u;
    local.zero += i < n && ordered == 0x80000000u;
    local.nan += i < n && (bits & 0x7fffffffu) > 0x7f800000u;
    // Positive-zero is counted by reduction, avoiding its hot histogram bin.
    histogram_add(s.hist, i < n && ordered != 0x80000000u, coarse_bin(value));
    const bool positive = i < n && ordered > 0x80000000u;
    const int dest = reserve_wave(positive, &s.count);
    if (positive && dest < K) s.ids[dest] = i;
  }
  __syncthreads();
  const Counts all = CountReduce(s.temp.counts).Reduce(local, AddCounts{});
  if (tid == 0) {
    s.count = all.positive; s.equal = all.zero; s.active = all.nan;
    s.hist[coarse_bin(0.f)] += all.zero;
  }
  __syncthreads();
  if (s.active) {
    exact_select<false>(input, n, s);
    return;
  }
  const int positive = s.count;
  if (positive <= K && positive + s.equal >= K) {
    // The first full scan already collected every positive ID. Only the
    // earliest zeros needed to fill K remain; no second full-row gather.
    for (int i=tid; i<positive; i+=Threads) s.selected[i]=s.ids[i];
    if (tid == 0) { s.emitted = 0; s.eq_used = 0; s.route = 7; }
    __syncthreads();
    for (int base = 0; base < n && s.eq_used < K-positive; base += Threads) {
      const int i = base + tid;
      const uint32_t value = i < n ? key(input[i]) : 0;
      if (s.eq_used < K-positive) {
        const int match = i < n && value == 0x80000000u;
        int pos = 0, total = 0;
        Scan(s.temp.scan).ExclusiveSum(match, pos, total);
        __syncthreads();
        const int out = positive + s.eq_used + pos;
        if (match && out < K) s.selected[out] = i;
        __syncthreads();
        if (tid == 0) s.eq_used += total;
        __syncthreads();
      }
    }
    __syncthreads();
    return;
  }
  int cumulative = 0, total = 0;
  const int count = tid < 256 ? s.hist[tid] : 0;
  Scan(s.temp.scan).InclusiveSum(count, cumulative, total);
  __syncthreads();
  const int above = total - cumulative;
  if (tid < 256 && above < K && above + count >= K) {
    s.pivot = tid; s.rank = K-above; s.active = count;
  }
  __syncthreads();
  const int bin = s.pivot, remaining = s.rank, boundary_size = s.active;
  __syncthreads();
  if (tid == 0) { s.count = 0; s.emitted = 0; }
  __syncthreads();
  KeyRange local_range{0xffffffffu,0};
  for (int base = 0; base < n; base += Threads) {
    const int i = base + tid;
    const float value = i < n ? input[i] : 0.f;
    const int digit = coarse_bin(value);
    const bool greater = i < n && digit > bin;
    const bool boundary = i < n && digit == bin;
    const int pos = reserve_wave(greater, &s.emitted);
    if (greater) s.selected[pos] = i;
    if (boundary_size <= Capacity) {
      const int dest = reserve_wave(boundary, &s.count);
      if (boundary) { s.keys[dest] = key(value); s.ids[dest] = i; }
    } else if (boundary) {
      const uint32_t v=key(value);
      local_range.low=::min(local_range.low,v);
      local_range.high=::max(local_range.high,v);
    }
  }
  __syncthreads();
  if (boundary_size > Capacity) {
    const KeyRange range=RangeReduce(s.temp.range).Reduce(local_range,MergeRange{});
    if (tid==0) { s.low=range.low; s.high=range.high; s.route=8; }
    __syncthreads();
    const uint32_t low=s.low,high=s.high;
    __syncthreads();
    range_select(input,n,s,low,high,remaining);
    return;
  }
  exact_select<true>(input, boundary_size, s, remaining, K-remaining);
  return;
}

struct LogicalTop256Row {
  const float* scores;

  __device__ float operator[](int index) const {
    if (index < 256) return -__builtin_inff();
    const float score = scores[index - 256];
    return (__float_as_uint(score) & 0x7fffffffU) == 0 ? 0.0f : score;
  }
};

} // namespace adaptive_topk_detail

template <int K, bool PhysicalPages = false, bool SortSelected = false, bool SuppliedCandidates = false,
          bool LogicalTop256 = false>
__global__ __launch_bounds__(adaptive_topk_detail::Threads)
void adaptive_topk_kernel(const float* scores, int64_t score_stride, int width,
            const int* lengths, const int* starts, const int* pages,
            int64_t page_stride, int page_width, const int* cu, int batches,
            int* raw, int* mapped, int* stats, bool adaptive,
            uint32_t page_bits = 0, const int* offsets = nullptr,
            float* sorted_values = nullptr, float* next_thresholds = nullptr,
            const uint32_t* supplied_keys = nullptr, const int* supplied_ids = nullptr,
            const int* supplied_counts = nullptr, int64_t* logical_ids = nullptr,
            bool order_logical_ids = false) {
  using namespace adaptive_topk_detail;
  static_assert(K == 256 || K == 512 || K == 1024 || K == 2048);
  constexpr int Capacity = 2*K;
  __shared__ SelectionStorage<K, SortSelected> storage;
  Shared<K>& s = storage.selection;
  const int tid = threadIdx.x, row = blockIdx.x;
  const int start = starts ? starts[row] : 0;
  int n = lengths[row];
  if constexpr (PhysicalPages) {
    // Fixed Top512/1024 clamp lengths to score/page-table capacity.
    const int64_t capacity = ::min(static_cast<int64_t>(width),
                                 static_cast<int64_t>(page_width) << page_bits);
    n = static_cast<int>(::max(int64_t{0}, ::min(static_cast<int64_t>(n), capacity)));
  }
  const auto input = [&] {
    if constexpr (LogicalTop256)
      return LogicalTop256Row{scores + row * score_stride};
    else
      return scores + row * score_stride + start;
  }();
  if (start < 0 || n < 0 || start > width || n > width - start) {
    for (int i = tid; i < K; i += Threads) {
      if (raw) raw[row*K+i] = -1;
      if constexpr (LogicalTop256) logical_ids[row*K+i] = -1;
      else mapped[row*K+i] = -1;
      if constexpr (SortSelected) if (sorted_values) sorted_values[row*K+i] = -__builtin_inff();
    }
    if (tid == 0 && stats) stats[row*4] = -1;
    if constexpr (SortSelected) if (tid == 0 && next_thresholds) next_thresholds[row] = -__builtin_inff();
    return;
  }
  if constexpr (LogicalTop256) {
    static_assert(K == 256 && !SortSelected && !PhysicalPages && !SuppliedCandidates);
    n += K;
  }
  if (tid == 0) { s.route = 0; s.count = 0; s.equal = 0; }
  __syncthreads();
  if (n <= K) {
    for (int i = tid; i < K; i += Threads) s.selected[i] = i < n ? i : INT_MAX;
    if (tid == 0) s.route = 1;
    __syncthreads();
  } else {
    bool resolved = false;
    if constexpr (SuppliedCandidates) {
      static_assert(K == 2048 && !PhysicalPages && !SortSelected);
      const int count = supplied_counts[row];
      if (n >= 32768 && count >= K && count <= Capacity) {
        for (int i = tid; i < count; i += Threads) {
          s.keys[i] = supplied_keys[int64_t(row)*Capacity+i];
          s.ids[i] = supplied_ids[int64_t(row)*Capacity+i];
        }
        __syncthreads();
        exact_select<true>(input, count, s);
        if (tid == 0) { s.route = 3; s.count = count; }
        resolved = true;
      }
    }
    if (!resolved && adaptive && n >= 32768) {
      uint32_t samples[SampleItems];
      for (int j = 0; j < SampleItems; ++j) {
        const int sample_id = tid * SampleItems + j;
        samples[j] = key(input[static_cast<int64_t>(sample_id) * n / Samples]);
      }
      int proposal_rank = ::min(Samples, ::max(1,
          static_cast<int>((int64_t{K+K/2}*Samples + n-1) / n)));
      int min_rank = 1, max_rank = Samples;
      constexpr int MaxProposals = K == 512 ? 3 : 1;
      // A small query batch cannot hide a rejected proposal's histogram scan.
      // Keep retries within the measured 128K--256K decode window, including
      // the generated-token margin. Larger rows retain the original fallback.
      const bool retry_proposal = K == 512 && n >= 131072 &&
                                  n <= 262656 && gridDim.x <= 6;
      for (int attempt = 0; attempt < MaxProposals; ++attempt) {
        if (attempt) {
          if (tid == 0) { s.count = 0; s.equal = 0; }
          __syncthreads();
        }
        sample_select(samples, proposal_rank, s);
        const uint32_t pivot = s.pivot;
        int equal = 0;
        // Certification and candidate formation share the mandatory complete scan.
        for (int base = 0; base < n; base += Threads) {
          const int i = base + tid;
          const uint32_t value = i < n ? key(input[i]) : 0;
          const bool greater = i < n && value > pivot;
          equal += i < n && value == pivot;
          const int dest = reserve_wave(greater, &s.count);
          if (greater && dest < Capacity) { s.keys[dest] = value; s.ids[dest] = i; }
        }
        __syncthreads();
        const int equal_total = Reduce(s.temp.reduce).Sum(equal);
        if (tid == 0) s.equal = equal_total;
        __syncthreads();
        const int greater = s.count;
        if (greater <= K && greater + s.equal >= K) {
          // The pivot itself is the exact boundary, including large zero plateaus.
          for (int i = tid; i < greater; i += Threads) s.selected[i] = s.ids[i];
          if (tid == 0) { s.eq_used = 0; s.route = 2; }
          __syncthreads();
          for (int base = 0; base < n && s.eq_used < K-greater; base += Threads) {
            const int i = base + tid;
            const int match = i < n && key(input[i]) == pivot;
            int pos = 0, total = 0;
            Scan(s.temp.scan).ExclusiveSum(match, pos, total);
            __syncthreads();
            const int out = greater + s.eq_used + pos;
            if (match && out < K) s.selected[out] = i;
            __syncthreads();
            if (tid == 0) s.eq_used += total;
            __syncthreads();
          }
          resolved = true;
        } else if (greater >= K && greater <= Capacity) {
          if (tid == 0) s.route = 3;
          exact_select<true>(input, greater, s);
          resolved = true;
        } else {
          // No output is committed from truncated/underfilled candidates.
          if (tid == 0) s.route = greater > Capacity ? 4 : 5;
        }
        __syncthreads();
        if (resolved || !retry_proposal || attempt + 1 == MaxProposals) break;
        if (greater < K) min_rank = proposal_rank + 1;
        else max_rank = proposal_rank - 1;
        if (min_rank > max_rank) break;
        const int denominator = ::max(greater, 1);
        const int next_rank = static_cast<int>(
            (int64_t{proposal_rank} * (K+K/2) + denominator/2) / denominator);
        proposal_rank = ::max(min_rank, ::min(max_rank, next_rank));
      }
    }
    if (!resolved) {
      const int original_count = s.count, original_equal = s.equal;
      const int original_route = s.route;
      __syncthreads();
      if (tid == 0 && s.route == 0) s.route = 6;
      __syncthreads();
      coarse_select(input, n, s);
      if (tid == 0 && (original_route == 4 || original_route == 5)) {
        s.route = original_route; s.count = original_count; s.equal = original_equal;
      }
    }
    // The selected set and tie policy are exact; output order is unspecified.
    __syncthreads();
  }
  if constexpr (LogicalTop256) {
    if (order_logical_ids) {
      if (tid < 64) {
        using Sort = hipcub::WarpMergeSort<int, 4, 64>;
        __shared__ typename Sort::TempStorage order_storage;
        int ids[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int selected = s.selected[4 * tid + i];
          ids[i] = selected >= K && selected < n ? selected - K : -1;
        }
        Sort(order_storage).Sort(ids, rocprim::less<int>{});
        #pragma unroll
        for (int i = 0; i < 4; ++i) logical_ids[row * K + 4 * tid + i] = ids[i];
      }
    } else if (tid < K) {
      const int index = s.selected[tid];
      logical_ids[row*K+tid] = index >= K && index < n ? index - K : -1;
    }
    return;
  }
  if constexpr (SortSelected) {
    static_assert(!PhysicalPages);
    uint32_t keys[Items<K>];
    int ids[Items<K>];
    for (int j = 0; j < Items<K>; ++j) {
      const int slot = tid*Items<K> + j;
      const int id = slot < K ? s.selected[slot] : -1;
      const bool valid = id >= 0 && id < n;
      ids[j] = valid ? id : -1;
      keys[j] = slot < K ? key(valid ? input[id] : -__builtin_inff()) : 0;
    }
    if (tid == 0 && stats) {
      stats[row*4] = s.route;
      stats[row*4+1] = s.count;
      stats[row*4+2] = s.equal;
      stats[row*4+3] = n;
    }
    sorted_topk_tail<K>(keys, ids, storage, row, offsets[row], raw, mapped,
                       sorted_values, next_thresholds);
    return;
  }
  int batch = 0;
  // cu is small; only lane 0 resolves mapping, then publishes it to the block.
  if (tid == 0) {
    int low = row;
    if (cu) {
      low = 0;
      int high = batches;
      while (low < high) {
        int mid = (low + high) / 2;
        if (cu[mid+1] <= row) low = mid+1; else high = mid;
      }
    }
    s.eq_used = low;
  }
  __syncthreads();
  batch = s.eq_used;
  for (int i = tid; i < K; i += Threads) {
    const int id = s.selected[i];
    const bool valid = id >= 0 && id < n;
    if (raw) raw[row*K+i] = valid ? id : -1;
    int result = -1;
    if (valid) {
      if (offsets) {
        result = id + offsets[row];
      } else if (batch < batches) {
        const uint32_t slot = static_cast<uint32_t>(id) >> page_bits;
        if (slot < static_cast<uint32_t>(page_width)) {
          const int page = pages[batch*page_stride+slot];
          if constexpr (PhysicalPages) {
            if (page >= 0) result = (static_cast<uint32_t>(page) << page_bits) |
                (static_cast<uint32_t>(id) & ((uint32_t{1} << page_bits)-1));
          } else {
            result = page;
          }
        }
      }
    }
    mapped[row*K+i] = result;
  }
  if (tid == 0 && stats) {
    stats[row*4] = s.route;
    stats[row*4+1] = s.count;
    stats[row*4+2] = s.equal;
    stats[row*4+3] = n;
  }
}

namespace fast_topk512_detail {

constexpr int kFastK = 512;
constexpr int kFastCandCap = 3072;
constexpr int kFastProposalThreads = 256;
constexpr int kFastCompactThreads = 256;
constexpr int kFastFinalizeThreads = 512;
constexpr int kFastSampleChunks = 1024;
constexpr int kFastSamples = kFastSampleChunks * 4;

using Scan256 = hipcub::BlockScan<int, kFastProposalThreads>;
using RangeReduce256 = hipcub::BlockReduce<adaptive_topk_detail::KeyRange, kFastProposalThreads>;
using Scan512 = hipcub::BlockScan<int, kFastFinalizeThreads>;
using RangeReduce512 = hipcub::BlockReduce<adaptive_topk_detail::KeyRange, kFastFinalizeThreads>;

// Use the same ordering as the generic path, including signed zero.
using adaptive_topk_detail::key;

struct FastProposalShared {
  int hist[256];
  union {
    Scan256::TempStorage scan;
    RangeReduce256::TempStorage range;
  } temp;
  uint32_t pivot, prefix, mask, low, high;
  int rank, active;
};

struct FastShared512 {
  int selected[kFastK];
  int hist[256];
  union {
    Scan512::TempStorage scan;
    RangeReduce512::TempStorage range;
  } temp;
  uint32_t prefix, mask, low, high;
  int rank, active, emitted, eq_used;
};

// The proposal is approximate. Later stages certify the count and refine ties.
template <int Items>
__device__ __forceinline__ void fast_sample_select_256(
    const uint32_t (&samples)[Items], int rank, FastProposalShared& s) {
  using namespace adaptive_topk_detail;
  const int tid = threadIdx.x;
  KeyRange local{UINT_MAX, 0};
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    local.low = ::min(local.low, samples[j]);
    local.high = ::max(local.high, samples[j]);
  }
  const KeyRange range = RangeReduce256(s.temp.range).Reduce(local, MergeRange{});
  if (tid == 0) { s.low = range.low; s.high = range.high; }
  __syncthreads();
  if (s.low == s.high) {
    if (tid == 0) s.pivot = s.low;
    __syncthreads();
    return;
  }
  const int first_shift = ((31 - __clz(s.low ^ s.high)) / 8) * 8;
  if (tid == 0) {
    s.mask = first_shift == 24 ? 0u : ~((1u << (first_shift + 8)) - 1u);
    s.prefix = s.low & s.mask;
    s.rank = rank;
  }
  __syncthreads();
  // Only the leading two varying bytes are needed for the proposal.
  for (int pass = 0, shift = first_shift; pass < 2 && shift >= 0; ++pass, shift -= 8) {
    s.hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s.prefix, mask = s.mask;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      histogram_add(s.hist, (samples[j] & mask) == prefix,
                    static_cast<int>((samples[j] >> shift) & 255u));
    }
    __syncthreads();
    const int count = s.hist[tid];
    int cumulative = 0, total = 0;
    Scan256(s.temp.scan).InclusiveSum(count, cumulative, total);
    __syncthreads();
    const int above = total - cumulative;
    if (above < s.rank && above + count >= s.rank) {
      s.active = count;
      s.hist[0] = s.rank - above;
      s.hist[1] = tid;
    }
    __syncthreads();
    if (tid == 0) {
      s.rank = s.hist[0];
      s.prefix |= static_cast<uint32_t>(s.hist[1]) << shift;
      s.mask |= 0xffu << shift;
    }
    __syncthreads();
    if (s.active == s.rank || shift == 0) break;
  }
  local = {UINT_MAX, 0};
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    if ((samples[j] & s.mask) == s.prefix) local.low = ::min(local.low, samples[j]);
  }
  const KeyRange boundary = RangeReduce256(s.temp.range).Reduce(local, MergeRange{});
  if (tid == 0) s.pivot = boundary.low;
  __syncthreads();
}

// Up to six candidates per lane. Resolve boundary ties by original index.
__device__ void fast_exact_select_regs_512(
    const uint32_t (&rk)[6], const int (&ri)[6], int n, FastShared512& s) {
  using namespace adaptive_topk_detail;
  const int tid = threadIdx.x;
  KeyRange local{UINT_MAX, 0};
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    if (tid + j * kFastFinalizeThreads < n) {
      local.low = ::min(local.low, rk[j]);
      local.high = ::max(local.high, rk[j]);
    }
  }
  const KeyRange range = RangeReduce512(s.temp.range).Reduce(local, MergeRange{});
  if (tid == 0) { s.low = range.low; s.high = range.high; }
  __syncthreads();

  uint32_t boundary;
  int ties_needed, ties_present;
  if (s.low == s.high) {
    boundary = s.low;
    ties_needed = kFastK;
    ties_present = n;
  } else {
    const int first_shift = ((31 - __clz(s.low ^ s.high)) / 8) * 8;
    if (tid == 0) {
      s.mask = first_shift == 24 ? 0u : ~((1u << (first_shift + 8)) - 1u);
      s.prefix = s.low & s.mask;
      s.rank = kFastK;
    }
    __syncthreads();
    for (int shift = first_shift; shift >= 0; shift -= 8) {
      if (tid < 256) s.hist[tid] = 0;
      __syncthreads();
      const uint32_t prefix = s.prefix, mask = s.mask;
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const bool valid = (tid + j * kFastFinalizeThreads < n) && ((rk[j] & mask) == prefix);
        histogram_add(s.hist, valid, static_cast<int>((rk[j] >> shift) & 255u));
      }
      __syncthreads();
      int cumulative = 0, total = 0;
      const int count = tid < 256 ? s.hist[tid] : 0;
      Scan512(s.temp.scan).InclusiveSum(count, cumulative, total);
      __syncthreads();
      const int above = total - cumulative;
      if (tid < 256 && above < s.rank && above + count >= s.rank) {
        s.active = count;
        s.hist[0] = s.rank - above;
        s.hist[1] = tid;
      }
      __syncthreads();
      if (tid == 0) {
        s.rank = s.hist[0];
        s.prefix |= static_cast<uint32_t>(s.hist[1]) << shift;
        s.mask |= 0xffu << shift;
      }
      __syncthreads();
      if (s.active == s.rank) break;
    }
    boundary = s.prefix;
    ties_needed = s.rank;
    ties_present = s.active;
    __syncthreads();
  }

  uint32_t min_id_key = 0u;
  if (ties_present > ties_needed) {
    if (tid == 0) { s.prefix = 0u; s.mask = 0u; s.rank = ties_needed; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (tid < 256) s.hist[tid] = 0;
      __syncthreads();
      const uint32_t prefix = s.prefix, mask = s.mask;
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const uint32_t idk = ~static_cast<uint32_t>(ri[j]);
        const bool valid = (tid + j * kFastFinalizeThreads < n) &&
                           (rk[j] == boundary) && ((idk & mask) == prefix);
        histogram_add(s.hist, valid, static_cast<int>((idk >> shift) & 255u));
      }
      __syncthreads();
      int cumulative = 0, total = 0;
      const int count = tid < 256 ? s.hist[tid] : 0;
      Scan512(s.temp.scan).InclusiveSum(count, cumulative, total);
      __syncthreads();
      const int above = total - cumulative;
      if (tid < 256 && above < s.rank && above + count >= s.rank) {
        s.active = count;
        s.hist[0] = s.rank - above;
        s.hist[1] = tid;
      }
      __syncthreads();
      if (tid == 0) {
        s.rank = s.hist[0];
        s.prefix |= static_cast<uint32_t>(s.hist[1]) << shift;
        s.mask |= 0xffu << shift;
      }
      __syncthreads();
      if (s.active == s.rank) break;
    }
    min_id_key = s.prefix;
    __syncthreads();
  }

  if (tid == 0) s.emitted = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const bool keep = (tid + j * kFastFinalizeThreads < n) &&
        (rk[j] > boundary || (rk[j] == boundary && ~static_cast<uint32_t>(ri[j]) >= min_id_key));
    const int out = reserve_wave(keep, &s.emitted);
    if (keep && out < kFastK) {
      s.selected[out] = ri[j];
    }
  }
  __syncthreads();
}

template <bool SelectingID>
__device__ uint32_t fast_refine_uncached_512(
    const float* row_ptr, int n, FastShared512& s, int rank, uint32_t score_boundary = 0) {
  using namespace adaptive_topk_detail;
  const int tid = threadIdx.x;
  if (tid == 0) { s.prefix = 0; s.mask = 0; s.rank = rank; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) s.hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s.prefix, mask = s.mask;
    for (int64_t base = 0; base < n; base += kFastFinalizeThreads) {
      const int i = base + tid;
      uint32_t candidate_key = 0;
      bool valid = i < n;
      if (valid) {
        const uint32_t sk = key(row_ptr[i]);
        candidate_key = SelectingID ? ~static_cast<uint32_t>(i) : sk;
        if constexpr (SelectingID) valid = (sk == score_boundary);
        valid = valid && ((candidate_key & mask) == prefix);
      }
      histogram_add(s.hist, valid, static_cast<int>((candidate_key >> shift) & 255u));
    }
    __syncthreads();
    int cumulative = 0, total = 0;
    const int count = tid < 256 ? s.hist[tid] : 0;
    Scan512(s.temp.scan).InclusiveSum(count, cumulative, total);
    __syncthreads();
    const int above = total - cumulative;
    if (tid < 256 && above < s.rank && above + count >= s.rank) {
      s.active = count;
      s.hist[0] = s.rank - above;
      s.hist[1] = tid;
    }
    __syncthreads();
    if (tid == 0) {
      s.rank = s.hist[0];
      s.prefix |= static_cast<uint32_t>(s.hist[1]) << shift;
      s.mask |= 0xffu << shift;
    }
    __syncthreads();
    if (s.active == s.rank) break;
  }
  const uint32_t result = s.prefix;
  __syncthreads();
  return result;
}

__device__ void fast_exact_select_uncached_512(const float* row_ptr, int n, FastShared512& s) {
  using namespace adaptive_topk_detail;
  const int tid = threadIdx.x;
  const uint32_t boundary = fast_refine_uncached_512<false>(row_ptr, n, s, kFastK);
  const int ties_needed = s.rank;
  const int ties_present = s.active;
  __syncthreads();
  uint32_t min_id_key = 0;
  if (ties_present > ties_needed) {
    min_id_key = fast_refine_uncached_512<true>(row_ptr, n, s, ties_needed, boundary);
  }
  if (tid == 0) s.emitted = 0;
  __syncthreads();
  for (int64_t base = 0; base < n; base += kFastFinalizeThreads) {
    const int i = base + tid;
    const uint32_t value = i < n ? key(row_ptr[i]) : 0u;
    const bool keep = i < n && (value > boundary ||
        (value == boundary && ~static_cast<uint32_t>(i) >= min_id_key));
    const int out = reserve_wave(keep, &s.emitted);
    if (keep && out < kFastK) {
      s.selected[out] = i;
    }
  }
  __syncthreads();
}

template <bool PhysicalPages>
__device__ __forceinline__ bool resolve_row_bounds(
    int row, int width, const int* lengths, const int* starts,
    int page_width, uint32_t page_bits, int& start_out, int& n_out) {
  start_out = starts ? starts[row] : 0;
  int n = lengths ? lengths[row] : width;
  if constexpr (PhysicalPages) {
    const int64_t cap = ::min(static_cast<int64_t>(width),
                              static_cast<int64_t>(page_width) << page_bits);
    n = static_cast<int>(::max(int64_t{0}, ::min(static_cast<int64_t>(n), cap)));
  }
  n_out = n;
  return !(start_out < 0 || n < 0 || start_out > width || n > width - start_out);
}

} // namespace fast_topk512_detail

// Stage 1 samples the row to choose a per-row cutoff.
template <bool PhysicalPages>
__global__ __launch_bounds__(fast_topk512_detail::kFastProposalThreads)
void fast_topk512_proposal_kernel(
    const float* __restrict__ scores, int64_t score_stride, int width,
    const int* __restrict__ lengths, const int* __restrict__ starts,
    int page_width, uint32_t page_bits,
    uint32_t* __restrict__ pivots, int* __restrict__ gt_counts, int* __restrict__ eq_counts) {
  using namespace fast_topk512_detail;
  __shared__ FastProposalShared s;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid == 0) {
    gt_counts[row] = 0;
    eq_counts[row] = 0;
    pivots[row] = UINT_MAX;
  }
  int start = 0, n = 0;
  if (!resolve_row_bounds<PhysicalPages>(row, width, lengths, starts, page_width, page_bits, start, n)) {
    return;
  }
  if (n <= kFastCandCap) return;
  const float* row_ptr = scores + static_cast<int64_t>(row) * score_stride + start;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
  const int align_skip = (addr & 15u) ? static_cast<int>((16u - (addr & 15u)) >> 2) : 0;
  const float4* vec_ptr = reinterpret_cast<const float4*>(row_ptr + align_skip);
  const int n_vec = (n - align_skip) >> 2;

  // Sample four aligned vectors per lane, spread across the row.
  float4 vs[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int chunk_id = tid * 4 + c;
    const int vi = static_cast<int>(static_cast<int64_t>(chunk_id) * n_vec / kFastSampleChunks);
    vs[c] = vec_ptr[vi];
  }
  uint32_t samples[16];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    samples[c * 4 + 0] = key(vs[c].x);
    samples[c * 4 + 1] = key(vs[c].y);
    samples[c * 4 + 2] = key(vs[c].z);
    samples[c * 4 + 3] = key(vs[c].w);
  }
  // Aim between the requested rank and the compact buffer capacity.
  const int target_rank = ::min(kFastSamples, ::max(1,
      static_cast<int>((static_cast<int64_t>(1600) * kFastSamples + n - 1) / n)));
  fast_sample_select_256<16>(samples, target_rank, s);
  if (tid == 0) pivots[row] = s.pivot;
}

// Stage 2 compacts values above the cutoff and counts exact ties.
template <bool PhysicalPages>
__global__ __launch_bounds__(fast_topk512_detail::kFastCompactThreads)
void fast_topk512_compact_kernel(
    const float* __restrict__ scores, int64_t score_stride, int width,
    const int* __restrict__ lengths, const int* __restrict__ starts,
    int page_width, uint32_t page_bits,
    const uint32_t* __restrict__ pivots,
    uint32_t* __restrict__ cand_keys, int* __restrict__ cand_ids,
    int* __restrict__ gt_counts, int* __restrict__ eq_counts) {
  using namespace fast_topk512_detail;
  const int row = blockIdx.y;
  const int split = blockIdx.x;
  const int num_splits = gridDim.x;
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave_id = tid >> 6;

  int start = 0, n = 0;
  if (!resolve_row_bounds<PhysicalPages>(row, width, lengths, starts, page_width, page_bits, start, n)) {
    return;
  }
  if (n <= kFastCandCap) return;

  __shared__ int s_wave_n[4];
  __shared__ int s_wave_off[4];
  __shared__ int s_wave_eq[4];
  __shared__ int s_gbase;

  const uint32_t pivot = pivots[row];
  const float* row_ptr = scores + static_cast<int64_t>(row) * score_stride + start;
  uint32_t* row_ck = cand_keys + static_cast<int64_t>(row) * kFastCandCap;
  int* row_ci = cand_ids + static_cast<int64_t>(row) * kFastCandCap;

  uint32_t my_k[4];
  int my_id[4];
  int my_n = 0;
  int local_eq = 0;

  auto flush_thread_rare = [&]() {
    const int b = atomicAdd(gt_counts + row, my_n);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < my_n && b + j < kFastCandCap) {
        row_ck[b + j] = my_k[j];
        row_ci[b + j] = my_id[j];
      }
    }
    my_n = 0;
  };

  // Only normal finite pivots can use a floating-point comparison.
  bool use_fp32_cmp = false;
  float pivot_f = 0.0f;
  if (pivot >= 0x80800000u && pivot <= 0xff7fffffu) {
    pivot_f = __uint_as_float(pivot & 0x7fffffffu);
    use_fp32_cmp = true;
  } else if (pivot >= 0x00800000u && pivot <= 0x7f7fffffu) {
    pivot_f = __uint_as_float(~pivot);
    use_fp32_cmp = true;
  }

  auto check_elem_int = [&](float x, int id) {
    const uint32_t k = key(x);
    local_eq += (k == pivot);
    if (__builtin_expect(k > pivot, 0)) {
      my_k[my_n] = k;
      my_id[my_n] = id;
      ++my_n;
      if (__builtin_expect(my_n == 4, 0)) flush_thread_rare();
    }
  };

  auto check_elem_fp32 = [&](float x, int id) {
    local_eq += (x == pivot_f);
    if (__builtin_expect(!(x <= pivot_f), 0)) {
      const uint32_t k = key(x);
      if (k > pivot) {
        my_k[my_n] = k;
        my_id[my_n] = id;
        ++my_n;
        if (__builtin_expect(my_n == 4, 0)) flush_thread_rare();
      }
    }
  };

  const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
  int align_skip = (addr & 15u) ? static_cast<int>((16u - (addr & 15u)) >> 2) : 0;
  if (align_skip > n) align_skip = n;

  if (split == 0 && tid < align_skip) {
    check_elem_int(row_ptr[tid], tid);
  }

  const float4* vec_ptr = reinterpret_cast<const float4*>(row_ptr + align_skip);
  const int n_vec = (n - align_skip) >> 2;
  const int vec_per_split = (n_vec + num_splits - 1) / num_splits;
  const int v_begin = split * vec_per_split;
  const int v_end = ::min(n_vec, v_begin + vec_per_split);

  // Process two vectors per lane and handle the tail separately.
  int base_v = v_begin;
  if (use_fp32_cmp) {
    for (; base_v + 2 * kFastCompactThreads <= v_end; base_v += 2 * kFastCompactThreads) {
      const int vi0 = base_v + tid;
      const int vi1 = vi0 + kFastCompactThreads;
      const float4 v0 = vec_ptr[vi0];
      const float4 v1 = vec_ptr[vi1];
      const int id0 = align_skip + (vi0 << 2);
      const int id1 = align_skip + (vi1 << 2);
      check_elem_fp32(v0.x, id0);
      check_elem_fp32(v0.y, id0 + 1);
      check_elem_fp32(v0.z, id0 + 2);
      check_elem_fp32(v0.w, id0 + 3);
      check_elem_fp32(v1.x, id1);
      check_elem_fp32(v1.y, id1 + 1);
      check_elem_fp32(v1.z, id1 + 2);
      check_elem_fp32(v1.w, id1 + 3);
    }
    for (; base_v < v_end; base_v += kFastCompactThreads) {
      const int vi = base_v + tid;
      if (vi < v_end) {
        const float4 v = vec_ptr[vi];
        const int id0 = align_skip + (vi << 2);
        check_elem_fp32(v.x, id0);
        check_elem_fp32(v.y, id0 + 1);
        check_elem_fp32(v.z, id0 + 2);
        check_elem_fp32(v.w, id0 + 3);
      }
    }
  } else {
    for (; base_v + 2 * kFastCompactThreads <= v_end; base_v += 2 * kFastCompactThreads) {
      const int vi0 = base_v + tid;
      const int vi1 = vi0 + kFastCompactThreads;
      const float4 v0 = vec_ptr[vi0];
      const float4 v1 = vec_ptr[vi1];
      const int id0 = align_skip + (vi0 << 2);
      const int id1 = align_skip + (vi1 << 2);
      check_elem_int(v0.x, id0);
      check_elem_int(v0.y, id0 + 1);
      check_elem_int(v0.z, id0 + 2);
      check_elem_int(v0.w, id0 + 3);
      check_elem_int(v1.x, id1);
      check_elem_int(v1.y, id1 + 1);
      check_elem_int(v1.z, id1 + 2);
      check_elem_int(v1.w, id1 + 3);
    }
    for (; base_v < v_end; base_v += kFastCompactThreads) {
      const int vi = base_v + tid;
      if (vi < v_end) {
        const float4 v = vec_ptr[vi];
        const int id0 = align_skip + (vi << 2);
        check_elem_int(v.x, id0);
        check_elem_int(v.y, id0 + 1);
        check_elem_int(v.z, id0 + 2);
        check_elem_int(v.w, id0 + 3);
      }
    }
  }

  const int tail_start = align_skip + (n_vec << 2);
  if (split == num_splits - 1 && tid < n - tail_start) {
    check_elem_int(row_ptr[tail_start + tid], tail_start + tid);
  }

  // Reserve a contiguous range for the remaining buffered hits in this CTA.
  int w_inc = my_n;
#pragma unroll
  for (int off = 1; off < 64; off <<= 1) {
    const int up = __shfl_up(w_inc, off, 64);
    if (lane >= off) w_inc += up;
  }
  const int w_excl = w_inc - my_n;
  if (lane == 63) s_wave_n[wave_id] = w_inc;

#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    local_eq += __shfl_down(local_eq, off, 64);
  }
  if (lane == 0) s_wave_eq[wave_id] = local_eq;
  __syncthreads();

  if (tid == 0) {
    int sum = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      s_wave_off[w] = sum;
      sum += s_wave_n[w];
    }
    if (sum > 0) {
      s_gbase = atomicAdd(gt_counts + row, sum);
    } else {
      s_gbase = kFastCandCap;
    }
    const int total_eq = s_wave_eq[0] + s_wave_eq[1] + s_wave_eq[2] + s_wave_eq[3];
    if (total_eq > 0) atomicAdd(eq_counts + row, total_eq);
  }
  __syncthreads();

  const int gbase = s_gbase;
  if (my_n > 0 && gbase < kFastCandCap) {
    const int gpos0 = gbase + s_wave_off[wave_id] + w_excl;
    for (int j = 0; j < my_n; ++j) {
      const int dst = gpos0 + j;
      if (dst < kFastCandCap) {
        row_ck[dst] = my_k[j];
        row_ci[dst] = my_id[j];
      }
    }
  }
}

// Stage 3: 512-thread register-resident finalize + raw/mapped/page output
template <bool PhysicalPages>
__global__ __launch_bounds__(fast_topk512_detail::kFastFinalizeThreads)
void fast_topk512_finalize_kernel(
    const float* __restrict__ scores, int64_t score_stride, int width,
    const int* __restrict__ lengths, const int* __restrict__ row_starts,
    const int* __restrict__ pages, int64_t page_stride, int page_width, uint32_t page_bits,
    const int* __restrict__ offsets,
    const uint32_t* __restrict__ pivots,
    const uint32_t* __restrict__ cand_keys, const int* __restrict__ cand_ids,
    const int* __restrict__ gt_counts, const int* __restrict__ eq_counts,
    int* __restrict__ raw_out, int* __restrict__ mapped_out) {
  using namespace fast_topk512_detail;
  using namespace adaptive_topk_detail;
  __shared__ FastShared512 s;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;  // 0..511

  int start = 0, n = 0;
  const bool bounds_ok = resolve_row_bounds<PhysicalPages>(
      row, width, lengths, row_starts, page_width, page_bits, start, n);
  if (!bounds_ok) {
    if (raw_out) raw_out[row * kFastK + tid] = -1;
    mapped_out[row * kFastK + tid] = -1;
    return;
  }

  const float* row_ptr = scores + static_cast<int64_t>(row) * score_stride + start;
  if (n <= kFastK) {
    s.selected[tid] = (tid < n) ? tid : -1;
    __syncthreads();
  } else if (n <= kFastCandCap) {
    uint32_t rk[6];
    int ri[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int idx = tid + j * kFastFinalizeThreads;
      rk[j] = (idx < n) ? key(row_ptr[idx]) : 0u;
      ri[j] = idx;
    }
    fast_exact_select_regs_512(rk, ri, n, s);
  } else {
    const int gt = gt_counts[row];
    const int eq = eq_counts[row];
    const uint32_t* row_ck = cand_keys + static_cast<int64_t>(row) * kFastCandCap;
    const int* row_ci = cand_ids + static_cast<int64_t>(row) * kFastCandCap;
    if (gt >= kFastK && gt <= kFastCandCap) {
      uint32_t rk[6];
      int ri[6];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const int idx = tid + j * kFastFinalizeThreads;
        rk[j] = (idx < gt) ? row_ck[idx] : 0u;
        ri[j] = (idx < gt) ? row_ci[idx] : 0;
      }
      fast_exact_select_regs_512(rk, ri, gt, s);
    } else if (gt <= kFastK && gt + eq >= kFastK) {
      if (tid < gt) {
        s.selected[tid] = row_ci[tid];
      }
      if (tid == 0) s.eq_used = 0;
      __syncthreads();
      const uint32_t pivot = pivots[row];
      for (int64_t base = 0; base < n && s.eq_used < kFastK - gt; base += kFastFinalizeThreads) {
        const int i = base + tid;
        const int match = (i < n && key(row_ptr[i]) == pivot) ? 1 : 0;
        int pos = 0, total = 0;
        Scan512(s.temp.scan).ExclusiveSum(match, pos, total);
        __syncthreads();
        const int dst = gt + s.eq_used + pos;
        if (match && dst < kFastK) {
          s.selected[dst] = i;
        }
        __syncthreads();
        if (tid == 0) s.eq_used += total;
        __syncthreads();
      }
    } else {
      fast_exact_select_uncached_512(row_ptr, n, s);
    }
  }

  if constexpr (PhysicalPages) {
    const int id = s.selected[tid];
    const bool valid = id >= 0 && id < n;
    if (raw_out) raw_out[row * kFastK + tid] = valid ? id : -1;
    int result = -1;
    if (valid) {
      const uint32_t slot = static_cast<uint32_t>(id) >> page_bits;
      if (slot < static_cast<uint32_t>(page_width)) {
        const int page = pages[row * page_stride + slot];
        if (page >= 0) {
          result = static_cast<int>((static_cast<uint32_t>(page) << page_bits) |
              (static_cast<uint32_t>(id) & ((uint32_t{1} << page_bits) - 1u)));
        }
      }
    }
    mapped_out[row * kFastK + tid] = result;
  } else {
    const int id = s.selected[tid];
    const bool valid = id >= 0 && id < n;
    if (raw_out) raw_out[row * kFastK + tid] = valid ? id : -1;
    mapped_out[row * kFastK + tid] = valid ? (id + (offsets ? offsets[row] : 0)) : -1;
  }
}

} // namespace native
} // namespace at

namespace at::native {
void launch_paged_sample_proposal(const float*, const int*, int, uint32_t*, int*, int*, uint32_t*, int*, int, hipStream_t);
void launch_paged_candidate_topk(const float*, int64_t, int, const int*, const float*, const int*, const int*, const int*, const int*, int64_t, int, const int*, int*, int*, int*, int, hipStream_t);
}
