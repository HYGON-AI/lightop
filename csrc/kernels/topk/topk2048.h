// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <climits>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace lightop::topk2048 {
using u32 = uint32_t;
using Mask = unsigned long long;
constexpr u32 CAP = 6144, SAMPLE = 4096;
constexpr int ITEMS = CAP / 512;

constexpr int64_t MID_WIDTH = 131072, LONG_WIDTH = 262144, MID_ROWS = 128;
inline bool segmented(int64_t rows, int64_t width) {
  return width >= LONG_WIDTH || (width >= MID_WIDTH && rows <= MID_ROWS);
}
constexpr u32 RADIX_BINS = 256, RADIX_PARTS = 32;
struct RadixState {
  u32 cut, need, kept, before[RADIX_PARTS];
  u32 bins[RADIX_PARTS * RADIX_BINS];
};

// All columns, including those in the optional raw output, are window-local.
struct Rows {
  const float *scores;
  const int *lengths, *starts, *offsets, *requests, *pages, *cu;
  int *out, *raw;
  u32 *count, *scratch;
  int64_t stride, page_stride;
  u32 width, page_rows, page_cols, page_bits, k, split, pitch;
  bool ordered;
  RadixState *states;
  __device__ __forceinline__ u32 start(u32 r) const {
    return starts ? u32(starts[r]) : 0;
  }
  __device__ __forceinline__ u32 length(u32 r) const {
    u32 n = lengths[r], s = start(r);
    return s <= width && n <= width - s ? n : 0;
  }
  // Upper bound, including repeated cumulative lengths for empty requests.
  __device__ __forceinline__ u32 request(u32 r) const {
    if (!cu)
      return requests ? u32(requests[r]) : r;
    u32 lo = 0, hi = page_rows;
    while (lo < hi) {
      u32 mid = lo + (hi - lo) / 2;
      if (cu[mid + 1] <= int(r))
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  }
  __device__ __forceinline__ void emit(u32 r, u32 req, u32 slot, int id) const {
    const size_t at = size_t(r) * k + slot;
    if (raw)
      raw[at] = id;
    int64_t mapped = id;
    if (id >= 0 && page_bits != UINT_MAX) {
      u32 col = u32(id) >> page_bits;
      int pg = req < page_rows && col < page_cols
                   ? pages[size_t(req) * page_stride + col]
                   : -1;
      mapped = pg < 0 ? -1
                      : (int64_t(pg) << page_bits) +
                            (u32(id) & ((1u << page_bits) - 1));
    } else if (id >= 0 && offsets) {
      mapped += offsets[r];
    }
    out[at] = mapped >= 0 && mapped <= INT_MAX ? int(mapped) : -1;
  }
};

// Legacy LightOp ranks all FP32 encodings, including signed zeros and NaN
// payloads. The numeric API merges signed zeros and puts NaNs below -infinity.
__device__ __forceinline__ u32 key(float x, bool ordered) {
  u32 v = __float_as_uint(x);
  if (!ordered) {
    if ((v & 0x7fffffffu) > 0x7f800000u)
      return 1;
    if (!(v & 0x7fffffffu))
      v = 0;
  }
  return v ^ (v >> 31 ? ~0u : 0x80000000u);
}

template <int W> __device__ __forceinline__ u32 reduce(u32 v, int bit, u32 *s) {
  s += (bit & 1) * W;
#pragma unroll
  for (int d = 32; d; d >>= 1)
    v += __shfl_xor(v, d, 64);
  if ((threadIdx.x & 63) == 0)
    s[threadIdx.x / 64] = v;
  __syncthreads();
  u32 total = 0;
#pragma unroll
  for (int i = 0; i < W; ++i)
    total += s[i];
  return total;
}

__device__ __forceinline__ u32 prefix(u32 v) {
#pragma unroll
  for (u32 d = 1; d < 64; d <<= 1) {
    u32 prev = __shfl_up(v, d, 64);
    if ((threadIdx.x & 63) >= d)
      v += prev;
  }
  return v;
}

// One allocation per nonempty wave. Use a scalar prologue/tail ONLY for
// boundary packs, even when the first logical score is unaligned.
__device__ __forceinline__ void append(uint2 *buf, u32 *counter, u32 pivot,
                                       bool ordered, u32 base, float4 v,
                                       u32 valid, u32 *staged = nullptr) {
  u32 a[4] = {key(v.x, ordered), key(v.y, ordered), key(v.z, ordered),
              key(v.w, ordered)};
  u32 mask = valid & (u32(a[0] >= pivot) | (u32(a[1] >= pivot) << 1) |
                      (u32(a[2] >= pivot) << 2) | (u32(a[3] >= pivot) << 3));
  unsigned long long live = __ballot(mask != 0);
  if (!live)
    return;
  u32 lane = threadIdx.x & 63, count = __popc(mask);
  unsigned long long lower = (1ull << lane) - 1;
  u32 total = __popcll(live), rank = __popcll(live & lower);
  if (__any(count > 1)) {
#pragma unroll
    for (int j = 2; j <= 4; ++j) {
      unsigned long long more = __ballot(count >= j);
      total += __popcll(more);
      rank += __popcll(more & lower);
    }
  }
  u32 at = !lane ? atomicAdd(counter, total) : 0;
  u32 pos = __shfl(at, 0, 64) + rank;
  if (mask && pos < CAP) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (((mask >> j) & 1) && pos < CAP) {
        if (staged)
          staged[pos++] = base + j;
        else
          buf[pos++] = make_uint2(a[j], base + j);
      }
    }
  }
}

__global__ __launch_bounds__(256) void topk2048_filter(Rows p) {
  u32 r = blockIdx.x / p.split, part = blockIdx.x % p.split;
  u32 t = threadIdx.x, n = p.length(r);
  if (n <= CAP) {
    if (!part && !t)
      p.count[r] = n;
    return;
  }
  const float *x = p.scores + size_t(r) * p.stride + p.start(r);
  auto *buf = reinterpret_cast<uint2 *>(p.scratch + size_t(r) * p.pitch);
  __shared__ u32 sums[8], local;
  if (!t)
    local = 0;
  u32 sample[16];
  // Spread 128 contiguous half-wave loads over the entire window, including
  // both endpoints. Recent high scores must be represented even on long rows.
  const u32 sub = t >> 5, lane32 = t & 31;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const u32 slice = j * 8 + sub;
    const u32 base = uint64_t(slice) * (n - 32) / 127;
    sample[j] = key(x[base + lane32], p.ordered);
  }
  // Aim for 3584 candidates (sample rank 56 at 256K). The high 20 key
  // bits only propose a cutoff, never decide the final rank.
  u32 rank = (3584u * SAMPLE + n - 1) / n;
  u32 pivot = 0;
#pragma unroll 1
  for (int bit = 31; bit >= 12; --bit) {
    u32 probe = pivot | (1u << bit), hits = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      hits += sample[j] >= probe;
    if (reduce<4>(hits, bit, sums) >= rank)
      pivot = probe;
  }
  // Segmented rows reserve one global range per block. Even an overflowing
  // block reports its full count, but only complete shortlists need stores.
  extern __shared__ u32 staged_ids[];
  u32 *staged = p.states && p.split > 1 ? staged_ids : nullptr;
  u32 *counter = staged || p.split == 1 ? &local : p.count + r;
  u32 head = (0u - u32(uintptr_t(x) >> 2)) & 3, packs = (n - head) / 4;
  for (u32 i = part * 256 + t; i < packs; i += p.split * 256) {
    float4 v = reinterpret_cast<const float4 *>(x + head)[i];
    append(buf, counter, pivot, p.ordered, head + i * 4, v, 15, staged);
  }
  u32 tail = head + 4 * packs;
  if (!part && t < 64 && (head || tail != n)) {
    u32 id = t < head ? t : tail + t - head;
    float4 v = {};
    if (id < n)
      v.x = x[id];
    append(buf, counter, pivot, p.ordered, id, v, id < n, staged);
  }
  if (staged) {
    __syncthreads();
    if (!t)
      sums[0] = atomicAdd(p.count + r, local);
    __syncthreads();
    const u32 first = sums[0];
    if (first + local > CAP)
      return;
    for (u32 j = t; j < local; j += 256) {
      const u32 id = staged[j];
      buf[first + j] = make_uint2(key(x[id], p.ordered), id);
    }
  } else if (p.split == 1) {
    __syncthreads();
    if (!t)
      p.count[r] = local;
  }
}

// The complete shortlist fits in registers. Invalid lanes use id=n, so
// even an ordered FP32 key of zero remains selectable.
__device__ __forceinline__ void select(const float *x, u32 n, u32 count,
                                       u32 *bits, u32 *sums, bool ordered,
                                       u32 k) {
  const u32 t = threadIdx.x;
  uint2 a[ITEMS];
#pragma unroll
  for (u32 j = 0; j < ITEMS; ++j) {
    u32 i = t + j * 512;
    a[j] = i >= count ? make_uint2(0, n)
           : n <= CAP ? make_uint2(key(x[i], ordered), i)
                      : reinterpret_cast<const uint2 *>(bits)[i];
  }
  u32 cut = 0, size = count;
#pragma unroll 1
  for (int bit = 31; bit >= 0; --bit) {
    u32 probe = cut | (1u << bit), hits = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j)
      hits += a[j].x >= probe;
    u32 total = reduce<8>(hits, bit, sums);
    if (total >= k) {
      cut = probe;
      size = total;
    }
    if (total == k)
      break;
  }
  u32 last = n - 1;
  if (size > k) {
    __syncthreads();
    u32 low = 0;
#pragma unroll 1
    for (int bit = 31 - __clz(n); bit >= 0; --bit) {
      u32 mid = low | (1u << bit), hits = 0;
#pragma unroll
      for (int j = 0; j < ITEMS; ++j)
        hits += a[j].x > cut || (a[j].x == cut && a[j].y < mid);
      if (reduce<8>(hits, bit, sums) < k)
        low = mid;
    }
    last = low;
  }
  __syncthreads();
  if (n <= CAP) {
    // The original columns are already striped. Each wave owns both words.
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
      Mask take = __ballot(a[j].x > cut || (a[j].x == cut && a[j].y <= last));
      if (!(t & 63)) {
        u32 i = (t + j * 512) / 32;
        bits[i] = u32(take);
        bits[i + 1] = u32(take >> 32);
      }
    }
    return;
  }
  // The filter emitted unordered pairs to global scratch. Reuse its storage.
  for (u32 i = t; i < 2 * ((n + 63) / 64); i += 512)
    bits[i] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    u32 i = a[j].y;
    if (a[j].x > cut || (a[j].x == cut && i <= last))
      atomicOr(bits + i / 32, 1u << (i % 32));
  }
}

// Count four bins per lane in registers. Ballots split the wave by the
// eight bits of the digit. LDS sees only contiguous stores and broadcasts,
// even when every score falls in the same bin.
__device__ __forceinline__ void histogram(u32 bin, bool hit, u32 (&counts)[4]) {
  Mask match = __ballot(hit);
  if (!match)
    return;
#pragma unroll
  for (int bit = 0; bit < 6; ++bit) {
    Mask set = __ballot(bin & (1u << bit));
    match &= (threadIdx.x & (1u << bit)) ? set : ~set;
  }
  Mask a = __ballot(bin & 64), b = __ballot(bin & 128);
  counts[0] += __popcll(match & ~a & ~b);
  counts[1] += __popcll(match & a & ~b);
  counts[2] += __popcll(match & ~a & b);
  counts[3] += __popcll(match & a & b);
}

// Underfilled or truncated shortlists never participate in selection.
// Carry the residual one-based rank through four descending byte scans.
__device__ __forceinline__ void select_long(const Rows &p, u32 r, u32 req,
                                            const float *x, u32 n, u32 *hist) {
  const u32 t = threadIdx.x, w = t / 64, lane = t & 63;
  u32 cut = 0, mask = 0, need = p.k;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    u32 counts[4] = {};
    for (u32 base = w * 64; base < n; base += 512) {
      u32 i = base + lane;
      u32 k = i < n ? key(x[i], p.ordered) : 0;
      histogram(k >> shift, i < n && (k & mask) == cut, counts);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      hist[w * 256 + j * 64 + lane] = counts[j];
    __syncthreads();
    // Descending scan of 256 counts. Each lane owns one bin.
    u32 hits = 0, incl = 0;
    if (t < 256) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        hits += hist[j * 256 + 255 - t];
      incl = prefix(hits);
    }
    __syncthreads();
    if (t < 256 && lane == 63)
      hist[w] = incl;
    __syncthreads();
    if (t < 256) {
      for (u32 j = 0; j < w; ++j)
        incl += hist[j];
      if (incl >= need && incl - hits < need) {
        hist[4] = 255 - t;
        hist[5] = need - (incl - hits);
      }
    }
    __syncthreads();
    cut |= hist[4] << shift;
    mask |= 255u << shift;
    need = hist[5];
    __syncthreads();
  }
  // Each wave owns consecutive columns. Count both strict winners and ties
  // to derive the output prefix without a row-sized temporary or a sort.
  const u32 span = ((n + 511) / 512) * 64;
  u32 begin = w * span, end = min(n, begin + span);
  u32 greater = 0, equal = 0;
  for (u32 i = begin + lane; i < end; i += 64) {
    u32 k = key(x[i], p.ordered);
    greater += k > cut;
    equal += k == cut;
  }
  greater = prefix(greater);
  equal = prefix(equal);
  if (lane == 63) {
    hist[w] = greater;
    hist[8 + w] = equal;
  }
  __syncthreads();
  u32 before = 0, pos = 0;
  for (u32 j = 0; j < w; ++j) {
    pos += hist[j];
    before += hist[8 + j];
  }
  pos += min(before, need);
  const Mask lower = (1ull << lane) - 1;
  for (u32 base = begin; base < end; base += 64) {
    u32 i = base + lane, k = i < end ? key(x[i], p.ordered) : 0;
    Mask ties = __ballot(i < end && k == cut);
    u32 order = before + __popcll(ties & lower);
    bool keep = i < end && (k > cut || (k == cut && order < need));
    Mask take = __ballot(keep);
    if (keep)
      p.emit(r, req, pos + __popcll(take & lower), int(i));
    pos += __popcll(take);
    before += __popcll(ties);
  }
}

constexpr u32 HIST_STRIPES = 32, HIST_WORDS = RADIX_BINS / 2 * HIST_STRIPES;
constexpr u32 HIST_TILE = 49152;
static_assert(HIST_TILE < (1u << 16));

__device__ __forceinline__ void add_digit(u32 k, u32 mask, u32 cut, u32 shift,
                                          u32 *hist, u32 stripe) {
  if ((k & mask) == cut) {
    const u32 bin = (k >> shift) & 255;
    atomicAdd(hist + (bin >> 1) * HIST_STRIPES + stripe,
              1u << ((bin & 1) * 16));
  }
}

__device__ __forceinline__ void radix_hist(const float *x, u32 begin, u32 end,
                                           u32 shift, u32 cut, bool ordered,
                                           u32 *out, u32 *hist) {
  const u32 t = threadIdx.x, stripe = t % HIST_STRIPES;
  const u32 mask = 0xffffff00u << shift;
  u32 hits = 0;
  for (u32 base = begin; base < end; base += HIST_TILE) {
    const u32 stop = min(end, base + HIST_TILE);
#pragma unroll
    for (u32 j = t; j < HIST_WORDS; j += 256)
      hist[j] = 0;
    __syncthreads();
    const u32 head = (0u - u32(uintptr_t(x + base) >> 2)) & 3;
    const u32 first = min(stop, base + head), packs = (stop - first) / 4;
    for (u32 i = t; i < packs; i += 256) {
      const float4 pack = reinterpret_cast<const float4 *>(x + first)[i];
      const float v[] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
      for (int j = 0; j < 4; ++j)
        add_digit(key(v[j], ordered), mask, cut, shift, hist, stripe);
    }
    const u32 edge = t < head ? base + t : first + packs * 4 + t - head;
    if (edge < stop)
      add_digit(key(x[edge], ordered), mask, cut, shift, hist, stripe);
    __syncthreads();
    u32 pair = 0;
#pragma unroll
    for (u32 j = 0; j < HIST_STRIPES; j += 2)
      pair += hist[(t >> 1) * HIST_STRIPES + (stripe + j) % HIST_STRIPES];
    pair += __shfl_xor(pair, 1, 64);
    hits += (pair >> ((t & 1) * 16)) & 65535;
    if (stop < end)
      __syncthreads();
  }
  out[t] = hits;
}

struct RadixBucket {
  u32 bin, remaining, size, earlier_greater, earlier_equal;
};

__device__ __forceinline__ void radix_bucket(const u32 *in, u32 parts, u32 part,
                                             u32 need, u32 *s,
                                             RadixBucket &bucket) {
  const u32 t = threadIdx.x, w = t >> 6, bin = 255 - t;
  u32 hits = 0, earlier = 0;
  for (u32 j = 0; j < parts; ++j) {
    const u32 n = in[j * RADIX_BINS + bin];
    hits += n;
    earlier += j < part ? n : 0;
  }
  u32 incl = prefix(hits), prior = prefix(earlier);
  if ((t & 63) == 63) {
    s[w] = incl;
    s[4 + w] = prior;
  }
  __syncthreads();
#pragma unroll
  for (u32 j = 0; j < 3; ++j) {
    incl += j < w ? s[j] : 0;
    prior += j < w ? s[4 + j] : 0;
  }
  if (incl >= need && incl - hits < need) {
    bucket = {bin, need - (incl - hits), hits, prior - earlier, earlier};
  }
  __syncthreads();
}

__device__ __forceinline__ void radix_ties(const float *x, u32 begin, u32 end,
                                           u32 cut, u32 need, u32 before,
                                           bool ordered, u32 *bits, u32 *s) {
  const u32 t = threadIdx.x, w = t >> 6, lane = t & 63;
  for (u32 base = begin; base < end; base += 256) {
    const u32 i = base + t, k = i < end ? key(x[i], ordered) : 0;
    const auto ties = __ballot(i < end && k == cut);
    if (!lane)
      s[w] = __popcll(ties);
    __syncthreads();
    u32 order = before + __popcll(ties & ((1ull << lane) - 1));
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
      order += j < w ? s[j] : 0;
      before += s[j];
    }
    const auto chosen =
        __ballot(i < end && (k > cut || (k == cut && order < need)));
    if (!lane && i < end) {
      bits[i / 32] = u32(chosen);
      bits[i / 32 + 1] = u32(chosen >> 32);
    }
    __syncthreads();
  }
}

// Only incomplete or overflowing shortlists enter this path. Pass zero
// certifies a possible tie plateau. Otherwise descend one byte per pass,
// retaining exact earlier-part ranks. A nonzero kept skips later passes.
// UINT_MAX denotes a completed bitmap, including for ordered key zero.
__global__ __launch_bounds__(256) void topk2048_radix(Rows p, u32 parts,
                                                      u32 pass) {
  constexpr u32 K = 2048;
  const u32 r = blockIdx.x / parts, part = blockIdx.x % parts;
  const u32 count = p.count[r], n = p.length(r);
  if (n <= CAP || (count >= K && count <= CAP))
    return;
  const u32 t = threadIdx.x;
  const u32 span = ((n + 63) / 64 + parts - 1) / parts * 64;
  const u32 begin = part * span, end = min(n, begin + span);
  const float *x = p.scores + size_t(r) * p.stride + p.start(r);
  auto *out = p.states + 2 * size_t(r) + (pass & 1);
  const auto *in = p.states + 2 * size_t(r) + 1 - (pass & 1);
  u32 *bits = p.scratch + size_t(r) * p.pitch;
  if (pass && in->kept) {
    if (!part && !t)
      out->kept = in->kept;
    return;
  }
  __shared__ u32 hist[HIST_WORDS], s[8], next;
  __shared__ RadixBucket bucket;
  u32 cut = 0, need = K, before = 0;
  if (!pass) {
    const u32 pivot = key(x[n / 2], p.ordered);
    u32 gt = 0, eq = 0;
    for (u32 i = begin + t; i < end; i += 256) {
      const u32 k = key(x[i], p.ordered);
      gt += k > pivot;
      eq += k == pivot;
    }
    gt = reduce<4>(gt, 0, s);
    eq = reduce<4>(eq, 1, s);
    if (!t) {
      out->bins[part * RADIX_BINS] = gt;
      out->bins[part * RADIX_BINS + 1] = eq;
      if (!part)
        out->kept = 0;
    }
    return;
  }
  if (pass == 1) {
    u32 gt = 0, eq = 0, prior = 0;
    for (u32 j = 0; j < parts; ++j) {
      gt += in->bins[j * RADIX_BINS];
      eq += in->bins[j * RADIX_BINS + 1];
      if (j < part)
        prior += in->bins[j * RADIX_BINS + 1];
    }
    if (gt < K && gt + eq >= K) {
      if (!part && !t)
        out->kept = UINT_MAX;
      radix_ties(x, begin, end, key(x[n / 2], p.ordered), K - gt, prior,
                 p.ordered, bits, s);
      return;
    }
  } else {
    radix_bucket(in->bins, parts, part, in->need, s, bucket);
    cut = in->cut | (bucket.bin << (40 - pass * 8));
    need = bucket.remaining;
    before = in->before[part] + bucket.earlier_greater;
    const u32 narrowed = K - need + bucket.size;
    if (narrowed <= CAP) {
      if (!part && !t)
        out->kept = narrowed;
      if (!t)
        next = before + bucket.earlier_equal;
      __syncthreads();
      if (begin >= end)
        return;
      auto *pairs = reinterpret_cast<uint2 *>(bits);
      const u32 head = (0u - u32(uintptr_t(x) >> 2)) & 3;
      const u32 first = min(end, begin + head), packs = (end - first) / 4;
      for (u32 i = t; i < packs; i += 256) {
        const float4 v = reinterpret_cast<const float4 *>(x + first)[i];
        append(pairs, &next, cut, p.ordered, first + i * 4, v, 15);
      }
      if (t < 64) {
        const u32 id = t < head ? begin + t : first + packs * 4 + t - head;
        float4 v = {};
        if (id < end)
          v.x = x[id];
        append(pairs, &next, cut, p.ordered, id, v, id < end);
      }
      return;
    }
    if (pass == 5) {
      if (!part && !t)
        out->kept = UINT_MAX;
      radix_ties(x, begin, end, cut, need, bucket.earlier_equal, p.ordered,
                 bits, s);
      return;
    }
  }
  if (!t) {
    out->before[part] = before;
    if (!part) {
      out->cut = cut;
      out->need = need;
      out->kept = 0;
    }
  }
  radix_hist(x, begin, end, 32 - pass * 8, cut, p.ordered,
             out->bins + part * RADIX_BINS, hist);
}

// Direct also handles capture by v2 callers without a workspace. The
// short path needs only 192 bitmap words, sharing storage with the histogram.
template <bool Direct>
__global__ __launch_bounds__(512) void topk2048_collect(Rows p) {
  u32 r = blockIdx.x, t = threadIdx.x, w = t / 64, lane = t & 63;
  u32 n = p.length(r), req = p.request(r);
  if (Direct && p.count && !t)
    p.count[r] = n;
  if (n <= p.k) {
    for (u32 i = t; i < p.k; i += 512)
      p.emit(r, req, i, i < n ? int(i) : -1);
    return;
  }
  const float *x = p.scores + size_t(r) * p.stride + p.start(r);
  __shared__ u32 sums[16];
  __shared__ __align__(8) u32 hist[8 * 256];
  u32 count = Direct ? n : p.count[r];
  if (count < p.k || count > CAP) {
    if (!p.states) {
      select_long(p, r, req, x, n, hist);
      return;
    }
    count = p.states[2 * size_t(r) + 1].kept;
  }
  u32 *bits = Direct ? hist : p.scratch + size_t(r) * p.pitch;
  if (count != UINT_MAX)
    select(x, n, count, bits, sums, p.ordered, p.k);
  __syncthreads();
  // A wave owns a contiguous range. Prefix the eight wave totals once,
  // then stream the bitmap, with no fixed bound on the number of words.
  __shared__ u32 ids[2048];
  const auto *bitmap = reinterpret_cast<const Mask *>(bits);
  u32 words = (n + 63) / 64, span = ((words + 511) / 512) * 64;
  u32 begin = span * w, end = min(begin + span, words), total = 0;
  for (u32 i = begin + lane; i < end; i += 64)
    total += __popcll(bitmap[i]);
  total = prefix(total);
  if (lane == 63)
    sums[w] = total;
  __syncthreads();
  u32 base = 0;
  for (u32 i = 0; i < w; ++i)
    base += sums[i];
  for (u32 j = begin; j < end; j += 64) {
    u32 i = j + lane;
    Mask word = i < end ? bitmap[i] : 0;
    const u32 len = __popcll(word), incl = prefix(len);
    u32 pos = base + incl - len;
    base += __shfl(incl, 63, 64);
    // Dense words distribute the writes over a wave. Sparse lanes iterate
    // just their set bits. Map the compact IDs in coalesced output order.
    auto dense = __ballot(len > 16);
    while (dense) {
      const u32 owner = __ffsll(dense) - 1;
      const auto mask = __shfl(word, owner, 64);
      const u32 start = __shfl(pos, owner, 64);
      const u32 rank = __popcll(mask & ((1ull << lane) - 1));
      if ((mask >> lane) & 1)
        ids[start + rank] = (j + owner) * 64 + lane;
      dense &= dense - 1;
    }
    if (len > 16)
      word = 0;
    while (word) {
      ids[pos++] = i * 64 + __ffsll(word) - 1;
      word &= word - 1;
    }
  }
  __syncthreads();
  for (u32 i = t; i < p.k; i += 512)
    p.emit(r, req, i, int(ids[i]));
}
} // namespace lightop::topk2048
