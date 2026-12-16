// SPDX-License-Identifier: Apache-2.0
// histogram sampling and exact selection for out-of-range candidate counts.
// One CTA estimates a score threshold. The existing gather/finish pair
// verifies cardinality and performs exact selection on underflow or overflow.
template <int Waves, int PerLane, int Bins, bool Private, bool Hints = true>
__global__ void sample_score_histogram(const float* scores, const int* lengths, float* pivots,
                                    int* counts, int width, int target) {
  const int row = blockIdx.x, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  constexpr int Threads = Waves * 64, Sample = Threads * PerLane;

  const int n = min(width, max(0, lengths[row]));

  if (n <= (Hints ? 2048 : 0)) {
    if (tid == 0) {
      pivots[row] = Hints ? INFINITY : -INFINITY;
      counts[row] = 0;
    }
    return;
  }
  __shared__ int bins[Private ? Waves : 1][Bins];
  __shared__ float lows[Waves], highs[Waves];
  __shared__ int valids[Waves];
  float values[PerLane], low = INFINITY, high = -INFINITY;
  int finite = 0;
  for (int i = tid; i < (Private ? Waves : 1) * Bins; i += Threads) bins[i / Bins][i % Bins] = 0;

#pragma unroll
  for (int j = 0; j < PerLane; ++j) {
    const int block = j * Waves + wave;
    const int at = block * n / (Sample / 64) + lane;
    float x = at < n ? scores[int64_t(row) * width + at] : -INFINITY;
    const bool ok = isfinite(x);
    values[j] = ok ? x : -INFINITY;
    low = fminf(low, ok ? x : INFINITY);
    high = fmaxf(high, values[j]);
    finite += int(ok);
  }

#pragma unroll
  for (int delta = 32; delta; delta /= 2) {
    low = fminf(low, __shfl_xor(low, delta));
    high = fmaxf(high, __shfl_xor(high, delta));
    finite += __shfl_xor(finite, delta);
  }
  if (lane == 0) {
    lows[wave] = low;
    highs[wave] = high;
    valids[wave] = finite;
  }
  __syncthreads();
  low = INFINITY;
  high = -INFINITY;
  finite = 0;

#pragma unroll
  for (int w = 0; w < Waves; ++w) {
    low = fminf(low, lows[w]);
    high = fmaxf(high, highs[w]);
    finite += valids[w];
  }
  const float spread = high - low;
  if (!(spread > 0) || !isfinite(spread)) {
    if (tid == 0) {
      if constexpr (Hints) {
        const bool uniform = finite > 0 && low == high;
        pivots[row] = uniform ? INFINITY : (finite ? high : -INFINITY);
        counts[row] = uniform ? 4097 : 0;
      } else {
        const int desired = min(Sample, (Sample * target + n - 1) / n);
        pivots[row] = finite >= desired ? high : -INFINITY;
        counts[row] = 0;
      }
    }
    return;
  }
  const float scale = Bins / spread;

#pragma unroll
  for (int j = 0; j < PerLane; ++j) {
    if (isfinite(values[j])) {
      float b = (values[j] - low) * scale;
      int bin = int(fminf(float(Bins - 1), fmaxf(0.f, b)));
      atomicAdd(&bins[Private ? wave : 0][bin], 1);
    }
  }
  __syncthreads();
  if (wave == 0) {
    int prior = 0;
    int desired = min(Sample, (Sample * target + n - 1) / n);

#pragma unroll
    for (int chunk = 0; chunk < Bins / 64; ++chunk) {
      const int bin = Bins - 1 - chunk * 64 - lane;
      int num = 0;

#pragma unroll
      for (int w = 0; w < (Private ? Waves : 1); ++w) num += bins[w][bin];
      int inc = num;

#pragma unroll
      for (int shift = 1; shift < 64; shift *= 2) {
        int up = __shfl_up(inc, shift);
        if (lane >= shift) inc += up;
      }
      if (prior + inc >= desired && prior + inc - num < desired)
        pivots[row] = low + spread * (float(bin) / Bins);
      prior += __shfl(inc, 63);
    }
    if (lane == 0) {
      if (finite < desired) pivots[row] = -INFINITY;
      counts[row] = 0;
    }
  }
}

__device__ __forceinline__ uint32_t ordered(float x) {
  if (!__builtin_isfinite(x)) return 0;
  uint32_t u = __float_as_uint(x == 0.f ? 0.f : x);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct Scratch {
  unsigned hist[256];
  unsigned threshold, remaining, emitted, equal_seen, keep_all;
  unsigned wave_counts[16];
  uint64_t pool[1024];
};

template <int Threads>
__device__ __noinline__ void exact_pool(const float* scores, int n, Scratch& s) {
  const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
  if (!tid) {
    s.threshold = 0;
    s.remaining = 1024;
    s.emitted = 0;
    s.equal_seen = 0;
    s.keep_all = 0;
  }
  for (int i = tid; i < 1024; i += Threads) s.pool[i] = 0;
  __syncthreads();
  uint32_t mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int bin = tid; bin < 256; bin += Threads) s.hist[bin] = 0;
    __syncthreads();
    const uint32_t prefix = s.threshold;

    for (int base = 0; base < n; base += Threads) {
      const int pos = base + tid;
      const uint32_t k = pos < n ? ordered(scores[pos]) : 0;
      const bool eligible = k && (k & mask) == prefix;
      const unsigned bin = (k >> shift) & 255;
      const unsigned long long votes = __ballot(eligible);
      if (votes) {
        const unsigned first = __ffsll(votes) - 1;
        const unsigned first_bin = __shfl(bin, first, 64);
        if (__ballot(eligible && bin != first_bin) == 0) {
          if (lane == first) atomicAdd(s.hist + bin, static_cast<unsigned>(__popcll(votes)));
        } else if (eligible)
          atomicAdd(s.hist + bin, 1u);
      }
    }

    __syncthreads();

    if (wave == 0) {
      const int high = 255 - 4 * lane;
      const unsigned need = s.remaining;
      unsigned group = 0;
      for (int j = 0; j < 4; ++j) group += s.hist[high - j];
      unsigned inclusive = group;
      for (int delta = 1; delta < 64; delta *= 2) {
        const unsigned prev = __shfl_up(inclusive, delta, 64);
        if (lane >= delta) inclusive += prev;
      }
      if (lane == 63 && inclusive < need) s.keep_all = 1;
      if (inclusive - group < need && need <= inclusive) {
        unsigned left = need - (inclusive - group);
        for (int j = 0; j < 4; ++j) {
          const unsigned count = s.hist[high - j];
          if (left <= count) {
            s.threshold = prefix | (uint32_t(high - j) << shift);
            s.remaining = left;
            break;
          }
          left -= count;
        }
      }
    }

    __syncthreads();
    if (s.keep_all) break;
    mask |= uint32_t(255) << shift;
  }
  // The remaining equals are accepted in ascending original logical position.
  for (int start = 0; start < n; start += Threads) {
    int pos = start + tid;
    uint32_t k = pos < n ? ordered(scores[pos]) : 0;
    bool equal = k && k == s.threshold;
    unsigned long long votes = __ballot(equal);
    if (!lane) s.wave_counts[wave] = __popcll(votes);
    __syncthreads();
    unsigned offset = s.equal_seen;
    for (int w = 0; w < wave; ++w) offset += s.wave_counts[w];
    unsigned low = __builtin_amdgcn_mbcnt_lo(uint32_t(votes), 0);
    unsigned before = __builtin_amdgcn_mbcnt_hi(uint32_t(votes >> 32), low);
    bool take = (k > s.threshold) || (equal && offset + before < s.remaining);
    if (take) {
      unsigned dest = atomicAdd(&s.emitted, 1u);
      if (dest < 1024) s.pool[dest] = (uint64_t(k) << 32) | ~uint32_t(pos);
    }
    __syncthreads();
    if (!tid) {
      for (int w = 0; w < Threads / 64; ++w) s.equal_seen += s.wave_counts[w];
    }
    __syncthreads();

    if (s.emitted >= 1024) break;
  }
}
