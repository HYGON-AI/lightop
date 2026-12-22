// SPDX-License-Identifier: Apache-2.0
// Four waves read 4,096 consecutive indices per block on the long-context score layouts.
#pragma once

template <bool Partition>
__global__ void collect_score_tile(const float* scores, const int* lengths, const float* pivots,
                                      uint64_t* keys, int* counts) {
  constexpr int Waves = 4, Groups = 4, Width = 65600;
  constexpr int width = Width;
  constexpr int key_count = Width == 66048 ? 65536 : Width;
  // Sixteen 252-key runs plus the final 64 columns fill one 4096-key row.
  const int row = blockIdx.y, part = blockIdx.x;
  const int capacity = Partition ? (part == 16 ? 64 : 252) : 4096;
  keys += row * 4096 + (Partition ? part * 252 : 0);
  constexpr int tile = 256 * Waves * Groups;
  static_assert(Width == 66048 || Width == 51264 || Width == 65600);

  const int first = blockIdx.x * tile;
  const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  const int n = min(key_count, max(0, lengths[row]));
  const float pivot = pivots[row];
  if (first >= n || pivot == INFINITY) {
    if (Partition && !tid) counts[row * 17 + part] = 0;
    return;
  }
  const float* input = scores + int64_t(row) * width;
  const bool full_tile = first + tile <= n;

  // Decode has a short final physical tile. Its loads stop at the allocation boundary.
  // Issue the independent reads together, then filter the partial tile at its true length.
  float4 values[Groups];
#pragma unroll
  for (int j = 0; j < Groups; ++j) {
    const int col = first + 4 * ((j * Waves + wave) * 64 + lane);
    if constexpr (key_count % tile == 0) {
      values[j] = *reinterpret_cast<const float4*>(input + col);
    } else {
      values[j] = col < key_count ? *reinterpret_cast<const float4*>(input + col) : float4{};
    }
  }
  __builtin_amdgcn_sched_barrier(0);
  unsigned mask = 0;
#pragma unroll
  for (int j = 0; j < Groups; ++j) {
    const float4 v = values[j];
    unsigned keep = unsigned(isfinite(v.x) && v.x >= pivot) |
                    (unsigned(isfinite(v.y) && v.y >= pivot) << 1) |
                    (unsigned(isfinite(v.z) && v.z >= pivot) << 2) |
                    (unsigned(isfinite(v.w) && v.w >= pivot) << 3);
    if (!full_tile) {
      const int col = first + 4 * ((j * Waves + wave) * 64 + lane);
      keep &= (1u << min(4, max(0, n - col))) - 1;
    }
    mask |= keep << (4 * j);
  }

  const unsigned hits = __popc(mask);
  unsigned rank = 0, total = 0;
#pragma unroll
  for (int bit = 0; (1 << bit) <= 4 * Groups; ++bit) {
    const auto votes = __ballot((hits >> bit) & 1u);
    if (votes) {
      unsigned before = __builtin_amdgcn_mbcnt_lo(uint32_t(votes), 0);
      before = __builtin_amdgcn_mbcnt_hi(uint32_t(votes >> 32), before);
      rank += before << bit;
      total += __popcll(votes) << bit;
    }
  }
  unsigned base = 0;
  {
    __shared__ unsigned starts[Waves], block_base;
    if (!lane) starts[wave] = total;
    __syncthreads();
    if (!tid) {
      unsigned sum = 0;
      for (int w = 0; w < Waves; ++w) {
        const unsigned count = starts[w];
        starts[w] = sum;
        sum += count;
      }
      if constexpr (Partition) {
        counts[row * 17 + part] = sum;
        block_base = 0;
      } else
        block_base = sum ? atomicAdd(counts + row, int(sum)) : 0;
    }
    __syncthreads();
    base = block_base + starts[wave];
  }
  unsigned slot = base + rank;
  while (mask && slot < capacity) {
    const unsigned bit = __ffs(mask) - 1;
    const int col = first + 4 * ((bit / 4 * Waves + wave) * 64 + lane) + (bit % 4);
    float value = input[col];
    const unsigned u = __float_as_uint(value == 0.f ? 0.f : value);
    const unsigned ordered = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    keys[slot++] = (uint64_t(ordered) << 32) | ~uint32_t(col);
    mask &= mask - 1;
  }
}
