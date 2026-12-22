// SPDX-License-Identifier: Apache-2.0
// Included in lightop::deep_gemm by the paged FP8 verify kernel.
#pragma once

// One-dimensional persistent grid, 1..32 requests, 6 rows per request.
// Every wave builds the same compact task list from live device lengths.
// Each lane represents two consecutive query pairs (96 pairs fit in wave64).
// Unscheduled output tiles must be filled with -inf separately.
template <int Groups, int ContextPages>
struct PagedMqaPairWork {
  static_assert(Groups > 0 && Groups <= 16 && ContextPages > 0);
  static constexpr int Tile = 4 * 64;
  static constexpr int GroupCount = (ContextPages + Groups * 4 - 1) / (Groups * 4);

  // The short-prefix layout stripes successive tiles over GroupCount groups.
  // A pair owns a task iff its group's first 256-token tile is visible.
  __device__ __forceinline__ static int tasks(int a, int b) {
    const int longest = a > b ? a : b;
    const int cap = ContextPages * 64;
    const int n = longest > cap ? cap : longest;
    if (n <= 0) return 0;
    const int count = n < 4096 ? (n + Tile - 1) / Tile
                               : (n + Groups * Tile - 1) / (Groups * Tile);
    return count < GroupCount ? count : GroupCount;
  }

  __device__ __forceinline__ PagedMqaPairWork(const int* lengths, int batch)
      : cursor(blockIdx.x) {
    const int lane = threadIdx.x & 63;
    const int row = lane * 4;
    const int first = row < batch * 6 ? tasks(lengths[row], lengths[row + 1]) : 0;
    const int second = row + 2 < batch * 6 ? tasks(lengths[row + 2], lengths[row + 3]) : 0;
    int prefix = first + second;
#pragma unroll
    for (int offset = 1; offset < 64; offset <<= 1) {
      const int left = __shfl_up(prefix, offset, 64);
      if (lane >= offset) prefix += left;
    }
    end = prefix;
    middle = prefix - second;
    begin = middle - first;
  }

  __device__ __forceinline__ bool next(int& req, int& pair, int& logical_group) {
    // The first end strictly above cursor skips any run of empty pairs.
    const auto mask = __ballot(end > cursor);
    if (!mask) return false;
    const int owner = __builtin_ctzll(mask);
    const int split = __builtin_amdgcn_readlane(middle, owner);
    const bool second = cursor >= split;
    const int id = owner * 2 + int(second);
    req = id / 3;
    pair = id % 3;
    logical_group = cursor - (second ? split : __builtin_amdgcn_readlane(begin, owner));
    cursor += gridDim.x;
    return true;
  }

 private:
  int cursor;
  int begin, middle, end;
};
