// SPDX-License-Identifier: Apache-2.0
#include "swiglu.cuh"

namespace {
// Each wave independently maps a compact index to the same expert and row.
// Only valid rows run the activation, including when routing is very skewed.
__global__
__launch_bounds__(Threads) void masked_swiglu(const B8 *x, Q8 *q, float *scales,
                                              const int *counts, int experts,
                                              int capacity, int nan_column) {
  const int lane = threadIdx.x % 64, block = blockIdx.x;
  const int n = lane < experts ? min(capacity, max(0, counts[lane])) : 0;
  if (block < experts && threadIdx.x < 16) {
    const int count = min(capacity, max(0, counts[block]));
    const int row = count + threadIdx.x;
    if (row < capacity && row < ((count + 15) & -16))
      scales[block * capacity + row] = 1.0f;
  }
  int sum = n;
  // Inclusive scan within 16 lanes, then broadcast lane 15 to the
  // next row and lane 31 to the high half of this gfx938 wave.
  sum += __builtin_amdgcn_update_dpp(0, sum, 273, 15, 15, true);
  sum += __builtin_amdgcn_update_dpp(0, sum, 274, 15, 15, true);
  sum += __builtin_amdgcn_update_dpp(0, sum, 276, 15, 15, true);
  sum += __builtin_amdgcn_update_dpp(0, sum, 280, 15, 15, true);
  sum += __builtin_amdgcn_update_dpp(0, sum, 322, 10, 15, true);
  sum += __builtin_amdgcn_update_dpp(0, sum, 323, 12, 15, true);
  const int total = __builtin_amdgcn_readlane(sum, 63);
  for (int i = block; i < total; i += gridDim.x) {
    const int expert = __popcll(__ballot(i >= sum));
    const int start = __builtin_amdgcn_readlane(
        sum - n, __builtin_amdgcn_readfirstlane(expert));
    swiglu_row<true>(expert * capacity + i - start, x, q, scales, nan_column);
    __syncthreads(); // finish all reads of maxima before reusing LDS
  }
}
} // namespace

extern "C" int lightop_swiglu_masked(const B8 *x, Q8 *q, float *scales,
                                    const int *counts, int experts,
                                    int capacity, int nan_column,
                                    hipStream_t stream) {
  masked_swiglu<<<64, Threads, 0, stream>>>(x, q, scales, counts, experts,
                                            capacity, nan_column);
  return hipGetLastError();
}
