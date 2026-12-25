// SPDX-License-Identifier: Apache-2.0
#include "swiglu.cuh"

namespace {
// All 2^16 BF16 encodings, including subnormals and both NaN signs.
// Use exactly the same instructions as the direct gate computation. Only
// the gate benefits from the extra load. The up branch still uses ALU.
__global__ void init_masked_gate(float *gate_values) {
  const unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
  const float g = soften<true>(static_cast<uint16_t>(bits));
  gate_values[bits] = g * sigmoid(g);
}

// Each wave independently maps a compact index to the same expert and row.
// Only valid rows run the activation, including when routing is very skewed.
template <bool LookupGate>
__global__
__launch_bounds__(Threads) void masked_swiglu(const B8 *x, Q8 *q, float *scales,
                                              const int *counts, int experts,
                                              int capacity, int nan_column,
                                              const float *gate_values) {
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
    swiglu_row<true, LookupGate>(expert * capacity + i - start, x, q, scales,
                                  nan_column, gate_values);
    __syncthreads(); // finish all reads of maxima before reusing LDS
  }
}
} // namespace

extern "C" int lightop_swiglu_masked(const B8 *x, Q8 *q, float *scales,
                                    const int *counts, int experts,
                                    int capacity, int nan_column, int blocks,
                                    hipStream_t stream) {
  masked_swiglu<false><<<blocks, Threads, 0, stream>>>(
      x, q, scales, counts, experts, capacity, nan_column, nullptr);
  return hipGetLastError();
}

extern "C" int lightop_init_masked_gate(float *gate_values, hipStream_t stream) {
  init_masked_gate<<<256, 256, 0, stream>>>(gate_values);
  return hipGetLastError();
}

extern "C" int lightop_swiglu_masked_lut(
    const B8 *x, Q8 *q, float *scales, const int *counts, int experts,
    int capacity, int nan_column, int blocks, const float *gate_values,
    hipStream_t stream) {
  masked_swiglu<true><<<blocks, Threads, 0, stream>>>(
      x, q, scales, counts, experts, capacity, nan_column, gate_values);
  return hipGetLastError();
}
