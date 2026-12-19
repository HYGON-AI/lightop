// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

namespace csa_pair {
// Each 1024-column block publishes two independent 16-bit counters per bin.
// Keep signed zeros together, and retain the original selector's center (512).
// Interior bins fix the top 12 bits. In the clipped tails mag>>20 is <=960
// or >=1086, so both high bits of the ordered key are still fixed. Refining
// 30 bits there (20 elsewhere) therefore preserves every FP32 tie.
__device__ __forceinline__ unsigned bucket(float score) {
  const unsigned u = __float_as_uint(score);
  const unsigned mag = u & 0x7fffffffu;
  const unsigned band = min(127, max(1, int(mag >> 20) - 959));
  return mag == 0 ? 512 : (u >> 31) ? 512 - band : 512 + band;
}

__device__ __forceinline__ bool tail(unsigned cut) {
  return cut == 385 || cut == 639 || cut == 511 || cut == 513;
}
} // namespace csa_pair
