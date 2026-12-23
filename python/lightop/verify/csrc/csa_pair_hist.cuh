// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

namespace csa_pair {
// Each score block publishes two independent 16-bit counters per bin.
// Keep signed zeros together, and retain the original selector's center (512).
// Interior bins fix the top 12 bits. In the clipped tails mag>>20 is <=960
// or >=1086, so both high bits of the ordered key are still fixed. Refining
// 30 bits there (20 elsewhere) therefore preserves every FP32 tie.
constexpr int kBandOffset = 959;

__device__ __forceinline__ unsigned bucket(float score) {
  const unsigned u = __float_as_uint(score);
  const unsigned mag = u & 0x7fffffffu;
  const unsigned band = min(127, max(1, int(mag >> 20) - kBandOffset));
  return mag == 0 ? 512 : (u >> 31) ? 512 - band : 512 + band;
}

__device__ __forceinline__ bool tail(unsigned cut) {
  return cut == 385 || cut == 639 || cut == 511 || cut == 513;
}

// First ordered FP32 key of a nonempty bucket. The negative half reverses
// the magnitude bits. Both signed zeros map to the single key 0x80000000.
__device__ __forceinline__ unsigned lower_bound_key(unsigned cut) {
  if (cut == 385)
    return 0;
  if (cut == 512 || cut == 513)
    return 0x80000000u + (cut - 512);
  if (cut < 512)
    return (2047u - (kBandOffset + (512 - cut))) << 20;
  return (2048u + kBandOffset + (cut - 512)) << 20;
}
} // namespace csa_pair
