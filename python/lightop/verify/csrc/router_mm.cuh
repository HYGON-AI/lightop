// SPDX-License-Identifier: Apache-2.0
// gfx938: one BF16 router tile. The standalone and shared-expert launches
// must accumulate exactly the same 32 MMAC steps per K split.
#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
namespace router {
using B4 = short __attribute__((ext_vector_type(4)));
using B8 = short __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));
constexpr int K = 7168, N = 576;
constexpr int Vectors = K / 8;

__device__ __forceinline__ int slot(int row, int col) {
  return row * 16 + (col ^ (row & 7));
}

__device__ __forceinline__ B4 fragment(const B8 *tile, int row, int group,
                                       int step) {
  int index = slot(row, step * 2 + group / 2);
  return reinterpret_cast<const B4 *>(tile + index)[group & 1];
}

template <int Tiles>
__device__ __forceinline__ void
project_tile(const B8 *__restrict__ x, const B8 *__restrict__ w,
             float *__restrict__ partial, int rows, int n, int split, B8 *a,
             B8 *b, int owner = -1, const B8 *owned = nullptr,
             int first_row = 0) {
  int t = threadIdx.x, wave = t / 64, lane = t % 16, group = (t / 16) % 4;
  int r = t / 16, v = t % 16, start = split * 64 + v;
  B8 ax[Tiles], bx[4];
  auto fetch = [&](int phase) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      bx[i] = w[(n + r + i * 16) * Vectors + start + phase * 16];
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      int row = first_row + r + i * 16;
      ax[i] = row >= rows
                  ? B8{}
                  : (row == owner ? owned[v + phase * 16]
                                  : x[row * Vectors + start + phase * 16]);
    }
  };
  F4 acc[Tiles] = {};
  fetch(0);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    if (p)
      __syncthreads();
#pragma unroll
    for (int i = 0; i < Tiles; ++i)
      a[slot(r + i * 16, v)] = ax[i];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      b[slot(r + i * 16, v)] = bx[i];
    __syncthreads();
    if (p < 3)
      fetch(p + 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      B4 wb = fragment(b, wave * 16 + lane, group, i);
#pragma unroll
      for (int j = 0; j < Tiles; ++j) {
        B4 xa = fragment(a, j * 16 + lane, group, i);
        acc[j] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(xa, wb, acc[j],
                                                              true, false);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < Tiles; ++j) {
    int row = first_row + j * 16 + lane;
    if (row < rows)
      *reinterpret_cast<F4 *>(partial + (split * rows + row) * N + n +
                              wave * 16 + group * 4) = acc[j];
  }
}
} // namespace router
} // namespace
