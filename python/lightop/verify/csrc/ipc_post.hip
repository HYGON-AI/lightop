// SPDX-License-Identifier: Apache-2.0
// Use the registered IPC pool and per-block protocol of all_reduce_mhc_hip.cuh.
// Never register a graph allocation on gfx938.
#include "ihc_math.cuh"
#include <custom_all_reduce.cuh>

namespace {
// TP4 verify: one persistent CTA per (row lane, 1024-column stripe). The
// input is the O projection's registered pool, reused on the same stream.
constexpr int kPostTiles = Splits / 4;
constexpr int kPostBlocks = 6 * kPostTiles;
static_assert(kPostTiles == 7 && kPostBlocks <= aiter::kMaxBlocks);

__global__ __launch_bounds__(1024) void ipc_post_reduce_tiled(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *local,
    int rank, const B4 *__restrict__ residual, const float *__restrict__ post,
    const F4 *__restrict__ weight, B4 *__restrict__ updated,
    float *__restrict__ partial, float *__restrict__ squares, int rows) {
  using P = opus::vector_t<opus::bf16_t, 4>;
  using A = opus::vector_t<float, 4>;
  __shared__ B4 cache[256];
  __shared__ float sums[4][9][4];
  int t = threadIdx.x % 256, group = threadIdx.x / 256;
  int row = blockIdx.x / kPostTiles, tile = blockIdx.x % kPostTiles;
  int split = tile + group * kPostTiles, off = split * 256 + t;

  // Use the same two epochs and signal arrays as AITER start_sync and
  // end_sync<4, true>. Only this CTA advances its block's local counter.
  const uint32_t start = local->_flag[blockIdx.x] + 1, done = start + 1;
  if (threadIdx.x < 4)
    __scoped_atomic_store_n(
        &signals.signals[threadIdx.x]->start[blockIdx.x][rank], start,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  const P *inputs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    inputs[i] = reinterpret_cast<const P *>(peers->ptrs[(rank + i) & 3]);
  if (threadIdx.x < 4) {
    while (int32_t(
               __scoped_atomic_load_n(&local->start[blockIdx.x][threadIdx.x],
                                      __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) -
               start) < 0) {
    }
  }
  __syncthreads();
  F4 w[8];
#pragma unroll
  for (int g = 0; g < 8; ++g)
    w[g] = weight[g * D + off];
  // Never exceed the communicator's signal array. A single start/end
  // epoch covers all rows assigned to a CTA and all of its remote reads.
  for (; row < rows; row += gridDim.x / kPostTiles) {
    B4 v = residual[row * D + off];
    float k = post[row * 4 + group];
    int idx = (rank * rows + row) * (D / 4) + tile * 256 + t;
    if (group == 0)
      cache[t] =
          __builtin_bit_cast(B4, (aiter::packed_reduce<P, 4, A>(inputs, idx)));
    __syncthreads();
    B4 x = cache[t];
    F4 a;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      B2 b = pack(add_ordered(mul_ordered(k, fp(x[j])), fp(v[j])),
                  add_ordered(mul_ordered(k, fp(x[j + 1])), fp(v[j + 1])));
      v[j] = b[0];
      v[j + 1] = b[1];
      a[j] = fp(b[0]);
      a[j + 1] = fp(b[1]);
    }
    updated[row * D + off] = v;
    // Match the existing IPC kernel's gfx938 operand order for NaN payloads.
#pragma unroll
    for (int g = 0; g < 9; ++g) {
      float s = wave_sum<true>(ordered_dot(g == 8 ? a : w[g], a));
      if ((t & 63) == 63)
        sums[group][g][t / 64] = s;
    }
    __syncthreads();
    if (t < 9) {
      const float *p = sums[group][t];
      float s = add_ordered(p[3], add_ordered(p[2], add_ordered(p[0], p[1])));
      int dest = row * Splits + split;
      if (t == 8)
        squares[dest] = s;
      else
        partial[dest * 8 + t] = s;
    }
    __syncthreads();
  }
  if (threadIdx.x < 4)
    __scoped_atomic_store_n(
        &signals.signals[threadIdx.x]->end[blockIdx.x][rank], done,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  if (threadIdx.x < 4) {
    while (int32_t(__scoped_atomic_load_n(&local->end[blockIdx.x][threadIdx.x],
                                          __ATOMIC_RELAXED,
                                          __MEMORY_SCOPE_DEVICE) -
                   done) < 0) {
    }
    if (threadIdx.x == 0)
      local->_flag[blockIdx.x] = done;
  }
}
} // namespace

extern "C" int lightop_ihc_ipc_post(aiter::CustomAllreduce *comm, void *pool,
                                   const B4 *residual, const float *post,
                                   const F4 *weight, B4 *updated,
                                   float *partial, float *squares, int rows,
                                   hipStream_t stream) {
  if (rows < 1 || rows > INT32_MAX / (4 * D) || !comm ||
      comm->world_size_ != 4 || !comm->input_buffer.count(pool) || !residual ||
      !post || !weight || !updated || !partial || !squares)
    return hipErrorInvalidValue;
  const int blocks = rows * kPostTiles < kPostBlocks ? rows * kPostTiles : kPostBlocks;
  ipc_post_reduce_tiled<<<blocks, 1024, 0, stream>>>(
      comm->get_buffer_RD(stream, pool), comm->sg_, comm->self_sg_, comm->rank_,
      residual, post, weight, updated, partial, squares, rows);
  return hipGetLastError();
}
