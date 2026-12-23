// SPDX-License-Identifier: Apache-2.0
// Reduce fourteen independent router tiles, then select eight routes per wave.
#include "swiglu.cuh"
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
// Cross-row XOR 32/16, followed by row rotations and quad permutations.
// Compose the half-row and quad mirrors for exact XOR 4, even with NaNs.
template <int Step>
__device__ __forceinline__ void select_peer(float &best, int &id) {
  float other;
  int peer;
  if constexpr (Step >= 16) {
    other = __shfl_xor(best, Step, 64);
    peer = __shfl_xor(id, Step, 64);
  } else {
    constexpr int control = Step == 8   ? 0x128
                            : Step == 4 ? 0x1b
                            : Step == 2 ? 0x4e
                                        : 0xb1;
    int bits = __float_as_int(best);
    peer = id;
    if constexpr (Step == 4) {
      bits = __builtin_amdgcn_mov_dpp(bits, 0x141, 15, 15, true);
      peer = __builtin_amdgcn_mov_dpp(peer, 0x141, 15, 15, true);
    }
    other =
        __int_as_float(__builtin_amdgcn_mov_dpp(bits, control, 15, 15, true));
    peer = __builtin_amdgcn_mov_dpp(peer, control, 15, 15, true);
  }
  // Match tl.argmax's tie break by global expert index.
  bool take = other > best || (other == best && peer < id);
  best = take ? other : best;
  id = take ? peer : id;
}

template <int Unroll = 2, bool Team = false, typename Id>
__device__ __forceinline__ void
topk_row(int rows, const float *__restrict__ partials,
         const float *__restrict__ bias, float *__restrict__ logits,
         float *__restrict__ weights, Id *__restrict__ ids, const int *valid,
         int pad_id, bool renorm, float factor) {
  int row = blockIdx.x, lane = threadIdx.x;
  float score[9] = {}, key[9];
  if constexpr (Team) {
    // Three waves sum disjoint experts in split order. Restore the original
    // lane assignment before Top8 to preserve NaN and tie selection.
    static_assert(Threads == 192);
    __shared__ float lanes[576];
    float sums[3] = {};
#pragma unroll 7
    for (int sk = 0; sk < 14; ++sk) {
      const float *p = partials + (sk * rows + row) * 576 + lane;
#pragma unroll
      for (int j = 0; j < 3; ++j)
        sums[j] += p[j * Threads];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j)
      lanes[j * Threads + lane] = sums[j];
    __syncthreads();
    if (lane >= 64)
      return;
#pragma unroll
    for (int j = 0; j < 9; ++j)
      score[j] = lanes[j * 64 + lane];
  } else {
#pragma unroll Unroll
    for (int sk = 0; sk < 14; ++sk) {
      const float *p = partials + (sk * rows + row) * 576 + lane;
#pragma unroll
      for (int j = 0; j < 9; ++j)
        score[j] += p[j * 64];
    }
  }
  // The output contract includes unmodified logits, even for padding rows.
#pragma unroll
  for (int j = 0; j < 9; ++j)
    logits[row * 576 + lane + j * 64] = score[j];
  if (valid && row >= *valid) {
    if (lane < 8) {
      ids[row * 8 + lane] = pad_id;
      weights[row * 8 + lane] = 0.0f;
    }
    return;
  }

#pragma unroll
  for (int j = 0; j < 9; ++j) {
    score[j] =
        1.0f / (1.0f + __builtin_amdgcn_exp2f(-0x1.715476p+0f * score[j]));
    key[j] = score[j] + bias[lane + j * 64];
  }

  float sum = 0.0f, out = 0.0f;
  int expert = 0;
  // Pipeline two successive selections without changing the winner mask,
  // tie order, or the order used to add their probabilities.
  constexpr int Picks = Unroll == 7 && !Team ? 2 : 1;
#pragma unroll Picks
  for (int rank = 0; rank < 8; ++rank) {
    float best = key[0], raw = score[0];
    int id = lane;
#pragma unroll
    for (int j = 1; j < 9; ++j) {
      bool take = key[j] > best;
      id = take ? lane + j * 64 : id;
      raw = take ? score[j] : raw;
      best = take ? key[j] : best;
    }
    select_peer<32>(best, id);
    select_peer<16>(best, id);
    select_peer<8>(best, id);
    select_peer<4>(best, id);
    select_peer<2>(best, id);
    select_peer<1>(best, id);
    float chosen = __shfl(raw, id & 63, 64);
    sum += chosen;
    if (rank == lane) {
      expert = id;
      out = chosen;
    }
#pragma unroll
    for (int j = 0; j < 9; ++j)
      if (id == lane + j * 64)
        key[j] = -1e30f;
  }
  if (lane < 8) {
    if (renorm)
      out = out / (sum + 1e-20f);
    ids[row * 8 + lane] = expert;
    weights[row * 8 + lane] = out * factor;
  }
}

// Each router or activation CTA owns one row. No cross-CTA dependency.
template <int Unroll, bool Team = false>
__global__ __launch_bounds__(Threads) void co_topk_swiglu(
    const float *partials, const float *bias, float *logits, float *weights,
    int64_t *ids, const int *valid, const B8 *gate_up, Q8 *q, float *scales,
    int rows, int pad_id, bool renorm, float factor) {
  if (blockIdx.x < rows) {
    if (Team || threadIdx.x < 64)
      topk_row<Unroll, Team>(rows, partials, bias, logits, weights, ids, valid,
                             pad_id, renorm, factor);
  } else {
    swiglu_row(blockIdx.x - rows, gate_up, q, scales);
  }
}
} // namespace

extern "C" int lightop_topk8(const float *partials, const float *bias,
                            float *logits, float *weights, void *ids,
                            const int *valid, const B8 *gate_up, Q8 *q,
                            float *scales, int rows, int pad_id, int renorm,
                            float factor, hipStream_t stream) {
  // Extra LDS and a block barrier pay off only on the 16-row tile.
  if (!valid || !gate_up || rows < 1 || rows > INT32_MAX / (14 * 576))
    return hipErrorInvalidValue;
  if (rows == 16)
    co_topk_swiglu<7, true><<<2 * rows, Threads, 0, stream>>>(
        partials, bias, logits, weights, static_cast<int64_t *>(ids), valid,
        gate_up, q, scales, rows, pad_id, renorm, factor);
  else
    co_topk_swiglu<7><<<2 * rows, Threads, 0, stream>>>(
        partials, bias, logits, weights, static_cast<int64_t *>(ids), valid,
        gate_up, q, scales, rows, pad_id, renorm, factor);
  return hipGetLastError();
}
