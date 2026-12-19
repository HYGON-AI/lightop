// SPDX-License-Identifier: Apache-2.0
// HCU dense top-1 verification with deferred ReplaySSM commit.
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
using H = uint16_t;
using H4 = H __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
struct Args {
  const H *qkv;
  const float *weights;
  H *conv;
  H *scratch;
  const int *scratch_ids;
  const int *ids;
  int64_t strides[4];
  int64_t slots, windows;
};

__device__ __forceinline__ float fp(H x) {
  return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ __forceinline__ H bf(float x) {
  unsigned u = __float_as_uint(x);
  if ((u & 0x7fffffffU) > 0x7f800000U)
    return static_cast<H>((u >> 16) | 0x40);
  return static_cast<H>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// Separate vectorized convolution control. Every tile owns all time
// steps for a contiguous band of channels. Keep raw windows for rollback.
template <int steps>
__device__ __forceinline__ void conv_tile(Args a, H *out, int row, int tile) {
  constexpr int width = 2, channels = 9216;
  using Vec = H __attribute__((ext_vector_type(width)));
  const int slot = a.ids[row];
  const int col = (tile * blockDim.x + threadIdx.x) * width;
  if (col >= channels)
    return;
  const int scratch = a.scratch_ids[row];
  if (slot < 0 || slot >= a.slots || scratch < 0 || scratch >= a.windows) {
#pragma unroll
    for (int t = 0; t < steps; ++t)
      *reinterpret_cast<Vec *>(out + (row * steps + t) * channels + col) =
          Vec{};
    return;
  }
  H *memory = a.conv + slot * a.strides[0] + col;
  H *window = a.scratch + scratch * a.strides[1] + col;
  Vec x0 = *reinterpret_cast<Vec *>(memory);
  Vec x1 = *reinterpret_cast<Vec *>(memory + channels);
  Vec x2 = *reinterpret_cast<Vec *>(memory + 2 * channels);
  F4 w[width];
#pragma unroll
  for (int k = 0; k < width; k++)
    w[k] = *reinterpret_cast<const F4 *>(a.weights + (col + k) * 4);
#pragma unroll
  for (int t = 0; t < steps; ++t) {
    int token = row * steps + t;
    Vec x3 = *reinterpret_cast<const Vec *>(a.qkv + token * a.strides[3] + col);
    Vec y;
#pragma unroll
    for (int k = 0; k < width; k++) {
      float v = 0.f;
      const H taps[4] = {x0[k], x1[k], x2[k], x3[k]};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float product = fp(taps[i]) * w[k][i];
        // The gfx938 pack-4 kernel keeps the last NaN payload. A smaller
        // vector can commute the operands of v_add_f32 without this guard.
        v = __builtin_isnan(product) ? product : v + product;
      }
      y[k] = bf(v / (1.0f + exp2f(v * -0x1.715476p+0f)));
    }
    *reinterpret_cast<Vec *>(out + token * channels + col) = y;
    H *p = window + t * a.strides[2];
    *reinterpret_cast<Vec *>(p) = x1;
    *reinterpret_cast<Vec *>(p + channels) = x2;
    *reinterpret_cast<Vec *>(p + 2 * channels) = x3;
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
  *reinterpret_cast<Vec *>(memory) = x0;
  *reinterpret_cast<Vec *>(memory + channels) = x1;
  *reinterpret_cast<Vec *>(memory + 2 * channels) = x2;
}

struct GateArgs {
  const H *bfg, *weight;
  H *beta, *fg;
};

// TP4: 24 local heads. F and G have independent [3072,128] weights.
// Each wave owns 16 columns and walks K in the same order as _kda_fg.
using B4 = short __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void fg_tile(GateArgs g, int block, int m) {
  const int t = threadIdx.x, lane = t % 16, group = (t / 16) % 4;
  const int branch = block / 48, n = (block % 48) * 64 + (t / 64) * 16;
  if (block < m && t < 6)
    reinterpret_cast<H4 *>(g.beta + block * 24)[t] =
        reinterpret_cast<const H4 *>(g.bfg + block * 280)[t];
  F4 acc[2] = {};
#pragma unroll
  for (int k = 0; k < 128; k += 16) {
    const int offset = k + group * 4;
    B4 w = *reinterpret_cast<const B4 *>(
        g.weight + (branch * 3072 + n + lane) * 128 + offset);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int row = j * 16 + lane;
      B4 x = row < m ? *reinterpret_cast<const B4 *>(g.bfg + row * 280 + 24 +
                                                     branch * 128 + offset)
                     : B4{};
      acc[j] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(x, w, acc[j], true,
                                                            false);
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int row = j * 16 + lane;
    if (row < m) {
      H4 y;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        y[i] = bf(acc[j][i]);
      *reinterpret_cast<H4 *>(g.fg + (branch * m + row) * 3072 + n +
                              group * 4) = y;
    }
  }
}

// Independent CTAs: no grid barrier or change to the pending SSM cursor.
template <int steps>
__global__ __launch_bounds__(256) void conv_kda_fg(Args a, H *out, GateArgs g,
                                                   int rows) {
  const int id = blockIdx.x;
  // Issue the 96 independent F/G tiles first to overlap their weight loads
  // with the subsequent convolution tiles. Each tile has a unique output.
  if (id < 96)
    fg_tile(g, id, rows * steps);
  else
    conv_tile<steps>(a, out, (id - 96) / 18, (id - 96) % 18);
}

} // namespace

extern "C" int launch_kda_conv_fg(const Args *a, H *out, const GateArgs *g,
                                  int rows, int steps, hipStream_t stream) {
  if (a->strides[3] != 9216 || (steps != 4 && steps != 6) || rows < 1 ||
      rows * steps < 8 || rows * steps > 24)
    return hipErrorInvalidValue;
  const int blocks = rows * 18 + 96;
  if (steps == 6)
    conv_kda_fg<6><<<blocks, 256, 0, stream>>>(*a, out, *g, rows);
  else
    conv_kda_fg<4><<<blocks, 256, 0, stream>>>(*a, out, *g, rows);
  return hipGetLastError();
}
