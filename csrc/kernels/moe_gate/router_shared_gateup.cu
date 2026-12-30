// SPDX-License-Identifier: Apache-2.0
#include "kernels/moe_gate/router_shared_gateup.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_runtime.h>

#include <cstring>

namespace lightop::moe {

namespace {
using I4 = int __attribute__((ext_vector_type(4)));
using I2 = int __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using B4 = short __attribute__((ext_vector_type(4)));

union Tile {
  I4 v;
  I2 i[2];
  B4 b[2];
};

constexpr int kHiddenSize = 4096;
constexpr int kExperts = 352;
constexpr int kSharedWidth = 1536;
constexpr int kSplits = 4;
constexpr int kSplitSize = kHiddenSize / kSplits;
constexpr int kWaveSize = 64;
constexpr int kTileSize = 16;

// One wave reuses 16 activation rows across two adjacent 16-column tiles.
// Router and shared weights are packed in units of 32 and 64 K values.
constexpr int kRouterTiles = kExperts / kTileSize;
constexpr int kSharedTiles = kSharedWidth / kTileSize;
constexpr int kRouterWaves = kSplits * (kRouterTiles / 2);
constexpr int kSharedWaves = kSplits * (kSharedTiles / 2);
constexpr int kRouterSteps = kSplitSize / 32;
constexpr int kSharedSteps = kSplitSize / 64;
constexpr int kRouterStages = 6;
constexpr int kSharedStages = 2;

__global__ void router_shared_gateup_kernel(
    const short* __restrict__ x, const signed char* __restrict__ xq,
    const I4* __restrict__ router, const I4* __restrict__ shared,
    int* __restrict__ parts, int rows) {
#if defined(__gfx938__)
  const int lane = threadIdx.x;
  const int h = lane % kTileSize;
  const int group = lane / kTileSize;
  const int padded = gridDim.y * kTileSize;
  const int dst = blockIdx.y * kTileSize + h;
  const int row = min(dst, rows - 1);

  // 17 and 236 are coprime, interleaving both branches without collisions.
  const int wave = (blockIdx.x * 17) % (kRouterWaves + kSharedWaves);
  if (wave < kRouterWaves) {
    const int n = wave / kSplits * 2;
    const int split = wave % kSplits;
    const short* input = x + row * kHiddenSize + split * kSplitSize + group * 4;
    Tile weights[kRouterStages][2];
    B4 activations[kRouterStages][2];
    F4 acc[2] = {};

    auto load = [&](int i, int k) __attribute__((always_inline)) {
      const int pos = split * kRouterSteps + k;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        weights[i][j].v = router[(pos * kRouterTiles + n + j) * kWaveSize + lane];
      }
      activations[i][0] = *reinterpret_cast<const B4*>(input + k * 32);
      activations[i][1] = *reinterpret_cast<const B4*>(input + k * 32 + 16);
      __builtin_amdgcn_sched_barrier(0);
    };

#pragma unroll
    for (int i = 0; i < kRouterStages; ++i) {
      load(i, i);
    }
#pragma unroll
    for (int k = 0; k < kRouterSteps; ++k) {
      const int i = k % kRouterStages;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[j] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
              activations[i][p], weights[i][j].b[p], acc[j], false, false);
        }
      }
      if (k + kRouterStages < kRouterSteps) {
        load(i, k + kRouterStages);
      }
    }
    // The epilogue reads FP32 router partials in split order.
    const int offset = (split * padded + dst) * kExperts + n * kTileSize + group * 4;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      *reinterpret_cast<F4*>(parts + offset + j * kTileSize) = acc[j];
    }
  } else {
    const int id = wave - kRouterWaves;
    const int n = id / kSplits * 2;
    const int split = id % kSplits;
    const signed char* input = xq + row * kHiddenSize + group * 16;
    Tile activations[kSharedStages], gate_weights[kSharedStages][2], up_weights[kSharedStages][2];
    I4 gate[2] = {}, up[2] = {};

    auto load = [&](int i, int k) __attribute__((always_inline)) {
      const int pos = split * kSharedSteps + k;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int offset = (pos * kSharedTiles + n + j) * (2 * kWaveSize) + lane;
        gate_weights[i][j].v = shared[offset];
        up_weights[i][j].v = shared[offset + kWaveSize];
      }
      activations[i].v = *reinterpret_cast<const I4*>(input + pos * 64);
      __builtin_amdgcn_sched_barrier(0);
    };

#pragma unroll
    for (int i = 0; i < kSharedStages; ++i) {
      load(i, i);
    }
#pragma unroll
    for (int k = 0; k < kSharedSteps; ++k) {
      const int i = k % kSharedStages;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          gate[j] = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
              activations[i].i[p], gate_weights[i][j].i[p], gate[j], false, false, false);
          up[j] = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
              activations[i].i[p], up_weights[i][j].i[p], up[j], false, false, false);
        }
      }
      if (k + kSharedStages < kSharedSteps) {
        load(i, k + kSharedStages);
      }
    }
    // INT32 gate and up partials follow the router buffer, contiguous by row.
    const int offset = kSplits * padded * kExperts + (split * padded + dst) * 2 * kSharedWidth +
                       n * kTileSize + group * 4;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      *reinterpret_cast<I4*>(parts + offset + j * kTileSize) = gate[j];
      *reinterpret_cast<I4*>(parts + offset + kSharedWidth + j * kTileSize) = up[j];
    }
  }
#endif
}
}  // namespace

void router_shared_gateup(const at::Tensor& x, const at::Tensor& xq, const at::Tensor& router,
                          const at::Tensor& shared, const at::Tensor& partials) {
  const auto rows = x.size(0);
  TORCH_CHECK(rows >= 1 && rows <= 64 && x.sizes() == at::IntArrayRef({rows, kHiddenSize}) &&
                  xq.sizes() == x.sizes() && x.scalar_type() == at::kBFloat16 &&
                  xq.scalar_type() == at::kChar,
              "Expected BF16 x and INT8 xq [M, 4096] with 1 <= M <= 64");
  TORCH_CHECK(router.sizes() == at::IntArrayRef({kHiddenSize, kExperts}) &&
                  shared.sizes() == at::IntArrayRef({2 * kSharedWidth, kHiddenSize}) &&
                  router.scalar_type() == at::kBFloat16 && shared.scalar_type() == at::kChar,
              "Expected packed BF16 router [4096, 352] and INT8 shared weights [3072, 4096]");
  const int tiles = (rows + kTileSize - 1) / kTileSize;
  const int capacity = kSplits * tiles * kTileSize * (kExperts + 2 * kSharedWidth);
  TORCH_CHECK(partials.scalar_type() == at::kInt && partials.numel() >= capacity,
              "Expected workspace for at least ", capacity, " INT32 values");
  TORCH_CHECK(x.is_cuda() && x.get_device() == c10::cuda::current_device(),
              "Expected x on the current HIP device");
  for (const auto* tensor : {&x, &xq, &router, &shared, &partials}) {
    TORCH_CHECK(tensor->device() == x.device() && tensor->is_contiguous() &&
                    reinterpret_cast<uintptr_t>(tensor->data_ptr()) % 16 == 0,
                "Expected contiguous, 16-byte aligned tensors on the same device");
  }
  TORCH_CHECK(std::strncmp(at::cuda::getCurrentDeviceProperties()->gcnArchName, "gfx938", 6) == 0,
              "router_shared_gateup requires gfx938");
  const dim3 grid(kRouterWaves + kSharedWaves, tiles);
  router_shared_gateup_kernel<<<grid, kWaveSize, 0, at::cuda::getCurrentCUDAStream()>>>(
      static_cast<const short*>(x.data_ptr()), xq.data_ptr<int8_t>(),
      static_cast<const I4*>(router.data_ptr()), static_cast<const I4*>(shared.data_ptr()),
      partials.data_ptr<int>(), rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace lightop::moe
