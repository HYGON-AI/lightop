// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "multidie_launch.cuh"
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "moe_gate_utils.cuh"

namespace at {
namespace native {
namespace {

#include "bf16_mega_gate_mls.cuh"

// Four waves produce FP32 logits with the baseline K reduction order.
// The last producer CTA uses all resident waves, two tokens per wave, for Top-K.
template <int EXPERT_CAPACITY, int TOP_K, int HIDDEN = 0, bool PADDED = true,
          int TILE_M = 16, int TILE_N = 32, int THREADS = 256,
          bool USE_MLS = false>
__global__ __launch_bounds__(THREADS, 1024 / THREADS) void bf16_mega_gate_kernel(
    const BFloat16* __restrict__ x, const BFloat16* __restrict__ w,
    const float* __restrict__ bias, const bool* __restrict__ mask,
    float* __restrict__ logits, float* __restrict__ routes,
    int* __restrict__ counters, float* __restrict__ weights,
    int64_t* __restrict__ ids, const int64_t* __restrict__ physical_map, int m, int num_experts, int hidden_size,
    bool renormalize, float scale, bool apply_scale, bool round_logits_to_bf16) {
  static_assert(!USE_MLS || (TILE_M == 16 && TILE_N == 32 && THREADS >= 256));
  constexpr int BN = TILE_N, BM = TILE_M, NT = BN / 16;
  const int experts = PADDED ? num_experts : EXPERT_CAPACITY;
  const int hidden = HIDDEN ? HIDDEN : hidden_size;
  const int producer_ctas = (experts + BN - 1) / BN;
  const int wave = threadIdx.x / 64;
  const int lane = threadIdx.x % 64;
  const int row = lane % 16;
  const int col_group = lane / 16;
  const int ar = blockIdx.y * BM + row;
  const bool valid_row = row < BM && ar < m;
  float4_t acc[NT];
#pragma unroll
  for (int tile = 0; tile < NT; ++tile) acc[tile] = {0, 0, 0, 0};
  // Overlap wave-private MLS tiles (12 KiB) with wave-reduction partial buffer
  // (4 KiB for NT=2 parallel 2-wave reduction): lifetimes are strictly disjoint
  // across the K-loop barrier.
  union alignas(USE_MLS ? 1024 : 16) SharedScratch {
    short mls_tiles[USE_MLS ? 4 * 1536 : 1];
    float4_t partial[(NT == 2 ? 4 : 2) * 64];
  };
  __shared__ SharedScratch scratch;
#if defined(__gfx938__)
  // Wave-private tiles: X is 16x32 BF16 and W is 32x32 BF16.
  // One stage is faster than two for this small producer tile.
  if (USE_MLS && blockIdx.y * BM + BM <= m &&
      (!PADDED || blockIdx.x * BN + BN <= experts)) {
    if constexpr (USE_MLS) {
      if (wave < 4) {
        short* tile = scratch.mls_tiles + wave * 1536;
        auto issue = [&](int base) {
          mega_gate_mls::load_xw(
              x + blockIdx.y * BM * hidden + base,
              w + blockIdx.x * BN * hidden + base, tile, hidden);
        };
        issue(wave * 32);
        for (int base = wave * 32; base < hidden; base += 128) {
          mega_gate_mls::wait_load();
          auto ar = mega_gate_mls::read_direct(tile);
          auto br0 = mega_gate_mls::read_direct(tile + 512);
          auto br1 = mega_gate_mls::read_direct(tile + 1024);
          mega_gate_mls::wait_read();
          half4x2 av = mega_gate_mls::fragment_direct(ar, lane);
          half4x2 bv0 = mega_gate_mls::fragment_direct(br0, lane);
          half4x2 bv1 = mega_gate_mls::fragment_direct(br1, lane);
          // The DS reads are complete before this wave reuses its LDS region.
          // Prefetch overlaps the current iteration's four MMAC instructions.
          if (base + 128 < hidden) issue(base + 128);
          builtin_amdgcn_mmac<false>(bv0.data[0], av.data[0], acc[0]);
          builtin_amdgcn_mmac<false>(bv0.data[1], av.data[1], acc[0]);
          builtin_amdgcn_mmac<false>(bv1.data[0], av.data[0], acc[1]);
          builtin_amdgcn_mmac<false>(bv1.data[1], av.data[1], acc[1]);
        }
      }
    }
  } else
#endif
  {
    if (wave < 4) {
      const int safe_ar = valid_row ? ar : 0;
      const BFloat16* x_row = x + safe_ar * hidden;
      const BFloat16* w_rows[NT];
#pragma unroll
      for (int tile = 0; tile < NT; ++tile) {
        const int br = blockIdx.x * BN + tile * 16 + row;
        const int safe_br = (!PADDED || br < experts) ? br : 0;
        w_rows[tile] = w + safe_br * hidden;
      }
      for (int base = wave * 32; base < hidden; base += 128) {
        const int offset = base + col_group * 8;
        const half4x2 av = *reinterpret_cast<const half4x2*>(x_row + offset);
        half4x2 bv[NT];
#pragma unroll
        for (int tile = 0; tile < NT; ++tile)
          bv[tile] = *reinterpret_cast<const half4x2*>(w_rows[tile] + offset);
#pragma unroll
        for (int tile = 0; tile < NT; ++tile) {
          // Swapping operands makes each fragment span four tokens, so the
          // gate can load consecutive expert scores without a transpose pass.
          builtin_amdgcn_mmac<false>(bv[tile].data[0], av.data[0], acc[tile]);
          builtin_amdgcn_mmac<false>(bv[tile].data[1], av.data[1], acc[tile]);
        }
      }
    }
  }
  __shared__ int is_last;
  // Separate mls_tiles reads from partial writes inside the SharedScratch union.
  if constexpr (USE_MLS) __syncthreads();
  if constexpr (NT == 2) {
    // Reduce both N-tiles across waves 0..3 simultaneously so wave 0 owns
    // tile 0 and wave 1 owns tile 1, halving barrier count and doubling
    // epilogue sqrtsoftplus / store throughput while keeping the exact
    // ((w0 + w2) + (w1 + w3)) reduction order.
    if (wave == 2 || wave == 3) {
      scratch.partial[(wave - 2) * 64 + lane] = acc[0];
      scratch.partial[wave * 64 + lane] = acc[1];
    }
    __syncthreads();
    if (wave < 2) {
      const float4_t other0 = scratch.partial[wave * 64 + lane];
      const float4_t other1 = scratch.partial[(wave + 2) * 64 + lane];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[0][j] += other0[j];
        acc[1][j] += other1[j];
      }
    }
    __syncthreads();
    if (wave == 1) scratch.partial[lane] = acc[0];
    if (wave == 0) scratch.partial[64 + lane] = acc[1];
    __syncthreads();
    if (wave < 2) {
      float4_t out_acc = (wave == 0) ? acc[0] : scratch.partial[64 + lane];
      const float4_t other = (wave == 0) ? scratch.partial[lane] : acc[1];
#pragma unroll
      for (int j = 0; j < 4; ++j) out_acc[j] += other[j];
      if (round_logits_to_bf16) {
#pragma unroll
        for (int j = 0; j < 4; ++j) out_acc[j] = float(BFloat16(out_acc[j]));
      }
      float scores[4] = {};
      if (routes != nullptr) {
        float ex[4], sp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ex[j] = exp_func(out_acc[j]);
#pragma unroll
        for (int j = 0; j < 4; ++j) sp[j] = moe_gate::fast_log1pf(ex[j]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          scores[j] = sqrtf(out_acc[j] > 20.0f ? out_acc[j] : sp[j]);
      }
      const int tile = wave;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int token = col_group + j * 4;
        const int expert = blockIdx.x * BN + tile * 16 + row;
        const int global_row = blockIdx.y * BM + token;
        if (token < BM && global_row < m && (!PADDED || expert < experts)) {
          const int index = global_row * experts + expert;
          logits[index] = out_acc[j];
          if (routes != nullptr) routes[index] = scores[j];
        }
      }
    }
  } else {
#pragma unroll
    for (int tile = 0; tile < NT; ++tile) {
#pragma unroll
      for (int active = 4; active > 1; active /= 2) {
        const int half = active / 2;
        if (wave >= half && wave < active)
          scratch.partial[(wave - half) * 64 + lane] = acc[tile];
        __syncthreads();
        if (wave < half) {
          const float4_t other = scratch.partial[wave * 64 + lane];
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[tile][j] += other[j];
        }
        __syncthreads();
      }
      if (wave == 0) {
        if (round_logits_to_bf16) {
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[tile][j] = float(BFloat16(acc[tile][j]));
        }
        float scores[4] = {};
        if (routes != nullptr) {
          float ex[4], sp[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) ex[j] = exp_func(acc[tile][j]);
#pragma unroll
          for (int j = 0; j < 4; ++j) sp[j] = moe_gate::fast_log1pf(ex[j]);
#pragma unroll
          for (int j = 0; j < 4; ++j)
            scores[j] = sqrtf(acc[tile][j] > 20.0f ? acc[tile][j] : sp[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int token = col_group + j * 4;
          const int expert = blockIdx.x * BN + tile * 16 + row;
          const int global_row = blockIdx.y * BM + token;
          if (token < BM && global_row < m && (!PADDED || expert < experts)) {
            const int index = global_row * experts + expert;
            logits[index] = acc[tile][j];
            if (routes != nullptr) routes[index] = scores[j];
          }
        }
      }
    }
  }

  // Every writer publishes its global stores before the CTA leader announces
  // completion. A barrier alone is insufficient for cross-CTA visibility.
  if (wave < (NT == 2 ? 2 : 1)) __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int old = __hip_atomic_fetch_add(
        counters + blockIdx.y, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    is_last = old == producer_ctas - 1;
  }
  __syncthreads();
  if (!is_last) return;

  // Each consumer acquires the producers' release sequence, rather than
  // assuming the leader's acquire also invalidates another wave's cache.
  (void)__hip_atomic_load(counters + blockIdx.y, __ATOMIC_ACQUIRE,
                          __HIP_MEMORY_SCOPE_AGENT);
  constexpr int SUBWAVES = THREADS / 32;
  if constexpr (BM <= SUBWAVES) {
    const int token_offset = threadIdx.x / 32;
    if (token_offset < BM) {
      const int token = blockIdx.y * BM + token_offset;
      moe_gate::topk_row<EXPERT_CAPACITY, TOP_K, PADDED>(
          routes, bias, logits, mask, weights, ids, token, m, experts,
          renormalize, scale, apply_scale, physical_map);
    }
  } else {
    // Keep the 2-token consumer loop rolled so LLVM does not duplicate
    // topk_row or overlap live ranges across tokens (keeps CAPACITY=512
    // VGPRs <= 64 with zero register spills).
#pragma unroll 1
    for (int token_offset = threadIdx.x / 32; token_offset < BM;
         token_offset += SUBWAVES) {
      const int token = blockIdx.y * BM + token_offset;
      moe_gate::topk_row<EXPERT_CAPACITY, TOP_K, PADDED>(
          routes, bias, logits, mask, weights, ids, token, m, experts,
          renormalize, scale, apply_scale, physical_map);
    }
  }
  // All consumers finish before the counter is reset. The next launch on this
  // stream starts after this entire kernel; concurrent users need distinct
  // workspace (including independent/concurrently replayed graphs).
  __syncthreads();
  if (threadIdx.x == 0)
    __hip_atomic_store(counters + blockIdx.y, 0, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_AGENT);
}

size_t compute_gfx938_l2_smem(int m, int experts, int hidden, int cus,
                              int l2_bytes, size_t lds_per_cu,
                              size_t lds_per_block) {
  // On gfx938 (e.g. BW1100: 64 CUs, 8 MiB L2, 64 KiB LDS/CU), the 256-thread
  // MLS kernel uses ~12 KiB static LDS, allowing up to 5 CTAs/CU (320 CTAs in
  // flight). When a multi-wave grid's live X+W working set exceeds L2, CTA
  // K-phase drift triggers bistable L2 thrashing (2x-3x slowdown on H=7168
  // and E=128,H=5120). Pad dynamic LDS to cap concurrent CTAs/CU within L2.
  if (cus <= 0 || l2_bytes <= 0 || lds_per_cu < 32768) return 0;
  const int64_t gx = (experts + 31) / 32;
  const int64_t gy = (m + 15) / 16;
  const int64_t total_ctas = gx * gy;
  // Single-wave small grids (<= 4 CTAs/CU total, e.g. M=128 decode) launch all
  // CTAs together at K=0 without inter-wave drift; keep full occupancy.
  if (total_ctas <= int64_t(cus) * 4) return 0;

  auto working_set_bytes = [&](int64_t ctas_per_cu) -> int64_t {
    const int64_t concurrent = std::min(total_ctas, int64_t(cus) * ctas_per_cu);
    const int64_t live_n = std::min(gx, concurrent);
    const int64_t live_m = std::min(gy, (concurrent + gx - 1) / gx);
    // Each M-tile reads 16*H BF16 (X) and each N-tile reads 32*H BF16 (W).
    return (live_m * 16 + live_n * 32) * int64_t(hidden) * 2;
  };

  const int64_t l2 = int64_t(l2_bytes);
  const int64_t x_bytes = int64_t(m) * int64_t(hidden) * 2;
  const int64_t w_bytes = int64_t(experts) * int64_t(hidden) * 2;
  // Drop to 2 CTAs/CU only when all four physical criteria hold:
  //   1. 4 CTAs/CU overflows L2 while 2 CTAs/CU actually fits in L2 (otherwise
  //      halving waves/SIMD loses latency hiding without avoiding L2 misses);
  //   2. X exceeds L2 (small grids whose full X fits in L2, e.g. 512x384x7168,
  //      lose throughput when split into 3 low-occupancy waves) and stays in
  //      the intermediate multi-wave thrashing regime (<= 32 * L2);
  //   3. Either W consumes > half of L2 or gx <= 4 drives excessive concurrent
  //      M-tiles (e.g. 4096x128x5120).
  // Otherwise cap at 4 CTAs/CU (keeps borderline shapes such as H=5120,E=384
  // from spilling over 8 MiB at 5 CTAs/CU while preserving 4 waves/SIMD).
  const bool need_cap_2 = working_set_bytes(4) > l2 &&
                          working_set_bytes(2) <= l2 &&
                          x_bytes > l2 && x_bytes <= l2 * 32 &&
                          (w_bytes > l2 / 2 || gx <= 4);
  const int64_t target_ctas_per_cu = need_cap_2 ? 2 : 4;

  constexpr size_t kStaticLdsBytes = 12288;  // 12 KiB SharedScratch
  const size_t min_total = lds_per_cu / (target_ctas_per_cu + 1) + 1024;
  const size_t max_total = lds_per_cu / target_ctas_per_cu;
  if (min_total <= kStaticLdsBytes || min_total > max_total) return 0;
  const size_t dyn = (min_total - kStaticLdsBytes + 511) & ~size_t(511);
  if (kStaticLdsBytes + 512 + dyn > max_total ||
      kStaticLdsBytes + 512 + dyn > lds_per_block) {
    return 0;
  }
  return dyn;
}

// Align only the template capacity. Scratch keeps the real [M,E] stride,
// and the producer grid covers ceil(E/BN) tiles, including a guarded tail.
template <int CAPACITY, int TOP_K>
void launch_router(const Tensor& x, const Tensor& w, const Tensor& bias,
                   const Tensor& mask, Tensor logits, Tensor routes,
                   Tensor counters, Tensor weights, Tensor ids,
                   bool renormalize, float scale, bool apply_scale, const Tensor& physical_map, bool round_logits_to_bf16) {
  const int m = x.size(0), experts = w.size(0), hidden = x.size(1);
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
#define LAUNCH_ROUTER(H, PAD, TM, TN, THREADS, MLS, DYN_SMEM) \
  lightop::multidie::launch<true, lightop::multidie::GroupPolicy::KeepX>( \
      bf16_mega_gate_kernel<CAPACITY, TOP_K, H, PAD, TM, TN, THREADS, MLS>, \
      dim3((experts + TN - 1) / TN, (m + TM - 1) / TM), THREADS, DYN_SMEM, stream, \
      x.data_ptr<BFloat16>(), w.data_ptr<BFloat16>(),                       \
      bias.defined() ? bias.data_ptr<float>() : nullptr,                    \
      mask.defined() ? mask.data_ptr<bool>() : nullptr,                     \
      logits.data_ptr<float>(),                                             \
      routes.defined() ? routes.data_ptr<float>() : nullptr,                \
      counters.data_ptr<int>(), weights.data_ptr<float>(),                  \
      ids.data_ptr<int64_t>(), physical_map.defined() ? physical_map.data_ptr<int64_t>() : nullptr, m, experts, hidden, renormalize, scale,      \
      apply_scale, round_logits_to_bf16)
  const auto* props = at::cuda::getDeviceProperties(x.get_device());
  const bool is_gfx938 = std::strncmp(props->gcnArchName, "gfx938", 6) == 0;
  if (is_gfx938) {
    const size_t dyn_smem = compute_gfx938_l2_smem(
        m, experts, hidden, props->multiProcessorCount, props->l2CacheSize,
        props->maxSharedMemoryPerMultiProcessor, props->sharedMemPerBlock);
    // Keep the compile-time H=5120 / unpadded specialization for the hot 384/6
    // shape, specialize unpadded TOP_K=6 for exact 128/256/384/512 expert
    // counts (removes per-group bounds checks and enables power-of-2 stride
    // shifts), and enable MLS for all other shapes via the guarded tail path.
    if constexpr (CAPACITY == 384 && TOP_K == 6) {
      if (experts == CAPACITY && hidden == 5120) {
        LAUNCH_ROUTER(5120, false, 16, 32, 256, true, dyn_smem);
        return;
      }
    }
    if constexpr (TOP_K == 6 &&
                  (CAPACITY == 128 || CAPACITY == 256 || CAPACITY == 384 ||
                   CAPACITY == 512)) {
      if (experts == CAPACITY) {
        LAUNCH_ROUTER(0, false, 16, 32, 256, true, dyn_smem);
        return;
      }
    }
    LAUNCH_ROUTER(0, true, 16, 32, 256, true, dyn_smem);
    return;
  }
  if constexpr (CAPACITY == 384 && TOP_K == 6) {
    if (experts == CAPACITY && hidden == 5120) {
      const bool is_gfx936 = std::strncmp(props->gcnArchName, "gfx936", 6) == 0;
      if (round_logits_to_bf16 && is_gfx936 && (m == 6 || m == 12)) {
        LAUNCH_ROUTER(5120, false, 4, 16, 256, false, 0);
      } else if (round_logits_to_bf16 && is_gfx936 && (m == 18 || m == 24)) {
        LAUNCH_ROUTER(5120, false, 8, 16, 256, false, 0);
      } else if (round_logits_to_bf16 && is_gfx936 && (m == 30 || m == 36 || m == 42 || m == 48)) {
        LAUNCH_ROUTER(5120, false, 16, 16, 512, false, 0);
      } else {
        LAUNCH_ROUTER(5120, false, 16, 32, 512, false, 0);
      }
      return;
    }
  }
  LAUNCH_ROUTER(0, true, 16, 32, 256, false, 0);
#undef LAUNCH_ROUTER
}

template <int CAPACITY>
void dispatch_topk(const Tensor& x, const Tensor& w, const Tensor& bias,
                   const Tensor& mask, Tensor logits, Tensor routes,
                   Tensor counters, Tensor weights, Tensor ids, int topk,
                   bool renormalize, float scale, bool apply_scale, const Tensor& physical_map, bool round_logits_to_bf16) {
#define TOPK_CASE(K)                                                           \
  case K:                                                                      \
    launch_router<CAPACITY, K>(x, w, bias, mask, logits, routes, counters,     \
                               weights, ids, renormalize, scale, apply_scale, physical_map, round_logits_to_bf16); \
    break
  switch (topk) {
    TOPK_CASE(1);
    TOPK_CASE(2);
    TOPK_CASE(3);
    TOPK_CASE(4);
    TOPK_CASE(5);
    TOPK_CASE(6);
    TOPK_CASE(7);
    TOPK_CASE(8);
    TOPK_CASE(9);
    TOPK_CASE(10);
    TOPK_CASE(11);
    TOPK_CASE(12);
    TOPK_CASE(13);
    TOPK_CASE(14);
    TOPK_CASE(15);
    TOPK_CASE(16);
    TOPK_CASE(17);
    TOPK_CASE(18);
    TOPK_CASE(19);
    TOPK_CASE(20);
    TOPK_CASE(21);
    TOPK_CASE(22);
    TOPK_CASE(23);
    TOPK_CASE(24);
    TOPK_CASE(25);
    TOPK_CASE(26);
    TOPK_CASE(27);
    TOPK_CASE(28);
    TOPK_CASE(29);
    TOPK_CASE(30);
    TOPK_CASE(31);
    TOPK_CASE(32);
  }
#undef TOPK_CASE
}

void check_tensor(const Tensor& t, const Tensor& x, ScalarType dtype,
                  const char* name) {
  TORCH_CHECK(
      t.device() == x.device() && t.scalar_type() == dtype && t.is_contiguous(),
      name, " has incorrect device, dtype or layout");
}
void check_router_inputs(const Tensor& x, const Tensor& weight,
                         const Tensor& bias, const Tensor& mask, int64_t topk,
                         double routed_scaling_factor) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
                  x.scalar_type() == kBFloat16,
              "x must be contiguous GPU BF16 [M,H]");
  const auto* props = at::cuda::getDeviceProperties(x.get_device());
  const std::string arch = std::string(props->gcnArchName).substr(0, 6);
  TORCH_CHECK(arch == "gfx92a" || arch == "gfx928" || arch == "gfx936" || (arch == "gfx938" || arch == "gfx946"),
              "bf16_mega_gate_hcu requires gfx92a/gfx928/gfx936/gfx938/gfx946");
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(k > 0 && k % 256 == 0, "H must be positive and divisible by 256");
  TORCH_CHECK(weight.dim() == 2 && weight.size(1) == k, "weight must be [E,H]");
  const int64_t experts = weight.size(0);
  TORCH_CHECK(experts > 0 && experts <= 512 && experts % 4 == 0,
              "E must be in [4,512] and divisible by 4");
  TORCH_CHECK(topk > 0 && topk <= 32 && topk <= experts,
              "topk must be in [1,min(E,32)]");
  TORCH_CHECK(
      k <= INT_MAX / experts && m <= INT_MAX / k && m <= INT_MAX / experts,
      "tensor dimensions exceed INT32 indexing");
  check_tensor(weight, x, kBFloat16, "weight");
  if (bias.defined()) {
    check_tensor(bias, x, kFloat, "bias");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == experts, "bias must be [E]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(bias.data_ptr()) % 32 == 0,
                "bias must be 32-byte aligned");
  }
  if (mask.defined()) {
    check_tensor(mask, x, kBool, "mask");
    TORCH_CHECK(mask.dim() == 1 && mask.size(0) == m, "mask must be [M]");
  }
  TORCH_CHECK(std::isfinite(routed_scaling_factor),
              "routed_scaling_factor must be finite");
  for (const auto& t : {x, weight})
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "BF16 pointers must be 16-byte aligned");
}

Tensor get_stream_counters(const Tensor& x) {
  // H >= 256 and M * H <= INT_MAX bound every supported launch. Reserve the
  // full range once (2 MiB/stream) so later shapes cannot replace addresses
  // already referenced by captured graphs.
  constexpr int64_t kMaxTokenBlocks = (INT_MAX / 256 + 15) / 16;
  static std::mutex mutex;
  static std::unordered_map<c10::cuda::CUDAStream, Tensor> counters_by_stream;
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  std::lock_guard<std::mutex> lock(mutex);
  auto& counters = counters_by_stream[stream];
  if (!counters.defined()) {
    hipStreamCaptureStatus status;
    C10_CUDA_CHECK(hipStreamIsCapturing(stream, &status));
    TORCH_CHECK(
        status == hipStreamCaptureStatusNone,
        "warm up bf16_mega_gate_hcu on this stream before graph capture");
    counters = torch::zeros({kMaxTokenBlocks}, x.options().dtype(kInt));
  }
  // Calls/graphs sharing this capture stream must execute sequentially.
  return counters;
}

void run_router_out(const Tensor& x, const Tensor& weight, const Tensor& bias,
                    const Tensor& mask, Tensor logits, Tensor routes,
                    Tensor counters, Tensor weights, Tensor ids, int64_t topk,
                    bool renormalize, double routed_scaling_factor,
                    bool apply_scale, const Tensor& physical_map, bool round_logits_to_bf16) {
  const int64_t m = x.size(0), experts = weight.size(0), blocks = (m + 15) / 16;
  check_tensor(logits, x, kFloat, "logits");
  check_tensor(counters, x, kInt, "counters");
  check_tensor(weights, x, kFloat, "weights");
  check_tensor(ids, x, kLong, "ids");
  TORCH_CHECK(
      logits.dim() == 2 && logits.size(0) >= m && logits.size(1) == experts,
      "logits workspace is too small");
  TORCH_CHECK(counters.dim() == 1 && counters.numel() >= blocks,
              "counter workspace is too small");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == m &&
                  weights.size(1) == topk && ids.sizes() == weights.sizes(),
              "out must be FP32/INT64 [M,topk]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(logits.data_ptr()) % 32 == 0,
              "logits must be 32-byte aligned");
  TORCH_CHECK(!bias.defined() || routes.defined(),
              "routes workspace is required when bias is defined");
  std::vector<Tensor> outputs{logits, counters, weights, ids};
  if (routes.defined()) {
    check_tensor(routes, x, kFloat, "routes");
    TORCH_CHECK(
        routes.dim() == 2 && routes.size(0) >= m && routes.size(1) == experts,
        "routes workspace is too small");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(routes.data_ptr()) % 32 == 0,
                "routes must be 32-byte aligned");
    outputs.push_back(routes);
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    for (const auto& input : {x, weight, bias, mask, physical_map})
      if (input.defined()) assert_no_overlap(outputs[i], input);
    for (size_t j = i + 1; j < outputs.size(); ++j)
      assert_no_overlap(outputs[i], outputs[j]);
  }
  if (m == 0) return;
#define EXPERT_CASE(CAPACITY)                                                \
  case CAPACITY:                                                             \
    dispatch_topk<CAPACITY>(x, weight, bias, mask, logits, routes, counters, \
                            weights, ids, topk, renormalize,                 \
                            routed_scaling_factor, apply_scale, physical_map, round_logits_to_bf16);             \
    break
  switch ((experts + 127) / 128 * 128) {
    EXPERT_CASE(128);
    EXPERT_CASE(256);
    EXPERT_CASE(384);
    EXPERT_CASE(512);
  }
#undef EXPERT_CASE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

std::vector<Tensor> bf16_mega_gate_hcu_impl(
    const Tensor& x, const Tensor& weight,
    const torch::optional<Tensor>& optional_bias, int64_t topk,
    bool renormalize, double routed_scaling_factor, bool apply_scale,
    const torch::optional<std::vector<Tensor>>& out,
    const torch::optional<Tensor>& optional_mask,
    const torch::optional<Tensor>& optional_physical_map = c10::nullopt,
    bool round_logits_to_bf16 = false) {
  const Tensor bias = optional_bias.value_or(Tensor());
  const Tensor mask = optional_mask.value_or(Tensor());
  const Tensor physical_map = optional_physical_map.value_or(Tensor());
  if (physical_map.defined()) {
    check_tensor(physical_map, x, kLong, "physical_map");
    TORCH_CHECK(physical_map.dim()==1 && physical_map.numel()==weight.size(0), "physical_map must be INT64 [E]");
  }
  check_router_inputs(x, weight, bias, mask, topk, routed_scaling_factor);
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto m = x.size(0), experts = weight.size(0);
  TORCH_CHECK(!out.has_value() || out->size() == 2,
              "out must be (weights_fp32, ids_int64)");
  Tensor weights = out.has_value()
                       ? (*out)[0]
                       : torch::empty({m, topk}, x.options().dtype(kFloat));
  Tensor ids = out.has_value()
                   ? (*out)[1]
                   : torch::empty({m, topk}, x.options().dtype(kLong));
  // PyTorch's allocator manages scratch lifetime, including graph capture.
  // Materialize routes in parallel across producer CTAs when bias is present
  // so the single is_last CTA avoids serializing E*2 sqrtsoftplus evaluations.
  // Without bias, ranking stays on raw logits and only TOP_K winners activate.
  auto logits = torch::empty({m, experts}, x.options().dtype(kFloat));
  auto routes = bias.defined()
                    ? torch::empty({m, experts}, x.options().dtype(kFloat))
                    : Tensor();
  auto counters = m == 0 ? torch::empty({0}, x.options().dtype(kInt))
                         : get_stream_counters(x);
  run_router_out(x, weight, bias, mask, logits, routes, counters, weights, ids,
                 topk, renormalize, routed_scaling_factor, apply_scale,
                 physical_map, round_logits_to_bf16);
  return {weights, ids, logits};
}


std::tuple<Tensor, Tensor> bf16_mega_gate_hcu(
    const Tensor& x, const Tensor& weight, int64_t num_topk,
    bool use_shared_as_routed, int64_t num_shared_experts,
    double routed_scaling_factor, int64_t ep_rank,
    const std::string& scoring_func, const torch::optional<Tensor>& mask,
    const torch::optional<Tensor>& bias,
    const torch::optional<Tensor>& image_bias,
    const torch::optional<Tensor>& image_token_mask,
    const torch::optional<Tensor>& fix_routing_mask,
    const torch::optional<Tensor>& to_physical_map,
    const torch::optional<Tensor>& logical_count,
    const torch::optional<Tensor>& unmapped_topk_idx,
    const torch::optional<Tensor>& force_random,
    const torch::optional<std::tuple<Tensor, Tensor>>& out) {
  TORCH_CHECK(scoring_func == "sqrtsoftplus",
              "scoring_func must be sqrtsoftplus");
  TORCH_CHECK(ep_rank >= 0, "ep_rank must be nonnegative");
  TORCH_CHECK_NOT_IMPLEMENTED(
      !use_shared_as_routed,
      "HCU mega gate does not support shared-as-routed experts");
  TORCH_CHECK_NOT_IMPLEMENTED(!image_bias && !image_token_mask,
                              "HCU mega gate does not support image routing");
  TORCH_CHECK_NOT_IMPLEMENTED(
      !fix_routing_mask && !unmapped_topk_idx,
      "HCU mega gate does not support fixed/unmapped routing");
  TORCH_CHECK_NOT_IMPLEMENTED(
      !to_physical_map && !logical_count,
      "HCU mega gate does not support physical expert mapping");
  TORCH_CHECK_NOT_IMPLEMENTED(!force_random,
                              "HCU mega gate does not support random routing");
  // Like DeepGEMM, num_shared_experts is unused when use_shared_as_routed is
  // false.
  (void)num_shared_experts;
  torch::optional<std::vector<Tensor>> buffers;
  if (out) buffers = std::vector<Tensor>{std::get<1>(*out), std::get<0>(*out)};
  auto result =
      bf16_mega_gate_hcu_impl(x, weight, bias, num_topk, true,
                              routed_scaling_factor, true, buffers, mask);
  return {result[1], result[0]};
}

}  // namespace native
}  // namespace at
