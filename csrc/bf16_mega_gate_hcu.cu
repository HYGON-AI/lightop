// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#if defined(USE_ROCM)
#include "rocblas.h"
#include <hipblaslt/hipblaslt.h>
#endif

#include <cstring>
#include <mutex>
#include <unordered_map>

#include "moe_gate_utils.cuh"

namespace at {
namespace native {
namespace {

constexpr int64_t kMegaGateRocblasMinM = 257;
constexpr int64_t kMegaGateRocblasMinArea = 65537;  // > 512*128: keeps narrow-E small-M fused
constexpr int64_t kMegaGateHipblasLtMinM = 5120;    // MT256x256 saturates 64 CUs only above M=4096
constexpr int64_t kMegaGateBf16LtMinM = 128;

#include "bf16_mega_gate_mls.cuh"

// Four waves produce FP32 logits with the baseline K reduction order.
// The last producer CTA uses all resident waves, two tokens per wave, for Top-K.
template <int EXPERT_CAPACITY, int TOP_K, int HIDDEN = 0, bool PADDED = true,
          int TILE_M = 16, int TILE_N = 32, int THREADS = 256,
          bool USE_MLS = false>
__global__ __launch_bounds__(THREADS) void bf16_mega_gate_kernel(
    const BFloat16* __restrict__ x, const BFloat16* __restrict__ w,
    const float* __restrict__ bias, const bool* __restrict__ mask,
    float* __restrict__ logits,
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
#if defined(__gfx938__)
  // Wave-private tiles: X is 16x32 BF16 and W is 32x32 BF16.
  // One stage is faster than two for this small producer tile.
  __shared__ __align__(1024) short mls_tiles[USE_MLS ? 4 * 1536 : 1];
  if (USE_MLS && blockIdx.y * BM + BM <= m &&
      blockIdx.x * BN + BN <= experts) {
    if constexpr (USE_MLS) {
      if (wave < 4) {
        short* tile = mls_tiles + wave * 1536;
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
  __shared__ float4_t partial[2 * 64];
  __shared__ int is_last;
#pragma unroll
  for (int tile = 0; tile < NT; ++tile) {
#pragma unroll
    for (int active = 4; active > 1; active /= 2) {
      const int half = active / 2;
      if (wave >= half && wave < active)
        partial[(wave - half) * 64 + lane] = acc[tile];
      __syncthreads();
      if (wave < half) {
        const float4_t other = partial[wave * 64 + lane];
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
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int token = col_group + j * 4;
        const int expert = blockIdx.x * BN + tile * 16 + row;
        const int global_row = blockIdx.y * BM + token;
        if (token < BM && global_row < m && (!PADDED || expert < experts)) {
          const int index = global_row * experts + expert;
          logits[index] = acc[tile][j];
        }
      }
    }
  }

  // Every writer publishes its global stores before the CTA leader announces
  // completion. A barrier alone is insufficient for cross-CTA visibility.
  if (wave == 0) __threadfence();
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
#pragma unroll
  for (int token_offset = threadIdx.x / 32; token_offset < BM;
       token_offset += SUBWAVES) {
    const int token = blockIdx.y * BM + token_offset;
    moe_gate::topk_row_from_logits<EXPERT_CAPACITY, TOP_K, PADDED, float, false>(
        logits, nullptr, bias, mask, weights, ids, token, m, experts, TOP_K,
        renormalize, scale, apply_scale, physical_map);
  }
  // All consumers finish before the counter is reset. The next launch on this
  // stream starts after this entire kernel; concurrent users need distinct
  // workspace (including independent/concurrently replayed graphs).
  __syncthreads();
  if (threadIdx.x == 0)
    __hip_atomic_store(counters + blockIdx.y, 0, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_AGENT);
}

// Align only the template capacity. Scratch keeps the real [M,E] stride,
// and the producer grid covers ceil(E/BN) tiles, including a guarded tail.
template <int CAPACITY, int TOP_K>
void launch_router(const Tensor& x, const Tensor& w, const Tensor& bias,
                   const Tensor& mask, Tensor logits,
                   Tensor counters, Tensor weights, Tensor ids,
                   bool renormalize, float scale, bool apply_scale, const Tensor& physical_map, bool round_logits_to_bf16) {
  const int m = x.size(0), experts = w.size(0), hidden = x.size(1);
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
#define LAUNCH_ROUTER(H, PAD, TM, TN, THREADS, MLS)                                               \
  bf16_mega_gate_kernel<CAPACITY, TOP_K, H, PAD, TM, TN, THREADS, MLS> \
      <<<dim3((experts + TN - 1) / TN, (m + TM - 1) / TM), THREADS, 0, stream>>>( \
      x.data_ptr<BFloat16>(), w.data_ptr<BFloat16>(),                       \
      bias.defined() ? bias.data_ptr<float>() : nullptr,                    \
      mask.defined() ? mask.data_ptr<bool>() : nullptr,                     \
      logits.data_ptr<float>(),                                             \
      counters.data_ptr<int>(), weights.data_ptr<float>(),                  \
      ids.data_ptr<int64_t>(), physical_map.defined() ? physical_map.data_ptr<int64_t>() : nullptr, m, experts, hidden, renormalize, scale,      \
      apply_scale, round_logits_to_bf16)
  const auto* props = at::cuda::getDeviceProperties(x.get_device());
  const bool is_gfx938 = std::strncmp(props->gcnArchName, "gfx938", 6) == 0;
  if (is_gfx938) {
    // Keep the compile-time H=5120 / unpadded specialization for the hot 384/6
    // shape, and enable MLS for all other shapes via the guarded tail path.
    if constexpr (CAPACITY == 384 && TOP_K == 6) {
      if (experts == CAPACITY && hidden == 5120) {
        LAUNCH_ROUTER(5120, false, 16, 32, 256, true);
        return;
      }
    }
    LAUNCH_ROUTER(0, true, 16, 32, 256, true);
    return;
  }
  if constexpr (CAPACITY == 384 && TOP_K == 6) {
    if (experts == CAPACITY && hidden == 5120) {
      const bool is_gfx936 = std::strncmp(props->gcnArchName, "gfx936", 6) == 0;
      if (round_logits_to_bf16 && is_gfx936 && (m == 6 || m == 12)) {
        LAUNCH_ROUTER(5120, false, 4, 16, 256, false);
      } else if (round_logits_to_bf16 && is_gfx936 && (m == 18 || m == 24)) {
        LAUNCH_ROUTER(5120, false, 8, 16, 256, false);
      } else if (round_logits_to_bf16 && is_gfx936 && (m == 30 || m == 36 || m == 42 || m == 48)) {
        LAUNCH_ROUTER(5120, false, 16, 16, 512, false);
      } else {
        LAUNCH_ROUTER(5120, false, 16, 32, 512, false);
      }
      return;
    }
  }
  LAUNCH_ROUTER(0, true, 16, 32, 256, false);
#undef LAUNCH_ROUTER
}

template <int CAPACITY>
void dispatch_topk(const Tensor& x, const Tensor& w, const Tensor& bias,
                   const Tensor& mask, Tensor logits,
                   Tensor counters, Tensor weights, Tensor ids, int topk,
                   bool renormalize, float scale, bool apply_scale, const Tensor& physical_map, bool round_logits_to_bf16) {
#define TOPK_CASE(K)                                                           \
  case K:                                                                      \
    launch_router<CAPACITY, K>(x, w, bias, mask, logits, counters,             \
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
                    const Tensor& mask, Tensor logits,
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
  const std::vector<Tensor> outputs{logits, counters, weights, ids};
  for (size_t i = 0; i < outputs.size(); ++i) {
    for (const auto& input : {x, weight, bias, mask, physical_map})
      if (input.defined()) assert_no_overlap(outputs[i], input);
    for (size_t j = i + 1; j < outputs.size(); ++j)
      assert_no_overlap(outputs[i], outputs[j]);
  }
  if (m == 0) return;
#define EXPERT_CASE(CAPACITY)                                                \
  case CAPACITY:                                                             \
    dispatch_topk<CAPACITY>(x, weight, bias, mask, logits, counters,         \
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

template <int CAPACITY, int TOP_K_STATIC, typename InT, bool WRITE_FP32_LOGITS>
__global__ __launch_bounds__(256) void bf16_mega_gate_topk_kernel(
    const InT* __restrict__ logits_in,
    float* __restrict__ logits_fp32_out,
    const float* __restrict__ bias, const bool* __restrict__ mask,
    float* __restrict__ weights, int64_t* __restrict__ ids,
    const int64_t* __restrict__ physical_map, int m, int num_experts,
    int runtime_topk, bool renormalize, float scale, bool apply_scale) {
  constexpr int kTokensPerBlock = 256 / 32;
  const int row = blockIdx.x * kTokensPerBlock + threadIdx.x / 32;
  moe_gate::topk_row_from_logits<CAPACITY, TOP_K_STATIC, true, InT,
                                 WRITE_FP32_LOGITS>(
      logits_in, logits_fp32_out, bias, mask, weights, ids, row, m,
      num_experts, runtime_topk, renormalize, scale, apply_scale,
      physical_map);
}

template <int CAPACITY, typename InT, bool WRITE_FP32_LOGITS>
void launch_standalone_topk_k(
    const InT* logits_in, float* logits_fp32_out, const Tensor& bias,
    const Tensor& mask, Tensor weights, Tensor ids, const Tensor& physical_map,
    int m, int experts, int topk, bool renormalize, float scale,
    bool apply_scale, cudaStream_t stream) {
  const int grid = (m + 7) / 8;
  const float* bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;
  const bool* mask_ptr = mask.defined() ? mask.data_ptr<bool>() : nullptr;
  const int64_t* map_ptr =
      physical_map.defined() ? physical_map.data_ptr<int64_t>() : nullptr;
#define LAUNCH_TOPK(K_STATIC)                                                  \
  bf16_mega_gate_topk_kernel<CAPACITY, K_STATIC, InT, WRITE_FP32_LOGITS>      \
      <<<grid, 256, 0, stream>>>(                                              \
          logits_in, logits_fp32_out, bias_ptr, mask_ptr,                     \
          weights.data_ptr<float>(), ids.data_ptr<int64_t>(), map_ptr, m,      \
          experts, topk, renormalize, scale, apply_scale)
  switch (topk) {
    case 1: LAUNCH_TOPK(1); break;
    case 2: LAUNCH_TOPK(2); break;
    case 4: LAUNCH_TOPK(4); break;
    case 6: LAUNCH_TOPK(6); break;
    case 8: LAUNCH_TOPK(8); break;
    default: LAUNCH_TOPK(0); break;
  }
#undef LAUNCH_TOPK
}

template <typename InT, bool WRITE_FP32_LOGITS>
void launch_standalone_topk(
    const InT* logits_in, float* logits_fp32_out, const Tensor& bias,
    const Tensor& mask, Tensor weights, Tensor ids, const Tensor& physical_map,
    int m, int experts, int topk, bool renormalize, float scale,
    bool apply_scale, cudaStream_t stream) {
  switch ((experts + 127) / 128 * 128) {
    case 128:
      launch_standalone_topk_k<128, InT, WRITE_FP32_LOGITS>(
          logits_in, logits_fp32_out, bias, mask, weights, ids, physical_map,
          m, experts, topk, renormalize, scale, apply_scale, stream);
      break;
    case 256:
      launch_standalone_topk_k<256, InT, WRITE_FP32_LOGITS>(
          logits_in, logits_fp32_out, bias, mask, weights, ids, physical_map,
          m, experts, topk, renormalize, scale, apply_scale, stream);
      break;
    case 384:
      launch_standalone_topk_k<384, InT, WRITE_FP32_LOGITS>(
          logits_in, logits_fp32_out, bias, mask, weights, ids, physical_map,
          m, experts, topk, renormalize, scale, apply_scale, stream);
      break;
    case 512:
      launch_standalone_topk_k<512, InT, WRITE_FP32_LOGITS>(
          logits_in, logits_fp32_out, bias, mask, weights, ids, physical_map,
          m, experts, topk, renormalize, scale, apply_scale, stream);
      break;
    default:
      TORCH_CHECK(false, "unsupported expert count for standalone Top-K");
  }
}

#if defined(USE_ROCM)
bool run_rocblas_bf16_gemm(const Tensor& x, const Tensor& weight, void* out,
                           bool output_bf16) {
  const int m = static_cast<int>(x.size(0));
  const int experts = static_cast<int>(weight.size(0));
  const int hidden = static_cast<int>(x.size(1));
  // Reuse ATen's stream-bound BLAS handle: zero mutex contention, zero static
  // teardown ordering risk, and zero extra device memory allocation.
  rocblas_handle handle =
      reinterpret_cast<rocblas_handle>(at::cuda::getCurrentCUDABlasHandle());
  if (handle == nullptr) return false;
  const float alpha = 1.0f, beta = 0.0f;
  const rocblas_datatype out_type =
      output_bf16 ? rocblas_datatype_bf16_r : rocblas_datatype_f32_r;
  const rocblas_status status = rocblas_gemm_ex(
      handle, rocblas_operation_transpose, rocblas_operation_none, experts, m,
      hidden, &alpha, weight.data_ptr(), rocblas_datatype_bf16_r, hidden,
      x.data_ptr(), rocblas_datatype_bf16_r, hidden, &beta, out, out_type,
      experts, out, out_type, experts, rocblas_datatype_f32_r,
      rocblas_gemm_algo_standard, 0, 0);
  return status == rocblas_status_success;
}

struct MegaGateLtKey {
  int device, m, experts, hidden;
  bool output_bf16;
  bool operator==(const MegaGateLtKey& other) const {
    return device == other.device && m == other.m && experts == other.experts &&
           hidden == other.hidden && output_bf16 == other.output_bf16;
  }
};

struct MegaGateLtKeyHash {
  size_t operator()(const MegaGateLtKey& key) const {
    size_t value = std::hash<int>{}(key.device);
    value ^= std::hash<int>{}(key.m) + 0x9e3779b9 + (value << 6) + (value >> 2);
    value ^= std::hash<int>{}(key.experts) + 0x9e3779b9 + (value << 6) + (value >> 2);
    value ^= std::hash<int>{}(key.hidden) + 0x9e3779b9 + (value << 6) + (value >> 2);
    value ^= std::hash<int>{}(key.output_bf16) + 0x9e3779b9 + (value << 6) + (value >> 2);
    return value;
  }
};

struct MegaGateLtAlgo {
  hipblasLtMatmulAlgo_t algo{};
  size_t workspace_size = 0;
  bool valid = false;
};

bool run_hipblaslt_bf16_gemm(const Tensor& x, const Tensor& weight, void* out,
                             bool output_bf16, cudaStream_t stream) {
  const int device = x.get_device();
  const int m = static_cast<int>(x.size(0));
  const int experts = static_cast<int>(weight.size(0));
  const int hidden = static_cast<int>(x.size(1));
  const MegaGateLtKey key{device, m, experts, hidden, output_bf16};
  hipblasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  if (handle == nullptr) return false;
  void* ws = at::cuda::getCUDABlasLtWorkspace();
  const size_t max_workspace = at::cuda::getCUDABlasLtWorkspaceSize();
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t mat_a = nullptr, mat_b = nullptr, mat_d = nullptr;
  hipblasLtMatmulPreference_t preference = nullptr;
  const hipDataType output_type = output_bf16 ? HIP_R_16BF : HIP_R_32F;
  auto cleanup = [&]() {
    if (preference) hipblasLtMatmulPreferenceDestroy(preference);
    if (mat_a) hipblasLtMatrixLayoutDestroy(mat_a);
    if (mat_b) hipblasLtMatrixLayoutDestroy(mat_b);
    if (mat_d) hipblasLtMatrixLayoutDestroy(mat_d);
    if (desc) hipblasLtMatmulDescDestroy(desc);
  };
  if (hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
      HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&mat_a, HIP_R_16BF, hidden, experts, hidden) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&mat_b, HIP_R_16BF, hidden, m, hidden) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&mat_d, output_type, experts, m, experts) !=
          HIPBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  hipblasOperation_t trans_a = HIPBLAS_OP_T;
  hipblasOperation_t trans_b = HIPBLAS_OP_N;
  if (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                      &trans_a, sizeof(trans_a)) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                      &trans_b, sizeof(trans_b)) != HIPBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  MegaGateLtAlgo entry;
  {
    static std::mutex cache_mutex;
    static std::unordered_map<MegaGateLtKey, MegaGateLtAlgo, MegaGateLtKeyHash> cache;
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
      entry = it->second;
    } else {
      hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(stream, &capture_status) != hipSuccess ||
          capture_status != hipStreamCaptureStatusNone) {
        cleanup();
        return false;
      }
      if (hipblasLtMatmulPreferenceCreate(&preference) != HIPBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
      }
      if (hipblasLtMatmulPreferenceSetAttribute(
              preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
              &max_workspace, sizeof(max_workspace)) != HIPBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
      }
      hipblasLtMatmulHeuristicResult_t result{};
      int returned = 0;
      const auto status = hipblasLtMatmulAlgoGetHeuristic(
          handle, desc, mat_a, mat_b, mat_d, mat_d, preference, 1, &result,
          &returned);
      if (status != HIPBLAS_STATUS_SUCCESS || returned <= 0 ||
          result.workspaceSize > max_workspace) {
        cleanup();
        return false;
      }
      entry.algo = result.algo;
      entry.workspace_size = result.workspaceSize;
      entry.valid = true;
      cache.emplace(key, entry);
    }
  }
  if (!entry.valid) {
    cleanup();
    return false;
  }
  const float alpha = 1.0f, beta = 0.0f;
  const auto status = hipblasLtMatmul(
      handle, desc, &alpha, weight.data_ptr(), mat_a, x.data_ptr(), mat_b,
      &beta, out, mat_d, out, mat_d, &entry.algo,
      entry.workspace_size > 0 ? ws : nullptr, entry.workspace_size, stream);
  cleanup();
  return status == HIPBLAS_STATUS_SUCCESS;
}
#endif
}  // namespace

std::vector<Tensor> bf16_mega_gate_hcu_impl(
    const Tensor& x, const Tensor& weight,
    const torch::optional<Tensor>& optional_bias, int64_t topk,
    bool renormalize, double routed_scaling_factor, bool apply_scale,
    const torch::optional<std::vector<Tensor>>& out,
    const torch::optional<Tensor>& optional_mask, const torch::optional<Tensor>& optional_physical_map = c10::nullopt, bool round_logits_to_bf16 = false, bool return_logits = true) {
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
  check_tensor(weights, x, kFloat, "weights");
  check_tensor(ids, x, kLong, "ids");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == m &&
                  weights.size(1) == topk && ids.sizes() == weights.sizes(),
              "out must be FP32/INT64 [M,topk]");
  const std::vector<Tensor> outputs{weights, ids};
  for (size_t i = 0; i < outputs.size(); ++i) {
    for (const auto& input : {x, weight, bias, mask, physical_map})
      if (input.defined()) assert_no_overlap(outputs[i], input);
    for (size_t j = i + 1; j < outputs.size(); ++j)
      assert_no_overlap(outputs[i], outputs[j]);
  }
  if (m == 0) {
    Tensor empty_logits = return_logits
        ? torch::empty({0, experts}, x.options().dtype(kFloat))
        : Tensor();
    return {weights, ids, empty_logits};
  }
  const auto* props = at::cuda::getDeviceProperties(x.get_device());
  const bool is_gfx938_or_946 =
      std::strncmp(props->gcnArchName, "gfx938", 6) == 0 ||
      std::strncmp(props->gcnArchName, "gfx946", 6) == 0;
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

#if defined(USE_ROCM)
  if (is_gfx938_or_946 && round_logits_to_bf16 && m >= kMegaGateBf16LtMinM) {
    auto logits_bf16 = torch::empty({m, experts}, x.options().dtype(kBFloat16));
    const bool used_lt = run_hipblaslt_bf16_gemm(
        x, weight, logits_bf16.data_ptr(), true, stream);
    const bool used_rocblas =
        !used_lt && run_rocblas_bf16_gemm(
                         x, weight, logits_bf16.data_ptr(), true);
    if (used_lt || used_rocblas) {
      Tensor logits_fp32 = return_logits
          ? torch::empty({m, experts}, x.options().dtype(kFloat))
          : Tensor();
      if (return_logits) {
        launch_standalone_topk<BFloat16, true>(
            logits_bf16.data_ptr<BFloat16>(), logits_fp32.data_ptr<float>(),
            bias, mask, weights, ids, physical_map, static_cast<int>(m),
            static_cast<int>(experts), static_cast<int>(topk), renormalize,
            static_cast<float>(routed_scaling_factor), apply_scale, stream);
      } else {
        launch_standalone_topk<BFloat16, false>(
            logits_bf16.data_ptr<BFloat16>(), nullptr, bias, mask, weights, ids,
            physical_map, static_cast<int>(m), static_cast<int>(experts),
            static_cast<int>(topk), renormalize,
            static_cast<float>(routed_scaling_factor), apply_scale, stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return {weights, ids, logits_fp32};
    }
  }

  if (is_gfx938_or_946 && !round_logits_to_bf16 &&
      m >= kMegaGateRocblasMinM && m * experts >= kMegaGateRocblasMinArea) {
    auto logits = torch::empty({m, experts}, x.options().dtype(kFloat));
    bool used_lt = false;
    if (m >= kMegaGateHipblasLtMinM)
      used_lt = run_hipblaslt_bf16_gemm(x, weight, logits.data_ptr(), false, stream);
    const bool used_rocblas =
        used_lt || run_rocblas_bf16_gemm(x, weight, logits.data_ptr(), false);
    if (used_rocblas) {
      launch_standalone_topk<float, false>(
          logits.data_ptr<float>(), nullptr, bias, mask, weights, ids,
          physical_map, static_cast<int>(m), static_cast<int>(experts),
          static_cast<int>(topk), renormalize,
          static_cast<float>(routed_scaling_factor), apply_scale, stream);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return {weights, ids, return_logits ? logits : Tensor()};
    }
  }
#endif

  // Regime 0 keeps the fused path for small M and architectures without the
  // BLAS backend. The logits allocation is still needed internally by the
  // consumer CTA, but callers can request an undefined return value.
  auto logits = torch::empty({m, experts}, x.options().dtype(kFloat));
  auto counters = get_stream_counters(x);
  run_router_out(x, weight, bias, mask, logits, counters, weights, ids, topk,
                 renormalize, routed_scaling_factor, apply_scale, physical_map,
                 round_logits_to_bf16);
  return {weights, ids, return_logits ? logits : Tensor()};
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
                              routed_scaling_factor, true, buffers, mask,
                              c10::nullopt, false, false);
  return {result[1], result[0]};
}

}  // namespace native
}  // namespace at
