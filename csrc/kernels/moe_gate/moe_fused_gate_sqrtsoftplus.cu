// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cfloat>
#include <cstdint>
#include <limits>
#include <vector>
#include <type_traits>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#ifdef USE_ROCM
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <rocprim/warp/warp_sort.hpp>
#endif

#if defined(__gfx938__)
constexpr float LOG2_E_VAL = 1.44269504089f;
__device__ inline float exp_func(float x) {
  return __builtin_amdgcn_exp2f(x * LOG2_E_VAL);
}
#else
__device__ inline float exp_func(float x) {
  return __expf(x);
}
#endif

namespace at {
namespace native {

#ifndef USE_ROCM
#define LIGHTOP_SHFL_XOR_WIDTH(var, lane_mask, width) \
  __shfl_xor_sync(uint32_t(-1), var, lane_mask, width)
#define LIGHTOP_SHFL_BCAST_WIDTH(var, src_lane, width) \
  __shfl_sync(uint32_t(-1), var, src_lane, width)
#else
#define LIGHTOP_SHFL_XOR_WIDTH(var, lane_mask, width) \
  __shfl_xor(var, lane_mask, width)
#define LIGHTOP_SHFL_BCAST_WIDTH(var, src_lane, width) \
  __shfl(var, src_lane, width)
#endif

static constexpr int WARP_SIZE = 64;
static constexpr int MAX_TOPK = 16;

template <typename T, int N, int Alignment = sizeof(T) * N>
class alignas(Alignment) AlignedArray {
  T data[N];

 public:
  __device__ T& operator[](int index) { return data[index]; }
  __device__ const T& operator[](int index) const { return data[index]; }
};

template <int VPT_, int NUM_EXPERTS_, int THREADS_PER_ROW_,
          int ROWS_PER_WARP_, int ROWS_PER_CTA_, int WARPS_PER_CTA_>
struct KernelParams {
  static constexpr int VPT = VPT_;
  static constexpr int NUM_EXPERTS = NUM_EXPERTS_;
  static constexpr int THREADS_PER_ROW = THREADS_PER_ROW_;
  static constexpr int ROWS_PER_WARP = ROWS_PER_WARP_;
  static constexpr int ROWS_PER_CTA = ROWS_PER_CTA_;
  static constexpr int WARPS_PER_CTA = WARPS_PER_CTA_;
};

__device__ __forceinline__ float sqrtsoftplus_score(float x) {
  return sqrtf(log1pf(exp_func(x)));
}

__device__ __forceinline__ float sqrtsoftplus_score_v41(float x) {
  const float softplus = x > 20.0f ? x : log1pf(exp_func(x));
  return sqrtf(softplus);
}

template <int VPT_LOCAL, int NUM_EXPERTS, int TOPK, bool V41,
          typename Params, typename IndexT, typename CountT>
__global__ void moe_fused_gate_sqrtsoftplus_kernel_group1(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    IndexT* __restrict__ indices,
    const CountT* __restrict__ num_token_non_padded,
    int64_t num_rows,
    int64_t bias_row_stride,
    int64_t num_fused_shared_experts,
    bool renormalize,
    float routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output,
    int64_t padding_id) {
  constexpr float NEG_INF = -FLT_MAX;
  static_assert(NUM_EXPERTS % VPT_LOCAL == 0,
                "NUM_EXPERTS must be divisible by VPT_LOCAL");
  constexpr int EFFECTIVE_THREADS = NUM_EXPERTS / VPT_LOCAL;
  static_assert(EFFECTIVE_THREADS <= Params::THREADS_PER_ROW,
                "THREADS_PER_ROW does not cover all experts");
  static_assert(Params::THREADS_PER_ROW <= WARP_SIZE,
                "one token must fit in a single wave");

  const int tidx = threadIdx.x;
  const int group_row = tidx / Params::THREADS_PER_ROW;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * Params::ROWS_PER_CTA + group_row;
  if (row >= num_rows) return;

  const int lane = tidx % Params::THREADS_PER_ROW;
  const int start_col = lane * VPT_LOCAL;
  const int topk_routed = TOPK - static_cast<int>(num_fused_shared_experts);

  float choice_scores[VPT_LOCAL];
  float route_scores[VPT_LOCAL];
  bool remaining[VPT_LOCAL];

  if (lane < EFFECTIVE_THREADS) {
    using Vec = AlignedArray<float, VPT_LOCAL>;
    const float* row_input = input + row * NUM_EXPERTS + start_col;
    const float* row_bias = bias + row * bias_row_stride + start_col;
    Vec input_vec = *reinterpret_cast<const Vec*>(row_input);
    Vec bias_vec = *reinterpret_cast<const Vec*>(row_bias);

#pragma unroll
    for (int i = 0; i < VPT_LOCAL; ++i) {
      const float score = V41 ? sqrtsoftplus_score_v41(input_vec[i])
                              : sqrtsoftplus_score(input_vec[i]);
      route_scores[i] = score;
      choice_scores[i] = score + bias_vec[i];
      if (V41 && choice_scores[i] != choice_scores[i]) {
        choice_scores[i] = std::numeric_limits<float>::infinity();
      }
      remaining[i] = true;
    }
  } else {
#pragma unroll
    for (int i = 0; i < VPT_LOCAL; ++i) {
      route_scores[i] = 0.0f;
      choice_scores[i] = NEG_INF;
      remaining[i] = false;
    }
  }

  float stored_weight = 0.0f;
  int stored_expert = 0;
  float routed_sum = 0.0f;

  for (int k = 0; k < TOPK; ++k) {
    if (k >= topk_routed) break;

    float local_max =
        V41 ? -std::numeric_limits<float>::infinity() : NEG_INF;
    int local_expert =
        V41 ? NUM_EXPERTS + 1
            : ((lane < EFFECTIVE_THREADS) ? start_col : 0);

#pragma unroll
    for (int i = 0; i < VPT_LOCAL; ++i) {
      const int expert = start_col + i;
      if ((!V41 || remaining[i]) &&
          (choice_scores[i] > local_max ||
           (V41 && choice_scores[i] == local_max &&
            expert < local_expert))) {
        local_max = choice_scores[i];
        local_expert = expert;
      }
    }

    float best_val = local_max;
    int best_expert = local_expert;
#pragma unroll
    for (int mask = Params::THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      const float other_val =
          LIGHTOP_SHFL_XOR_WIDTH(best_val, mask, Params::THREADS_PER_ROW);
      const int other_expert =
          LIGHTOP_SHFL_XOR_WIDTH(best_expert, mask, Params::THREADS_PER_ROW);
      if (other_val > best_val ||
          (V41 && other_val == best_val && other_expert < best_expert)) {
        best_val = other_val;
        best_expert = other_expert;
      }
    }

    const int winner_lane = best_expert / VPT_LOCAL;
    const int winner_offset = best_expert % VPT_LOCAL;
    float winner_route_score = 0.0f;
    if (lane == winner_lane) {
      choice_scores[winner_offset] = NEG_INF;
      remaining[winner_offset] = false;
      winner_route_score = route_scores[winner_offset];
    }

    const float selected_weight = LIGHTOP_SHFL_BCAST_WIDTH(
        winner_route_score, winner_lane, Params::THREADS_PER_ROW);

    routed_sum += selected_weight;
    if (lane == k) {
      stored_weight = selected_weight;
      stored_expert = best_expert;
    }
  }

  if (num_fused_shared_experts > 0 && lane >= topk_routed && lane < TOPK) {
    const int shared_offset = lane - topk_routed;
    stored_weight = routed_sum / routed_scaling_factor;
    stored_expert = NUM_EXPERTS + shared_offset;
  }

  if (lane < TOPK) {
    const int64_t out_idx = row * TOPK + lane;
    const float norm = (renormalize && routed_sum > 0.0f) ? routed_sum : 1.0f;
    const float scale =
        apply_routed_scaling_factor_on_output ? routed_scaling_factor : 1.0f;
    // Preserve the routing work for padded rows. Mask at the final stores,
    // keeping the existing active/empty-rank scheduling as close as possible.
    bool padded = false;
    if constexpr (std::is_same<IndexT, int64_t>::value) {
      padded = num_token_non_padded != nullptr && row >= *num_token_non_padded;
    }
    output[out_idx] = padded ? 0.0f : stored_weight / norm * scale;
    indices[out_idx] = padded ? padding_id : stored_expert;
  }
}

#define LAUNCH_SQRTSOFTPLUS_GATE(                                                 \
    TOPK_VAL, NUM_EXPERTS_VAL, THREADS_PER_ROW_VAL, VPT_VAL, N_WARP_VAL, V41_VAL) \
  do {                                                                              \
    constexpr int TOPK_C = TOPK_VAL;                                                \
    constexpr int NUM_EXPERTS_C = NUM_EXPERTS_VAL;                                  \
    constexpr int THREADS_PER_ROW_C = THREADS_PER_ROW_VAL;                          \
    constexpr int VPT_C = VPT_VAL;                                                  \
    constexpr int N_WARP_C = N_WARP_VAL;                                            \
    constexpr int ROWS_PER_WARP_C = WARP_SIZE / THREADS_PER_ROW_C;                  \
    constexpr int ROWS_PER_CTA_C = N_WARP_C * ROWS_PER_WARP_C;                      \
    dim3 block_dim(WARP_SIZE * N_WARP_C);                                           \
    int64_t grid = (num_rows + ROWS_PER_CTA_C - 1) / ROWS_PER_CTA_C;                \
    using ParamsT = KernelParams<VPT_C, NUM_EXPERTS_C, THREADS_PER_ROW_C,           \
                                 ROWS_PER_WARP_C, ROWS_PER_CTA_C, N_WARP_C>;        \
    moe_fused_gate_sqrtsoftplus_kernel_group1<VPT_C, NUM_EXPERTS_C, TOPK_C,         \
                                              V41_VAL, ParamsT, IndexT, CountT>                     \
        <<<grid, block_dim, 0, stream>>>(                                           \
            input.data_ptr<float>(), bias.data_ptr<float>(),                        \
            output.data_ptr<float>(), indices.data_ptr<IndexT>(), num_token_non_padded_ptr, num_rows,        \
            bias_row_stride, num_fused_shared_experts, renormalize,                  \
            static_cast<float>(routed_scaling_factor),                              \
            apply_routed_scaling_factor_on_output, padding_id);                     \
    dispatched = true;                                                              \
  } while (0)

#define DISPATCH_TOPK(TOPK_VAL)                                                     \
  case TOPK_VAL:                                                                    \
    if (num_experts == 256 && num_rows < 512) {                                     \
      LAUNCH_SQRTSOFTPLUS_GATE(TOPK_VAL, 256, 64, 4, 1, V41);                       \
    } else if (num_experts == 256) {                                                \
      LAUNCH_SQRTSOFTPLUS_GATE(TOPK_VAL, 256, 32, 8, 2, V41);                       \
    } else if (num_rows < 512) {                                                    \
      /* Match the tuned 384-expert group-1 layout in moe_fused_gate.cu:            \
       * one token per wave, eight contiguous FP32 values per active lane. */       \
      LAUNCH_SQRTSOFTPLUS_GATE(TOPK_VAL, 384, 64, 8, 1, V41);                       \
    } else {                                                                        \
      LAUNCH_SQRTSOFTPLUS_GATE(TOPK_VAL, 384, 64, 8, 2, V41);                       \
    }                                                                               \
    break

template <bool V41, typename IndexT = int32_t, typename CountT = int32_t>
std::vector<torch::Tensor> moe_fused_gate_sqrtsoftplus_impl(
    torch::Tensor& input,
    torch::Tensor& bias,
    int64_t topk,
    int64_t num_fused_shared_experts,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output,
    torch::optional<torch::Tensor> num_token_non_padded = torch::nullopt,
    int64_t padding_id = 0) {
  TORCH_CHECK(input.dim() == 2, "input must be 2D");
  TORCH_CHECK(bias.dim() == 1 || bias.dim() == 2,
              "bias must be 1D [num_experts] or 2D [num_rows, num_experts]");
  TORCH_CHECK(input.is_cuda(), "input must be on CUDA/ROCm device");
  TORCH_CHECK(bias.is_cuda(), "bias must be on CUDA/ROCm device");
  TORCH_CHECK(input.device() == bias.device(),
              "input and bias must be on the same device");
  const char* op_name = V41 ? "moe_fused_gate_sqrtsoftplus_v41_hcu"
                             : "moe_fused_gate_sqrtsoftplus";
  TORCH_CHECK(input.scalar_type() == at::kFloat,
              op_name, " only supports float32 input");
  TORCH_CHECK(bias.scalar_type() == at::kFloat,
              op_name, " only supports float32 bias");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
  const int64_t num_experts = input.size(1);
  const int64_t num_experts_bias = bias.size(bias.dim() - 1);
  TORCH_CHECK(num_experts == num_experts_bias,
              "input and bias must have the same num_experts");
  TORCH_CHECK(num_experts == 256 || num_experts == 384,
              op_name, " supports 256 or 384 experts, got ", num_experts);
  TORCH_CHECK(topk > 0 && topk <= MAX_TOPK,
              "topk must be in [1, ", MAX_TOPK, "], got ", topk);
  TORCH_CHECK(num_fused_shared_experts >= 0 &&
                  num_fused_shared_experts < topk,
              "num_fused_shared_experts must be >= 0 and < topk");
  TORCH_CHECK(routed_scaling_factor > 0.0,
              "routed_scaling_factor must be positive");

  const CountT* num_token_non_padded_ptr = nullptr;
  if (num_token_non_padded.has_value()) {
    const auto& count = num_token_non_padded.value();
    TORCH_CHECK(count.device() == input.device(),
                "num_token_non_padded must be on the input device");
    TORCH_CHECK(count.is_contiguous() && count.numel() == 1,
                "num_token_non_padded must be contiguous with one element");
    TORCH_CHECK(count.scalar_type() == c10::CppTypeToScalarType<CountT>::value,
                "num_token_non_padded must be int32 or int64");
    num_token_non_padded_ptr = count.data_ptr<CountT>();
  }
  const int64_t num_rows = input.size(0);
  int64_t bias_row_stride;
  if (bias.dim() == 1) {
    bias_row_stride = 0;  // single bias broadcast to every token
  } else {
    TORCH_CHECK(bias.size(0) == num_rows,
                "2D bias must have num_rows rows to match input");
    bias_row_stride = num_experts;  // per-token bias
  }
  auto output = torch::empty({num_rows, topk},
                             torch::TensorOptions()
                                 .dtype(torch::kFloat32)
                                 .device(input.device()));
  torch::Tensor indices = torch::empty({num_rows, topk},
                              torch::TensorOptions()
                                  .dtype(c10::CppTypeToScalarType<IndexT>::value)
                                  .device(input.device()));
  if (num_rows == 0) return {output, indices};

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  bool dispatched = false;
  switch (topk) {
    DISPATCH_TOPK(1);
    DISPATCH_TOPK(2);
    DISPATCH_TOPK(3);
    DISPATCH_TOPK(4);
    DISPATCH_TOPK(5);
    DISPATCH_TOPK(6);
    DISPATCH_TOPK(7);
    DISPATCH_TOPK(8);
    DISPATCH_TOPK(9);
    DISPATCH_TOPK(10);
    DISPATCH_TOPK(11);
    DISPATCH_TOPK(12);
    DISPATCH_TOPK(13);
    DISPATCH_TOPK(14);
    DISPATCH_TOPK(15);
    DISPATCH_TOPK(16);
    default:
      break;
  }
  TORCH_CHECK(dispatched, "failed to dispatch ", op_name);
  return {output, indices};
}

std::vector<torch::Tensor> moe_fused_gate_sqrtsoftplus(
    torch::Tensor& input,
    torch::Tensor& bias,
    int64_t topk,
    int64_t num_fused_shared_experts,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output) {
  return moe_fused_gate_sqrtsoftplus_impl<false>(
      input, bias, topk, num_fused_shared_experts, renormalize,
      routed_scaling_factor, apply_routed_scaling_factor_on_output);
}

std::vector<torch::Tensor> moe_fused_gate_sqrtsoftplus_v41_hcu(
    torch::Tensor& input,
    torch::Tensor& bias,
    int64_t topk,
    int64_t num_fused_shared_experts,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output) {
  return moe_fused_gate_sqrtsoftplus_impl<true>(
      input, bias, topk, num_fused_shared_experts, renormalize,
      routed_scaling_factor, apply_routed_scaling_factor_on_output);
}

#ifdef USE_ROCM
static std::vector<torch::Tensor> route_sqrtsoftplus_512(
    torch::Tensor& input, torch::Tensor& bias, bool renormalize, double scaling_factor,
    bool apply_scale, torch::optional<torch::Tensor> valid, bool int32_ids,
    torch::optional<torch::Tensor> logical_to_physical_map = torch::nullopt,
    int64_t padding_id = 0);
#endif

std::vector<torch::Tensor> moe_fused_gate_sqrtsoftplus_v41_hcu_fused(
    torch::Tensor& input,
    torch::Tensor& bias,
    int64_t topk,
    int64_t num_fused_shared_experts,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output,
    torch::optional<torch::Tensor> num_token_non_padded,
    bool int32_ids,
    torch::optional<torch::Tensor> logical_to_physical_map,
    int64_t padding_id) {
#ifdef USE_ROCM
  if (input.dim() == 2 && input.size(1) == 512) {
    TORCH_CHECK(topk == 6 && num_fused_shared_experts == 0,
                "512-expert routing supports topk=6 with no fused shared experts");
    return route_sqrtsoftplus_512(input, bias, renormalize, routed_scaling_factor,
                                 apply_routed_scaling_factor_on_output, num_token_non_padded,
                                 int32_ids, logical_to_physical_map, padding_id);
  }
#endif
  TORCH_CHECK(!int32_ids, "int32_ids is supported only for 512-expert routing");
  if (num_token_non_padded.has_value() &&
      num_token_non_padded.value().scalar_type() == at::kLong) {
    return moe_fused_gate_sqrtsoftplus_impl<true, int64_t, int64_t>(
        input, bias, topk, num_fused_shared_experts, renormalize,
        routed_scaling_factor, apply_routed_scaling_factor_on_output,
        num_token_non_padded);
  }
  return moe_fused_gate_sqrtsoftplus_impl<true, int64_t, int32_t>(
      input, bias, topk, num_fused_shared_experts, renormalize,
      routed_scaling_factor, apply_routed_scaling_factor_on_output,
      num_token_non_padded);
}

// DeepEP consumes -1 for invalid expert IDs; the legacy fused API keeps 0.
std::vector<torch::Tensor> moe_fused_gate_sqrtsoftplus_v41_hcu_deepep(
    torch::Tensor& input,
    torch::Tensor& bias,
    int64_t topk,
    int64_t num_fused_shared_experts,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output,
    torch::optional<torch::Tensor> num_token_non_padded) {
  if (num_token_non_padded.has_value() &&
      num_token_non_padded.value().scalar_type() == at::kLong) {
    return moe_fused_gate_sqrtsoftplus_impl<true, int64_t, int64_t>(
        input, bias, topk, num_fused_shared_experts, renormalize,
        routed_scaling_factor, apply_routed_scaling_factor_on_output,
        num_token_non_padded, /*padding_id=*/-1);
  }
  return moe_fused_gate_sqrtsoftplus_impl<true, int64_t, int32_t>(
      input, bias, topk, num_fused_shared_experts, renormalize,
      routed_scaling_factor, apply_routed_scaling_factor_on_output,
      num_token_non_padded, /*padding_id=*/-1);
}

#undef DISPATCH_TOPK
#undef LAUNCH_SQRTSOFTPLUS_GATE
#undef LIGHTOP_SHFL_XOR_WIDTH
#undef LIGHTOP_SHFL_BCAST_WIDTH

// Score experts with exact sqrt(softplus(logit)). Bias only changes their order.
// The split ln(2) and the two partial sums reproduce its FP32 Triton results.
#if defined(USE_ROCM)
namespace {
__device__ __forceinline__ float sqrtsoftplus_exact_score(float x) {
  const float t = -fabsf(x) * 0x1.715476p+0f;
  const bool tiny = t < -126.0f;
  const float z = __builtin_amdgcn_exp2f(t + (tiny ? 64.0f : 0.0f))
                  * (tiny ? 0x1p-64f : 1.0f);
  const float u = 1.0f + z;
  const float log2_u = __builtin_amdgcn_logf(u);
  constexpr float ln2_hi = 0x1.62e42ep-1f, ln2_lo = 0x1.efa39ep-25f;
  const float prod = ln2_hi * log2_u;
  const float residual = fmaf(log2_u, ln2_hi, -prod);
  const float ln_u = fmaf(log2_u, ln2_hi, fmaf(log2_u, ln2_lo, residual));
  const float correction = u == 1.0f ? z : (z * ln_u) / (u - 1.0f);
  return __builtin_amdgcn_sqrtf(fmaxf(x, 0.0f) + correction);
}

template <typename InT, typename Count, typename Id, typename MapT>
__global__ __launch_bounds__(512) void moe_fused_gate_sqrtsoftplus_512_top6_kernel(
    const InT* input, const float* bias, float* weights, Id* ids,
    const Count* valid, const MapT* l2p_map, int64_t padding_id,
    bool normalize, float scale) {
  const int expert = threadIdx.x;
  const int row = blockIdx.x;
  const int lane = expert % 64;
  const int wave = expert / 64;
  if (valid && row >= *valid) {
    if (expert < 6) {
      weights[row * 6 + expert] = 0.0f;
      ids[row * 6 + expert] = static_cast<Id>(padding_id);
    }
    return;
  }
  const float x_val = static_cast<float>(input[row * 512 + expert]);
  const float score = sqrtsoftplus_exact_score(x_val);
  float choice = score + bias[expert];
  if (choice != choice) choice = -1e30f;
  if (choice == 0.0f) choice = 0.0f;  // Both signs of zero tie on the lower ID.
  const unsigned bits = __float_as_uint(choice);
  const unsigned ordered = bits ^ (static_cast<int>(bits) < 0 ? 0xffffffffu : 0x80000000u);
  using Key = unsigned long long;
  using Sort = rocprim::warp_sort<Key, 64>;
  Key key = (static_cast<Key>(ordered) << 9) | static_cast<Key>(511 - expert);
  __shared__ float original_score[512];
  __shared__ Key candidates[48];
  original_score[expert] = score;
  Sort().sort(key, rocprim::greater<Key>());
  if (lane < 6) candidates[wave * 6 + lane] = key;
  __syncthreads();
  if (wave != 0) return;
  key = lane < 48 ? candidates[lane] : 0;
  Sort().sort(key, rocprim::greater<Key>());
  const int winner = 511 - static_cast<int>(key & 511);
  const float w = lane < 6 ? original_score[winner] : 0.0f;
  const float w0 = __shfl(w, 0, 64), w1 = __shfl(w, 1, 64), w2 = __shfl(w, 2, 64);
  const float w3 = __shfl(w, 3, 64), w4 = __shfl(w, 4, 64), w5 = __shfl(w, 5, 64);
  if (lane < 6) {
    const float sum = (((w0 + w1) + w2) + w3) + (w4 + w5);
    weights[row * 6 + lane] = w / (normalize && sum > 0.0f ? sum : 1.0f) * scale;
    ids[row * 6 + lane] = l2p_map ? static_cast<Id>(l2p_map[winner]) : static_cast<Id>(winner);
  }
}
}  // namespace

static std::vector<torch::Tensor> route_sqrtsoftplus_512(
    torch::Tensor& input, torch::Tensor& bias, bool renormalize,
    double routed_scaling_factor, bool apply_scale, torch::optional<torch::Tensor> valid,
    bool int32_ids, torch::optional<torch::Tensor> logical_to_physical_map,
    int64_t padding_id) {
  TORCH_CHECK(input.is_cuda() && input.device() == bias.device() && input.dim() == 2 &&
              input.size(1) == 512 &&
              (input.scalar_type() == at::kFloat || input.scalar_type() == at::kBFloat16) &&
              input.is_contiguous(),
              "512-expert sqrtsoftplus top-6 routing expects contiguous FP32/BF16 logits shaped [tokens, 512] on HCU");
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == 512 && bias.scalar_type() == at::kFloat &&
              bias.is_contiguous(), "512-expert sqrtsoftplus top-6 routing expects 512 contiguous FP32 bias values");
  if (valid) {
    TORCH_CHECK(valid->device() == input.device() && valid->numel() == 1 &&
                (valid->scalar_type() == at::kInt || valid->scalar_type() == at::kLong),
                "expected one device-local int32/int64 padding count");
  }
  if (logical_to_physical_map) {
    TORCH_CHECK(logical_to_physical_map->device() == input.device() &&
                logical_to_physical_map->dim() == 1 &&
                logical_to_physical_map->size(0) >= 512 &&
                logical_to_physical_map->is_contiguous() &&
                (logical_to_physical_map->scalar_type() == at::kInt ||
                 logical_to_physical_map->scalar_type() == at::kLong),
                "logical_to_physical_map must be contiguous int32/int64 [>=512]");
  }
  const c10::cuda::CUDAGuard guard(input.device());
  static thread_local int checked_device = -1;
  if (checked_device != input.get_device()) {
    const auto* props = at::cuda::getDeviceProperties(input.get_device());
    TORCH_CHECK(std::string(props->gcnArchName).substr(0, 6) == "gfx936" && props->warpSize == 64,
                "512-expert sqrtsoftplus top-6 routing requires gfx936 wave64");
    checked_device = input.get_device();
  }
  const auto rows = input.size(0);
  TORCH_CHECK(rows <= std::numeric_limits<int>::max() / 512, "too many tokens for 512-expert routing");
  auto weights = torch::empty({rows, 6}, input.options().dtype(at::kFloat));
  auto ids = torch::empty({rows, 6}, input.options().dtype(int32_ids ? at::kInt : at::kLong));
  if (rows == 0) return {weights, ids};
  const auto stream = at::cuda::getCurrentCUDAStream();
  const float scale = apply_scale ? static_cast<float>(routed_scaling_factor) : 1.0f;

  const auto launch_map = [&](auto* in_ptr, auto* out_ptr, const auto* count_ptr) {
    if (logical_to_physical_map && logical_to_physical_map->scalar_type() == at::kLong) {
      moe_fused_gate_sqrtsoftplus_512_top6_kernel<<<rows, 512, 0, stream>>>(
          in_ptr, bias.data_ptr<float>(), weights.data_ptr<float>(), out_ptr,
          count_ptr, logical_to_physical_map->data_ptr<int64_t>(), padding_id,
          renormalize, scale);
    } else {
      const int32_t* map32 = logical_to_physical_map ? logical_to_physical_map->data_ptr<int32_t>() : nullptr;
      moe_fused_gate_sqrtsoftplus_512_top6_kernel<<<rows, 512, 0, stream>>>(
          in_ptr, bias.data_ptr<float>(), weights.data_ptr<float>(), out_ptr,
          count_ptr, map32, padding_id, renormalize, scale);
    }
  };
  const auto launch_ids = [&](auto* in_ptr, const auto* count_ptr) {
    if (int32_ids) launch_map(in_ptr, ids.data_ptr<int32_t>(), count_ptr);
    else launch_map(in_ptr, ids.data_ptr<int64_t>(), count_ptr);
  };
  const auto launch_in = [&](const auto* count_ptr) {
    if (input.scalar_type() == at::kBFloat16) {
      launch_ids(input.data_ptr<c10::BFloat16>(), count_ptr);
    } else {
      launch_ids(input.data_ptr<float>(), count_ptr);
    }
  };
  if (valid && valid->scalar_type() == at::kLong) {
    launch_in(valid->data_ptr<int64_t>());
  } else {
    launch_in(valid ? valid->data_ptr<int32_t>() : nullptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {weights, ids};
}

#endif

}  // namespace native
}  // namespace at
