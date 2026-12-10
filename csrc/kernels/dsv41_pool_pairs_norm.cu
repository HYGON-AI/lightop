// Copyright 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/all.h>

#include <cmath>
#include <limits>

namespace at {
namespace native {
namespace {

__device__ __forceinline__ float pool_pair(
    float previous, float current, float previous_score, float score) {
#pragma clang fp contract(off)
  const float maximum = fmaxf(previous_score, score);
  const float a = expf(previous_score - maximum);
  const float b = expf(score - maximum);
  const float denominator = a + b;
  // Keep the reference's two products and sum before its BF16 cast.
  return static_cast<float>(at::BFloat16(previous * (a / denominator) + current * (b / denominator)));
}

template <typename Weight>
__global__ void dsv41_pool_pairs_norm_kernel(
    const float* __restrict__ previous, const float* __restrict__ current,
    const float* __restrict__ previous_score, const float* __restrict__ score,
    const Weight* __restrict__ weight, at::BFloat16* __restrict__ output,
    int64_t previous_stride, int64_t current_stride,
    int64_t previous_score_stride, int64_t score_stride, float eps) {
#pragma clang fp contract(off)
  const int64_t row = blockIdx.x;
  const int column = threadIdx.x * 2;
  const float x = pool_pair(previous[row * previous_stride + column],
                            current[row * current_stride + column],
                            previous_score[row * previous_score_stride + column],
                            score[row * score_stride + column]);
  const float y = pool_pair(previous[row * previous_stride + column + 1],
                            current[row * current_stride + column + 1],
                            previous_score[row * previous_score_stride + column + 1],
                            score[row * score_stride + column + 1]);
  float sum = x * x + y * y;
#pragma unroll
  for (int delta = 8; delta; delta >>= 1) sum += __shfl_xor(sum, delta, 16);
  sum += __shfl_xor(sum, 16, 64);
  sum += __shfl_xor(sum, 32, 64);
  __shared__ float wave_sums[4];
  __shared__ float inverse_rms;
  if (threadIdx.x % 64 == 0) wave_sums[threadIdx.x / 64] = sum;
  __syncthreads();
  if (column == 0) {
    // Match the reference's sizePerThread=2 / wave64 / four-wave reduction.
    const float total = (wave_sums[0] + wave_sums[2]) + (wave_sums[1] + wave_sums[3]);
    inverse_rms = rsqrtf(total * (1.f / 512.f) + eps);
  }
  __syncthreads();
  output[row * 512 + column] = at::BFloat16((x * inverse_rms) * static_cast<float>(weight[column]));
  output[row * 512 + column + 1] =
      at::BFloat16((y * inverse_rms) * static_cast<float>(weight[column + 1]));
}

}  // namespace

at::Tensor dsv41_pool_pairs_norm(
    const at::Tensor& previous, const at::Tensor& current,
    const at::Tensor& previous_score, const at::Tensor& score,
    const at::Tensor& weight, double eps) {
  for (const auto* tensor : {&previous, &current, &previous_score, &score}) {
    TORCH_CHECK(tensor->is_cuda() && tensor->device() == current.device() &&
                    tensor->scalar_type() == at::kFloat && tensor->dim() == 2 &&
                    tensor->size(0) == current.size(0) && tensor->size(1) == 512 &&
                    tensor->stride(1) == 1 && tensor->stride(0) >= 512 && !tensor->is_neg(),
                "pair inputs must be FP32 [N,512] on one GPU with contiguous columns");
  }
  TORCH_CHECK(weight.is_cuda() && weight.device() == current.device() && weight.dim() == 1 &&
                  weight.numel() == 512 && weight.is_contiguous() && !weight.is_neg() &&
                  (weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kBFloat16),
              "norm weight must be contiguous FP32/BF16 [512] on the input GPU");
  TORCH_CHECK(std::isfinite(eps) && eps > 0 && std::isfinite(static_cast<float>(eps)) &&
                  static_cast<float>(eps) > 0, "eps must be positive finite FP32");
  TORCH_CHECK(current.size(0) <= 2147483647, "too many token rows");
  const c10::cuda::CUDAGuard guard(current.device());
  auto output = at::empty({current.size(0), 512}, current.options().dtype(at::kBFloat16));
  if (current.size(0) == 0) return output;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (weight.scalar_type() == at::kFloat) {
    dsv41_pool_pairs_norm_kernel<float><<<current.size(0), 256, 0, stream>>>(
        previous.data_ptr<float>(), current.data_ptr<float>(), previous_score.data_ptr<float>(),
        score.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<at::BFloat16>(),
        previous.stride(0), current.stride(0), previous_score.stride(0), score.stride(0), eps);
  } else {
    dsv41_pool_pairs_norm_kernel<at::BFloat16><<<current.size(0), 256, 0, stream>>>(
        previous.data_ptr<float>(), current.data_ptr<float>(), previous_score.data_ptr<float>(),
        score.data_ptr<float>(), weight.data_ptr<at::BFloat16>(), output.data_ptr<at::BFloat16>(),
        previous.stride(0), current.stride(0), previous_score.stride(0), score.stride(0), eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

namespace {
__global__ void index_max4_norm_kernel(const at::BFloat16* input, const at::BFloat16* weight,
                                       at::BFloat16* output, int rows, float eps) {
#pragma clang fp contract(off)
  const int row = blockIdx.x * 8 + threadIdx.y;
  if (row >= rows) return;
  const int first = 4 * threadIdx.x;
  float values[4];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = first + j;
    const at::BFloat16* x = input + row * 512 + col;
    float v = static_cast<float>(x[0]);
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      const float a = static_cast<float>(x[i * 128]);
      if (a > v || (::isnan(a) && !::isnan(v))) v = a;
    }
    values[j] = v;
    sum += v * v;
  }
#pragma unroll
  for (int d = 1; d < 32; d *= 2) sum += __shfl_down(sum, d, 32);
  const float inv0 = threadIdx.x == 0 ? static_cast<float>(1.0 / ::sqrt(static_cast<double>(sum * (1.0f / 128) + eps))) : 0.0f;
  const float inv = __shfl(inv0, 0, 32);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    output[row * 128 + first + j] =
        at::BFloat16((values[j] * inv) * static_cast<float>(weight[first + j]));
  }
}
}

at::Tensor index_max4_norm(const at::Tensor& input, const at::Tensor& weight, double eps) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kBFloat16 &&
              input.is_contiguous() && input.dim() == 3 && input.size(1) == 4 &&
              input.size(2) == 128 && input.size(0) <= INT_MAX / 512 && !input.is_neg(),
              "expected contiguous BF16 [rows, 4, 128]");
  TORCH_CHECK(weight.device() == input.device() && weight.scalar_type() == at::kBFloat16 &&
              weight.dim() == 1 && weight.size(0) == 128 && weight.is_contiguous() &&
              !weight.is_neg() && std::isfinite(eps) && eps > 0,
              "expected 128 BF16 norm weights and positive epsilon");
  const c10::cuda::CUDAGuard guard(input.device());
  const int rows = input.size(0);
  auto output = at::empty({rows, 128}, input.options());
  if (rows) {
    index_max4_norm_kernel<<<(rows + 7) / 8, dim3(32, 8), 0,
        at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<at::BFloat16>(), weight.data_ptr<at::BFloat16>(),
        output.data_ptr<at::BFloat16>(), rows, static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return output;
}


namespace {

template <typename Index>
__global__ void pool_adjacent_rows_kernel(
    const float* values, const float* gates, const float* previous_value,
    const float* previous_gate, const Index* positions, const bool* valid,
    at::BFloat16* output, int64_t width) {
#pragma clang fp contract(off)
  const int64_t row = blockIdx.x;
  const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const bool has_previous = positions[row] > 0;
  const bool has_current = valid[row];

  float pooled = 0.0f;
  if (has_previous && has_current) {
    const int64_t prior = (row - 1) * 2 * width + col;
    const int64_t current = (row * 2 + 1) * width + col;
    const float prev_v = row == 0 ? previous_value[col] : values[prior];
    const float prev_g = row == 0 ? previous_gate[col] : gates[prior];
    const float curr_g = gates[current];
    const float maximum = fmaxf(prev_g, curr_g);
    constexpr float log2e = 1.4426950408889634f;
    const float a = exp2f((prev_g - maximum) * log2e);
    const float b = exp2f((curr_g - maximum) * log2e);
    pooled = (prev_v * a + values[current] * b) / (a + b);
  } else if (has_previous) {
    pooled = row == 0 ? previous_value[col] : values[(row - 1) * 2 * width + col];
  } else if (has_current) {
    pooled = values[(row * 2 + 1) * width + col];
  }
  output[row * width + col] = at::BFloat16(pooled);
}

}  // namespace

at::Tensor dsv41_pool_adjacent_rows(
    const at::Tensor& values, const at::Tensor& gates,
    const at::Tensor& previous_value, const at::Tensor& previous_gate,
    const at::Tensor& positions, const at::Tensor& valid) {
  TORCH_CHECK(values.is_cuda() && values.dim() == 2 && values.size(1) > 0 &&
                  values.size(1) % 2 == 0 && values.size(1) / 2 <= 256 * 65535,
              "expected CUDA/HIP values [rows, 2 * width]");
  const int64_t rows = values.size(0);
  const int64_t width = values.size(1) / 2;
  for (const auto* tensor : {&values, &gates, &previous_value, &previous_gate}) {
    TORCH_CHECK(tensor->device() == values.device() && tensor->scalar_type() == at::kFloat &&
                    tensor->is_contiguous() && !tensor->is_neg(),
                "values and gates must be contiguous FP32 tensors on one device");
  }
  TORCH_CHECK(values.sizes() == gates.sizes() && previous_value.dim() == 1 &&
                  previous_value.numel() == width && previous_value.sizes() == previous_gate.sizes(),
              "mismatched shapes for pair pooling");
  TORCH_CHECK(positions.dim() == 1 && positions.size(0) == rows &&
                  (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong) &&
                  valid.scalar_type() == at::kBool && valid.sizes() == positions.sizes(),
              "expected one integer position and boolean validity per row");
  for (const auto* tensor : {&positions, &valid}) {
    TORCH_CHECK(tensor->device() == values.device() && tensor->is_contiguous() && !tensor->is_neg(),
                "pair metadata must be contiguous and on the input device");
  }
  TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "too many rows to pool");
  const c10::cuda::CUDAGuard guard(values.device());
  auto output = at::empty({rows, width}, values.options().dtype(at::kBFloat16));
  if (rows == 0) return output;
  constexpr int threads = 256;
  const dim3 grid(rows, (width + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto launch = [&](const auto* indices) {
    pool_adjacent_rows_kernel<<<grid, threads, 0, stream>>>(
        values.data_ptr<float>(), gates.data_ptr<float>(), previous_value.data_ptr<float>(),
        previous_gate.data_ptr<float>(), indices, valid.data_ptr<bool>(),
        output.data_ptr<at::BFloat16>(), width);
  };
  if (positions.scalar_type() == at::kInt) {
    launch(positions.data_ptr<int32_t>());
  } else {
    launch(positions.data_ptr<int64_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace native
}  // namespace at
