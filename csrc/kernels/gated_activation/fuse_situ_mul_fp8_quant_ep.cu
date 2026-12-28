// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// SiTU (SoftCap-GLU) + per-token FP8 quant for the EP masked layout.
// input      : [experts, tokens, 2 * hidden], float/float16/bfloat16, contiguous
// masked_m   : [experts], int32, valid token count per expert
// output     : [experts, tokens, hidden], float8_e4m3fn (fp8type=0) / float8_e5m2 (fp8type=1), as uint8
// scales     : [experts, tokens, 1], float32
//
// Only the valid rows (row < masked_m[e]) are touched; padding rows keep the
// caller's initial output/scale contents, matching the masked GEMM contract.
//
// Scheduling: the device counts are summed on GPU (no host readback, no extra
// launch), and the valid rows are compacted into a logical range [0, total).
// A fixed 1024-block grid then walks that range with grid-stride, so decode
// shapes with only a few dozen valid rows still spread across all CUs instead
// of concentrating the work in the first block of each expert.

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include "situ_fp8_quant_common.h"

namespace at {
namespace native {

namespace {

using situ_fp8_detail::kCompactBlocks;
using situ_fp8_detail::kHidden3072;

template <typename scalar_t, bool E4M3>
__global__ void __launch_bounds__(situ_fp8_detail::kWaveSize)
fuse_situ_mul_fp8_quant_ep_kernel(const scalar_t* __restrict__ input,
                                  uint8_t* __restrict__ output,
                                  float* __restrict__ scales,
                                  int tokens,
                                  int experts,
                                  int hidden,
                                  float beta,
                                  float inv_beta,
                                  float linear_beta,
                                  float inv_linear_beta,
                                  float limit,
                                  const int* __restrict__ masked_m) {
  const int lane = threadIdx.x;

  int total = 0;
  for (int e = 0; e < experts; ++e) {
    int count = masked_m[e];
    count = count < 0 ? 0 : (count > tokens ? tokens : count);
    total += count;
  }

  for (int i = blockIdx.x; i < total; i += gridDim.x) {
    int acc = 0;
    int e = 0;
    for (; e < experts - 1; ++e) {
      int count = masked_m[e];
      count = count < 0 ? 0 : (count > tokens ? tokens : count);
      if (acc + count > i) {
        break;
      }
      acc += count;
    }
    const int64_t row = static_cast<int64_t>(e) * tokens + (i - acc);
    if (hidden == kHidden3072) {
      situ_fp8_detail::situ_row_3072<scalar_t, E4M3>(
          input, output, scales, row, lane, beta, inv_beta, linear_beta,
          inv_linear_beta, limit);
    } else {
      situ_fp8_detail::situ_row_generic<scalar_t, E4M3>(
          input, output, scales, row, lane, hidden, beta, inv_beta,
          linear_beta, inv_linear_beta, limit);
    }
  }
}

template <bool E4M3>
void launch_fuse_situ_mul_fp8_quant_ep(const torch::Tensor& input,
                                       torch::Tensor& output,
                                       torch::Tensor& scales,
                                       const torch::Tensor& masked_m,
                                       int tokens,
                                       int experts,
                                       int hidden,
                                       float beta,
                                       float inv_beta,
                                       float linear_beta,
                                       float inv_linear_beta,
                                       float limit) {
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int blocks = kCompactBlocks;
  switch (input.scalar_type()) {
    case at::ScalarType::Float:
      fuse_situ_mul_fp8_quant_ep_kernel<float, E4M3><<<blocks, situ_fp8_detail::kWaveSize, 0, stream>>>(
          input.data_ptr<float>(), output.data_ptr<uint8_t>(), scales.data_ptr<float>(),
          tokens, experts, hidden, beta, inv_beta, linear_beta, inv_linear_beta,
          limit, masked_m.data_ptr<int>());
      break;
    case at::ScalarType::Half:
      fuse_situ_mul_fp8_quant_ep_kernel<c10::Half, E4M3><<<blocks, situ_fp8_detail::kWaveSize, 0, stream>>>(
          input.data_ptr<c10::Half>(), output.data_ptr<uint8_t>(), scales.data_ptr<float>(),
          tokens, experts, hidden, beta, inv_beta, linear_beta, inv_linear_beta,
          limit, masked_m.data_ptr<int>());
      break;
    case at::ScalarType::BFloat16:
      fuse_situ_mul_fp8_quant_ep_kernel<c10::BFloat16, E4M3><<<blocks, situ_fp8_detail::kWaveSize, 0, stream>>>(
          input.data_ptr<c10::BFloat16>(), output.data_ptr<uint8_t>(), scales.data_ptr<float>(),
          tokens, experts, hidden, beta, inv_beta, linear_beta, inv_linear_beta,
          limit, masked_m.data_ptr<int>());
      break;
    default:
      TORCH_CHECK(false, "fuse_situ_mul_fp8_quant_ep: unsupported input dtype ", input.scalar_type());
  }
}

}  // namespace

void fuse_situ_mul_fp8_quant_ep(torch::Tensor& input,
                                torch::Tensor& output,
                                torch::Tensor& scales,
                                int64_t fp8type,
                                torch::Tensor& masked_m,
                                double situ_beta,
                                double situ_linear_beta,
                                double limit,
                                int64_t expect_m) {
  TORCH_CHECK(input.is_cuda(), "fuse_situ_mul_fp8_quant_ep: input must be a CUDA tensor");
  TORCH_CHECK(input.dim() == 3, "fuse_situ_mul_fp8_quant_ep: input must be 3-D [experts, tokens, 2*hidden]");
  TORCH_CHECK(input.is_contiguous(), "fuse_situ_mul_fp8_quant_ep: input must be contiguous");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Float ||
                  input.scalar_type() == at::ScalarType::Half ||
                  input.scalar_type() == at::ScalarType::BFloat16,
              "fuse_situ_mul_fp8_quant_ep: input must be float/float16/bfloat16");
  TORCH_CHECK(fp8type == 0 || fp8type == 1, "fuse_situ_mul_fp8_quant_ep: fp8type must be 0 (e4m3) or 1 (e5m2)");
  TORCH_CHECK(situ_beta > 0.0, "fuse_situ_mul_fp8_quant_ep: situ_beta must be positive");
  TORCH_CHECK(situ_linear_beta > 0.0, "fuse_situ_mul_fp8_quant_ep: situ_linear_beta must be positive");

  const int experts = static_cast<int>(input.size(0));
  const int tokens = static_cast<int>(input.size(1));
  const int doubled_hidden = static_cast<int>(input.size(2));
  TORCH_CHECK(doubled_hidden % 2 == 0, "fuse_situ_mul_fp8_quant_ep: last dim must be even");
  const int hidden = doubled_hidden / 2;
  TORCH_CHECK(hidden % situ_fp8_detail::kWaveSize == 0,
              "fuse_situ_mul_fp8_quant_ep: hidden must be a multiple of 64");

  TORCH_CHECK(masked_m.dim() == 1 && masked_m.size(0) == experts,
              "fuse_situ_mul_fp8_quant_ep: masked_m must be [experts]");
  TORCH_CHECK(masked_m.scalar_type() == at::ScalarType::Int,
              "fuse_situ_mul_fp8_quant_ep: masked_m must be int32");
  TORCH_CHECK(masked_m.is_contiguous() && masked_m.device() == input.device(),
              "fuse_situ_mul_fp8_quant_ep: masked_m must be contiguous on input device");
  (void)expect_m;  // scheduling hint; the compact grid does not need it

  TORCH_CHECK(output.scalar_type() == at::ScalarType::Byte &&
                  output.is_contiguous() && output.device() == input.device() &&
                  output.dim() == 3 && output.size(0) == experts &&
                  output.size(1) == tokens && output.size(2) == hidden,
              "fuse_situ_mul_fp8_quant_ep: output must be a contiguous uint8 [experts, tokens, hidden] on input device");
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Float &&
                  scales.is_contiguous() && scales.device() == input.device() &&
                  scales.dim() == 3 && scales.size(0) == experts &&
                  scales.size(1) == tokens && scales.size(2) == 1,
              "fuse_situ_mul_fp8_quant_ep: scales must be a contiguous float32 [experts, tokens, 1] on input device");
  if (experts == 0 || tokens == 0) {
    return;
  }

  const at::cuda::CUDAGuard device_guard(input.device());
  const float beta = static_cast<float>(situ_beta);
  const float linear_beta = static_cast<float>(situ_linear_beta);
  const float inv_beta = 1.0f / beta;
  const float inv_linear_beta = 1.0f / linear_beta;
  const float limit_f = static_cast<float>(limit);
  if (fp8type == 0) {
    launch_fuse_situ_mul_fp8_quant_ep<true>(input, output, scales, masked_m,
                                            tokens, experts, hidden, beta, inv_beta,
                                            linear_beta, inv_linear_beta, limit_f);
  } else {
    launch_fuse_situ_mul_fp8_quant_ep<false>(input, output, scales, masked_m,
                                             tokens, experts, hidden, beta, inv_beta,
                                             linear_beta, inv_linear_beta, limit_f);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace native
}  // namespace at
