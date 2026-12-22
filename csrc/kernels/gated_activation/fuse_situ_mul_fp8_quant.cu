// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// SiTU (SoftCap-GLU) + per-token FP8 quant for the contiguous layout.
// input  : [tokens, 2 * hidden], float/float16/bfloat16, contiguous
// output : [tokens, hidden], float8_e4m3fn (fp8type=0) / float8_e5m2 (fp8type=1), as uint8
// scales : [tokens, 1], float32

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include "situ_fp8_quant_common.h"

namespace at {
namespace native {

namespace {

using situ_fp8_detail::kDenseRowsPerBlock;
using situ_fp8_detail::kHidden3072;

template <typename scalar_t, bool E4M3>
__global__ void __launch_bounds__(situ_fp8_detail::kWaveSize)
fuse_situ_mul_fp8_quant_kernel(const scalar_t* __restrict__ input,
                               uint8_t* __restrict__ output,
                               float* __restrict__ scales,
                               int tokens,
                               int hidden,
                               float beta,
                               float inv_beta,
                               float linear_beta,
                               float inv_linear_beta,
                               float limit) {
  const int lane = threadIdx.x;
  const int row0 = blockIdx.x * kDenseRowsPerBlock;
  const int row_end = (row0 + kDenseRowsPerBlock < tokens) ? (row0 + kDenseRowsPerBlock) : tokens;
  if (hidden == kHidden3072) {
    for (int row = row0; row < row_end; ++row) {
      situ_fp8_detail::situ_row_3072<scalar_t, E4M3>(
          input, output, scales, row, lane, beta, inv_beta, linear_beta,
          inv_linear_beta, limit);
    }
  } else {
    for (int row = row0; row < row_end; ++row) {
      situ_fp8_detail::situ_row_generic<scalar_t, E4M3>(
          input, output, scales, row, lane, hidden, beta, inv_beta,
          linear_beta, inv_linear_beta, limit);
    }
  }
}

template <bool E4M3>
void launch_fuse_situ_mul_fp8_quant(const torch::Tensor& input,
                                    torch::Tensor& output,
                                    torch::Tensor& scales,
                                    int tokens,
                                    int hidden,
                                    float beta,
                                    float inv_beta,
                                    float linear_beta,
                                    float inv_linear_beta,
                                    float limit) {
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((tokens + kDenseRowsPerBlock - 1) / kDenseRowsPerBlock);
  switch (input.scalar_type()) {
    case at::ScalarType::Float:
      fuse_situ_mul_fp8_quant_kernel<float, E4M3><<<grid, situ_fp8_detail::kWaveSize, 0, stream>>>(
          input.data_ptr<float>(), output.data_ptr<uint8_t>(), scales.data_ptr<float>(),
          tokens, hidden, beta, inv_beta, linear_beta, inv_linear_beta, limit);
      break;
    case at::ScalarType::Half:
      fuse_situ_mul_fp8_quant_kernel<c10::Half, E4M3><<<grid, situ_fp8_detail::kWaveSize, 0, stream>>>(
          input.data_ptr<c10::Half>(), output.data_ptr<uint8_t>(), scales.data_ptr<float>(),
          tokens, hidden, beta, inv_beta, linear_beta, inv_linear_beta, limit);
      break;
    case at::ScalarType::BFloat16:
      fuse_situ_mul_fp8_quant_kernel<c10::BFloat16, E4M3><<<grid, situ_fp8_detail::kWaveSize, 0, stream>>>(
          input.data_ptr<c10::BFloat16>(), output.data_ptr<uint8_t>(), scales.data_ptr<float>(),
          tokens, hidden, beta, inv_beta, linear_beta, inv_linear_beta, limit);
      break;
    default:
      TORCH_CHECK(false, "fuse_situ_mul_fp8_quant: unsupported input dtype ", input.scalar_type());
  }
}

}  // namespace

void fuse_situ_mul_fp8_quant(torch::Tensor& input,
                             torch::Tensor& output,
                             torch::Tensor& scales,
                             int64_t fp8type,
                             double situ_beta,
                             double situ_linear_beta,
                             double limit) {
  TORCH_CHECK(input.is_cuda(), "fuse_situ_mul_fp8_quant: input must be a CUDA tensor");
  TORCH_CHECK(input.dim() == 2, "fuse_situ_mul_fp8_quant: input must be 2-D [tokens, 2*hidden]");
  TORCH_CHECK(input.is_contiguous(), "fuse_situ_mul_fp8_quant: input must be contiguous");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Float ||
                  input.scalar_type() == at::ScalarType::Half ||
                  input.scalar_type() == at::ScalarType::BFloat16,
              "fuse_situ_mul_fp8_quant: input must be float/float16/bfloat16");
  TORCH_CHECK(fp8type == 0 || fp8type == 1, "fuse_situ_mul_fp8_quant: fp8type must be 0 (e4m3) or 1 (e5m2)");
  TORCH_CHECK(situ_beta > 0.0, "fuse_situ_mul_fp8_quant: situ_beta must be positive");
  TORCH_CHECK(situ_linear_beta > 0.0, "fuse_situ_mul_fp8_quant: situ_linear_beta must be positive");

  const int tokens = static_cast<int>(input.size(0));
  const int doubled_hidden = static_cast<int>(input.size(1));
  TORCH_CHECK(doubled_hidden % 2 == 0, "fuse_situ_mul_fp8_quant: last dim must be even");
  const int hidden = doubled_hidden / 2;
  TORCH_CHECK(hidden % situ_fp8_detail::kWaveSize == 0,
              "fuse_situ_mul_fp8_quant: hidden must be a multiple of 64");

  TORCH_CHECK(output.scalar_type() == at::ScalarType::Byte &&
                  output.is_contiguous() && output.device() == input.device() &&
                  output.dim() == 2 && output.size(0) == tokens &&
                  output.size(1) == hidden,
              "fuse_situ_mul_fp8_quant: output must be a contiguous uint8 [tokens, hidden] on input device");
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Float &&
                  scales.is_contiguous() && scales.device() == input.device() &&
                  scales.dim() == 2 && scales.size(0) == tokens &&
                  scales.size(1) == 1,
              "fuse_situ_mul_fp8_quant: scales must be a contiguous float32 [tokens, 1] on input device");
  if (tokens == 0) {
    return;
  }

  const at::cuda::CUDAGuard device_guard(input.device());
  const float beta = static_cast<float>(situ_beta);
  const float linear_beta = static_cast<float>(situ_linear_beta);
  const float inv_beta = 1.0f / beta;
  const float inv_linear_beta = 1.0f / linear_beta;
  const float limit_f = static_cast<float>(limit);
  if (fp8type == 0) {
    launch_fuse_situ_mul_fp8_quant<true>(input, output, scales, tokens, hidden,
                                         beta, inv_beta, linear_beta, inv_linear_beta, limit_f);
  } else {
    launch_fuse_situ_mul_fp8_quant<false>(input, output, scales, tokens, hidden,
                                          beta, inv_beta, linear_beta, inv_linear_beta, limit_f);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace native
}  // namespace at
