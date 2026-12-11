// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/BFloat16.h>

namespace at::native {
namespace {
using BF = c10::BFloat16;
constexpr int kHead = 512, kRotary = 64, kVec = 8;

#ifdef USE_ROCM
template <typename Index>
__global__ void x3_kv_norm_rope_kernel(const BF* input, const BF* gamma,
                                       const float2* freqs, const Index* positions,
                                       BF* output, int64_t row_stride,
                                       int64_t num_positions, float epsilon) {
  // One gfx936 wave processes one 512-element row as 64 adjacent BF16 vectors.
  const int64_t row = blockIdx.x;
  const int col = threadIdx.x * kVec;
  uint4 values = *reinterpret_cast<const uint4*>(input + row * row_stride + col);
  const uint4 weights = *reinterpret_cast<const uint4*>(gamma + col);
  auto* x = reinterpret_cast<BF*>(&values);
  const auto* weight = reinterpret_cast<const BF*>(&weights);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const float v = static_cast<float>(x[i]);
    sum += v * v;
  }
#pragma unroll
  for (int delta = 32; delta > 0; delta >>= 1) {
    sum += __shfl_down(sum, delta, 64);
  }
  const float inv_rms = rsqrtf(__shfl(sum, 0, 64) / kHead + epsilon);
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    x[i] = BF(static_cast<float>(x[i]) * inv_rms * static_cast<float>(weight[i]));
  }
  if (col >= kHead - kRotary) {
    const int64_t pos = positions[row];
    if (pos >= 0 && pos < num_positions) {
      const float2* phase = freqs + pos * (kRotary / 2) + (col - (kHead-kRotary)) / 2;
#pragma unroll
      for (int i = 0; i < kVec; i += 2) {
        const float even = static_cast<float>(x[i]);
        const float odd = static_cast<float>(x[i + 1]);
        const float2 cs = phase[i / 2];
        // The deployed rotary kernel lowers its negation to +0 - (odd * sin).
        // Preserve the resulting positive zero even when the product is +0.
        const uint32_t sine_bits = __float_as_uint(odd * cs.y);
        const float negative_sine = __uint_as_float(
            (sine_bits & 0x7fffffffU) == 0 ? 0U : sine_bits ^ 0x80000000U);
        x[i] = BF(fmaf(even, cs.x, negative_sine));
        x[i+1] = BF(fmaf(odd, cs.x, even * cs.y));
      }
    }
  }
  *reinterpret_cast<uint4*>(output + row * kHead + col) = values;
}
#endif
}

Tensor x3_kv_norm_rope(const Tensor& kv, const Tensor& weight, const Tensor& freqs,
                       const Tensor& positions, double epsilon) {
  TORCH_CHECK(kv.is_cuda() && kv.scalar_type() == kBFloat16 && kv.dim() == 2 &&
              kv.size(1) == kHead && kv.stride(1) == 1 && kv.stride(0) >= kHead &&
              kv.stride(0) % kVec == 0 && reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0,
              "X3 KV requires an aligned BF16 [rows,512] view with unit inner stride");
  TORCH_CHECK(weight.device() == kv.device() && weight.scalar_type() == kBFloat16 &&
              weight.dim() == 1 && weight.size(0) == kHead && weight.is_contiguous() &&
              reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
              "X3 KV RMS requires an aligned BF16 weight[512]");
  TORCH_CHECK(freqs.device() == kv.device() && freqs.scalar_type() == kComplexFloat &&
              freqs.dim() == 2 && freqs.size(1) == kRotary/2 && freqs.is_contiguous(),
              "X3 rotary frequencies must be contiguous complex64 [positions,32]");
  TORCH_CHECK(positions.device() == kv.device() && positions.dim() == 1 &&
              positions.size(0) == kv.size(0) && positions.is_contiguous() &&
              (positions.scalar_type() == kInt || positions.scalar_type() == kLong),
              "X3 positions must be contiguous device int32/int64 [rows]");
#ifdef USE_ROCM
  const at::cuda::OptionalCUDAGuard guard(device_of(kv));
  auto output = at::empty(kv.sizes(), kv.options());
  if (kv.size(0) == 0) return output;
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* phase = reinterpret_cast<const float2*>(freqs.data_ptr<c10::complex<float>>());
  AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "x3_kv_norm_rope", [&] {
    x3_kv_norm_rope_kernel<index_t><<<kv.size(0), 64, 0, stream>>>(
        kv.data_ptr<BF>(), weight.data_ptr<BF>(), phase, positions.data_ptr<index_t>(),
        output.data_ptr<BF>(), kv.stride(0), freqs.size(0), static_cast<float>(epsilon));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
#else
  TORCH_CHECK(false, "X3 KV RMSNorm + RoPE currently supports HCU");
#endif
}
} // namespace at::native
