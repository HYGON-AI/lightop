// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "mqa_logits_ext.h"
#include "ext/fp8/mqa_logits_fp8_ext.hpp"
#include "ext/mxfp4/mqa_logits_mxfp4_gfx946.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <string>

namespace at::native {
torch::Tensor mqa_logits_ext(
    const torch::Tensor& q, const torch::optional<torch::Tensor>& q_scale,
    const torch::Tensor& k, const torch::optional<torch::Tensor>& k_scale,
    const torch::Tensor& weights, const torch::Tensor& ks,
    const torch::Tensor& ke, int64_t max_seqlen_k, bool clean_logits) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && q.device() == k.device(),
                "mqa_logits_ext inputs must share a CUDA/HIP device");
    const bool fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    const bool mxfp4 = q.scalar_type() == at::kByte || q.scalar_type() == at::kChar;
    TORCH_CHECK(fp8 || mxfp4, "mqa_logits_ext supports FP8 or MXFP4 Q");
    TORCH_CHECK(k.scalar_type() == q.scalar_type(),
                "mqa_logits_ext requires Q and K to use the same data type");
    if (fp8) {
        TORCH_CHECK(!q_scale.has_value(), "FP8 Q must not provide a Q scale tensor");
        return lightop::mqa_fp8::run_ext(q, k, weights, ks, ke, k_scale, clean_logits);
    }

    TORCH_CHECK(q_scale.has_value() && k_scale.has_value(),
                "MXFP4 Q and K require scale tensors");
    const auto& qs = *q_scale;
    const auto& kscl = *k_scale;
    TORCH_CHECK(q.dim() == 3 && q.size(2) == 64 && q.size(1) == 32 && q.is_contiguous(),
                "MXFP4 Q must be contiguous packed [T,32,64]");
    TORCH_CHECK(qs.is_cuda() && qs.device() == q.device() &&
                    qs.scalar_type() == at::kInt && qs.dim() == 2 &&
                    qs.size(0) == q.size(0) && qs.size(1) == q.size(1) &&
                    qs.is_contiguous(),
                "MXFP4 Q scale must be contiguous int32 [T,H]");
    TORCH_CHECK(k.dim() == 2 && k.size(1) == 64 &&
                    k.is_contiguous(),
                "MXFP4 K must be contiguous packed [L,64]");
    TORCH_CHECK(kscl.is_cuda() && kscl.device() == q.device() &&
                    kscl.scalar_type() == at::kInt && kscl.dim() == 1 &&
                    kscl.size(0) == k.size(0) && kscl.is_contiguous(),
                "MXFP4 K scale must be contiguous int32 [L]");
    TORCH_CHECK(weights.is_cuda() && weights.device() == q.device() &&
                    weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                    weights.size(0) == q.size(0) && weights.size(1) == q.size(1) &&
                    weights.is_contiguous(),
                "mqa_logits_ext weights must be contiguous FP32 [T,H]");
    TORCH_CHECK(ks.is_cuda() && ke.is_cuda() && ks.device() == q.device() &&
                    ke.device() == q.device() && ks.scalar_type() == at::kInt &&
                    ke.scalar_type() == at::kInt && ks.dim() == 1 && ke.dim() == 1 &&
                    ks.numel() == q.size(0) &&
                    ke.numel() == q.size(0) && ks.is_contiguous() && ke.is_contiguous(),
                "mqa_logits_ext bounds must be contiguous int32 [T]");
    TORCH_CHECK(!clean_logits, "MXFP4 mqa_logits_ext requires clean_logits=False");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
                "MXFP4 Q must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(k.data_ptr()) % 8 == 0,
                "MXFP4 K must be 8-byte aligned");
    TORCH_CHECK(max_seqlen_k >= 0 && max_seqlen_k <= INT32_MAX,
                "MXFP4 max_seqlen_k must fit a nonnegative int32");
    const c10::cuda::CUDAGuard guard(q.device());
    const auto arch = std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName);
    TORCH_CHECK(arch.rfind("gfx946", 0) == 0,
                "MXFP4 scaled MMAC requires gfx946, got ", arch);
    auto out = torch::full({q.size(0), max_seqlen_k}, -INFINITY,
                           q.options().dtype(at::kFloat));
    if (q.size(0) == 0 || k.size(0) == 0 || max_seqlen_k == 0) return out;
    const dim3 grid(static_cast<unsigned>((max_seqlen_k + 255) / 256),
                    static_cast<unsigned>(q.size(0)));
    lightop::mqa_mxfp4::mqa_causal_prefill<<<grid, 256, 0,
                                             at::cuda::getCurrentCUDAStream(q.get_device())>>>(
        reinterpret_cast<const unsigned char*>(q.data_ptr()), qs.data_ptr<int32_t>(),
        reinterpret_cast<const unsigned char*>(k.data_ptr()), kscl.data_ptr<int32_t>(),
        weights.data_ptr<float>(), ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
        out.data_ptr<float>(), k.size(0), out.stride(0), 32);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "MXFP4 scaled MMAC MQA kernel launch failed: ",
                hipGetErrorString(status));
    return out;
}
} // namespace at::native
