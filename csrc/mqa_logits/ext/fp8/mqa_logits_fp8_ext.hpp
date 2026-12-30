// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../beta/fp8/mqa_logits_fp8_interface.h"
#include "mqa_logits_fp8_gfx946.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <string>

namespace lightop::mqa_fp8 {
inline torch::Tensor run_ext(
    const torch::Tensor &Q, const torch::Tensor &K, const torch::Tensor &weights,
    const torch::Tensor &ks, const torch::Tensor &ke,
    const torch::optional<torch::Tensor> &kv_scale, bool clean_logits) {
    TORCH_CHECK(Q.dim() == 3 && Q.size(2) == 128 && K.dim() == 2 && K.size(1) == 128 &&
                    Q.size(0) <= INT32_MAX && K.size(0) <= INT32_MAX,
                "Expected FP8 Q [T,H,128] and K [L,128]");
    const int64_t m = Q.size(0), n = K.size(0), h = Q.size(1);
    TORCH_CHECK(h > 0 && h <= 128 && !(h & (h - 1)), "FP8 requires a power-of-two H in [1,128]");
    const c10::cuda::CUDAGuard guard(Q.device());
    const auto *prop = at::cuda::getCurrentDeviceProperties();
    if (std::string(prop->gcnArchName).compare(0, 6, "gfx946") != 0)
        return at::native::mqa_logits_fp8(Q, K, weights, ks, ke, m, n, h, 128, kv_scale,
                                          clean_logits, torch::nullopt);

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx946__)
    TORCH_CHECK(prop->warpSize == 64 && Q.is_contiguous() && K.is_contiguous(),
                "gfx946 FP8 requires wave64 and contiguous Q/K");
    TORCH_CHECK(weights.device() == Q.device() && weights.scalar_type() == at::kFloat &&
                    weights.dim() == 2 && weights.size(0) == m && weights.size(1) == h &&
                    weights.stride(1) == 1 && weights.stride(0) >= h,
                "FP8 weights must be FP32 [T,H] with contiguous columns on Q's device");
    for (const auto *bound : {&ks, &ke})
        TORCH_CHECK(bound->device() == Q.device() && bound->scalar_type() == at::kInt &&
                        bound->dim() == 1 && bound->numel() >= m && bound->is_contiguous(),
                    "FP8 bounds must be contiguous int32 vectors on Q's device");
    const bool scaled = kv_scale.has_value() && kv_scale->defined();
    if (scaled)
        TORCH_CHECK(kv_scale->device() == Q.device() && kv_scale->scalar_type() == at::kFloat &&
                        kv_scale->is_contiguous() && kv_scale->numel() >= n,
                    "FP8 K scale must contain at least L contiguous FP32 values on Q's device");
    if (!m || !n) return torch::empty({m, n}, Q.options().dtype(at::kFloat));
    TORCH_CHECK((reinterpret_cast<uintptr_t>(Q.data_ptr()) |
                 reinterpret_cast<uintptr_t>(K.data_ptr())) % 4 == 0,
                "FP8 Q/K must be 4-byte aligned");

    const int64_t padded_m = (m + 63) / 64 * 64;
    const int64_t padded_n = (n + 255) / 256 * 256;
    const bool causal = h >= 8 && h <= 64 && m * n >= 1024 * 8192 && m >= 64 &&
                        padded_m / 64 <= prop->maxGridSize[1] &&
                        (padded_m / 64) * (padded_n / 256) <= UINT32_MAX;
    const bool packed = causal && h == 64 && n % 512 == 0;
    auto result = torch::empty({packed ? padded_m : m, n}, Q.options().dtype(at::kFloat));
    if (packed && padded_m != m) result = result.narrow(0, 0, m);
    MqaFp8Params p{};
    p.q = static_cast<const uint8_t *>(Q.data_ptr());
    p.kv = static_cast<const uint8_t *>(K.data_ptr());
    p.weights = weights.data_ptr<float>();
    p.kv_scale = scaled ? kv_scale->data_ptr<float>() : nullptr;
    p.out = result.data_ptr<float>();
    p.m = m;
    p.n = n;
    p.h = h;
    p.d = 128;
    p.q_stride_m = Q.stride(0);
    p.q_stride_h = Q.stride(1);
    p.kv_stride_n = K.stride(0);
    p.weights_stride_m = weights.stride(0);
    p.out_stride_m = result.stride(0);
    p.ks = ks.data_ptr<int32_t>();
    p.ke = ke.data_ptr<int32_t>();
    p.clean_logits = clean_logits;
    const auto stream = at::cuda::getCurrentCUDAStream(Q.get_device());
    hipError_t status;
    if (causal) {
        // TLS reads whole tiles. Only materialize padding for incomplete inputs.
        auto pad_rows = [](const torch::Tensor &x, int64_t rows) {
            if (x.size(0) == rows) return x;
            auto shape = x.sizes().vec();
            shape[0] = rows;
            auto padded = torch::zeros(shape, x.options());
            padded.narrow(0, 0, x.size(0)).copy_(x);
            return padded;
        };
        auto q_tiles = pad_rows(Q, padded_m);
        auto k_tiles = pad_rows(K, padded_n);
        auto scales = scaled ? pad_rows(kv_scale->view({-1}).narrow(0, 0, n), padded_n)
                             : torch::ones({padded_n}, result.options());
        auto head_weights = torch::empty({padded_m / 64, int64_t(h) * 64 + 1}, result.options());
        torch::Tensor packed_q;
        if (packed)
            packed_q = torch::empty({padded_m, 64 * 136}, Q.options().dtype(at::kByte));
        p.q = static_cast<const uint8_t *>(q_tiles.data_ptr());
        p.kv = static_cast<const uint8_t *>(k_tiles.data_ptr());
        p.kv_scale = scales.data_ptr<float>();
        status = launch_causal(p, head_weights.data_ptr<float>(),
                               packed ? packed_q.data_ptr<uint8_t>() : nullptr, stream);
    } else {
        TORCH_CHECK(m <= prop->maxGridSize[0] && (n + 63) / 64 <= prop->maxGridSize[1],
                    "FP8 input exceeds the device grid limits");
        score_small<<<dim3(m, (n + 63) / 64), 256, 0, stream>>>(p);
        status = hipGetLastError();
    }
    TORCH_CHECK(status == hipSuccess, "mqa_logits_ext FP8: ", hipGetErrorString(status));
    return result;
#else
    return {};
#endif
}
} // namespace lightop::mqa_fp8
