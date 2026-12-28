// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "mqa_logits_fp8_interface.h"
#include "mqa_logits_fp8_dispatch.h"
#include "../memory.h"
#include "../../ext/fp8/mqa_logits_ext_fp8_interface.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <limits>
#include <string>

namespace at::native {
namespace {
using lightop::mqa_beta::ByteRows;

void check_tensor(const torch::Tensor &t, const torch::Tensor &q, at::ScalarType dtype,
                  const char *name) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == q.device(),
                "mqa_logits beta FP8: ", name, " must be on Q's CUDA/HIP device");
    TORCH_CHECK(t.scalar_type() == dtype, "mqa_logits beta FP8: ", name, " must have dtype ", dtype,
                ", got ", t.scalar_type());
}

ByteRows tensor_rows(const torch::Tensor &t, int64_t rows, int64_t stride, int64_t width,
                     const char *name) {
    const uint64_t bytes = t.element_size();
    const uint64_t limit = uint64_t(std::numeric_limits<int64_t>::max()) / bytes;
    TORCH_CHECK(rows > 0 && width > 0 && stride >= width && uint64_t(width) <= limit &&
                    uint64_t(rows - 1) <= (limit - width) / uint64_t(stride),
                "mqa_logits beta FP8: ", name, " address span exceeds signed 64-bit range");
    const uint64_t address = reinterpret_cast<uintptr_t>(t.data_ptr());
    TORCH_CHECK((address & 3) == 0, "mqa_logits beta FP8: ", name,
                " requires 4-byte pointer alignment");
    const ByteRows result{address, uint64_t(rows), uint64_t(rows == 1 ? width : stride) * bytes,
                          uint64_t(width) * bytes};
    TORCH_CHECK(lightop::mqa_beta::valid_rows(result), "mqa_logits beta FP8: ", name,
                " address span overflows");
    return result;
}

void check_disjoint(const ByteRows &out, const ByteRows &input, const char *name) {
    TORCH_CHECK(!lightop::mqa_beta::rows_overlap(out, input), "mqa_logits beta FP8: D_out overlaps ",
                name);
}
} // namespace

static torch::Tensor mqa_logits_fp8_impl(
    const torch::Tensor &Q, const torch::Tensor &K, const torch::Tensor &weights,
    const torch::Tensor &ks, const torch::Tensor &ke, int m, int n, int h, int d,
    const torch::optional<torch::Tensor> &kv_scale, bool clean_logits,
    const torch::optional<torch::Tensor> &out, bool use_causal) {
    using namespace lightop::mqa_fp8;
    TORCH_CHECK(Q.defined() && Q.is_cuda(), "mqa_logits beta FP8 requires CUDA/HIP Q");
    TORCH_CHECK(Q.scalar_type() == at::ScalarType::Float8_e4m3fn,
                "mqa_logits beta FP8 supports FP8 E4M3FN only");
    check_tensor(K, Q, at::ScalarType::Float8_e4m3fn, "K");
    check_tensor(weights, Q, at::kFloat, "weights");
    check_tensor(ks, Q, at::kInt, "ks");
    check_tensor(ke, Q, at::kInt, "ke");
    TORCH_CHECK(m >= 0 && n >= 0 && h >= 1 && h <= 128 && !(h & (h - 1)) && d == 128,
                "mqa_logits beta FP8 requires M,N>=0, D=128 and power-of-two H in [1,128]");
    TORCH_CHECK(Q.dim() == 3 && Q.size(0) == m && Q.size(1) == h && Q.size(2) == d &&
                    K.dim() == 2 && K.size(0) == n && K.size(1) == d,
                "mqa_logits beta FP8: explicit M/N/H/D must match Q and K shapes");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == m && weights.size(1) == h,
                "mqa_logits beta FP8: weights must have shape [M,H]");
    TORCH_CHECK(
        ks.dim() == 1 && ke.dim() == 1 && ks.numel() >= m && ke.numel() >= m &&
            ks.is_contiguous() && ke.is_contiguous(),
        "mqa_logits beta FP8: ks/ke must be contiguous int32 vectors with at least M elements");
    const bool scaled = kv_scale.has_value() && kv_scale->defined();
    if (scaled) {
        check_tensor(*kv_scale, Q, at::kFloat, "kv_scale");
        TORCH_CHECK(kv_scale->is_contiguous() && kv_scale->numel() >= n,
                    "mqa_logits beta FP8: kv_scale must be contiguous with at least N elements");
    }
    const c10::cuda::CUDAGuard guard(Q.device());
    hipDeviceProp_t prop{};
    auto status = hipGetDeviceProperties(&prop, Q.get_device());
    TORCH_CHECK(status == hipSuccess, "mqa_logits: ", hipGetErrorString(status));
    const auto arch = std::string(prop.gcnArchName).substr(0, 6);
    TORCH_CHECK((arch == "gfx938" || arch == "gfx946") && prop.warpSize == 64,
                "mqa_logits beta FP8 requires gfx938/gfx946 with wave64; unset LIGHTOP_MQA_LOGITS_BETA "
                "or set it to 0 to use the original FP8 implementation");
    // At 512x8192 the preparation and TLS launches cost more than the beta
    // kernel on gfx946. At 1024x8192 the packed path wins for 64 heads.
    constexpr int64_t min_causal_scores = 1024 * 8192;
    const int64_t padded_m = (int64_t(m) + 63) / 64 * 64;
    const int64_t padded_n = (int64_t(n) + 255) / 256 * 256;
    // The TLS loop processes groups of eight heads. Leave the legacy API
    // and shapes outside the tile/grid limits on the existing dispatcher.
    const bool causal = use_causal && arch == "gfx946" && h >= 8 && h <= 64 &&
                        int64_t(m) * n >= min_causal_scores && m >= 64 &&
                        padded_m / 64 <= prop.maxGridSize[1] &&
                        (padded_m / 64) * (padded_n / 256) <= UINT32_MAX;
    const bool packed = causal && h == 64 && n >= 512 && n % 512 == 0;
    torch::Tensor result;
    if (out.has_value() && out->defined()) {
        check_tensor(*out, Q, at::kFloat, "D_out");
        TORCH_CHECK(out->dim() == 2 && out->size(0) >= m && out->size(1) >= n,
                    "mqa_logits beta FP8: D_out must cover [M,N]");
        result =
            (out->size(0) == m && out->size(1) == n) ? *out : out->slice(0, 0, m).slice(1, 0, n);
    } else {
        // Packed matrix stores write a complete 16-row tile at the tail.
        result = torch::empty({packed ? padded_m : int64_t(m), int64_t(n)}, Q.options().dtype(at::kFloat));
        if (packed && padded_m != m) result = result.narrow(0, 0, m);
    }
    if (!m || !n)
        return result;
    TORCH_CHECK(Q.stride(2) == 1 && Q.stride(1) == 128 && Q.stride(0) == int64_t(h) * 128 &&
                    K.stride(1) == 1 && K.stride(0) == 128,
                "mqa_logits beta FP8: Q/K require contiguous D=128 layout; got strides ",
                Q.strides(), " and ", K.strides());
    TORCH_CHECK(
        weights.stride(1) == 1 && weights.stride(0) >= h && result.stride(1) == 1 &&
            result.stride(0) >= n,
        "mqa_logits beta FP8: weights/D_out need contiguous columns and nonoverlapping rows; "
        "got strides ",
        weights.strides(), " and ", result.strides());
    const auto output_rows = tensor_rows(result, m, result.stride(0), n, "D_out");
    check_disjoint(output_rows, tensor_rows(Q, m, int64_t(h) * 128, int64_t(h) * 128, "Q"), "Q");
    check_disjoint(output_rows, tensor_rows(K, n, 128, 128, "K"), "K");
    check_disjoint(output_rows, tensor_rows(weights, m, weights.stride(0), h, "weights"),
                   "weights");
    check_disjoint(output_rows, tensor_rows(ks, 1, m, m, "ks"), "ks");
    check_disjoint(output_rows, tensor_rows(ke, 1, m, m, "ke"), "ke");
    if (scaled) {
        check_disjoint(output_rows, tensor_rows(*kv_scale, 1, n, n, "kv_scale"), "kv_scale");
    }
    // M64 rebases weights per CTA and uses a 32-bit buffer byte offset.
    const int64_t weight_rows = std::min(m, 64);
    TORCH_CHECK(weight_rows <= 1 ||
                    weights.stride(0) <= (int64_t(UINT32_MAX) / 4 - h) / (weight_rows - 1),
                "mqa_logits beta FP8: weights CTA span must fit the 32-bit buffer offset");
    MqaFp8Params p{};
    p.q = static_cast<const uint8_t *>(Q.data_ptr());
    p.kv = static_cast<const uint8_t *>(K.data_ptr());
    p.weights = weights.data_ptr<float>();
    p.kv_scale = scaled ? kv_scale->data_ptr<float>() : nullptr;
    p.out = result.data_ptr<float>();
    p.m = m;
    p.n = n;
    p.h = h;
    p.d = d;
    p.q_stride_m = Q.stride(0);
    p.q_stride_h = Q.stride(1);
    p.kv_stride_n = K.stride(0);
    p.weights_stride_m = weights.stride(0);
    p.out_stride_m = result.stride(0);
    p.ks = ks.data_ptr<int32_t>();
    p.ke = ke.data_ptr<int32_t>();
    p.clean_logits = clean_logits;
    const auto stream = at::cuda::getCurrentCUDAStream(Q.get_device());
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
        status = launch(p, resolve(p), stream, prop.maxGridSize[0], prop.maxGridSize[1]);
    }
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits FP8 launch/configuration failed: ", hipGetErrorString(status));
    return result;
}

torch::Tensor mqa_logits_fp8(const torch::Tensor &Q, const torch::Tensor &K,
                             const torch::Tensor &weights, const torch::Tensor &ks,
                             const torch::Tensor &ke, int m, int n, int h, int d,
                             const torch::optional<torch::Tensor> &kv_scale, bool clean_logits,
                             const torch::optional<torch::Tensor> &out) {
    return mqa_logits_fp8_impl(Q, K, weights, ks, ke, m, n, h, d, kv_scale, clean_logits, out, false);
}

torch::Tensor mqa_logits_fp8_ext(const torch::Tensor &q, const torch::Tensor &k,
                                 const torch::Tensor &weights, const torch::Tensor &ks,
                                 const torch::Tensor &ke,
                                 const torch::optional<torch::Tensor> &scale, bool clean) {
    TORCH_CHECK(q.dim() == 3 && k.dim() == 2 && q.size(0) <= INT32_MAX &&
                    k.size(0) <= INT32_MAX, "Expected FP8 Q [T,H,128] and K [L,128]");
    return mqa_logits_fp8_impl(q, k, weights, ks, ke, q.size(0), k.size(0), q.size(1),
                               q.size(2), scale, clean, torch::nullopt, true);
}
} // namespace at::native
