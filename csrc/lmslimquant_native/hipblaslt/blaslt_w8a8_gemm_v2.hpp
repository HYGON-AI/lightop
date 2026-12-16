// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "blaslt_w8a8_common.hpp"

#include <map>
#include <tuple>

namespace hipblaslt_gemm_v2 {

enum class BlockMode {
    block_128x128x1x128 = 1,
    block_64x64x1x64 = 2,
};

enum class GemmPath { Standard, Kme, Fast };

// Keep the V2 thread-local cache for bias-free calls. Never retain a bias
// pointer (including on a failed call). All W8A8 scales are FP32.
inline hipblaslt_gemm::ScopedMatmulDesc& cached_desc(hipblasComputeType_t compute) {
    using hipblaslt_gemm::ScopedMatmulDesc;
    static thread_local std::map<hipblasComputeType_t, std::unique_ptr<ScopedMatmulDesc>> cache;
    auto& desc = cache[compute];
    if (!desc) {
        auto fresh = std::make_unique<ScopedMatmulDesc>();
        fresh->init(compute, HIP_R_32F);
        desc = std::move(fresh);
    }
    return *desc;
}

// Channelwise, KME and blockwise share the same checked setup and launch.
// Inputs arrive in BLAS order: A is the weight, B is the activation.
inline torch::Tensor scaled_gemm(const torch::Tensor& a, const torch::Tensor& b,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        at::ScalarType out_dtype, int64_t m, int64_t n, int64_t k, int64_t batch,
        const std::string& transpose_flag, const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias, GemmPath path,
        std::optional<int> block_flag = std::nullopt) {
    TORCH_CHECK(transpose_flag.size() == 2, "Expected two hipBLASLt transpose flags");
    const auto trans_a = hipblaslt_gemm::get_transpose(transpose_flag[0]);
    const auto trans_b = hipblaslt_gemm::get_transpose(transpose_flag[1]);
    auto mode_a = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    auto mode_b = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    int block_width = 0;
    if (block_flag) {
        TORCH_CHECK(batch == 1, "hipBLASLt blockwise requires batch=1");
        TORCH_CHECK(trans_a == HIPBLAS_OP_N && trans_b == HIPBLAS_OP_N,
                    "hipBLASLt blockwise requires NN");
        TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
                    "hipBLASLt blockwise requires FP8 E4M3FN inputs");
        switch (static_cast<BlockMode>(*block_flag)) {
            case BlockMode::block_128x128x1x128:
                block_width = 128;
                mode_a = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F;
                mode_b = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
                break;
            case BlockMode::block_64x64x1x64:
                block_width = 64;
                mode_a = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK64x64_32F;
                mode_b = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_32F;
                break;
            default:
                TORCH_CHECK(false, "Invalid hipBLASLt block mode: ", *block_flag);
        }
    }
    hipblaslt_gemm::check_inputs(a, b, scale_a, scale_b, m, n, k, batch, trans_a, trans_b,
                                 alpha, beta, bias, out_dtype, block_width);
    const c10::DeviceGuard guard(a.device());
    auto output = at::empty({batch, n, m}, a.options().dtype(out_dtype));
    if (output.numel() == 0) return output;
    auto handle = hipblaslt_gemm::HipBlasLtHandleManager::instance().getHandleForCurrentDevice();
    const auto input_type = a.scalar_type() == at::kChar ? HIP_R_8I : HIP_R_8F_E4M3;
    const auto out_type = out_dtype == at::kHalf ? HIP_R_16F : HIP_R_16BF;
    const auto c_type = input_type == HIP_R_8I && path != GemmPath::Kme ? HIP_R_32I : out_type;
    const auto compute = path == GemmPath::Kme || alpha.scalar_type() == at::kFloat
                       ? HIPBLAS_COMPUTE_32F : HIPBLAS_COMPUTE_32I;

    if (path == GemmPath::Fast) {
        const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
        const auto lda = trans_a == HIPBLAS_OP_N ? m : k;
        const auto ldb = trans_b == HIPBLAS_OP_N ? k : n;
        void* bias_ptr = bias ? bias->data_ptr() : nullptr;
        if (batch == 1) {
            hipblaslt_gemm::check(hipblasLtGemmExQ(handle, trans_a, trans_b, m, n, k,
                    alpha.data_ptr(), a.data_ptr(), input_type, lda, b.data_ptr(), input_type, ldb,
                    beta.data_ptr(), output.data_ptr(), c_type, m, output.data_ptr(), out_type, m,
                    compute, scale_a.data_ptr(), mode_a, scale_b.data_ptr(), mode_b,
                    bias_ptr, out_type, stream), "hipblasLtGemmExQ");
        } else {
            hipblaslt_gemm::check(hipblasLtStridedBatchedGemmExQ(handle, trans_a, trans_b, m, n, k,
                    alpha.data_ptr(), a.data_ptr(), input_type, lda, m * k,
                    b.data_ptr(), input_type, ldb, n * k, beta.data_ptr(),
                    output.data_ptr(), c_type, m, m * n, output.data_ptr(), out_type, m, m * n,
                    batch, compute, scale_a.data_ptr(), mode_a, scale_b.data_ptr(), mode_b,
                    bias_ptr, out_type, stream), "hipblasLtStridedBatchedGemmExQ");
        }
        return output;
    }

    hipblaslt_gemm::ScopedMatmulDesc local_desc;
    if (bias) local_desc.init(compute, HIP_R_32F);
    auto& desc = bias ? local_desc : cached_desc(compute);
    desc.configure(trans_a, trans_b, mode_a, mode_b, scale_a, scale_b, bias, out_type);

    // KME uses FP32 compute/scalars even for INT8 inputs, and C has D's dtype.
    const bool kme = path == GemmPath::Kme;
    float alpha_f = kme ? alpha.item<float>() : 0.0f;
    float beta_f = 0.0f;
    hipblaslt_gemm::run_matmul(handle, desc.desc, m, n, k, batch, trans_a, trans_b,
            input_type, c_type, out_type, kme ? &alpha_f : alpha.data_ptr(),
            kme ? &beta_f : beta.data_ptr(), a, b, output.data_ptr(), output);
    return output;
}

torch::Tensor hipblaslt_gemm_channelwise(const torch::Tensor& d_A, const torch::Tensor& d_B,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        at::ScalarType out_dtype,
        const int64_t m, const int64_t n, const int64_t k, const int64_t batch,
        const std::string& transpose_flag,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias) {
    return scaled_gemm(d_A, d_B, scale_a, scale_b, out_dtype, m, n, k, batch,
                       transpose_flag, alpha, beta, bias, GemmPath::Standard);
}

torch::Tensor hipblaslt_gemm_channelwise_kme(const torch::Tensor& d_A, const torch::Tensor& d_B,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        at::ScalarType out_dtype,
        const int64_t m, const int64_t n, const int64_t k, const int64_t batch,
        const std::string& transpose_flag,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias) {
    return scaled_gemm(d_A, d_B, scale_a, scale_b, out_dtype, m, n, k, batch,
                       transpose_flag, alpha, beta, bias, GemmPath::Kme);
}

torch::Tensor hipblaslt_gemm_channelwise_fast(const torch::Tensor& d_A, const torch::Tensor& d_B,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        at::ScalarType out_dtype,
        const int64_t m, const int64_t n, const int64_t k, const int64_t batch,
        const std::string& transpose_flag,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias) {
    return scaled_gemm(d_A, d_B, scale_a, scale_b, out_dtype, m, n, k, batch,
                       transpose_flag, alpha, beta, bias, GemmPath::Fast);
}

torch::Tensor hipblaslt_gemm_blockwise(const torch::Tensor& d_A, const torch::Tensor& d_B,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        at::ScalarType out_dtype,
        const int64_t m, const int64_t n, const int64_t k, const int64_t batch,
        const std::string& transpose_flag, const int block_flag,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias) {
    return scaled_gemm(d_A, d_B, scale_a, scale_b, out_dtype, m, n, k, batch,
                       transpose_flag, alpha, beta, bias, GemmPath::Standard, block_flag);
}

torch::Tensor hipblaslt_gemm_blockwise_fast(const torch::Tensor& d_A, const torch::Tensor& d_B,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        at::ScalarType out_dtype,
        const int64_t m, const int64_t n, const int64_t k, const int64_t batch,
        const std::string& transpose_flag, const int block_flag,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias) {
    return scaled_gemm(d_A, d_B, scale_a, scale_b, out_dtype, m, n, k, batch,
                       transpose_flag, alpha, beta, bias, GemmPath::Fast, block_flag);
}

namespace per_token_per_tensor_detail {

void check(hipblasStatus_t status) {
    TORCH_CHECK(status == HIPBLAS_STATUS_SUCCESS,
                "LightOp FP8 BLASLt failed with status ", static_cast<int>(status));
}

struct Plan {
    hipblasLtHandle_t handle = nullptr;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
    hipblasLtMatmulPreference_t preference = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
    bool expand_weight_scale = false;
    float alpha = 1.0f, beta = 0.0f;

    ~Plan() {
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
        if (d) hipblasLtMatrixLayoutDestroy(d);
        if (preference) hipblasLtMatmulPreferenceDestroy(preference);
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (handle) hipblasLtDestroy(handle);
    }

    void scales(void* sa, void* sb) {
        check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                              &sa, sizeof(sa)));
        check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                              &sb, sizeof(sb)));
    }

    bool select() {
        hipblasLtMatmulHeuristicResult_t results[8];
        int count = 0;
        auto status = hipblasLtMatmulAlgoGetHeuristic(
            handle, desc, a, b, c, d, preference, 8, results, &count);
        if (status == HIPBLAS_STATUS_NOT_SUPPORTED)
            return false;
        check(status);
        for (int i = 0; i < count; ++i) {
            if (results[i].state == HIPBLAS_STATUS_SUCCESS) {
                algo = results[i].algo;
                workspace_size = results[i].workspaceSize;
                return true;
            }
        }
        return false;
    }

    void init(int64_t m, int64_t n, int64_t k, void* bias, void* sa, void* sb) {
        check(hipblasLtCreate(&handle));
        check(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
        check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
        auto scalar = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        auto vector = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        // BLAS sees W.T @ A.T, so its A scale belongs to the weight.
        check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &scalar, sizeof(scalar)));
        check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &vector, sizeof(vector)));
        scales(sa, sb);
        if (bias) {
            auto epilogue = HIPBLASLT_EPILOGUE_BIAS;
            auto dtype = HIP_R_16BF;
            check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
            check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &dtype, sizeof(dtype)));
            check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
        }
        check(hipblasLtMatrixLayoutCreate(&a, HIP_R_8F_E4M3, k, n, k));
        check(hipblasLtMatrixLayoutCreate(&b, HIP_R_8F_E4M3, k, m, k));
        check(hipblasLtMatrixLayoutCreate(&c, HIP_R_16BF, n, m, n));
        check(hipblasLtMatrixLayoutCreate(&d, HIP_R_16BF, n, m, n));
        check(hipblasLtMatmulPreferenceCreate(&preference));
        size_t limit = 32 * 1024 * 1024;
        check(hipblasLtMatmulPreferenceSetAttribute(
            preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)));
        if (!select()) {
            // Repeating one weight scale does not change its quantization granularity.
            check(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &vector, sizeof(vector)));
            expand_weight_scale = true;
            TORCH_CHECK(select(), "No FP8 per-token/per-tensor BLASLt algorithm for M=", m,
                        ", N=", n, ", K=", k, ", bias=", bias != nullptr);
        }
    }
};

}  // namespace per_token_per_tensor_detail

torch::Tensor hipblaslt_gemm_per_token_per_tensor(
        const torch::Tensor& input, const torch::Tensor& weight,
        const torch::Tensor& activation_scale, const torch::Tensor& weight_scale,
        const std::optional<torch::Tensor>& bias) {
    TORCH_CHECK(input.is_cuda() && weight.device() == input.device()
                && activation_scale.device() == input.device() && weight_scale.device() == input.device()
                && (!bias || bias->device() == input.device()), "FP8 GEMM tensors must share one HCU device");
    TORCH_CHECK(input.scalar_type() == at::kFloat8_e4m3fn && weight.scalar_type() == at::kFloat8_e4m3fn,
                "FP8 GEMM requires E4M3FN inputs");
    TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && input.is_contiguous(),
                "Expected contiguous input[M,K] and column-major weight[K,N]");
    const auto m = input.size(0), k = input.size(1), n = weight.size(1);
    TORCH_CHECK(k > 0 && n > 0 && k % 16 == 0 && n % 16 == 0 && weight.size(0) == k
                && weight.stride(0) == 1 && weight.stride(1) == k,
                "FP8 GEMM requires column-major weight[K,N] and positive K,N divisible by 16");
    TORCH_CHECK(activation_scale.scalar_type() == at::kFloat && activation_scale.is_contiguous()
                && activation_scale.dim() == 2 && activation_scale.size(0) == m && activation_scale.size(1) == 1,
                "activation_scale must be contiguous FP32 [M,1]");
    TORCH_CHECK(weight_scale.scalar_type() == at::kFloat && weight_scale.is_contiguous()
                && weight_scale.numel() == 1 && weight_scale.dim() <= 1,
                "weight_scale must be an FP32 scalar or [1]");
    TORCH_CHECK(!bias || (bias->scalar_type() == at::kBFloat16 && bias->is_contiguous()
                && bias->dim() == 1 && bias->size(0) == n), "bias must be contiguous BF16 [N]");
    const c10::DeviceGuard guard(input.device());
    hipDeviceProp_t properties;
    TORCH_CHECK(hipGetDeviceProperties(&properties, input.get_device()) == hipSuccess);
    std::string arch(properties.gcnArchName);
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx938", "FP8 per-token/per-tensor GEMM currently requires gfx938");
    auto output = torch::empty({m, n}, input.options().dtype(at::kBFloat16));
    if (m == 0)
        return output;

    using per_token_per_tensor_detail::Plan;
    using per_token_per_tensor_detail::check;
    using Key = std::tuple<int, int64_t, int64_t, int64_t, bool>;
    static thread_local std::map<Key, std::unique_ptr<Plan>> plans;
    Key key(input.get_device(), m, n, k, bias.has_value());
    auto it = plans.find(key);
    if (it == plans.end()) {
        hipStreamCaptureStatus capture;
        const auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
        TORCH_CHECK(hipStreamIsCapturing(stream, &capture) == hipSuccess);
        TORCH_CHECK(capture == hipStreamCaptureStatusNone, "Warm up FP8 GEMM shape before graph capture");
        auto plan = std::make_unique<Plan>();
        plan->init(m, n, k, bias ? bias->data_ptr() : nullptr, weight_scale.data_ptr(), activation_scale.data_ptr());
        if (plans.size() >= 16)
            plans.erase(plans.begin());
        it = plans.emplace(key, std::move(plan)).first;
    }
    auto& plan = *it->second;
    auto ws = plan.expand_weight_scale ? weight_scale.reshape({1}).expand({n}).contiguous() : weight_scale;
    plan.scales(ws.data_ptr(), activation_scale.data_ptr());
    if (bias) {
        void* ptr = bias->data_ptr();
        check(hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));
    }
    auto workspace = torch::empty({static_cast<int64_t>(plan.workspace_size)}, input.options().dtype(at::kByte));
    const auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    check(hipblasLtMatmul(plan.handle, plan.desc, &plan.alpha,
                         weight.data_ptr(), plan.a, input.data_ptr(), plan.b, &plan.beta,
                         output.data_ptr(), plan.c, output.data_ptr(), plan.d, &plan.algo,
                         workspace.data_ptr(), plan.workspace_size, stream));
    return output;
}


}  // namespace hipblaslt_gemm_v2
