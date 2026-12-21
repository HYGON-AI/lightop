// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "blaslt_w8a8_common.hpp"

namespace hipblaslt_gemm {

inline void w8a8_gemm_impl(const torch::Tensor& mat_a, const torch::Tensor& mat_b,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        torch::Tensor& output,
        const int64_t m, const int64_t n, const int64_t k, const int64_t batch,
        const std::string& transpose_flag,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias,
        hipDataType out_type) {

    // Legacy arguments are (weight, activation) but m,n are in public order.
    TORCH_CHECK(transpose_flag == "TN", "W8A8 requires TN in hipBLASLt order");
    TORCH_CHECK(batch == 1, "Legacy W8A8 requires batch=1");
    TORCH_CHECK(mat_a.scalar_type() == at::kChar && alpha.scalar_type() == at::kInt,
                "Legacy W8A8 requires INT8 inputs and INT32 alpha");
    const auto dtype = out_type == HIP_R_16F ? at::kHalf : at::kBFloat16;
    check_inputs(mat_a, mat_b, scale_a, scale_b, n, m, k, batch, HIPBLAS_OP_T, HIPBLAS_OP_N,
                 alpha, beta, bias, dtype);
    TORCH_CHECK(output.device() == mat_a.device() && output.scalar_type() == dtype && output.is_contiguous() &&
                output.dim() == 2 && output.size(0) == m && output.size(1) == n, "Invalid legacy W8A8 output");
    if (output.numel() == 0) return;
    const c10::DeviceGuard guard(mat_a.device());
    auto handle = HipBlasLtHandleManager::instance().getHandleForGuardedDevice(mat_a.get_device());

    static thread_local MatmulDescSlot slots[2];
    auto& slot = slots[bias.has_value()];
    auto desc = slot.acquire(mat_a.get_device(), HIPBLAS_COMPUTE_32I);
    const auto mode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    desc->configure(HIPBLAS_OP_T, HIPBLAS_OP_N, mode, mode, scale_a, scale_b, bias, out_type);
    // Legacy INT32 C is unused (beta == 0); retain the existing placeholder.
    run_matmul(handle, desc->desc, n, m, k, batch, HIPBLAS_OP_T, HIPBLAS_OP_N,
               HIP_R_8I, HIP_R_32I, out_type, alpha.data_ptr(), beta.data_ptr(),
               mat_a, mat_b, reinterpret_cast<void*>(0x01), output);
    slot.release(mat_a.get_device(), HIPBLAS_COMPUTE_32I, std::move(desc));
}

void w8a8_fp16_gemm(const torch::Tensor& mat_a, const torch::Tensor& mat_b,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        torch::Tensor& output,
        const int64_t m, const int64_t n, const int64_t k, const int64_t batch,
        const std::string& transpose_flag,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias) {
    w8a8_gemm_impl(mat_a, mat_b, scale_a, scale_b, output,
            m, n, k, batch, transpose_flag, alpha, beta, bias, HIP_R_16F);
}

void w8a8_bf16_gemm(const torch::Tensor& mat_a, const torch::Tensor& mat_b,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        torch::Tensor& output,
        const int64_t m, const int64_t n, const int64_t k, const int64_t batch,
        const std::string& transpose_flag,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias) {
    w8a8_gemm_impl(mat_a, mat_b, scale_a, scale_b, output,
            m, n, k, batch, transpose_flag, alpha, beta, bias, HIP_R_16BF);
}
} // hipblaslt_gemm
