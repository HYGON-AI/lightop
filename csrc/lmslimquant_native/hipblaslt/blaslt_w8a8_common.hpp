// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_bf16.h>
#include <library_types.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>

#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hipblaslt_gemm {

// Only this exception is eligible for a Python fallback. In particular, an
// unsuccessful query with count == 0 is NOT necessarily a missing algorithm.
struct Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void check(hipblasStatus_t status, const char* op) {
    if (status == HIPBLAS_STATUS_NOT_SUPPORTED) {
        throw Unavailable(std::string(op) + ": HIPBLAS_STATUS_NOT_SUPPORTED");
    }
    TORCH_CHECK(status == HIPBLAS_STATUS_SUCCESS, op, " failed with hipBLASLt status ",
                static_cast<int>(status));
}

// Destructors must not mask an exception already in flight.
inline void check_cleanup(hipblasStatus_t status, const char* op) noexcept {
    if (status != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s failed with hipBLASLt status %d\n", op, static_cast<int>(status));
    }
}

class HipBlasLtHandleManager {
public:
    static HipBlasLtHandleManager& instance() {
        static HipBlasLtHandleManager mgr;
        return mgr;
    }

    // The caller holds a DeviceGuard for dev; avoid a second HIP device query.
    hipblasLtHandle_t getHandleForGuardedDevice(int dev) {
        TORCH_CHECK(dev >= 0 && static_cast<size_t>(dev) < handles.size(), "Invalid HIP device");
        std::call_once(*init_flags[dev], [&](){
            check(hipblasLtCreate(&handles[dev]), "hipblasLtCreate");
        });
        return handles[dev];
    }

private:
    HipBlasLtHandleManager() {
        int device_count = 0;
        TORCH_CHECK(hipGetDeviceCount(&device_count) == hipSuccess, "hipGetDeviceCount failed");
        handles.resize(device_count);
        init_flags.resize(device_count);
        for (int i = 0; i < device_count; i++) {
            init_flags[i] = std::make_unique<std::once_flag>();
        }
    }

    ~HipBlasLtHandleManager() {
        for (auto& h : handles) {
            if (h != nullptr) {
                check_cleanup(hipblasLtDestroy(h), "hipblasLtDestroy");
            }
        }
    }

    std::vector<hipblasLtHandle_t> handles;
    std::vector<std::unique_ptr<std::once_flag>> init_flags;
};

inline hipblasOperation_t get_transpose(char trans) {
    if (trans == 'N' || trans == 'n') return HIPBLAS_OP_N;
    TORCH_CHECK(trans == 'T' || trans == 't', "Invalid hipBLASLt transpose flag: ", trans);
    return HIPBLAS_OP_T;
}

// Validate buffers before querying the library: an invalid input must not be
// misclassified as an unsupported algorithm and retried with a different backend.
inline void check_inputs(const torch::Tensor& a, const torch::Tensor& b,
        const torch::Tensor& scale_a, const torch::Tensor& scale_b,
        int64_t m, int64_t n, int64_t k, int64_t batch,
        hipblasOperation_t trans_a, hipblasOperation_t trans_b,
        const torch::Tensor& alpha, const torch::Tensor& beta,
        const std::optional<torch::Tensor>& bias, at::ScalarType out_dtype, int block_width = 0) {
    TORCH_CHECK(m >= 0 && n >= 0 && k > 0 && batch > 0 && batch <= std::numeric_limits<int32_t>::max(),
                "Invalid hipBLASLt dimensions or batch");
    TORCH_CHECK(a.scalar_type() == b.scalar_type() &&
                (a.scalar_type() == at::kChar || a.scalar_type() == at::kFloat8_e4m3fn),
                "hipBLASLt W8A8 expects matching INT8 or FP8 E4M3FN inputs");
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16,
                "hipBLASLt W8A8 expects FP16 or BF16 output");
    auto matrix = [batch](const torch::Tensor& t, int64_t rows, int64_t cols) {
        return ((t.dim() == 2 && batch == 1) || (t.dim() == 3 && t.size(0) == batch)) &&
               t.size(-2) == rows && t.size(-1) == cols && t.is_contiguous();
    };
    TORCH_CHECK(matrix(a, trans_a == HIPBLAS_OP_T ? m : k, trans_a == HIPBLAS_OP_T ? k : m) &&
                matrix(b, trans_b == HIPBLAS_OP_N ? n : k, trans_b == HIPBLAS_OP_N ? k : n),
                "hipBLASLt input shapes, batch or layout mismatch");
    TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_b.scalar_type() == at::kFloat &&
                scale_a.is_contiguous() && scale_b.is_contiguous(), "Expected contiguous FP32 scales");
    if (block_width) {
        const auto kb = (k - 1) / block_width + 1;
        const auto mb = m / block_width + (m % block_width != 0);
        TORCH_CHECK(matrix(scale_a, kb, mb) && matrix(scale_b, n, kb), "Invalid blockwise scale shapes");
    } else {
        TORCH_CHECK((scale_a.numel() == m || scale_a.numel() == batch * m) &&
                    (scale_b.numel() == n || scale_b.numel() == batch * n), "Invalid channelwise scale sizes");
    }
    TORCH_CHECK(!bias || (bias->scalar_type() == out_dtype && bias->is_contiguous() &&
                (bias->numel() == m || bias->numel() == batch * m)), "Invalid hipBLASLt bias");
    TORCH_CHECK(alpha.device().is_cpu() && beta.device().is_cpu() && alpha.numel() == 1 && beta.numel() == 1 &&
                alpha.scalar_type() == beta.scalar_type() && beta.const_data_ptr() != nullptr &&
                ((beta.scalar_type() == at::kInt && *beta.const_data_ptr<int32_t>() == 0) ||
                 (beta.scalar_type() == at::kFloat && *beta.const_data_ptr<float>() == 0.0f)),
                "Expected CPU INT32/FP32 scalars with beta=0");
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.device() == scale_a.device() &&
                a.device() == scale_b.device() && (!bias || bias->device() == a.device()),
                "hipBLASLt tensors must share one HCU device");
}

struct ScopedMatrixLayout {
    hipblasLtMatrixLayout_t layout = nullptr;
    ScopedMatrixLayout() = default;
    ScopedMatrixLayout(const ScopedMatrixLayout&) = delete;
    ScopedMatrixLayout& operator=(const ScopedMatrixLayout&) = delete;
    ~ScopedMatrixLayout() {
        if (layout) check_cleanup(hipblasLtMatrixLayoutDestroy(layout), "hipblasLtMatrixLayoutDestroy");
    }

    void init(hipDataType type, int64_t rows, int64_t cols, int32_t batch) {
        check(hipblasLtMatrixLayoutCreate(&layout, type, rows, cols, rows), "hipblasLtMatrixLayoutCreate");
        if (batch > 1) {
            int64_t stride = rows * cols;
            check(hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                  &batch, sizeof(batch)), "hipblasLtMatrixLayoutSetAttribute(batch_count)");
            check(hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                  &stride, sizeof(stride)), "hipblasLtMatrixLayoutSetAttribute(batch_offset)");
        }
    }
};

struct ScopedMatmulDesc {
    hipblasLtMatmulDesc_t desc = nullptr;
    ScopedMatmulDesc() = default;
    ScopedMatmulDesc(const ScopedMatmulDesc&) = delete;
    ScopedMatmulDesc& operator=(const ScopedMatmulDesc&) = delete;
    ~ScopedMatmulDesc() {
        if (desc) check_cleanup(hipblasLtMatmulDescDestroy(desc), "hipblasLtMatmulDescDestroy");
    }

    void init(hipblasComputeType_t compute_type, hipDataType scale_type) {
        check(hipblasLtMatmulDescCreate(&desc, compute_type, scale_type), "hipblasLtMatmulDescCreate");
    }

    template <typename Attribute, typename T>
    void set(Attribute attr, T value) {
        check(hipblasLtMatmulDescSetAttribute(desc, attr, &value, sizeof(value)),
              "hipblasLtMatmulDescSetAttribute");
    }

    void configure(hipblasOperation_t trans_a, hipblasOperation_t trans_b,
                   hipblasLtMatmulMatrixScale_t mode_a, hipblasLtMatmulMatrixScale_t mode_b,
                   const torch::Tensor& scale_a, const torch::Tensor& scale_b,
                   const std::optional<torch::Tensor>& bias, hipDataType out_type) {
        set(HIPBLASLT_MATMUL_DESC_TRANSA, trans_a);
        set(HIPBLASLT_MATMUL_DESC_TRANSB, trans_b);
        set(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, mode_a);
        set(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, mode_b);
        set(HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale_a.data_ptr());
        set(HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, scale_b.data_ptr());
        if (bias) {
            set(HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, out_type);
            set(HIPBLASLT_MATMUL_DESC_BIAS_POINTER, bias->data_ptr());
        }
        set(HIPBLASLT_MATMUL_DESC_EPILOGUE, bias ? HIPBLASLT_EPILOGUE_BIAS : HIPBLASLT_EPILOGUE_DEFAULT);
    }
};

// The caller owns the descriptor until a successful launch. Any exception
// destroys it, and a reentrant call cannot see partially configured state.
// Keep bias-free and biased descriptors separate (#232); configure() rewrites
// all scale pointers and, for the biased slot, the bias pointer and dtype.
class MatmulDescSlot {
public:
    std::unique_ptr<ScopedMatmulDesc> acquire(int device, hipblasComputeType_t compute) {
        if (idle_ && device_ == device && compute_ == compute) return std::move(idle_);
        auto desc = std::make_unique<ScopedMatmulDesc>();
        desc->init(compute, HIP_R_32F);
        return desc;
    }

    void release(int device, hipblasComputeType_t compute, std::unique_ptr<ScopedMatmulDesc> desc) {
        device_ = device;
        compute_ = compute;
        idle_ = std::move(desc);
    }

private:
    int device_ = -1;
    hipblasComputeType_t compute_{};
    std::unique_ptr<ScopedMatmulDesc> idle_;
};

struct ScopedMatmulPreference {
    hipblasLtMatmulPreference_t pref = nullptr;
    ScopedMatmulPreference() = default;
    ScopedMatmulPreference(const ScopedMatmulPreference&) = delete;
    ScopedMatmulPreference& operator=(const ScopedMatmulPreference&) = delete;
    ~ScopedMatmulPreference() {
        if (pref) check_cleanup(hipblasLtMatmulPreferenceDestroy(pref), "hipblasLtMatmulPreferenceDestroy");
    }
};

// All dimensions and strides here are in hipBLASLt's column-major order.
inline void run_matmul(hipblasLtHandle_t handle, hipblasLtMatmulDesc_t desc,
        int64_t m, int64_t n, int64_t k, int32_t batch,
        hipblasOperation_t trans_a, hipblasOperation_t trans_b,
        hipDataType input_type, hipDataType c_type, hipDataType out_type,
        const void* alpha, const void* beta, const torch::Tensor& a, const torch::Tensor& b,
        const void* c, const torch::Tensor& output) {
    ScopedMatrixLayout mat_a, mat_b, mat_c, mat_d;
    mat_a.init(input_type, trans_a == HIPBLAS_OP_N ? m : k, trans_a == HIPBLAS_OP_N ? k : m, batch);
    mat_b.init(input_type, trans_b == HIPBLAS_OP_N ? k : n, trans_b == HIPBLAS_OP_N ? n : k, batch);
    mat_c.init(c_type, m, n, batch);
    mat_d.init(out_type, m, n, batch);

    ScopedMatmulPreference pref;
    check(hipblasLtMatmulPreferenceCreate(&pref.pref), "hipblasLtMatmulPreferenceCreate");
    size_t limit = 0;
    check(hipblasLtMatmulPreferenceSetAttribute(pref.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
          &limit, sizeof(limit)), "hipblasLtMatmulPreferenceSetAttribute");
    hipblasLtMatmulHeuristicResult_t result{};
    int count = 0;
    check(hipblasLtMatmulAlgoGetHeuristic(handle, desc, mat_a.layout, mat_b.layout, mat_c.layout,
          mat_d.layout, pref.pref, 1, &result, &count), "hipblasLtMatmulAlgoGetHeuristic");
    if (count == 0) {
        throw Unavailable("hipblasLtMatmulAlgoGetHeuristic returned no algorithm");
    }
    TORCH_CHECK(count == 1, "Invalid hipBLASLt algorithm count: ", count);
    check(result.state, "hipblasLtMatmulAlgoGetHeuristic result");
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    check(hipblasLtMatmul(handle, desc, alpha, a.data_ptr(), mat_a.layout, b.data_ptr(), mat_b.layout,
          beta, c, mat_c.layout, output.data_ptr(), mat_d.layout, &result.algo, nullptr, 0, stream),
          "hipblasLtMatmul");
}

}  // namespace hipblaslt_gemm
