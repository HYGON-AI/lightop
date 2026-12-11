// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifdef USE_ROCM
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>
#include <climits>
#include <string_view>

namespace at::native {
namespace {

template<int Width, int Threads>
__global__ __launch_bounds__(Threads) void x3_per_token_int8_bf16_kernel(
        const c10::BFloat16* __restrict__ input, int8_t* __restrict__ output,
        float* __restrict__ scales) {
    constexpr int vector_width = 8;
    constexpr int chunks = (Width + Threads * vector_width - 1) / (Threads * vector_width);
    using InputVector = at::native::memory::aligned_vector<uint32_t, vector_width / 2>;
    using OutputVector = at::native::memory::aligned_vector<int8_t, vector_width>;

    const int thread = threadIdx.x;
    const int64_t row_offset = static_cast<int64_t>(blockIdx.x) * Width;
    float values[chunks][vector_width];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < chunks; ++i) {
        const int column = (i * Threads + thread) * vector_width;
        if (column < Width) {
            const auto packed = *reinterpret_cast<const InputVector*>(input + row_offset + column);
#pragma unroll
            for (int j = 0; j < vector_width / 2; ++j) {
                const uint32_t bits = packed.val[j];
                const float low = __uint_as_float(bits << 16);
                const float high = __uint_as_float(bits & 0xffff0000u);
                values[i][2 * j] = low;
                values[i][2 * j + 1] = high;
                maximum = fmaxf(maximum, fmaxf(fabsf(low), fabsf(high)));
            }
        }
    }

    // Reduce each 16-lane row, then gather the four row maxima at wave64 lane 63.
    // DPP row_shr:8/4/2/1, row_bcast:15 and row_bcast:31.
#define X3_DPP_MAX(control, rows) \
    maximum = fmaxf(maximum, __uint_as_float(__builtin_amdgcn_mov_dpp( \
        __float_as_uint(maximum), control, rows, 0xf, 0)))
    X3_DPP_MAX(0x118, 0xf);
    X3_DPP_MAX(0x114, 0xf);
    X3_DPP_MAX(0x112, 0xf);
    X3_DPP_MAX(0x111, 0xf);
    X3_DPP_MAX(0x142, 0xa);
    X3_DPP_MAX(0x143, 0xf);
#undef X3_DPP_MAX
    __shared__ float wave_maxima[Threads / 64];
    if ((thread & 63) == 63) wave_maxima[thread >> 6] = maximum;
    __syncthreads();
    maximum = 0.0f;
#pragma unroll
    for (int wave = 0; wave < Threads / 64; ++wave) {
        maximum = fmaxf(maximum, wave_maxima[wave]);
    }

    maximum = fmaxf(maximum, 1.0e-10f);
    const float inverse = 127.0f / maximum;
    if (thread == 0) scales[blockIdx.x] = maximum / 127.0f;
#pragma unroll
    for (int i = 0; i < chunks; ++i) {
        const int column = (i * Threads + thread) * vector_width;
        if (column < Width) {
            OutputVector packed;
#pragma unroll
            for (int j = 0; j < vector_width; ++j) {
                packed.val[j] = static_cast<int8_t>(nearbyintf(values[i][j] * inverse));
            }
            *reinterpret_cast<OutputVector*>(output + row_offset + column) = packed;
        }
    }
}

template<int Width, int Threads>
void launch_x3_quant(const Tensor& input, Tensor& output, Tensor& scales, int64_t rows) {
    x3_per_token_int8_bf16_kernel<Width, Threads><<<rows, Threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<c10::BFloat16>(), output.data_ptr<int8_t>(), scales.data_ptr<float>());
}
} // namespace

std::vector<Tensor> x3_per_token_int8(const Tensor& input) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.scalar_type() == kBFloat16 &&
                input.is_contiguous(), "X3 token quantization requires a contiguous BF16 GPU matrix");
    const auto width = input.size(1);
    const auto rows = input.size(0);
    TORCH_CHECK(width == 1792 || width == 2048 || width == 4096 || width == 14336, "unsupported X3 FFN width");
    TORCH_CHECK(rows <= INT_MAX, "X3 quantization exceeds the 1-D grid size limit");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0, "X3 quantization requires 16-byte alignment");
    const at::cuda::OptionalCUDAGuard guard(device_of(input));
    static thread_local int checked_device = -1;
    if (checked_device != input.get_device()) {
        hipDeviceProp_t properties{};
        TORCH_CHECK(hipGetDeviceProperties(&properties, input.get_device()) == hipSuccess,
                    "cannot read the HCU device properties");
        const std::string_view name(properties.gcnArchName);
        TORCH_CHECK(properties.warpSize == 64 && name.substr(0, name.find(':')) == "gfx936",
                    "X3 BF16 token quantization requires gfx936 wave64");
        checked_device = input.get_device();
    }
    Tensor output = at::empty_like(input, input.options().dtype(kChar));
    Tensor scales = at::empty({rows, 1}, input.options().dtype(kFloat));
    if (rows != 0) {
        switch (width) {
        case 1792: launch_x3_quant<1792, 256>(input, output, scales, rows); break;
        case 2048: launch_x3_quant<2048, 256>(input, output, scales, rows); break;
        case 4096: launch_x3_quant<4096, 512>(input, output, scales, rows); break;
        case 14336: launch_x3_quant<14336, 512>(input, output, scales, rows); break;
        }
        TORCH_CHECK(hipGetLastError() == hipSuccess, "X3 token quantization launch failed");
    }
    return {output, scales};
}
} // namespace at::native
#endif
