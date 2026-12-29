// SPDX-License-Identifier: Apache-2.0
#include "tp_collective.cuh"

namespace lightop::communication::tp {

__global__ __launch_bounds__(512) void add_rmsnorm_int8_quant_kernel(
    const void* __restrict__ input, const uint16_t* __restrict__ routed,
    const float* __restrict__ residual, const float* __restrict__ weight,
    float* __restrict__ summed, uint16_t* __restrict__ norm, int8_t* __restrict__ quant,
    float* __restrict__ scales, int* __restrict__ counters, int width,
    int residual_stride, float eps) {
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int col = tid * 8, row = blockIdx.x;
    __shared__ float scratch[8];
    __shared__ float inverse_rms, maximum;
    union F8 {
        float a[8];
        float4 v[2];
    };
    union B8 {
        uint16_t a[8];
        uint4 v;
    };
    union Q8 {
        int8_t a[8];
        uint64_t v;
    };
    F8 values, weights;
    B8 norm_values;
    Q8 quant_values;
    float ss = 0.f;
    if (counters && row == 0 && tid == 0) {
        counters[0] = 0;
        counters[1] = 0;
    }
    if (col < width) {
        weights.v[0] = reinterpret_cast<const float4*>(weight + col)[0];
        weights.v[1] = reinterpret_cast<const float4*>(weight + col)[1];
        {
            B8 a, b;
            a.v = *reinterpret_cast<const uint4*>(
                static_cast<const uint16_t*>(input) + row * width + col);
            b.v = *reinterpret_cast<const uint4*>(routed + row * width + col);
            F8 rv;
            rv.v[0] = reinterpret_cast<const float4*>(residual + row * residual_stride + col)[0];
            rv.v[1] = reinterpret_cast<const float4*>(residual + row * residual_stride + col)[1];
#pragma unroll
            for (int j = 0; j < 8; j++)
                values.a[j] = (from_bf16(a.a[j]) + from_bf16(b.a[j])) + rv.a[j];
        }
        if (summed) {
            reinterpret_cast<float4*>(summed + row * width + col)[0] = values.v[0];
            reinterpret_cast<float4*>(summed + row * width + col)[1] = values.v[1];
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            weights.a[j] = 1.f + weights.a[j];
            ss = fmaf(values.a[j], values.a[j], ss);
        }
    }
#pragma unroll
    for (int d = 32; d > 0; d >>= 1)
        ss += __shfl_down(ss, d, 64);
    if (lane == 0)
        scratch[wave] = ss;
    __syncthreads();
    if (tid < 8) {
        ss = scratch[tid];
#pragma unroll
        for (int d = 4; d > 0; d >>= 1)
            ss += __shfl_down(ss, d, 64);
        if (tid == 0)
            inverse_rms = rsqrtf(ss / float(width) + eps);
    }
    __syncthreads();
    float hi = 0.f;
    if (col < width) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            uint16_t y = to_bf16((values.a[j] * inverse_rms) * weights.a[j]);
            values.a[j] = from_bf16(y);
            hi = fmaxf(hi, fabsf(values.a[j]));
            norm_values.a[j] = y;
        }
    }
    if (col < width && norm)
        *reinterpret_cast<uint4*>(norm + row * width + col) = norm_values.v;
#pragma unroll
    for (int d = 32; d > 0; d >>= 1)
        hi = fmaxf(hi, __shfl_down(hi, d, 64));
    if (lane == 0)
        scratch[wave] = hi;
    __syncthreads();
    if (tid < 8) {
        hi = scratch[tid];
#pragma unroll
        for (int d = 4; d > 0; d >>= 1)
            hi = fmaxf(hi, __shfl_down(hi, d, 64));
        if (tid == 0) {
            maximum = fmaxf(hi, 1.e-10f);
            scales[row] = maximum / 127.f;
        }
    }
    __syncthreads();
    if (col < width) {
        float inv = 127.f / maximum;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float y = nearbyintf(values.a[j] * inv);
            // Comparisons preserve the native NaN conversion path.
            y = y > 127.f ? 127.f : y;
            y = y < -128.f ? -128.f : y;
            quant_values.a[j] = static_cast<int8_t>(static_cast<int>(y));
        }
        *reinterpret_cast<uint64_t*>(quant + row * width + col) = quant_values.v;
    }
}

void add_rmsnorm_int8_quant_out(
    hipStream_t stream, void* x, void* routed, void* residual, void* weight, void* summed,
    void* quant, void* scales, void* counters, int rows, int stride, float eps) {
    add_rmsnorm_int8_quant_kernel<<<rows, 512, 0, stream>>>(
        x, static_cast<uint16_t*>(routed), static_cast<float*>(residual),
        static_cast<float*>(weight), static_cast<float*>(summed), nullptr,
        static_cast<int8_t*>(quant), static_cast<float*>(scales), static_cast<int*>(counters),
        4096, stride, eps);
}
}  // namespace lightop::communication::tp
