// SPDX-License-Identifier: Apache-2.0
#include "tp_collective.cuh"

namespace lightop::communication::tp {
__device__ __forceinline__ float ogf_from_bf16(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ __forceinline__ uint16_t ogf_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    return isnan(x) ? uint16_t(0x7fc0) : uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

template <int ngpus, int Replicas, bool DeferEnd, typename Peers>
__global__ __launch_bounds__(512) void owner_gather_release(
    Peers peers, int rank, int rows, int offset, uint4 *global_quant,
    uint32_t *global_scales, const void *__restrict__ input, const uint16_t *__restrict__ routed,
    const float *__restrict__ residual, const float *__restrict__ weight, float *__restrict__ summed,
    uint16_t *__restrict__ norm, int *__restrict__ counters, int width, int residual_stride, float eps) {
    const int replica = blockIdx.x / rows;
    const int replica_offset = replica * rows * (width + 16);
    if (replica != 0) {
        summed = nullptr;
        counters = nullptr;
    }
    char *stage =
        const_cast<char *>(reinterpret_cast<const char *>(peers[rank])) + offset + replica_offset;
    int8_t *quant = reinterpret_cast<int8_t *>(stage);
    float *scales = reinterpret_cast<float *>(stage + rows * width);
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int col = tid * 8, row = blockIdx.x % rows;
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
        weights.v[0] = reinterpret_cast<const float4 *>(weight + col)[0];
        weights.v[1] = reinterpret_cast<const float4 *>(weight + col)[1];
        if constexpr (true) {
            B8 a, b;
            a.v = *reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(input) + row * width +
                                                   col);
            b.v = *reinterpret_cast<const uint4 *>(routed + row * width + col);
            F8 rv;
            rv.v[0] = reinterpret_cast<const float4 *>(residual + row * residual_stride + col)[0];
            rv.v[1] = reinterpret_cast<const float4 *>(residual + row * residual_stride + col)[1];
#pragma unroll
            for (int j = 0; j < 8; j++)
                values.a[j] = (ogf_from_bf16(a.a[j]) + ogf_from_bf16(b.a[j])) + rv.a[j];
        } else {
            values.v[0] = reinterpret_cast<const float4 *>(static_cast<const float *>(input) +
                                                           row * width + col)[0];
            values.v[1] = reinterpret_cast<const float4 *>(static_cast<const float *>(input) +
                                                           row * width + col)[1];
        }
        if (summed) {
            reinterpret_cast<float4 *>(summed + row * width + col)[0] = values.v[0];
            reinterpret_cast<float4 *>(summed + row * width + col)[1] = values.v[1];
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
            uint16_t y = ogf_to_bf16((values.a[j] * inverse_rms) * weights.a[j]);
            values.a[j] = ogf_from_bf16(y);
            hi = fmaxf(hi, fabsf(values.a[j]));
            norm_values.a[j] = y;
        }
    }
    if (col < width && norm)
        *reinterpret_cast<uint4 *>(norm + row * width + col) = norm_values.v;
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
        *reinterpret_cast<uint64_t *>(quant + row * width + col) = quant_values.v;
    }

    // Every producing thread completes its uncached staging writes before
    // the CTA's release flag. Every consumer acquires all four source rows.
    sync_peers<ngpus, Phase::Publish>(peers, rank);
    constexpr int sources = ngpus / Replicas;
    constexpr int lanes = 512 / sources;
    const int src = replica * sources + tid / lanes, index = tid % lanes;
    const char *remote = reinterpret_cast<const char *>(peers[src]) + offset + replica_offset;
    const uint4 *qrow = reinterpret_cast<const uint4 *>(remote + row * width);
    for (int v = index; v < width / 16; v += lanes)
        global_quant[(src * rows + row) * (width / 16) + v] = qrow[v];
    if (tid < sources) {
        const int scale_src = replica * sources + tid;
        const char *scale_remote =
            reinterpret_cast<const char *>(peers[scale_src]) + offset + replica_offset;
        global_scales[scale_src * rows + row] =
            reinterpret_cast<const uint32_t *>(scale_remote + rows * width)[row];
    }
    if constexpr (!DeferEnd)
        sync_peers<ngpus, Phase::Finish>(peers, rank);
    else
        __syncthreads();
}

void owner_gather_release_out(
    hipStream_t stream, PeerGroup group, int rank, void *shared, void *routed,
    void *residual, void *weight, void *summed, void *result, void *scales, void *counters,
    int rows, int stride, float eps, int offset, bool defer_end, int replicas) {
    if ((rows < 1 || rows > 16) || stride < 4096 || stride % 4 ||
        offset < (5 << 20) || offset % 256 ||
        offset > (16 << 20) - rows * (4096 + 16) * replicas)
        throw std::invalid_argument("owner gather requires reserved TP4 FULL64 row slots");
    // Fabric reserves the upper portion of its 32 MiB input for Graph slots.
    if (!group.ipc && offset) offset += 16 << 20;
    dispatch_peers(group, rank, [&](auto peers) {
    #define LAUNCH_OWNER_GATHER(R, D)                                                                          \
        owner_gather_release<4, R, D><<<dim3(rows * R), dim3(512), 0, stream>>>(               \
            peers, rank, rows, offset, static_cast<uint4 *>(result),          \
            static_cast<uint32_t *>(scales), shared, static_cast<const uint16_t *>(routed),                 \
            static_cast<const float *>(residual), static_cast<const float *>(weight),                       \
            static_cast<float *>(summed), nullptr, static_cast<int *>(counters), 4096, stride, eps)
        if (replicas == 1) {
            if (defer_end) LAUNCH_OWNER_GATHER(1, true);
            else LAUNCH_OWNER_GATHER(1, false);
        } else {
            if (defer_end) LAUNCH_OWNER_GATHER(2, true);
            else LAUNCH_OWNER_GATHER(2, false);
        }
    #undef LAUNCH_OWNER_GATHER
    });
    auto error = hipGetLastError();
    if (error != hipSuccess)
        throw std::runtime_error(hipGetErrorString(error));
}
}  // namespace lightop::communication::tp
