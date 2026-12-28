// SPDX-License-Identifier: Apache-2.0
#include "tp_collective.cuh"

namespace lightop::communication::tp {
__device__ __forceinline__ float rsn_from_bf16(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ __forceinline__ uint16_t rsn_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    return isnan(x) ? uint16_t(0x7fc0) : uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

template <int ngpus, bool DeferEnd, typename Peers>
__global__ __launch_bounds__(512) void rs_norm(
    Peers peers, int rank, int rows, int offset,
    const float *__restrict__ residual, const float *__restrict__ weight, float *__restrict__ summed,
    uint16_t *__restrict__ norm, int8_t *__restrict__ quant, float *__restrict__ scales, int width,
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
    const B8 *ptrs[ngpus];
#pragma unroll
    for (int i = 0; i < ngpus; ++i)
        ptrs[i] = reinterpret_cast<const B8 *>(peers[(rank + i) % ngpus] + offset);
    sync_peers<ngpus, Phase::Start>(peers, rank);
    if (col < width) {
        weights.v[0] = reinterpret_cast<const float4 *>(weight + col)[0];
        weights.v[1] = reinterpret_cast<const float4 *>(weight + col)[1];
        B8 reduced;
        int reduce_index = (rank * rows + row) * 512 + tid;
        asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0\n\ts_nop 1"
                     : "+v"(reduce_index)
                     :
                     : "memory");
        // Add peers in the original rank-relative order, then round once to BF16.
#ifdef LIGHTOP_STEP5_AITER_FABRIC
        if constexpr (std::is_same_v<Peers, FabricPeers>) {
            using P = opus::vector_t<opus::bf16_t, 8>;
            using A = opus::vector_t<opus::fp32_t, 8>;
            const P* vec[ngpus];
#pragma unroll
            for (int i = 0; i < ngpus; ++i)
                vec[i] = reinterpret_cast<const P*>(ptrs[i]);
            P value = aiter::packed_reduce<P, ngpus, A>(vec, reduce_index);
            reduced.v = __builtin_bit_cast(uint4, value);
        } else
#endif
        {
            B8 inputs[ngpus];
#pragma unroll
            for (int i = 0; i < ngpus; ++i)
                inputs[i].v = ptrs[i][reduce_index].v;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x = rsn_from_bf16(inputs[0].a[j]);
#pragma unroll
                for (int i = 1; i < ngpus; ++i)
                    x += rsn_from_bf16(inputs[i].a[j]);
                reduced.a[j] = rsn_to_bf16(x);
            }
        }
        asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 3\n\ts_nop 1"
                     : "+v"(reduced.v.x), "+v"(reduced.v.y), "+v"(reduced.v.z), "+v"(reduced.v.w)
                     :
                     : "memory");
        F8 rv;
        rv.v[0] = reinterpret_cast<const float4 *>(residual + row * residual_stride + col)[0];
        rv.v[1] = reinterpret_cast<const float4 *>(residual + row * residual_stride + col)[1];
#pragma unroll
        for (int j = 0; j < 8; j++)
            values.a[j] = rsn_from_bf16(reduced.a[j]) + rv.a[j];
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
            uint16_t y = rsn_to_bf16((values.a[j] * inverse_rms) * weights.a[j]);
            values.a[j] = rsn_from_bf16(y);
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
    if constexpr (!DeferEnd)
        sync_peers<ngpus, Phase::Finish>(peers, rank);
    else
        __syncthreads();
}

bool fabric_available() {
#ifdef LIGHTOP_STEP5_AITER_FABRIC
    return true;
#else
    return false;
#endif
}

void rs_norm_out(hipStream_t stream, PeerGroup group, int rank, void *residual,
                         void *weight, void *summed, void *norm, void *quant, void *scales, int rows,
                         int residual_stride, float eps, int offset, bool defer_end) {
    const bool slots = offset == (4 << 20) || offset == (4 << 20) + (512 << 10);
    if ((!slots && (offset || defer_end)) || rows < 1 || rows > (slots ? 16 : 80))
        throw std::invalid_argument("invalid TP RS rows or slot");
    // Fabric reserves the upper portion of its 32 MiB input for Graph slots.
    if (!group.ipc && offset) offset += 16 << 20;
    dispatch_peers(group, rank, [&](auto peers) {
    #define LAUNCH_RS_SLOTS(D)                                                                              \
        rs_norm<4, D><<<dim3(rows), dim3(512), 0, stream>>>(                                          \
            peers, rank, rows, offset, static_cast<const float *>(residual),  \
            static_cast<const float *>(weight), static_cast<float *>(summed),                               \
            static_cast<uint16_t *>(norm), static_cast<int8_t *>(quant), static_cast<float *>(scales),      \
            4096, residual_stride, eps)
        if (defer_end) {
            LAUNCH_RS_SLOTS(true);
        } else {
            LAUNCH_RS_SLOTS(false);
        }
    #undef LAUNCH_RS_SLOTS
    });
}
}  // namespace lightop::communication::tp
