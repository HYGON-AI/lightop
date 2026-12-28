// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kNumRanks = 8;

template <typename VecT>
__global__ void __launch_bounds__(256) stage_copy_kernel(
    VecT* __restrict__ dst,
    const VecT* __restrict__ src,
    int64_t nvec) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < nvec; i += stride) {
        dst[i] = src[i];
    }
    return;
}

__global__ void __launch_bounds__(64) ipc_barrier_kernel(
    int32_t* __restrict__ sig0) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        int ticket = atomicAdd_system(&sig0[0], 1);
        int gen = (ticket / kNumRanks) + 1;
        if ((ticket % kNumRanks) == (kNumRanks - 1)) {
            __threadfence_system();
            __hip_atomic_store(
                &sig0[1], gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        } else {
            while (__hip_atomic_load(
                       &sig0[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < gen) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    return;
}

template <typename VecT>
__global__ void __launch_bounds__(256) ipc_pull_rank_major_kernel(
    VecT* __restrict__ dst_base,
    const VecT* __restrict__ local_src,
    const uint64_t* __restrict__ peer_bufs,
    int rank,
    int64_t slot_byte_offset,
    int64_t nvec) {
    const int p = (rank + static_cast<int>(blockIdx.y)) & (kNumRanks - 1);
    const VecT* __restrict__ src =
        (p == rank)
            ? local_src
            : reinterpret_cast<const VecT*>(peer_bufs[p] + static_cast<uint64_t>(slot_byte_offset));
    VecT* __restrict__ dst = dst_base + static_cast<int64_t>(p) * nvec;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < nvec; i += stride) {
        dst[i] = src[i];
    }
    return;
}

template <typename VecT>
__global__ void __launch_bounds__(256) ipc_pull_interleave_kernel(
    VecT* __restrict__ dst_base,
    const VecT* __restrict__ local_src,
    const uint64_t* __restrict__ peer_bufs,
    int rank,
    int64_t slot_byte_offset,
    int64_t nvec,
    int64_t row_vecs) {
    const int p = (rank + static_cast<int>(blockIdx.y)) & (kNumRanks - 1);
    const VecT* __restrict__ src =
        (p == rank)
            ? local_src
            : reinterpret_cast<const VecT*>(peer_bufs[p] + static_cast<uint64_t>(slot_byte_offset));
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < nvec; i += stride) {
        int64_t row = i / row_vecs;
        int64_t col = i - row * row_vecs;
        dst_base[(row * kNumRanks + p) * row_vecs + col] = src[i];
    }
    return;
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) int lightop_ipc_alloc_finegrained(int64_t nbytes, void** ptr_out) {
    void* ptr = nullptr;
    hipError_t rc = hipExtMallocWithFlags(
        &ptr, static_cast<size_t>(nbytes), hipDeviceMallocFinegrained);
    if (rc != hipSuccess) return static_cast<int>(rc);
    rc = hipMemset(ptr, 0, static_cast<size_t>(nbytes));
    if (rc != hipSuccess) {
        hipFree(ptr);
        return static_cast<int>(rc);
    }
    *ptr_out = ptr;
    return 0;
}

__attribute__((visibility("default"))) int lightop_ipc_alloc_uncached(int64_t nbytes, void** ptr_out) {
    void* ptr = nullptr;
    hipError_t rc = hipExtMallocWithFlags(
        &ptr, static_cast<size_t>(nbytes), hipDeviceMallocUncached);
    if (rc != hipSuccess) return static_cast<int>(rc);
    rc = hipMemset(ptr, 0, static_cast<size_t>(nbytes));
    if (rc != hipSuccess) {
        hipFree(ptr);
        return static_cast<int>(rc);
    }
    *ptr_out = ptr;
    return 0;
}

__attribute__((visibility("default"))) int lightop_ipc_free(void* ptr) {
    return static_cast<int>(hipFree(ptr));
}

__attribute__((visibility("default"))) int lightop_ipc_get_handle(void* ptr, void* handle_out, int64_t* offset_out) {
    hipDeviceptr_t base = 0;
    size_t length = 0;
    hipError_t rc = hipMemGetAddressRange(&base, &length, reinterpret_cast<hipDeviceptr_t>(ptr));
    if (rc != hipSuccess) return static_cast<int>(rc);
    *offset_out = static_cast<int64_t>(
        reinterpret_cast<uint8_t*>(ptr) - reinterpret_cast<uint8_t*>(base));
    hipIpcMemHandle_t handle{};
    rc = hipIpcGetMemHandle(&handle, reinterpret_cast<void*>(base));
    if (rc != hipSuccess) return static_cast<int>(rc);
    std::memcpy(handle_out, &handle, sizeof(handle));
    return 0;
}

__attribute__((visibility("default"))) int lightop_ipc_open_handle(const void* handle_in, int64_t offset, void** base_out, void** ptr_out) {
    hipIpcMemHandle_t handle{};
    std::memcpy(&handle, handle_in, sizeof(handle));
    void* base = nullptr;
    hipError_t rc = hipIpcOpenMemHandle(&base, handle, hipIpcMemLazyEnablePeerAccess);
    if (rc != hipSuccess) return static_cast<int>(rc);
    *base_out = base;
    *ptr_out = reinterpret_cast<uint8_t*>(base) + offset;
    return 0;
}

__attribute__((visibility("default"))) int lightop_ipc_close_handle(void* base_ptr) {
    return static_cast<int>(hipIpcCloseMemHandle(base_ptr));
}

__attribute__((visibility("default"))) int lightop_ipc_handle_size() {
    return static_cast<int>(sizeof(hipIpcMemHandle_t));
}

__attribute__((visibility("default"))) int lightop_ipc_allgather(
    void* output,
    const void* input,
    void* local_slot_buf,
    const uint64_t* peer_bufs_dev,
    int32_t* sig0_dev,
    int rank,
    int64_t slot_byte_offset,
    int64_t nbytes,
    int64_t row_bytes,
    int interleave,
    void* stream_ptr) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(input);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(output);
    const uintptr_t buf_addr = reinterpret_cast<uintptr_t>(local_slot_buf);
    const bool use_vec16 =
        ((nbytes & 15) == 0) &&
        ((in_addr & 15) == 0) &&
        ((out_addr & 15) == 0) &&
        ((buf_addr & 15) == 0) &&
        ((slot_byte_offset & 15) == 0) &&
        (!interleave || ((row_bytes & 15) == 0));

    if (use_vec16) {
        const int64_t nvec = nbytes >> 4;
        const int blocks = static_cast<int>(
            nvec < 256 ? 1 : (nvec + 255) / 256 > 256 ? 256 : (nvec + 255) / 256);
        const int pull_blocks = static_cast<int>(
            nvec < 256 ? 1 : (nvec + 255) / 256 > 64 ? 64 : (nvec + 255) / 256);
        hipLaunchKernelGGL(
            stage_copy_kernel<uint4>, dim3(blocks), dim3(256), 0, stream,
            reinterpret_cast<uint4*>(local_slot_buf),
            reinterpret_cast<const uint4*>(input),
            nvec);
        hipLaunchKernelGGL(
            ipc_barrier_kernel, dim3(1), dim3(64), 0, stream, sig0_dev);
        if (interleave) {
            const int64_t row_vecs = row_bytes >> 4;
            hipLaunchKernelGGL(
                ipc_pull_interleave_kernel<uint4>,
                dim3(pull_blocks, kNumRanks), dim3(256), 0, stream,
                reinterpret_cast<uint4*>(output),
                reinterpret_cast<const uint4*>(input),
                peer_bufs_dev, rank, slot_byte_offset, nvec, row_vecs);
        } else {
            hipLaunchKernelGGL(
                ipc_pull_rank_major_kernel<uint4>,
                dim3(pull_blocks, kNumRanks), dim3(256), 0, stream,
                reinterpret_cast<uint4*>(output),
                reinterpret_cast<const uint4*>(input),
                peer_bufs_dev, rank, slot_byte_offset, nvec);
        }
    } else {
        const int64_t nvec = nbytes >> 2;
        const int blocks = static_cast<int>(
            nvec < 256 ? 1 : (nvec + 255) / 256 > 256 ? 256 : (nvec + 255) / 256);
        const int pull_blocks = static_cast<int>(
            nvec < 256 ? 1 : (nvec + 255) / 256 > 64 ? 64 : (nvec + 255) / 256);
        hipLaunchKernelGGL(
            stage_copy_kernel<uint32_t>, dim3(blocks), dim3(256), 0, stream,
            reinterpret_cast<uint32_t*>(local_slot_buf),
            reinterpret_cast<const uint32_t*>(input),
            nvec);
        hipLaunchKernelGGL(
            ipc_barrier_kernel, dim3(1), dim3(64), 0, stream, sig0_dev);
        if (interleave) {
            const int64_t row_vecs = row_bytes >> 2;
            hipLaunchKernelGGL(
                ipc_pull_interleave_kernel<uint32_t>,
                dim3(pull_blocks, kNumRanks), dim3(256), 0, stream,
                reinterpret_cast<uint32_t*>(output),
                reinterpret_cast<const uint32_t*>(input),
                peer_bufs_dev, rank, slot_byte_offset, nvec, row_vecs);
        } else {
            hipLaunchKernelGGL(
                ipc_pull_rank_major_kernel<uint32_t>,
                dim3(pull_blocks, kNumRanks), dim3(256), 0, stream,
                reinterpret_cast<uint32_t*>(output),
                reinterpret_cast<const uint32_t*>(input),
                peer_bufs_dev, rank, slot_byte_offset, nvec);
        }
    }
    return static_cast<int>(hipGetLastError());
}

// Rank-major IPC all-gather pull with caller-selected blocks per peer.
// Keep the same stage, generation barrier and rank-major vector layout as lightop_ipc_allgather.
__attribute__((visibility("default"))) int lightop_ipc_pull_rank_major(
    void* output, const void* input, void* local_slot_buf, const uint64_t* peers,
    int32_t* signal, int rank, int64_t slot_offset, int64_t bytes,
    int blocks_per_peer, void* stream_ptr) {
    if (!output || !input || !local_slot_buf || !peers || !signal ||
        rank < 0 || rank >= kNumRanks || bytes <= 0 || bytes > (4LL << 20) ||
        slot_offset < 0 || slot_offset > (4LL << 20) ||
        ((uintptr_t(output) | uintptr_t(input) | uintptr_t(local_slot_buf) |
          uint64_t(slot_offset) | uint64_t(bytes)) & 15) ||
        (uintptr_t(peers) & 7) || (uintptr_t(signal) & 3) ||
        blocks_per_peer < 1 || blocks_per_peer > 64) return -1;
    const auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int64_t n = bytes / sizeof(uint4);
    const int blocks = n > 65536 ? 256 : int((n + 255) / 256);
    hipLaunchKernelGGL(stage_copy_kernel<uint4>, dim3(blocks), dim3(256), 0, stream,
                       static_cast<uint4*>(local_slot_buf), static_cast<const uint4*>(input), n);
    hipLaunchKernelGGL(ipc_barrier_kernel, dim3(1), dim3(64), 0, stream, signal);
    hipLaunchKernelGGL(ipc_pull_rank_major_kernel<uint4>, dim3(blocks_per_peer, kNumRanks),
                       dim3(256), 0, stream, static_cast<uint4*>(output),
                       static_cast<const uint4*>(input), peers, rank, slot_offset, n);
    return static_cast<int>(hipGetLastError());
}

}  // extern "C"

namespace {
template <typename VecT>
__global__ void __launch_bounds__(256) interleave_copy_kernel(
    VecT* __restrict__ dst,
    const VecT* __restrict__ src,
    int64_t rows_per_rank,
    int64_t row_vecs) {
    const int64_t total_vecs = rows_per_rank * row_vecs;
    const int p = static_cast<int>(blockIdx.y);
    const VecT* __restrict__ s = src + static_cast<int64_t>(p) * total_vecs;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < total_vecs; i += stride) {
        int64_t row = i / row_vecs;
        int64_t col = i - row * row_vecs;
        dst[(row * 8 + p) * row_vecs + col] = s[i];
    }
    return;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int lightop_interleave_copy(
    void* dst,
    const void* src,
    int64_t rows_per_rank,
    int64_t row_bytes,
    void* stream_ptr) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    const bool use_vec16 =
        ((row_bytes & 15) == 0) && ((s_addr & 15) == 0) && ((d_addr & 15) == 0);
    if (use_vec16) {
        int64_t row_vecs = row_bytes >> 4;
        int64_t total_vecs = rows_per_rank * row_vecs;
        int blocks = static_cast<int>(
            total_vecs < 256 ? 1 : (total_vecs + 255) / 256 > 128 ? 128 : (total_vecs + 255) / 256);
        hipLaunchKernelGGL(
            interleave_copy_kernel<uint4>, dim3(blocks, 8), dim3(256), 0, stream,
            reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src),
            rows_per_rank, row_vecs);
    } else {
        int64_t row_vecs = row_bytes >> 2;
        int64_t total_vecs = rows_per_rank * row_vecs;
        int blocks = static_cast<int>(
            total_vecs < 256 ? 1 : (total_vecs + 255) / 256 > 128 ? 128 : (total_vecs + 255) / 256);
        hipLaunchKernelGGL(
            interleave_copy_kernel<uint32_t>, dim3(blocks, 8), dim3(256), 0, stream,
            reinterpret_cast<uint32_t*>(dst), reinterpret_cast<const uint32_t*>(src),
            rows_per_rank, row_vecs);
    }
    return static_cast<int>(hipGetLastError());
}

namespace {
template <typename IdT>
__global__ void __launch_bounds__(256) ipc_embed_lookup_kernel(
    uint4* __restrict__ out,
    const IdT* __restrict__ ids,
    const uint64_t* __restrict__ peer_weights,
    int64_t num_rows,
    int64_t hidden_vecs,
    int64_t shard_size,
    int64_t org_vocab_size) {
    const int64_t row = blockIdx.x;
    if (row >= num_rows) return;
    const int64_t tok = static_cast<int64_t>(ids[row]);
    uint4* __restrict__ dst = out + row * hidden_vecs;
    if (tok >= 0 && tok < org_vocab_size) {
        const int peer = static_cast<int>(tok / shard_size);
        const int64_t local_idx = tok - static_cast<int64_t>(peer) * shard_size;
        if (peer >= 0 && peer < 8) {
            const uint4* __restrict__ src =
                reinterpret_cast<const uint4*>(peer_weights[peer]) + local_idx * hidden_vecs;
            for (int64_t c = threadIdx.x; c < hidden_vecs; c += blockDim.x) {
                dst[c] = src[c];
            }
            return;
        }
    }
    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (int64_t c = threadIdx.x; c < hidden_vecs; c += blockDim.x) {
        dst[c] = zero;
    }
    return;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int lightop_ipc_embed_lookup(
    void* out,
    const void* ids,
    const uint64_t* peer_weights_dev,
    int64_t num_rows,
    int64_t row_bytes,
    int64_t shard_size,
    int64_t org_vocab_size,
    int is_int64_ids,
    void* stream_ptr) {
    if ((row_bytes & 15) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int64_t hidden_vecs = row_bytes >> 4;
    if (is_int64_ids) {
        hipLaunchKernelGGL(
            ipc_embed_lookup_kernel<int64_t>, dim3(static_cast<unsigned>(num_rows)), dim3(256), 0, stream,
            reinterpret_cast<uint4*>(out),
            reinterpret_cast<const int64_t*>(ids),
            peer_weights_dev, num_rows, hidden_vecs, shard_size, org_vocab_size);
    } else {
        hipLaunchKernelGGL(
            ipc_embed_lookup_kernel<int32_t>, dim3(static_cast<unsigned>(num_rows)), dim3(256), 0, stream,
            reinterpret_cast<uint4*>(out),
            reinterpret_cast<const int32_t*>(ids),
            peer_weights_dev, num_rows, hidden_vecs, shard_size, org_vocab_size);
    }
    return static_cast<int>(hipGetLastError());
}

namespace {
__device__ __forceinline__ float comm_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t comm_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float engram_wave_sum(float (&parts)[4]) {
    float v = ((parts[0] + parts[1]) + parts[2]) + parts[3];
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        v += __shfl_down(v, d, 64);
    }
    return __shfl(v, 0, 64);
}

__device__ __forceinline__ float engram_inv_rms(float (&parts)[4]) {
    const float mean = engram_wave_sum(parts) * (1.f / 4096.f) + 1.e-20f;
    return static_cast<float>(1.0 / sqrt(static_cast<double>(mean)));
}

__device__ __forceinline__ void comm_load_w8(const void* data, int fp32, int offset, float (&out)[8]) {
    if (fp32) {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(data) + offset);
        float4 a = p[0], b = p[1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        union { uint4 u; uint16_t b[8]; } w;
        w.u = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(data) + offset);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = comm_bf16_to_f32(w.b[j]);
    }
}

__global__ void __launch_bounds__(256) engram_gated_residual_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ kv,
    const void* __restrict__ qw, int qw_fp32,
    const void* __restrict__ kw, int kw_fp32,
    const void* __restrict__ gw, int gw_fp32,
    uint16_t* __restrict__ output,
    int rows) {
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= rows) return;
    const int head = row & 3;
    const uint4* __restrict__ x_v = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 4096);
    const uint4* __restrict__ k_v = reinterpret_cast<const uint4*>(kv + static_cast<int64_t>(row >> 2) * 20480 + head * 4096);
    const uint4* __restrict__ v_v = reinterpret_cast<const uint4*>(kv + static_cast<int64_t>(row >> 2) * 20480 + 16384);
    uint4* __restrict__ out_v = reinterpret_cast<uint4*>(output + static_cast<int64_t>(row) * 4096);

    union Vec8 { uint4 u; uint16_t b[8]; };
    Vec8 x_reg[8];
    float qsum[4] = {}, ksum[4] = {}, partial[4] = {};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int vi_idx = lane + t * 64;
        Vec8 xv, kv_u;
        xv.u = x_v[vi_idx];
        kv_u.u = k_v[vi_idx];
        x_reg[t] = xv;
        float qwf[8], kwf[8];
        const int base_w = head * 4096 + vi_idx * 8;
        comm_load_w8(qw, qw_fp32, base_w, qwf);
        comm_load_w8(kw, kw_fp32, base_w, kwf);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float q = comm_bf16_to_f32(xv.b[j]);
            const float k = comm_bf16_to_f32(kv_u.b[j]);
            qsum[j & 3] += q * q;
            ksum[j & 3] += k * k;
            partial[j & 3] += (q * qwf[j]) * (k * kwf[j]);
        }
    }
    const float qi = engram_inv_rms(qsum);
    const float ki = engram_inv_rms(ksum);
    const float dot = engram_wave_sum(partial) * (qi * ki * 0.015625f);
    const float signed_root = copysignf(sqrtf(fabsf(dot) < 1.e-6f ? 1.e-6f : fabsf(dot)), dot);
    const float gate = __fdividef(1.f, 1.f + __expf(-signed_root));

    Vec8 v_reg[8];
    float vsum[4] = {};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int vi_idx = lane + t * 64;
        Vec8 vv;
        vv.u = v_v[vi_idx];
        v_reg[t] = vv;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = comm_bf16_to_f32(vv.b[j]) * gate;
            vsum[j & 3] += v * v;
        }
    }
    const float vi = engram_inv_rms(vsum);
    const float gv_scale = gate * vi;

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int vi_idx = lane + t * 64;
        float gwf[8];
        comm_load_w8(gw, gw_fp32, head * 4096 + vi_idx * 8, gwf);
        Vec8 ov;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float vf = comm_bf16_to_f32(v_reg[t].b[j]);
            const float v = vf * gate;
            const float val = vf * gv_scale * gwf[j];
            const float res = (comm_bf16_to_f32(x_reg[t].b[j]) + v) + __fdividef(val, 1.f + __expf(-val));
            ov.b[j] = comm_f32_to_bf16_rn(res);
        }
        out_v[vi_idx] = ov.u;
    }
    return;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int lightop_engram_gated_residual(
    const void* x, const void* kv,
    const void* qw, int qw_fp32,
    const void* kw, int kw_fp32,
    const void* gw, int gw_fp32,
    void* output, int num_tokens, void* stream_ptr) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        engram_gated_residual_kernel,
        dim3(static_cast<unsigned>(num_tokens)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x),
        reinterpret_cast<const uint16_t*>(kv),
        qw, qw_fp32, kw, kw_fp32, gw, gw_fp32,
        reinterpret_cast<uint16_t*>(output),
        num_tokens * 4);
    return static_cast<int>(hipGetLastError());
}


namespace {

__global__ void __launch_bounds__(256) ipc_source_a2a_interleave_kernel(
    uint4* __restrict__ dst_base,
    const uint4* __restrict__ local_src,
    const uint64_t* __restrict__ peer_bufs,
    int rank,
    int64_t slot_byte_offset,
    int64_t rows_per_peer,
    int64_t row_vecs) {
    const int p = (rank + static_cast<int>(blockIdx.y)) & (kNumRanks - 1);
    const uint4* __restrict__ src =
        (p == rank)
            ? local_src
            : reinterpret_cast<const uint4*>(
                  peer_bufs[p] + static_cast<uint64_t>(slot_byte_offset));
    const int64_t src_row_base = static_cast<int64_t>(rank) * rows_per_peer;
    const int64_t nvec = rows_per_peer * row_vecs;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < nvec; i += stride) {
        const int64_t r = i / row_vecs;
        const int64_t c = i - r * row_vecs;
        dst_base[(r * kNumRanks + p) * row_vecs + c] =
            src[(src_row_base + r) * row_vecs + c];
    }
    return;
}

__device__ __forceinline__ int engram_owner_column(
    int64_t key, int total, int column, int& owner) {
    if (key < 0 || key >= total) return -1;
    owner = static_cast<int>(((key + 1) * 8 - 1) / total);
    const int first = (owner == 0 ? 0 : (owner == 7 ? 19 : owner * 3 - 1));
    return column - first;
}

template <typename IndexT>
__global__ void __launch_bounds__(256) ipc_engram_unpack_kernel(
    const IndexT* __restrict__ ids,
    const uint4* __restrict__ local_send,
    const uint64_t* __restrict__ peer_bufs,
    uint4* __restrict__ out,
    int rank,
    int64_t slot_byte_offset,
    int tokens,
    int total) {
    const int vec = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int row = vec >> 5;
    if (row >= tokens * 24) return;
    int owner = 0;
    const int col = engram_owner_column(
        static_cast<int64_t>(ids[row]), total, row % 24, owner);
    uint4 data{};
    if (col >= 0 && col < 5) {
        const uint4* __restrict__ src =
            (owner == rank)
                ? local_send
                : reinterpret_cast<const uint4*>(
                      peer_bufs[owner] + static_cast<uint64_t>(slot_byte_offset));
        const int64_t t = row / 24;
        data = src[((static_cast<int64_t>(rank) * tokens + t) * 5 + col) * 32 + (vec & 31)];
        uint16_t* comps = reinterpret_cast<uint16_t*>(&data);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (comps[j] == 0x8000) comps[j] = 0;
        }
    }
    out[vec] = data;
    return;
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) int lightop_ipc_alloc_coarse(int64_t nbytes, void** ptr_out) {
    void* ptr = nullptr;
    hipError_t rc = hipMalloc(&ptr, static_cast<size_t>(nbytes));
    if (rc != hipSuccess) return static_cast<int>(rc);
    *ptr_out = ptr;
    return 0;
}

__attribute__((visibility("default"))) int lightop_ipc_source_a2a_interleave(
    void* dst,
    const void* src,
    void* local_stage,
    const uint64_t* peer_bufs,
    int32_t* sig0,
    int rank,
    int64_t slot_byte_offset,
    int64_t rows_per_rank,
    int64_t cols_bf16,
    void* stream_ptr) {
    if ((rows_per_rank & 7) != 0 || (cols_bf16 & 7) != 0) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int64_t rows_per_peer = rows_per_rank >> 3;
    const int64_t row_vecs = cols_bf16 >> 3;
    const int64_t total_vecs = rows_per_rank * row_vecs;
    uint4* stage_dst = reinterpret_cast<uint4*>(
        reinterpret_cast<uint8_t*>(local_stage) + slot_byte_offset);
    int stage_blocks = static_cast<int>((total_vecs + 255) / 256);
    if (stage_blocks > 512) stage_blocks = 512;
    hipLaunchKernelGGL(
        stage_copy_kernel<uint4>,
        dim3(stage_blocks), dim3(256), 0, stream,
        stage_dst, reinterpret_cast<const uint4*>(src), total_vecs);
    hipLaunchKernelGGL(
        ipc_barrier_kernel,
        dim3(1), dim3(64), 0, stream,
        sig0);
    const int64_t peer_vecs = rows_per_peer * row_vecs;
    int pull_blocks = static_cast<int>((peer_vecs + 255) / 256);
    if (pull_blocks > 256) pull_blocks = 256;
    hipLaunchKernelGGL(
        ipc_source_a2a_interleave_kernel,
        dim3(pull_blocks, kNumRanks), dim3(256), 0, stream,
        reinterpret_cast<uint4*>(dst),
        reinterpret_cast<const uint4*>(src),
        peer_bufs,
        rank,
        slot_byte_offset,
        rows_per_peer,
        row_vecs);
    return static_cast<int>(hipGetLastError());
}

__attribute__((visibility("default"))) int lightop_ipc_engram_unpack(
    void* dst,
    const void* ids,
    int ids_is_i32,
    const void* local_send,
    void* local_stage,
    const uint64_t* peer_bufs,
    int32_t* sig0,
    int rank,
    int64_t slot_byte_offset,
    int tokens,
    int total,
    void* stream_ptr) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    // local_send is [8, tokens, 5, 256] BF16 -> 8 * tokens * 5 * 32 uint4s
    const int64_t total_vecs = static_cast<int64_t>(tokens) * 8 * 5 * 32;
    uint4* stage_dst = reinterpret_cast<uint4*>(
        reinterpret_cast<uint8_t*>(local_stage) + slot_byte_offset);
    int stage_blocks = static_cast<int>((total_vecs + 255) / 256);
    if (stage_blocks > 512) stage_blocks = 512;
    hipLaunchKernelGGL(
        stage_copy_kernel<uint4>,
        dim3(stage_blocks), dim3(256), 0, stream,
        stage_dst, reinterpret_cast<const uint4*>(local_send), total_vecs);
    hipLaunchKernelGGL(
        ipc_barrier_kernel,
        dim3(1), dim3(64), 0, stream,
        sig0);
    const int out_vecs = tokens * 24 * 32;
    const int unpack_blocks = (out_vecs + 255) / 256;
    if (ids_is_i32) {
        hipLaunchKernelGGL(
            ipc_engram_unpack_kernel<int32_t>,
            dim3(unpack_blocks), dim3(256), 0, stream,
            reinterpret_cast<const int32_t*>(ids),
            reinterpret_cast<const uint4*>(local_send),
            peer_bufs,
            reinterpret_cast<uint4*>(dst),
            rank, slot_byte_offset, tokens, total);
    } else {
        hipLaunchKernelGGL(
            ipc_engram_unpack_kernel<int64_t>,
            dim3(unpack_blocks), dim3(256), 0, stream,
            reinterpret_cast<const int64_t*>(ids),
            reinterpret_cast<const uint4*>(local_send),
            peer_bufs,
            reinterpret_cast<uint4*>(dst),
            rank, slot_byte_offset, tokens, total);
    }
    return static_cast<int>(hipGetLastError());
}

}  // extern "C"
