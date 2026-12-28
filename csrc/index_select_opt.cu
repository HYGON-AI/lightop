// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Ported from custom_ops/custom_index_select_hip.hip for lightop P1.
// HIP runtime APIs rewritten to CUDA-style for lightop hipify build.

// Optimized index_select along dim=0 for contiguous 2D tensors (row gather).
//
// Workload shape (micro_perf): src[src_batch, dim], index[dst_batch] -> dst[dst_batch, dim]
//
// Strategy:
//   - 16B vectorized loads/stores (float4 / uint4)
//   - large dim: one block per output row + grid remap (L2 channel spread)
//   - small dim: multi-row per block, one warp (64) per row
//
// On BW1100 this recovers near-peak BW for large rows where ATen gather collapses.

#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

#define CUDA_CHECK(cmd)                                                                 \
    do {                                                                               \
        cudaError_t error = (cmd);                                                      \
        if (error != cudaSuccess) {                                                     \
            TORCH_CHECK(false, "HIP error: ", cudaGetErrorString(error));               \
        }                                                                              \
    } while (0)

namespace {

constexpr unsigned kGridRemapMult = 4097u;
constexpr int kWavefront = 64;
constexpr int kLargeDimThreshold = 4096;

// kGridRemapMult * bid (mod bcount) is only a bijection on [0, bcount) when
// gcd(kGridRemapMult, bcount) == 1; otherwise the mapping collapses and some
// output rows are never written (garbage) while others are hit twice.
constexpr unsigned long long kGridRemapGcdHelper(unsigned long long a, unsigned long long b) {
    return b == 0 ? a : kGridRemapGcdHelper(b, a % b);
}

bool grid_remap_is_bijective(int64_t bcount) {
    return kGridRemapGcdHelper(kGridRemapMult, static_cast<unsigned long long>(bcount)) == 1ULL;
}

__device__ __forceinline__ int map_block(int bid, int bcount, bool use_remap) {
    if (!use_remap || bcount <= 1 || bcount == 65536) {
        return bid;
    }
    return static_cast<int>(
        (static_cast<uint64_t>(bid) * kGridRemapMult) % static_cast<uint32_t>(bcount));
}

template <typename VecT, typename ScalarT>
__global__ void index_select_row_vec_kernel(
    const ScalarT* __restrict__ src,
    const int64_t* __restrict__ index,
    ScalarT* __restrict__ dst,
    int64_t dim,
    int64_t dst_batch,
    int64_t src_batch,
    int vec_elems,
    bool use_remap) {
    const int ob = map_block(static_cast<int>(blockIdx.x), static_cast<int>(dst_batch), use_remap);
    if (ob >= dst_batch) {
        return;
    }

    const int64_t src_row = index[ob];
    // The index tensor comes from the caller: a negative or oversized id would
    // turn into an out-of-bounds src row. Skip it instead of reading stray memory.
    if (src_row < 0 || src_row >= src_batch) {
        return;
    }
    const ScalarT* in = src + src_row * dim;
    ScalarT* out = dst + static_cast<int64_t>(ob) * dim;

    const int64_t nvec = dim / vec_elems;
    for (int64_t vi = threadIdx.x; vi < nvec; vi += blockDim.x) {
        const int64_t i = vi * vec_elems;
        *reinterpret_cast<VecT*>(out + i) = *reinterpret_cast<const VecT*>(in + i);
    }
    for (int64_t i = nvec * vec_elems + threadIdx.x; i < dim; i += blockDim.x) {
        out[i] = in[i];
    }
}

template <typename VecT, typename ScalarT, int Vectors, int Threads>
__global__ void index_select_fixed_kernel(
    const ScalarT* __restrict__ src,
    const int64_t* __restrict__ index,
    ScalarT* __restrict__ dst,
    int64_t src_batch) {
    const int64_t src_row = index[blockIdx.x];
    if (src_row < 0 || src_row >= src_batch) {
        return;
    }
    auto* out = reinterpret_cast<VecT*>(dst) + static_cast<int64_t>(blockIdx.x) * Vectors;
    const auto* in = reinterpret_cast<const VecT*>(src) + src_row * Vectors;
    #pragma unroll
    for (int i = threadIdx.x; i < Vectors; i += Threads) {
        out[i] = in[i];
    }
}

template <typename VecT, typename ScalarT, int Dim, int Lanes, int Rows>
__global__ void index_select_narrow_rows_kernel(
    const ScalarT* __restrict__ src,
    const int64_t* __restrict__ index,
    ScalarT* __restrict__ dst,
    int64_t dst_batch,
    int64_t src_batch) {
    constexpr int vectors = Dim * sizeof(ScalarT) / sizeof(VecT);
    const int64_t row = static_cast<int64_t>(blockIdx.x) * Rows + threadIdx.x / Lanes;
    if (row >= dst_batch) {
        return;
    }
    const int64_t src_row = index[row];
    if (src_row < 0 || src_row >= src_batch) {
        return;
    }

    auto* out = reinterpret_cast<VecT*>(dst) + row * vectors;
    const auto* in = reinterpret_cast<const VecT*>(src) + src_row * vectors;
    #pragma unroll
    for (int i = threadIdx.x % Lanes; i < vectors; i += Lanes) {
        out[i] = in[i];
    }
}

template <typename VecT, typename ScalarT, int Dim>
void launch_narrow_rows(const ScalarT* src, const int64_t* index, ScalarT* dst,
                        int64_t dst_batch, int64_t src_batch, cudaStream_t stream) {
    constexpr int vectors = Dim * sizeof(ScalarT) / sizeof(VecT);
    constexpr int lanes = vectors < kWavefront ? vectors : kWavefront;
    constexpr int rows = lanes <= 32 ? 8 : 4;
    const auto blocks = (dst_batch - 1) / rows + 1;
    index_select_narrow_rows_kernel<VecT, ScalarT, Dim, lanes, rows>
        <<<blocks, rows * lanes, 0, stream>>>(src, index, dst, dst_batch, src_batch);
}

template <typename VecT, typename ScalarT>
__global__ void index_select_multirow_vec_kernel(
    const ScalarT* __restrict__ src,
    const int64_t* __restrict__ index,
    ScalarT* __restrict__ dst,
    int64_t dim,
    int64_t dst_batch,
    int64_t src_batch,
    int rows_per_block,
    int vec_elems) {
    const int base = static_cast<int>(blockIdx.x) * rows_per_block;
    const int warp = threadIdx.x / kWavefront;
    const int lane = threadIdx.x % kWavefront;
    const int warps = blockDim.x / kWavefront;

    for (int r = warp; r < rows_per_block; r += warps) {
        const int ob = base + r;
        if (ob >= dst_batch) {
            return;
        }
        const int64_t src_row = index[ob];
        if (src_row < 0 || src_row >= src_batch) {
            continue;
        }
        const ScalarT* in = src + src_row * dim;
        ScalarT* out = dst + static_cast<int64_t>(ob) * dim;

        const int64_t nvec = dim / vec_elems;
        for (int64_t vi = lane; vi < nvec; vi += kWavefront) {
            const int64_t i = vi * vec_elems;
            *reinterpret_cast<VecT*>(out + i) = *reinterpret_cast<const VecT*>(in + i);
        }
        for (int64_t i = nvec * vec_elems + lane; i < dim; i += kWavefront) {
            out[i] = in[i];
        }
    }
}

template <typename VecT, typename ScalarT>
void launch_index_select(
    const ScalarT* src,
    const int64_t* index,
    ScalarT* out,
    int64_t dim,
    int64_t dst_batch,
    int64_t src_batch,
    int vec_elems,
    cudaStream_t stream) {
    // Each row is offset by src_row * dim * sizeof(ScalarT) bytes; the vectorized
    // kernels reinterpret that address as VecT* (16B), which is only well-defined
    // when every row start is 16B-aligned, i.e. dim is a multiple of vec_elems.
    // The base pointers must be aligned as well: a contiguous tensor can still come
    // from a sliced view whose storage_offset is not a multiple of 16B.
    // When either condition fails, fall back to a scalar (VecT == ScalarT)
    // instantiation so the tail-loop-only path is used and no misaligned vector
    // load/store occurs.
    constexpr size_t kVecBytes = sizeof(VecT);
    const bool aligned = (dim % vec_elems == 0) &&
                         (reinterpret_cast<uintptr_t>(src) % kVecBytes == 0) &&
                         (reinterpret_cast<uintptr_t>(out) % kVecBytes == 0);
    // Group narrow rows into wave segments and unroll the fixed copy.
    if (aligned && dst_batch >= 512 && dst_batch <= 2048) {
        if (dim == 128) {
            launch_narrow_rows<VecT, ScalarT, 128>(src, index, out, dst_batch, src_batch, stream);
            return;
        }
        if (dim == 256) {
            launch_narrow_rows<VecT, ScalarT, 256>(src, index, out, dst_batch, src_batch, stream);
            return;
        }
        if (dim == 512) {
            launch_narrow_rows<VecT, ScalarT, 512>(src, index, out, dst_batch, src_batch, stream);
            return;
        }
    }
    if (aligned && dim == 1024 && ((sizeof(ScalarT) == 4 && dst_batch <= 4096) || dst_batch <= 1024)) {
        // Fixed-width path: one aligned vector per thread, with natural row order.
        constexpr int vectors = 1024 * sizeof(ScalarT) / sizeof(VecT);
        index_select_fixed_kernel<VecT, ScalarT, vectors, vectors><<<dst_batch, vectors, 0, stream>>>(
            src, index, out, src_batch);
        return;
    }
    if (aligned && dim == 2048) {
        constexpr int vectors = 2048 * sizeof(ScalarT) / sizeof(VecT);
        constexpr int threads = 256;
        index_select_fixed_kernel<VecT, ScalarT, vectors, threads><<<dst_batch, threads, 0, stream>>>(
            src, index, out, src_batch);
        return;
    }
    if (dim >= kLargeDimThreshold) {
        int threads = 256;
        if (dim >= 16384) {
            threads = 512;
        }
        if (dim >= 65536) {
            threads = 1024;
        }
        const bool use_remap = grid_remap_is_bijective(dst_batch);
        if (aligned) {
            index_select_row_vec_kernel<VecT, ScalarT><<<dim3(dst_batch), dim3(threads), 0, stream>>>(
            src, index, out, dim, dst_batch, src_batch, vec_elems, use_remap);
        } else {
            index_select_row_vec_kernel<ScalarT, ScalarT><<<dim3(dst_batch), dim3(threads), 0, stream>>>(
            src, index, out, dim, dst_batch, src_batch, /*vec_elems=*/1, use_remap);
        }
    } else {
        int rows_per_block = (dim <= 256) ? 8 : 4;
        const int blocks = static_cast<int>((dst_batch + rows_per_block - 1) / rows_per_block);
        if (aligned) {
            index_select_multirow_vec_kernel<VecT, ScalarT><<<dim3(blocks), dim3(256), 0, stream>>>(
            src, index, out, dim, dst_batch, src_batch, rows_per_block, vec_elems);
        } else {
            index_select_multirow_vec_kernel<ScalarT, ScalarT><<<dim3(blocks), dim3(256), 0, stream>>>(
            src, index, out, dim, dst_batch, src_batch, rows_per_block, /*vec_elems=*/1);
        }
    }
}

}  // namespace

void index_select_opt_impl(torch::Tensor src, torch::Tensor index, torch::Tensor out) {
    // Shared by the allocating and the _out entry point: the _out variant used to
    // skip every device/dtype check and could hand host pointers to the kernel.
    TORCH_CHECK(src.is_cuda() && index.is_cuda() && out.is_cuda(),
                "custom_index_select: CUDA/HIP tensors required");
    TORCH_CHECK(src.dim() == 2 && index.dim() == 1 && out.dim() == 2,
                "custom_index_select: src/out must be 2D and index 1D");
    TORCH_CHECK(index.device() == src.device() && out.device() == src.device(),
                "custom_index_select: tensors must live on the same device");
    TORCH_CHECK(src.is_contiguous() && out.is_contiguous() && index.is_contiguous(),
                "custom_index_select: tensors must be contiguous");
    TORCH_CHECK(index.scalar_type() == at::kLong, "custom_index_select: index must be int64");
    TORCH_CHECK(out.scalar_type() == src.scalar_type(),
                "custom_index_select: out dtype must match src");

    const int64_t dim = src.size(1);
    const int64_t dst_batch = index.size(0);
    const int64_t src_batch = src.size(0);
    TORCH_CHECK(out.size(0) == dst_batch && out.size(1) == dim,
                "custom_index_select: out shape mismatch");
    if (dst_batch == 0 || dim == 0) {
        return;
    }


    const at::cuda::OptionalCUDAGuard device_guard(src.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t* ip = index.data_ptr<int64_t>();

    if (src.scalar_type() == at::kFloat) {
        launch_index_select<float4, float>(
            src.data_ptr<float>(), ip, out.data_ptr<float>(), dim, dst_batch, src_batch, /*vec=*/4, stream);
    } else if (src.scalar_type() == at::kBFloat16) {
        using BF = at::BFloat16;
        launch_index_select<uint4, BF>(
            src.data_ptr<BF>(), ip, out.data_ptr<BF>(), dim, dst_batch, src_batch, /*vec=*/8, stream);
    } else if (src.scalar_type() == at::kHalf) {
        using H = at::Half;
        launch_index_select<uint4, H>(
            src.data_ptr<H>(), ip, out.data_ptr<H>(), dim, dst_batch, src_batch, /*vec=*/8, stream);
    } else {
        TORCH_CHECK(false, "custom_index_select: only float16/bfloat16/float32 supported");
    }
    CUDA_CHECK(cudaGetLastError());
}


namespace at {
namespace native {

torch::Tensor index_select_opt(
    const torch::Tensor& src, int64_t dim, const torch::Tensor& index) {
  TORCH_CHECK(dim == 0, "index_select_opt: only dim=0 supported");
  TORCH_CHECK(
      src.scalar_type() == at::kHalf || src.scalar_type() == at::kBFloat16 ||
          src.scalar_type() == at::kFloat,
      "index_select_opt: float16/bfloat16/float32 only");
  auto out = torch::empty({index.size(0), src.size(1)}, src.options());
  index_select_opt_impl(src, index, out);
  return out;
}

torch::Tensor index_select_opt_out(
    const torch::Tensor& src,
    int64_t dim,
    const torch::Tensor& index,
    torch::Tensor& out) {
  TORCH_CHECK(dim == 0, "index_select_opt: only dim=0 supported");
  index_select_opt_impl(src, index, out);
  return out;
}

}  // namespace native
}  // namespace at
