// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "paged_mqa_logits.h"
#include "paged_mqa_logits_fp8_impl.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <string_view>

namespace lightop::deep_gemm {
namespace {

constexpr int kPage = 32;
constexpr int kHeads = 64;
constexpr int kDim = 128;
constexpr int kFragment = 16 * kDim;
constexpr int kQuery = kHeads * kDim;
constexpr int kWaves = 4;
constexpr int kTiles = 4;
constexpr int kColumns = kTiles * kWaves * 2 * kPage;

struct VerifyArgs {
    const uint8_t* q;
    const uint8_t* cache;
    const float* weights;
    const int* lengths;
    const int* table;
    float* scores;
    int64_t cache_stride, table_stride;
    int pages, steps, width;
    bool clean;
};

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
struct Fragment {
    f8x16_t part[2];
};

__device__ __forceinline__ Fragment read_fragment(uint8_t* lds) {
    Fragment f;
    *reinterpret_cast<v4i*>(&f.part[0]) = ds_read_matrix_trans_b8(lds);
    *reinterpret_cast<v4i*>(&f.part[1]) = ds_read_matrix_trans_b8(lds + kFragment / 2);
    return f;
}

__device__ __forceinline__ void wait_loads() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_reads() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// Transpose the MMAC: each lane now owns one token and four adjacent heads.
// Sum heads 16 apart first, then reduce adjacent pairs, fours, eights and
// sixteens in the same order as the regular paged FP8 scorer.
template <bool Packed>
__device__ __forceinline__ fp32x2 score_fragment(
    const Fragment& key, const Fragment (&query)[2][4], const fp32x4 (&weight)[2][4]) {
    fp32x4 sum[2] = {};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        fp32x4 dot[2] = {};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                builtin_fp8_mmac_mls(key.part[i].front, query[r][h].part[i].front, dot[r]);
                builtin_fp8_mmac_mls(key.part[i].rear, query[r][h].part[i].rear, dot[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (Packed) {
                // 128 * 448^2 < 2^25 for finite E4M3FN operands. Scale down
                // exactly so clamp implements ReLU without saturating the dot.
                const fp32x2 down = {0x1p-25f, 0x1p-25f};
                fp32x2 lo, hi;
                asm("v_pk_mul_f32 %0,%1,%2 clamp" : "=v"(lo) : "v"(dot[r].xy), "v"(down));
                asm("v_pk_mul_f32 %0,%1,%2 clamp" : "=v"(hi) : "v"(dot[r].zw), "v"(down));
                sum[r].xy += lo * weight[r][h].xy;
                sum[r].zw += hi * weight[r][h].zw;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    sum[r][j] += fmaxf(dot[r][j], 0.f) * weight[r][h][j];
            }
        }
    }
    fp32x2 result;
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        result[r] = (sum[r].x + sum[r].y) + (sum[r].z + sum[r].w);
    return result;
}

// Exchange the partial for the other group's token, keeping both query
// rows together. Each of the 64 lanes ends up writing one distinct token.
__device__ __forceinline__ fp32x2 fold16(fp32x2 a, fp32x2 b, int lane) {
    const bool odd = lane & 16;
    const fp32x2 src = odd ? a : b;
    fp32x2 peer;
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        peer[r] = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(src[r]), 0x401f));
    return (odd ? b : a) + peer;
}

template <bool Full>
__device__ __forceinline__ void score_tiles(
    const VerifyArgs& a, const int (&ids)[kTiles * 2], const Fragment (&query)[2][4],
    const fp32x4 (&weight)[2][4], uint8_t* scratch, float* out,
    int first, int len0, int len1, bool paired) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    // Reuse the two Q slots as private ping-pong buffers for each wave.
    // Adjacent logical pages need not be adjacent in physical memory.
    uint8_t* lds = scratch + wave * kFragment;
    auto load = [&](int id, int half) {
        if (Full || id >= 0) {
            const auto* key = a.cache + id * a.cache_stride + half * kFragment;
            matrix_load_128x16_b8_t(lds + half * kQuery, make_mls_128x16_b8_srsrc(key, kDim, 0));
        }
    };
    load(ids[0], 0);
    load(ids[0], 1);
    #pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
        const int col = first + tile * 256 + lane;
        const int page = lane < kPage ? ids[2 * tile] : ids[2 * tile + 1];
        float scale = 0.f;
        if (Full || page >= 0) {
            const auto* ptr = a.cache + page * a.cache_stride + kPage * kDim;
            scale = reinterpret_cast<const float*>(ptr)[lane % kPage];
        }
        fp32x2 partial[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = 2 * tile + i / 2;
            if (i % 2 == 0) wait_loads();
            Fragment key = {};
            if (Full || ids[p] >= 0) key = read_fragment(lds + (i % 2) * kQuery);
            wait_reads();
            if (p + 1 < kTiles * 2) load(ids[p + 1], i % 2);
            partial[i] = score_fragment<Full>(key, query, weight);
        }
        const fp32x2 lo = fold16(partial[0], partial[1], lane);
        const fp32x2 hi = fold16(partial[2], partial[3], lane);
        const bool high = lane & 32;
        const fp32x2 src = high ? lo : hi;
        fp32x2 peer;
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            peer[r] = __shfl_xor(src[r], 32, 64);
        const fp32x2 scores = ((high ? hi : lo) + peer) * scale;
        if constexpr (Full) {
            out[col] = scores[0];
            out[int64_t(a.width) + col] = scores[1];
        } else if (col < a.width) {
            out[col] = col < len0 ? scores[0] : -INFINITY;
            if (paired) out[int64_t(a.width) + col] = col < len1 ? scores[1] : -INFINITY;
        }
    }
}

__global__ __launch_bounds__(256) void verify_fp8_pairs(VerifyArgs a) {
    const int request = blockIdx.z;
    const int row = request * a.steps + 2 * blockIdx.x;
    const bool paired = 2 * blockIdx.x + 1 < a.steps;
    const int last = row + int(paired);
    const int len0 = min(a.width, max(0, a.lengths[row]));
    const int len1 = min(a.width, max(0, a.lengths[last]));
    const int limit = max(len0, len1);
    const int start = blockIdx.y * kColumns;
    float* out = a.scores + int64_t(row) * a.width;
    if (start >= limit) {
        if (a.clean) {
            #pragma unroll
            for (int i = 0; i < kTiles; ++i) {
                const int col = start + i * 256 + threadIdx.x;
                if (col < a.width) {
                    out[col] = -INFINITY;
                    if (paired) out[int64_t(a.width) + col] = -INFINITY;
                }
            }
        }
        return;
    }

    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const int first = start + wave * 64;
    const int* table = a.table + request * a.table_stride;
    bool full = first + (kTiles - 1) * 256 + 64 <= min(len0, len1);
    int ids[kTiles * 2];
    #pragma unroll
    for (int i = 0; i < kTiles * 2; ++i) {
        const int col = first + (i / 2) * 256 + (i % 2) * kPage;
        const int id = col < limit ? table[col / kPage] : -1;
        ids[i] = id >= 0 && id < a.pages ? id : -1;
        full &= ids[i] >= 0;
    }

    // Four waves publish two Q tiles. The odd last row duplicates the
    // final query in registers only and never writes a second output.
    extern __shared__ __align__(1024) uint8_t scratch[];
    Fragment query[2][4];
    fp32x4 weight[2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int64_t idx = r == 0 ? row : last;
        const auto* ptr = a.q + idx * kQuery + wave * kFragment;
        matrix_load_128x16_b8_t(scratch + r * kQuery + wave * kFragment,
                                make_mls_128x16_b8_srsrc(ptr, kDim, 0));
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const auto* w = a.weights + idx * kHeads + h * 16 + (lane / 16) * 4;
            weight[r][h] = *reinterpret_cast<const fp32x4*>(w);
        }
    }
    wait_loads();
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            query[r][h] = read_fragment(scratch + r * kQuery + h * kFragment);
    }
    wait_reads();
    __syncthreads();

    // A full wave can use packed clamp if the compensating scale is safe
    // for every weight. The tail and extreme weights take the general path.
    const float w0 = a.weights[int64_t(row) * kHeads + lane];
    const float w1 = a.weights[int64_t(last) * kHeads + lane];
    const bool safe = fabsf(w0) <= 0x1.fffffep102f && fabsf(w1) <= 0x1.fffffep102f;
    if (full && paired && __ballot(!safe) == 0) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) weight[r][h] *= 0x1p25f;
        }
        score_tiles<true>(a, ids, query, weight, scratch, out, first, len0, len1, paired);
    } else {
        score_tiles<false>(a, ids, query, weight, scratch, out, first, len0, len1, paired);
    }
}
#endif

}  // namespace

torch::Tensor paged_mqa_logits_verify_fp8(
    const torch::Tensor& q, const torch::Tensor& cache,
    const torch::Tensor& weights, const torch::Tensor& lengths,
    const torch::Tensor& block_table, int64_t max_context_len, bool clean_logits) {
    TORCH_CHECK(q.is_cuda() && cache.device() == q.device() && weights.device() == q.device() &&
                lengths.device() == q.device() && block_table.device() == q.device(),
                "all Verify inputs must be on the same HIP device");
    TORCH_CHECK(q.dim() == 4 && q.size(2) == kHeads && q.size(3) == kDim &&
                q.scalar_type() == at::kFloat8_e4m3fn && q.is_contiguous(),
                "Q must be contiguous E4M3FN [B, S, 64, 128]");
    const int64_t batch = q.size(0), steps = q.size(1);
    TORCH_CHECK(batch > 0 && batch <= 65535 && steps > 0 && steps <= INT_MAX / batch &&
                max_context_len > 0 && max_context_len <= 65535 * kColumns,
                "invalid Verify batch, steps or max_context_len");
    TORCH_CHECK(cache.dim() == 4 && cache.size(0) > 0 && cache.size(0) <= INT_MAX &&
                cache.scalar_type() == at::kByte && cache.size(1) == kPage &&
                cache.size(2) == 1 && cache.size(3) == kDim + 4 &&
                cache.stride(0) >= kPage * (kDim + 4) && cache.stride(1) == kDim + 4 &&
                cache.stride(3) == 1, "expected page-planar uint8 cache [pages, 32, 1, 132]");
    TORCH_CHECK(weights.scalar_type() == at::kFloat && weights.is_contiguous() &&
                weights.dim() == 2 && weights.size(0) == batch * steps && weights.size(1) == kHeads,
                "expected contiguous FP32 weights [B*S, 64]");
    TORCH_CHECK(lengths.scalar_type() == at::kInt && lengths.is_contiguous() &&
                lengths.dim() == 2 && lengths.size(0) == batch && lengths.size(1) == steps,
                "expected contiguous int32 lengths [B, S]");
    TORCH_CHECK(block_table.scalar_type() == at::kInt && block_table.dim() == 2 &&
                block_table.size(0) == batch && block_table.stride(1) == 1 &&
                block_table.size(1) >= (max_context_len + kPage - 1) / kPage,
                "expected int32 block table [B, pages] covering max_context_len");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(weights.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0 && cache.stride(0) % 16 == 0,
                "Q, weights and cache pages must be 16-byte aligned");
    const c10::cuda::CUDAGuard guard(q.device());
    const std::string_view arch(at::cuda::getDeviceProperties(q.get_device())->gcnArchName);
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx938", "FP8 Verify requires gfx938");
    auto output = torch::empty({batch * steps, max_context_len}, weights.options());
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
    const VerifyArgs args{reinterpret_cast<const uint8_t*>(q.data_ptr()), cache.data_ptr<uint8_t>(),
                          weights.data_ptr<float>(), lengths.data_ptr<int>(), block_table.data_ptr<int>(),
                          output.data_ptr<float>(), cache.stride(0), block_table.stride(0),
                          int(cache.size(0)), int(steps), int(max_context_len), clean_logits};
    const dim3 grid((steps + 1) / 2, (max_context_len + kColumns - 1) / kColumns, batch);
    verify_fp8_pairs<<<grid, 256, 2 * kQuery, at::cuda::getCurrentCUDAStream(q.get_device())>>>(args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
    return output;
}

}  // namespace lightop::deep_gemm
