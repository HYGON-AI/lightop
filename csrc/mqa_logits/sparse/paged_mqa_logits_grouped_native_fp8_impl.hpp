// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <cstring>

#include "sparse_page_mqa.h"
#include "../paged/paged_mqa_logits_fp8_impl.hpp"

namespace lightop {
namespace deep_gemm {
namespace grouped_sparse_native_fp8 {

using uintx4 = __attribute__((__vector_size__(4 * sizeof(unsigned)))) unsigned;

constexpr int kHeadDim = 128;
constexpr int kHeads = 32;
constexpr int kPageSize = 64;
constexpr int kTokenTile = 16;
constexpr int kTokenWarps = 4;
constexpr int kTokensPerCta = kTokenWarps * kPageSize;

inline int resolve_native_fp8_rows_per_cta(const int group_size) {
    switch (group_size) {
        case 1:
            return 1;
        case 3:
            return 3;
        case 4:
            return 2;
        case 5:
            return 3;
        case 6: {
            const char* rows =
                std::getenv("LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA");
            if (rows == nullptr || std::strcmp(rows, "3") == 0) {
                return 3;
            }
            if (std::strcmp(rows, "2") == 0) {
                return 2;
            }
            if (std::strcmp(rows, "6") == 0) {
                return 6;
            }
            TORCH_CHECK(
                false,
                "LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA must be 2, 3 or 6");
        }
        default:
            TORCH_CHECK(
                false, "native FP8 sparse MQA supports group_size 1/3/4/5/6");
    }
}

#if defined(__gfx938__)
// One 16-byte fragment holds two mmac k-slices (front and rear 8 bytes).
__device__ __forceinline__ void mma2(
    const uintx4& kv,
    const uintx4& q,
    fp32x4& c) {
    c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
        intx2{static_cast<int>(kv[0]), static_cast<int>(kv[1])},
        intx2{static_cast<int>(q[0]), static_cast<int>(q[1])},
        c,
        false,
        false);
    c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
        intx2{static_cast<int>(kv[2]), static_cast<int>(kv[3])},
        intx2{static_cast<int>(q[2]), static_cast<int>(q[3])},
        c,
        false,
        false);
}

struct PageFrag {
    uintx4 kv[4][2];
    float scale[4];
};

__device__ __forceinline__ void load_page(
    const uint8_t* __restrict__ kv,
    const uint64_t kv_stride,
    const int phys,
    const int lane,
    PageFrag& f) {
    const uint8_t* page = kv + static_cast<uint64_t>(phys) * kv_stride;
    const uint8_t* p = page + (lane & 15) * kHeadDim + (lane >> 4) * 16;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            f.kv[t][kb] = *reinterpret_cast<const uintx4*>(
                p + t * kTokenTile * kHeadDim + kb * 64);
        }
    }
    const float* sc =
        reinterpret_cast<const float*>(page + kPageSize * kHeadDim);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        f.scale[t] = sc[t * kTokenTile + (lane & 15)];
    }
}
#endif

// Zero nonzero_mask independently so compute CTAs can exit immediately when
// cta_seed * kTokensPerCta >= pair_max_length without global contention.
__global__ __launch_bounds__(256) void mqa_init_mask_kernel(
    int16_t* __restrict__ mask,
    const uint64_t mask_stride) {
    const uint64_t row = blockIdx.x;
    const uint64_t tid = threadIdx.x;
    int16_t* m = mask + row * mask_stride;
    if (mask_stride % 8 == 0 &&
        (reinterpret_cast<uintptr_t>(m) & 15u) == 0) {
        int4* m4 = reinterpret_cast<int4*>(m);
        for (uint64_t i = tid; i < mask_stride / 8; i += 256) {
            m4[i] = make_int4(0, 0, 0, 0);
        }
    } else {
        for (uint64_t i = tid; i < mask_stride; i += 256) {
            m[i] = 0;
        }
    }
}

// Direct global-to-VGPR native FP8 sparse MQA with double-buffered page
// prefetch and zero LDS allocation for maximum occupancy at small batch sizes.
template <int kGroupedRows, int kRowsPerCta>
__attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void paged_mqa_logits_grouped_native_fp8_kernel(
    const uint8_t* __restrict__ q,
    const uint8_t* __restrict__ kv_block,
    const uint64_t kv_cache_stride_bytes,
    const float* __restrict__ weights,
    const uint64_t logits_stride,
    const uint64_t mask_stride,
    const uint64_t block_table_stride,
    const int* __restrict__ context_lens,
    float* __restrict__ logits,
    const int* __restrict__ block_table,
    int16_t* __restrict__ sparse_mask,
    const int persistent_ctas_per_request) {
    static_assert(kGroupedRows == 1 ||
                  (kGroupedRows >= 3 && kGroupedRows <= 6));
#if defined(__gfx938__)
    static_assert(kRowsPerCta >= 1 && kRowsPerCta <= kGroupedRows);
    constexpr int kPairsPerRequest =
        (kGroupedRows + kRowsPerCta - 1) / kRowsPerCta;
    constexpr int kAlignment = 16;
    constexpr int kQElements = kHeads * kHeadDim;

    const int tid = threadIdx.x;
    const int token_warp = tid >> 6;
    const int lane = tid & 63;
    const int blocks_per_request =
        persistent_ctas_per_request * kPairsPerRequest;
    const int request = static_cast<int>(blockIdx.x) / blocks_per_request;
    const int request_block =
        static_cast<int>(blockIdx.x) - request * blocks_per_request;
    const int cta_seed = request_block / kPairsPerRequest;
    const int pair = request_block - cta_seed * kPairsPerRequest;
    const int group_first_row = request * kGroupedRows;
    const int pair_first_row = group_first_row + pair * kRowsPerCta;
    const int logits_limit = static_cast<int>(logits_stride);

    bool row_active[kRowsPerCta];
    int row_lengths[kRowsPerCta];
    int pair_max_length = 0;
    #pragma unroll
    for (int row = 0; row < kRowsPerCta; ++row) {
        row_active[row] = pair * kRowsPerCta + row < kGroupedRows;
        const int raw_length = row_active[row]
            ? context_lens[pair_first_row + row] : 0;
        const int length = raw_length < 0
            ? 0 : (raw_length > logits_limit ? logits_limit : raw_length);
        row_lengths[row] = length;
        pair_max_length = length > pair_max_length ? length : pair_max_length;
    }

    if (cta_seed * kTokensPerCta >= pair_max_length) {
        return;
    }

    uintx4 rq[kRowsPerCta][2][2];
    float rw[kRowsPerCta][8];
    const int q_lane = (lane & 15) * kHeadDim + (lane >> 4) * kAlignment;
    #pragma unroll
    for (int row = 0; row < kRowsPerCta; ++row) {
        if (!row_active[row]) continue;
        const uint8_t* qr =
            q + static_cast<uint64_t>(pair_first_row + row) * kQElements + q_lane;
        #pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                rq[row][qi][kb] = *reinterpret_cast<const uintx4*>(
                    qr + qi * kTokenTile * kHeadDim + kb * 64);
            }
            #pragma unroll
            for (int item = 0; item < 4; ++item) {
                rw[row][qi * 4 + item] = weights[
                    (pair_first_row + row) * kHeads +
                    qi * kTokenTile + item * 4 + (lane >> 4)];
            }
        }
    }

    const int n_pages = (pair_max_length + kPageSize - 1) / kPageSize;
    const int step = persistent_ctas_per_request * kTokenWarps;
    const int* btr = block_table +
        static_cast<uint64_t>(group_first_row) * block_table_stride;

    int pg = cta_seed * kTokenWarps + token_warp;
    if (pg < n_pages) {
        PageFrag cur;
        load_page(kv_block, kv_cache_stride_bytes, btr[pg], lane, cur);
        int nxt_pg = pg + step;
        int nxt_phys = btr[nxt_pg < n_pages ? nxt_pg : pg];
        while (true) {
            // Branch-free prefetch: past the end, re-read the current page.
            const int nn_pg = nxt_pg + step;
            const int nn_phys = btr[nn_pg < n_pages ? nn_pg : pg];
            PageFrag nxt;
            load_page(kv_block, kv_cache_stride_bytes, nxt_phys, lane, nxt);

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                fp32x4 acc[kRowsPerCta][2];
                #pragma unroll
                for (int row = 0; row < kRowsPerCta; ++row) {
                    acc[row][0] = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
                    acc[row][1] = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
                }
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    #pragma unroll
                    for (int row = 0; row < kRowsPerCta; ++row) {
                        if (!row_active[row]) continue;
                        #pragma unroll
                        for (int qi = 0; qi < 2; ++qi) {
                            mma2(cur.kv[t][kb], rq[row][qi][kb], acc[row][qi]);
                        }
                    }
                }
                float sums[kRowsPerCta];
                #pragma unroll
                for (int row = 0; row < kRowsPerCta; ++row) {
                    sums[row] = 0.0f;
                    if (!row_active[row]) continue;
                    #pragma unroll
                    for (int qi = 0; qi < 2; ++qi) {
                        #pragma unroll
                        for (int item = 0; item < 4; ++item) {
                            sums[row] += fmaxf(acc[row][qi][item], 0.0f) *
                                         rw[row][qi * 4 + item];
                        }
                    }
                    sums[row] += __shfl_down(sums[row], 16);
                    sums[row] += __shfl_down(sums[row], 32);
                    sums[row] *= cur.scale[t];
                }

                const int tile_token_offset =
                    pg * kPageSize + t * kTokenTile;
                const int token = tile_token_offset + lane;
                const uint64_t mask_tile =
                    static_cast<uint64_t>(tile_token_offset) / kTokenTile;
                #pragma unroll
                for (int row = 0; row < kRowsPerCta; ++row) {
                    if (!row_active[row]) continue;
                    const bool keep = lane < kTokenTile &&
                                      token < row_lengths[row] &&
                                      __float_as_uint(sums[row]) != 0u;
                    const uint64_t nonzero_bits = __ballot(keep);
                    const int q_idx = pair_first_row + row;
                    if (lane == 0 && tile_token_offset < logits_limit &&
                        mask_tile < mask_stride) {
                        sparse_mask[static_cast<uint64_t>(q_idx) * mask_stride +
                                    mask_tile] =
                            static_cast<int16_t>(nonzero_bits & 0xffffu);
                    }
                    if (keep) {
                        logits[static_cast<uint64_t>(q_idx) * logits_stride +
                               token] = sums[row];
                    }
                }
            }

            pg = nxt_pg;
            if (pg >= n_pages) break;
            cur = nxt;
            nxt_pg = nn_pg;
            nxt_phys = nn_phys;
        }
    }
#endif
}

template <int kGroupedRows, int kRowsPerCta>
void launch_grouped_kernel(
    const torch::Tensor& q,
    const torch::Tensor& kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    torch::Tensor& logits,
    torch::Tensor& nonzero_mask,
    const int persistent_ctas,
    cudaStream_t stream) {
    static_assert(kRowsPerCta >= 1 && kRowsPerCta <= kGroupedRows);
    constexpr int kPairsPerRequest =
        (kGroupedRows + kRowsPerCta - 1) / kRowsPerCta;
    constexpr int kThreads = kTokenWarps * WARP_SIZE_GPU;
    const auto logits_stride = static_cast<uint64_t>(logits.stride(0));
    const auto mask_stride = static_cast<uint64_t>(nonzero_mask.stride(0));
    const auto kv_cache_stride_bytes = static_cast<uint64_t>(
        kv_cache.stride(0) * kv_cache.element_size());
    const auto block_table_stride = static_cast<uint64_t>(block_table.stride(0));
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 16 == 0 &&
            kv_cache_stride_bytes % 16 == 0,
        "native FP8 sparse MQA requires 16-byte aligned q and kv_cache");
    const int64_t requests = q.size(0) / kGroupedRows;
    const int64_t blocks = persistent_ctas * requests * kPairsPerRequest;
    TORCH_CHECK(blocks <= INT32_MAX, "native FP8 sparse MQA grid is too large");
    const dim3 grid(static_cast<unsigned int>(blocks), 1, 1);
    const dim3 block(kThreads, 1, 1);

    mqa_init_mask_kernel<<<static_cast<unsigned int>(q.size(0)), 256, 0, stream>>>(
        nonzero_mask.data_ptr<int16_t>(), mask_stride);

    paged_mqa_logits_grouped_native_fp8_kernel<kGroupedRows, kRowsPerCta><<<
        grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()),
        kv_cache.data_ptr<uint8_t>(),
        kv_cache_stride_bytes,
        weights.data_ptr<float>(),
        logits_stride,
        mask_stride,
        block_table_stride,
        context_lens.data_ptr<int>(),
        logits.data_ptr<float>(),
        block_table.data_ptr<int>(),
        nonzero_mask.data_ptr<int16_t>(),
        persistent_ctas);
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "native FP8 sparse MQA launch failed: ",
                hipGetErrorString(error));
}

inline void dispatch_grouped_rows(
    const int group_size,
    const torch::Tensor& q,
    const torch::Tensor& kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    torch::Tensor& logits,
    torch::Tensor& nonzero_mask,
    const int persistent_ctas,
    cudaStream_t stream) {
    const int rows_per_cta = resolve_native_fp8_rows_per_cta(group_size);
    switch (group_size) {
        case 1:
            launch_grouped_kernel<1, 1>(q, kv_cache, weights, context_lens,
                block_table, logits, nonzero_mask, persistent_ctas, stream);
            return;
        case 3:
            launch_grouped_kernel<3, 3>(q, kv_cache, weights, context_lens,
                block_table, logits, nonzero_mask, persistent_ctas, stream);
            return;
        case 4:
            launch_grouped_kernel<4, 2>(q, kv_cache, weights, context_lens,
                block_table, logits, nonzero_mask, persistent_ctas, stream);
            return;
        case 5:
            launch_grouped_kernel<5, 3>(q, kv_cache, weights, context_lens,
                block_table, logits, nonzero_mask, persistent_ctas, stream);
            return;
        case 6: {
            if (rows_per_cta == 2) {
                launch_grouped_kernel<6, 2>(q, kv_cache, weights, context_lens,
                    block_table, logits, nonzero_mask, persistent_ctas, stream);
            } else if (rows_per_cta == 3) {
                launch_grouped_kernel<6, 3>(q, kv_cache, weights, context_lens,
                    block_table, logits, nonzero_mask, persistent_ctas, stream);
            } else {
                launch_grouped_kernel<6, 6>(q, kv_cache, weights, context_lens,
                    block_table, logits, nonzero_mask, persistent_ctas, stream);
            }
            return;
        }
        default:
            TORCH_CHECK(false, "native FP8 sparse MQA supports group_size 1/3/4/5/6");
    }
}

}  // namespace grouped_sparse_native_fp8
}  // namespace deep_gemm
}  // namespace lightop
