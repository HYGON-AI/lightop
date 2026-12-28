// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../../include/hcu_mmac.h"
#include "paged_mqa_logits_impl.hpp"

namespace lightop {
namespace deep_gemm {

using int8x8_t = __attribute__((__vector_size__(8 * sizeof(int8_t)))) int8_t;
using int8x16_t = __attribute__((__vector_size__(16 * sizeof(int8_t)))) int8_t;
using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;

union i8x16_t {
    int8x16_t data;
    struct {
        int8x8_t front;
        int8x8_t rear;
    };
};

inline __device__ __forceinline__ void builtin_i8_mmac(const int8x8_t& reg_a, const int8x8_t& reg_b, int32x4_t& reg_c) {
#if __has_builtin(__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts)
    const auto a = __builtin_bit_cast(intx2, reg_a);
    const auto b = __builtin_bit_cast(intx2, reg_b);
    reg_c = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(a, b, reg_c, false, false, false);
#elif __has_builtin(__builtin_hcu_mmac_i32_16x16x32_i8_clamp)
    reg_c = __builtin_hcu_mmac_i32_16x16x32_i8_clamp(
        __builtin_bit_cast(intx2, reg_a), __builtin_bit_cast(intx2, reg_b), reg_c, 0);
#elif __has_builtin(__builtin_amdgcn_mmac_i32_16x16x32i8)
    reg_c = __builtin_amdgcn_mmac_i32_16x16x32i8(
        __builtin_bit_cast(long, reg_a), __builtin_bit_cast(long, reg_b), reg_c);
#else
    // Wave64 fallback for the same 16x16x32 dot products. Each group of
    // 16 lanes supplies eight consecutive K values per row and column.
    const int lane = threadIdx.x % 64;
#pragma unroll 1
    for (int part = 0; part < 4; ++part) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int a = __shfl(int(reg_a[k]), 16 * part + lane % 16, 64);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = __shfl(int(reg_b[k]), 16 * part + 4 * j + lane / 16, 64);
                reg_c[j] += a * b;
            }
        }
    }
#endif
}

// DTK's wave64 acquire/release synchronization, from amd_warp_sync_functions.h.
// Used only after Q's cross-wave handoff: each wave then owns a disjoint 2KiB
// K region. Preserve cross-lane LDS visibility and completion before overwrite.
inline __device__ __forceinline__ void indexed_wave_barrier() {
#if defined(__gfx936__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#else
    __syncthreads();
#endif
}

// All active lanes in a wave carry the same metadata at these call sites.
// Mark that fact explicitly so page addressing uses scalar registers on gfx936.
inline __device__ __forceinline__ int indexed_wave_uniform(int value) {
#if defined(__gfx936__)
    return __builtin_amdgcn_readfirstlane(value);
#else
    return value;
#endif
}

// The existing INT8 matrix fragments are reused here, with arbitrary physical
// cache pages and optional candidate addressing. Dense waves process two
// complete pages to amortize Q/weight setup; general/candidate waves retain
// four tiles. Invalid tokens write -inf without reading their page.
template<int Heads, bool Candidates, int TableBlock = 0, int StoragePage = 0, bool Clean = true, bool RowsFirst = false, int CandidateBlock = 8, bool SeparatedCache = false>
__global__ void indexer_logits_paged_int8_kernel(
    const int8_t* q, const uint8_t* cache, const float* weights,
    const int32_t* lengths, const int32_t* table, const int32_t* candidates,
    float* output, int width, int output_stride, int table_columns,
    int64_t table_stride, int64_t candidate_stride, int candidate_columns,
    int runtime_table_block, int candidate_block, int runtime_storage_page,
    int64_t cache_pages, int64_t cache_stride,
    const float* cache_scales = nullptr,
    const int32_t* request_indices = nullptr,
    const int32_t* cand_lens = nullptr) {
    const int table_block = TableBlock ? TableBlock : runtime_table_block;
    const int storage_page = StoragePage ? StoragePage : runtime_storage_page;
    constexpr int HeadTiles = Heads / 16;
    constexpr bool DensePage = !SeparatedCache && !Candidates && TableBlock == 64 && StoragePage == 64;
    constexpr bool LiveGrid = DensePage && !Clean;
    constexpr int Tiles = DensePage ? 8 : 4;
    const int row = RowsFirst ? blockIdx.x : blockIdx.y;
    const int table_row = request_indices ? indexed_wave_uniform(request_indices[row]) : row;
    const int row_length = indexed_wave_uniform(lengths[row]);
    const int row_cand_len = (Candidates && cand_lens) ? indexed_wave_uniform(cand_lens[row]) : width;
    const int first_block_base = int(RowsFirst ? blockIdx.y : blockIdx.x) * (4 * Tiles * 16);
    if constexpr (Candidates) {
        if (cand_lens && first_block_base >= row_cand_len) {
            if constexpr (Clean) {
                for (int offset = threadIdx.x; offset < 4 * Tiles * 16; offset += 256) {
                    const int column = first_block_base + offset;
                    if (column < width) output[int64_t(row) * output_stride + column] = -INFINITY;
                }
            }
            return;
        }
    }
    // Graph replay keeps the maximum-context output shape. Entirely padded
    // CTAs only fill the promised -inf output: no Q/K loads or matrix work.
    // Candidate columns are indirect and cannot use this logical-length test.
    if constexpr (!Candidates) {
        if (first_block_base >= row_length) {
            if constexpr (Clean) {
                for (int offset = threadIdx.x; offset < 4 * Tiles * 16; offset += 256) {
                    const int column = first_block_base + offset;
                    if (column < width) output[int64_t(row) * output_stride + column] = -INFINITY;
                }
            }
            return;
        }
    }
    const int lane = threadIdx.x % 64;
    const int wave = indexed_wave_uniform(threadIdx.x / 64);
    const int channel_group = lane / 16;
    const int token_lane = lane % 16;
    // Stage one 16-token tile per wave. Four adjacent lanes load one 64-byte
    // half-row, matching the contiguous lane mapping of the regular INT8 path.
    // XOR the 16-byte chunks so MMAC fragment reads do not all hit one LDS bank.
    __shared__ __align__(16) uint8_t key_tiles[4 * 16 * 128];
    // Load Q once per CTA with contiguous vector loads. The four waves read
    // their MMAC fragments from LDS, then reuse the same storage for K tiles.
    #pragma unroll
    for (int vector_index = threadIdx.x; vector_index < Heads * 8; vector_index += 256) {
        const int head = vector_index / 8;
        const int chunk = vector_index % 8;
        const int swizzled = (chunk ^ (head & 7)) * 16;
        *reinterpret_cast<int8x16_t*>(key_tiles + head * 128 + swizzled) =
            *reinterpret_cast<const int8x16_t*>(q + int64_t(row) * Heads * 128 + vector_index * 16);
    }
    __syncthreads();
    int8x8_t queries[HeadTiles][4];
    float head_weights[HeadTiles][4];
    #pragma unroll
    for (int h = 0; h < HeadTiles; ++h) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int head = h * 16 + token_lane;
            const int channel = channel_group * 8 + k * 32;
            const int swizzled = ((channel / 16) ^ (head & 7)) * 16 + channel % 16;
            queries[h][k] = *reinterpret_cast<const int8x8_t*>(key_tiles + head * 128 + swizzled);
            head_weights[h][k] = weights[int64_t(row) * Heads + h * 16 + channel_group + k * 4];
        }
    }
    __syncthreads();
    // Query each physical page once and reuse it across four 16-token
    // MMAC tiles. The dense path handles a second page with the same Q setup.
    // A bounded grid walks live columns on device during graph replay. Q
    // remains in registers; each wave still owns its disjoint K staging area.
    const int walk_end = LiveGrid ? min(width, row_length) : first_block_base + 4 * Tiles * 16;
    const int walk_step = LiveGrid ? int(RowsFirst ? gridDim.y : gridDim.x) * (4 * Tiles * 16) : 4 * Tiles * 16;
    for (int64_t block_base = first_block_base; block_base < walk_end; block_base += walk_step) {
    const int wave_base = block_base + wave * Tiles * 16;
    int32_t dense_physical = -1;
    bool dense_page_valid = false;
    const uint8_t* dense_page = cache;
    if constexpr (DensePage) {
        if (wave_base < width && wave_base < row_length && wave_base / 64 < table_columns)
            dense_physical = indexed_wave_uniform(table[int64_t(row) * table_stride + wave_base / 64]);
        dense_page_valid = dense_physical >= 0 && int64_t(dense_physical) < cache_pages;
        if (dense_page_valid) dense_page = cache + int64_t(dense_physical) * cache_stride;
    }
    #pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int column = block_base + (wave * Tiles + tile) * 16 + token_lane;
        const int load_token = lane / 4;
        bool valid;
        bool load_valid;
        const uint8_t* load_page;
        int load_offset;
        float scale;
        if constexpr (DensePage) {
            if (tile == 4) {
                const int page_base = wave_base + 64;
                dense_physical = -1;
                if (page_base < width && page_base < row_length && page_base / 64 < table_columns)
                    dense_physical = indexed_wave_uniform(table[int64_t(row) * table_stride + page_base / 64]);
                dense_page_valid = dense_physical >= 0 && int64_t(dense_physical) < cache_pages;
                dense_page = dense_page_valid ? cache + int64_t(dense_physical) * cache_stride : cache;
            }
            const int page_tile = tile % 4;
            valid = dense_page_valid && column < width && column < row_length;
            scale = valid ? reinterpret_cast<const float*>(dense_page + 64 * 128)[page_tile * 16 + token_lane] : 0.f;
            const int load_column = wave_base + tile * 16 + load_token;
            load_valid = dense_page_valid && load_column < width && load_column < row_length;
            load_page = dense_page;
            load_offset = page_tile * 16 + load_token;
        } else {
        int64_t logical = column;
        valid = column < width && (!Candidates || !cand_lens || column < row_cand_len);
        if constexpr (Candidates) {
            const int block = column / CandidateBlock;
            const int32_t selected = valid && block < candidate_columns ? candidates[int64_t(row) * candidate_stride + block] : -1;
            logical = int64_t(selected) * CandidateBlock + column % CandidateBlock;
            valid = valid && selected >= 0;
        }
        if constexpr (SeparatedCache) {
            valid = valid && logical >= 0 && logical < row_length && logical < table_columns;
            const int32_t physical = valid ? table[int64_t(table_row) * table_stride + logical] : -1;
            valid = valid && physical >= 0 && int64_t(physical) < cache_pages;
            scale = valid ? cache_scales[physical] : 0.f;
            const int64_t load_slot = int64_t(__shfl(physical, load_token, 64));
            load_valid = __shfl(int(valid), load_token, 64) != 0;
            load_page = load_valid ? cache + load_slot * 128 : cache;
            load_offset = 0;
        } else {
            valid = valid && logical >= 0 && logical < row_length && logical / table_block < table_columns;
            const int32_t physical = valid ? table[int64_t(table_row) * table_stride + logical / table_block] : -1;
            const int64_t slot = int64_t(physical) * table_block + logical % table_block;
            valid = valid && physical >= 0 && slot >= 0 && slot < cache_pages * storage_page;
            const uint8_t* page = valid ? cache + slot / storage_page * cache_stride : cache;
            const int offset = valid ? slot % storage_page : 0;
            scale = valid ? reinterpret_cast<const float*>(page + storage_page * 128)[offset] : 0.f;
            // The first 16 lanes hold one address per token. Broadcast it to the
            // four adjacent loading lanes; MMAC retains its token-major mapping.
            const uint64_t load_slot = uint64_t(__shfl(uint32_t(slot), load_token, 64)) |
                (uint64_t(__shfl(uint32_t(uint64_t(slot) >> 32), load_token, 64)) << 32);
            load_valid = __shfl(int(valid), load_token, 64) != 0;
            load_page = load_valid ? cache + load_slot / storage_page * cache_stride : cache;
            load_offset = load_valid ? load_slot % storage_page : 0;
        }
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int channel = (lane % 4) * 16 + half * 64;
            // Raw dword transport avoids scalarizing the conditional i8x16
            // value into 16 byte phi nodes. The 128 payload bits are unchanged.
            uint4 vector = {};
            if (load_valid) vector = *reinterpret_cast<const uint4*>(load_page + load_offset * 128 + channel);
            const int swizzled = ((channel / 16) ^ (load_token & 7)) * 16;
            *reinterpret_cast<uint4*>(key_tiles + (wave * 16 + load_token) * 128 + swizzled) = vector;
        }
        indexed_wave_barrier();
        int32x4_t acc[HeadTiles];
        #pragma unroll
        for (int h = 0; h < HeadTiles; ++h) acc[h] = {0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int channel = channel_group * 8 + k * 32;
            const int swizzled = ((channel / 16) ^ (token_lane & 7)) * 16 + channel % 16;
            const int8x8_t key = *reinterpret_cast<const int8x8_t*>(
                key_tiles + (wave * 16 + token_lane) * 128 + swizzled);
            #pragma unroll
            for (int h = 0; h < HeadTiles; ++h) builtin_i8_mmac(key, queries[h][k], acc[h]);
        }
        float sum = 0.f;
        #pragma unroll
        for (int h = 0; h < HeadTiles; ++h) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) sum += fmaxf(float(acc[h][k]), 0.f) * head_weights[h][k];
        }
        sum *= scale;
        sum += __shfl_down(sum, 16, 64);
        sum += __shfl_down(sum, 32, 64);
        if (lane < 16 && column < width)
            output[int64_t(row) * output_stride + column] = valid ? sum : -INFINITY;
        indexed_wave_barrier();
    }
    }
}

template <typename Element, int kNextN = 1, int kNumHeads = 64, int kHeadDim = 128, int BLOCK_KV = 64, int kBatchSplit,
          int kNumWarps = 4, int kTokensPerWarp = BLOCK_KV>
__attribute__((amdgpu_flat_work_group_size(1, 512))) __global__ void
paged_mqa_logits_int8(const Element* q, const Element* kv_block, const float* kv_block_scales, const float* weights,
                      const int, const int, const uint64_t kv_cache_stride_bytes, const uint64_t logits_stride,
                      const uint64_t block_table_stride, const int* context_lens, float* logits, const int* block_table,
                      const int*) {
    const int& warp_idx = threadIdx.x / 64;
    const int& lane_idx = threadIdx.x % 64;
    const int& t_id = threadIdx.x;

    static constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;

    static constexpr int K_TILE = 64;
    static constexpr int Q_TILE = 16;
    static constexpr int KV_TILE = 16;
    static constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    static constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    static constexpr int PAGES_PER_WARP = kTokensPerWarp / BLOCK_KV;
    static constexpr int Stages = kHeadDim / K_TILE;
    LIGHTOP_STATIC_ASSERT(std::is_same<Element, int8_t>::value, "Invalid INT8 element type");
    LIGHTOP_STATIC_ASSERT(kBatchSplit == BLOCK_KV * kNumWarps, "Invalid INT8 batch split");
    LIGHTOP_STATIC_ASSERT(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64, "Invalid BLOCK_KV");
    LIGHTOP_STATIC_ASSERT(kTokensPerWarp % BLOCK_KV == 0 && kTokensPerWarp <= WARP_SIZE_GPU, "Invalid tokens per warp");

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];

    auto* smem_kv_block = reinterpret_cast<uint8_t*>(smem_buffer);

    const auto next_n = kNextN != 1 ? blockIdx.x % kNextN : 0;

    int q_idx = blockIdx.y;
    int start_kv_idx = blockIdx.x / kNextN * kNumWarps * PAGES_PER_WARP;
    int kv_idx = start_kv_idx + warp_idx * PAGES_PER_WARP;
    int context_len = context_lens[q_idx];
    int num_kv = ceil_div(context_len, BLOCK_KV);

    // Calculate logits KV block offset in advance
    auto base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;
    auto base_seq_kv_offset = kv_idx * BLOCK_KV;

    if (start_kv_idx >= num_kv) {
        uint32_t fill_offset = base_logits_offset + base_seq_kv_offset + lane_idx;
        if (lane_idx < kTokensPerWarp && base_seq_kv_offset + lane_idx < logits_stride) {
            logits[fill_offset] = -INFINITY;
        }
        return;
    }

    // fetch Q && Q weights
    auto gQ = q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim;
    constexpr int kAlignmentQ = 16 / sizeof(uint8_t);
    constexpr int fetch_q_cnt = constexpr_ceil_div(kNumHeads * kHeadDim, kNumWarps * WARP_SIZE_GPU * kAlignmentQ);
    constexpr int fetch_q_stride = kAlignmentQ * kNumWarps * WARP_SIZE_GPU;

#pragma unroll
    for (int i = 0; i < fetch_q_cnt; ++i) {
        auto pos = t_id * kAlignmentQ + i * fetch_q_stride;
        if (pos + kAlignmentQ <= kNumHeads * kHeadDim) {
            *reinterpret_cast<i8x16_t*>(&smem_kv_block[pos]) = *reinterpret_cast<const i8x16_t*>(&gQ[pos]);
        }
    }

    auto gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;
    auto smem_weight = reinterpret_cast<float*>(smem_kv_block + kNumHeads * kHeadDim);
    if (warp_idx == 0 && lane_idx < kNumHeads) {
        smem_weight[lane_idx] = gW[lane_idx];
    }

    // fetch kv block idx
    int kv_block_idx[PAGES_PER_WARP];
    uint64_t block_table_offset = q_idx * block_table_stride + kv_idx;
#pragma unroll
    for (int i = 0; i < PAGES_PER_WARP; ++i) {
        kv_block_idx[i] = kv_idx + i < num_kv ? block_table[block_table_offset + i] : -1;
    }

    // fetch kv block scales
    const int kv_scale_stride = kv_cache_stride_bytes / sizeof(float);
    auto* smem_kv_scales = reinterpret_cast<float*>(smem_kv_block + kNumHeads * kHeadDim + kNumHeads * sizeof(float));
    if (lane_idx < kTokensPerWarp) {
        const int lane_page_delta = lane_idx / BLOCK_KV;
        const int lane_row_in_page = lane_idx % BLOCK_KV;
        const int lane_block_idx = kv_block_idx[lane_page_delta];
        if (lane_block_idx != -1) {
            auto gKv_scales = kv_block_scales + lane_block_idx * kv_scale_stride;
            smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = gKv_scales[lane_row_in_page];
        } else {
            smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = 0.0f;
        }
    }

    constexpr int heads_cnt = Q_ITER;
    constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
    i8x16_t reg_q_operand[heads_cnt][K_BLOCK_MAX];

    __syncthreads();
    // pre-fetch Q from smem
    auto base_fetch_lds_Q = lane_idx % 16 * kHeadDim + lane_idx / 16 * 16;
#pragma unroll
    for (int i = 0; i < heads_cnt; ++i) {
#pragma unroll
        for (int j = 0; j < K_BLOCK_MAX; ++j) {
            auto offset = base_fetch_lds_Q + i * Q_TILE * kHeadDim + j * K_TILE;
            if constexpr (kNumHeads < Q_TILE) {
                reg_q_operand[i][j] = load_padded_q_operand<kNumHeads, Q_TILE, i8x16_t>(
                    smem_kv_block, offset, i * Q_TILE + lane_idx % Q_TILE);
            } else {
                reg_q_operand[i][j] = *reinterpret_cast<i8x16_t*>(&smem_kv_block[offset]);
            }
        }
    }

    // pre-fetch weights
    float reg_weights[heads_cnt * 4];
#pragma unroll
    for (int j = 0; j < Q_ITER; ++j) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (kNumHeads < Q_TILE) {
                reg_weights[j * 4 + k] = load_padded_weight<kNumHeads, Q_TILE>(
                    smem_weight, j * Q_TILE + k * 4 + lane_idx / Q_TILE);
            } else {
                reg_weights[j * 4 + k] = smem_weight[j * 16 + k * 4 + lane_idx / 16];
            }
        }
    }

    // pre-fetch kv_scale
    float kv_scale[KV_ITER];
    const int logits_t_offset = warp_idx * kTokensPerWarp + lane_idx % 16;
#pragma unroll
    for (int i = 0; i < KV_ITER; ++i) {
        kv_scale[i] = smem_kv_scales[logits_t_offset + i * 16];
    }

    __syncthreads();

    // shared data loading complete, invalid warps return in advance
    if (kv_idx >= num_kv) {
        uint32_t fill_offset = base_logits_offset + base_seq_kv_offset + lane_idx;
        if (lane_idx < kTokensPerWarp && base_seq_kv_offset + lane_idx < logits_stride) {
            logits[fill_offset] = -INFINITY;
        }
        return;
    }

    // fetch kv block
    constexpr int kAlignmentKV = 16 / sizeof(uint8_t);
    constexpr int prefetch_kv_stage = KV_ITER >= 2 ? 2 : 1;
    constexpr int smem_kv_block_per_warp = prefetch_kv_stage * KV_TILE * kHeadDim;

    auto smem_warp_kv_start = smem_kv_block + warp_idx * smem_kv_block_per_warp;

#pragma unroll
    for (int i = 0; i < prefetch_kv_stage; ++i) {
        const int page_delta = i * KV_TILE / BLOCK_KV;
        const int row_in_page = i * KV_TILE % BLOCK_KV;
        const int current_block_idx = kv_block_idx[page_delta];
        auto gKv =
            current_block_idx != -1 ? kv_block + (int64_t)current_block_idx * BLOCK_KV * (kHeadDim + 4) : kv_block;
        long glob_kv_desc[2];
        glob_kv_desc[0] = *reinterpret_cast<const long*>(&gKv);
        glob_kv_desc[1] = (long)0x20000 << 32 | 0xFFFFFFFE;
        auto* src = reinterpret_cast<v4i*>(glob_kv_desc);
        auto glob_stage_offset = row_in_page * kHeadDim;
        auto smem_per_stage = smem_warp_kv_start + i * KV_TILE * kHeadDim;
#pragma unroll
        for (int j = 0; j < Stages; ++j) {
            auto smem_ptr = smem_per_stage + j * KV_TILE * K_TILE;
            auto inner_warp_offset = current_block_idx != -1 ? glob_stage_offset + lane_idx % 4 * kAlignmentKV +
                                                                   lane_idx / 4 * kHeadDim + j * K_TILE
                                                             : -1;
            buffer_load_lds_x4(src, smem_ptr, inner_warp_offset);
        }
    }

    // pre-fetch KV from smem
    i8x16_t reg_kv_operand;

    auto base_fetch_lds_KV = lane_idx % 16 * K_TILE + lane_idx / 16 * 16;

    int32x4_t acc[Q_ITER][KV_ITER];
#pragma unroll
    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
#pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            acc[q_iter][kv_iter] = {0, 0, 0, 0};
        }
    }
    float sum_result[KV_ITER] = {0.f};
    constexpr int num_issue_kv_prefetch = Stages * prefetch_kv_stage;

#pragma unroll
    for (uint32_t kv_iter = 0; kv_iter < KV_ITER - prefetch_kv_stage; ++kv_iter) {
        const uint32_t load_kv_iter = kv_iter + prefetch_kv_stage;
        const int page_delta = load_kv_iter * KV_TILE / BLOCK_KV;
        const int row_in_page = load_kv_iter * KV_TILE % BLOCK_KV;
        const int current_block_idx = kv_block_idx[page_delta];
        auto gKv =
            current_block_idx != -1 ? kv_block + (int64_t)current_block_idx * BLOCK_KV * (kHeadDim + 4) : kv_block;
        long glob_kv_desc[2];
        glob_kv_desc[0] = *reinterpret_cast<const long*>(&gKv);
        glob_kv_desc[1] = (long)0x20000 << 32 | 0xFFFFFFFE;
        auto* src = reinterpret_cast<v4i*>(glob_kv_desc);
        auto glob_stage_offset = row_in_page * kHeadDim;
        auto smem_per_stage = smem_warp_kv_start + kv_iter % prefetch_kv_stage * KV_TILE * kHeadDim;
#pragma unroll
        for (uint32_t k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
            auto fetch_lds_kv = base_fetch_lds_KV + k_block * K_TILE * KV_TILE;
            WAIT_VMCNT_LDS(num_issue_kv_prefetch - 1);

            int lds_addr = reinterpret_cast<size_t>(smem_per_stage + fetch_lds_kv);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("\n ds_read_b128 %0 ,%1\n\t"
                         "s_waitcnt lgkmcnt(0) \n\t"
                         "s_barrier \n\t"
                         : "=v"(reg_kv_operand)
                         : "v"(lds_addr)
                         :);
            __builtin_amdgcn_sched_barrier(0);

            auto smem_ptr = smem_per_stage + k_block * KV_TILE * K_TILE;
            int inner_warp_offset = current_block_idx != -1 ? glob_stage_offset + lane_idx % 4 * kAlignmentKV +
                                                                  lane_idx / 4 * kHeadDim + k_block * K_TILE
                                                            : -1;
            buffer_load_lds_x4(src, smem_ptr, inner_warp_offset);

#pragma unroll
            for (int i = 0; i < Q_ITER; ++i) {
                builtin_i8_mmac(reg_kv_operand.front, reg_q_operand[i][k_block].front, acc[i][kv_iter]);
                builtin_i8_mmac(reg_kv_operand.rear, reg_q_operand[i][k_block].rear, acc[i][kv_iter]);
            }

            if (k_block == K_BLOCK_MAX - 1) {
                const auto& transform = [&](const uint32_t& j, const uint32_t& k, const int32_t& value) {
                    return fmaxf(static_cast<float>(value), 0.0f) * reg_weights[j * 4 + k];
                };

                auto& sum = sum_result[kv_iter];
                // Intra-thread reduction
                for (int j = 0; j < Q_ITER; ++j) {
                    for (int k = 0; k < 4; ++k) {
                        sum += transform(j, k, acc[j][kv_iter][k]);
                    }
                }

                sum *= kv_scale[kv_iter];

// Inter-thread reduction
#pragma unroll
                for (uint32_t shfl_idx = 16, j = 0; j < 2; ++j, shfl_idx = shfl_idx << 1) {
                    sum += __shfl_down_sync(0xffffffffffffffff, sum, shfl_idx);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t kv_iter = KV_ITER - prefetch_kv_stage; kv_iter < KV_ITER; ++kv_iter) {
        auto smem_per_stage = smem_warp_kv_start + kv_iter % prefetch_kv_stage * KV_TILE * kHeadDim;
#pragma unroll
        for (uint32_t k_block = 0; k_block < Stages; ++k_block) {
            auto fetch_lds_kv = base_fetch_lds_KV + k_block * K_TILE * KV_TILE;
            WAIT_VMCNT_LDS(num_issue_kv_prefetch - (kv_iter - (KV_ITER - prefetch_kv_stage)) * Stages - k_block - 1);

            int lds_addr = reinterpret_cast<size_t>(smem_per_stage + fetch_lds_kv);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("\n ds_read_b128 %0 ,%1\n\t"
                         "s_waitcnt lgkmcnt(0) \n\t"
                         : "=v"(reg_kv_operand)
                         : "v"(lds_addr)
                         :);
            __builtin_amdgcn_sched_barrier(0);

#pragma unroll
            for (int i = 0; i < Q_ITER; ++i) {
                builtin_i8_mmac(reg_kv_operand.front, reg_q_operand[i][k_block].front, acc[i][kv_iter]);
                builtin_i8_mmac(reg_kv_operand.rear, reg_q_operand[i][k_block].rear, acc[i][kv_iter]);
            }

            if (k_block == K_BLOCK_MAX - 1) {
                const auto& transform = [&](const uint32_t& j, const uint32_t& k, const int32_t& value) {
                    return fmaxf(static_cast<float>(value), 0.0f) * reg_weights[j * 4 + k];
                };

                auto& sum = sum_result[kv_iter];
                // Intra-thread reduction
                for (int j = 0; j < Q_ITER; ++j) {
                    for (int k = 0; k < 4; ++k) {
                        sum += transform(j, k, acc[j][kv_iter][k]);
                    }
                }

                sum *= kv_scale[kv_iter];

// Inter-thread reduction
#pragma unroll
                for (uint32_t shfl_idx = 16, j = 0; j < 2; ++j, shfl_idx = shfl_idx << 1) {
                    sum += __shfl_down_sync(0xffffffffffffffff, sum, shfl_idx);
                }
            }
        }
    }

    __syncthreads();
    auto* smem_write_back = reinterpret_cast<float*>(smem_kv_block);
    if (lane_idx < 16) {
#pragma unroll
        for (int i = 0; i < KV_ITER; ++i) {
            smem_write_back[warp_idx * kTokensPerWarp + i * KV_TILE + lane_idx % 16] = sum_result[i];
        }
    }
    __syncthreads();

    float permuted_result = lane_idx < kTokensPerWarp ? smem_write_back[warp_idx * kTokensPerWarp + lane_idx] : 0.0f;

    // Store into the global memory
    auto seq_kv_offset = base_seq_kv_offset + lane_idx;
    if (lane_idx < kTokensPerWarp && seq_kv_offset < context_len - (kNextN - next_n) + 1) {
        logits[base_logits_offset + seq_kv_offset] = permuted_result;
    } else if (lane_idx < kTokensPerWarp && seq_kv_offset < logits_stride) {
        logits[base_logits_offset + seq_kv_offset] = -INFINITY;
    }
}

// Multi-next dense INT8 path with Q and weights resident in VGPRs.
//
// Every wave owns one 16-token KV tile.  The four waves collectively cover a
// 256-token CTA, load each KV tile and its scales once, then each wave consumes
// that tile for all next queries.  Keeping every Q/weight operand in VGPRs is
// practical for H8/H16 and avoids both per-next KV reloads and an LDS Q cache.
template <typename Element, int kNextN, int kNumHeads, int kHeadDim = 128, int BLOCK_KV = 64>
__attribute__((amdgpu_flat_work_group_size(1, 512))) __global__ void
paged_mqa_logits_int8_multi_next_reg_qw(const Element* q,
                                         const Element* kv_block,
                                         const float* kv_block_scales,
                                         const float* weights,
                                         const int,
                                         const int,
                                         const uint64_t kv_cache_stride_bytes,
                                         const uint64_t logits_stride,
                                         const uint64_t block_table_stride,
                                         const int* context_lens,
                                         float* logits,
                                         const int* block_table,
                                         const int*) {
    constexpr int K_TILE = 64;
    constexpr int Q_TILE = 16;
    constexpr int KV_TILE = 16;
    constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
    constexpr int kNumWarps = 4;
    constexpr int KV_ITER = 4;
    constexpr int kTokensPerCta = kNumWarps * KV_ITER * KV_TILE;
    constexpr int kAlignmentQ = 16;

    LIGHTOP_STATIC_ASSERT(std::is_same<Element, int8_t>::value, "Invalid INT8 element type");
    LIGHTOP_STATIC_ASSERT(kNextN >= 2 && kNextN <= 5, "Invalid multi-next size");
    LIGHTOP_STATIC_ASSERT(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64,
                          "Invalid page-major BLOCK_KV");
    LIGHTOP_STATIC_ASSERT(kHeadDim == 128, "Invalid INT8 KV tile shape");
    LIGHTOP_STATIC_ASSERT(kNumHeads <= 16, "Register-QW INT8 multi-next path only supports H8/H16");

    const int warp_idx = threadIdx.x / WARP_SIZE_GPU;
    const int lane_idx = threadIdx.x % WARP_SIZE_GPU;
    const int t_id = threadIdx.x;
    const int q_idx = blockIdx.y;
    const int context_len = context_lens[q_idx];
    const int num_kv = ceil_div(context_len, BLOCK_KV);
    const int cta_seq_kv_offset = blockIdx.x * kTokensPerCta;
    if (cta_seq_kv_offset >= num_kv * BLOCK_KV) {
        #pragma unroll
        for (int next_n = 0; next_n < kNextN; ++next_n) {
            const int seq_kv_offset = cta_seq_kv_offset + t_id;
            if (seq_kv_offset < logits_stride) {
                logits[q_idx * kNextN * logits_stride + next_n * logits_stride + seq_kv_offset] = -INFINITY;
            }
        }
        return;
    }

    i8x16_t reg_q_operand[kNextN][Q_ITER][K_BLOCK_MAX];
    const int base_fetch_q = lane_idx % Q_TILE * kHeadDim + lane_idx / Q_TILE * kAlignmentQ;
    #pragma unroll
    for (int next_n = 0; next_n < kNextN; ++next_n) {
        const auto* gQ = q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim;
        #pragma unroll
        for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
            #pragma unroll
            for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
                const int head_idx = q_iter * Q_TILE + lane_idx % Q_TILE;
                const int q_offset = base_fetch_q + q_iter * Q_TILE * kHeadDim + k_block * K_TILE;
                i8x16_t value = {};
                if (head_idx < kNumHeads) {
                    value = *reinterpret_cast<const i8x16_t*>(&gQ[q_offset]);
                }
                reg_q_operand[next_n][q_iter][k_block] = value;
            }
        }
    }

    float reg_weights[kNextN][Q_ITER * 4];
    #pragma unroll
    for (int next_n = 0; next_n < kNextN; ++next_n) {
        const auto* gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;
        #pragma unroll
        for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
            #pragma unroll
            for (int weight_idx = 0; weight_idx < 4; ++weight_idx) {
                const int head_idx = q_iter * Q_TILE + weight_idx * 4 + lane_idx / Q_TILE;
                reg_weights[next_n][q_iter * 4 + weight_idx] =
                    head_idx < kNumHeads ? gW[head_idx] : 0.0f;
            }
        }
    }

    // The KV tile stays in registers.  This retains the one-load-per-tile
    // reuse across all next queries while avoiding a raw-buffer-to-LDS
    // dependency in the INT8 path.
    const uint64_t block_table_offset = q_idx * block_table_stride;
    const int kv_scale_stride = kv_cache_stride_bytes / sizeof(float);
    const int base_fetch_kv = lane_idx % KV_TILE * kHeadDim + lane_idx / KV_TILE * kAlignmentQ;

    #pragma unroll
    for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
        const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
        const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
        const bool valid = seq_kv_tile_offset / BLOCK_KV < num_kv;
        int kv_block_idx = -1;
        if (lane_idx == 0 && valid) {
            kv_block_idx = block_table[block_table_offset + seq_kv_tile_offset / BLOCK_KV];
        }
        kv_block_idx = __shfl_sync(0xffffffffffffffff, kv_block_idx, 0);
        const bool tile_valid = valid && kv_block_idx != -1;
        float lane_kv_scale = 0.0f;
        i8x16_t reg_kv_operands[K_BLOCK_MAX] = {};

        if (tile_valid) {
            const auto* page = reinterpret_cast<const uint8_t*>(kv_block) +
                static_cast<int64_t>(kv_block_idx) * kv_cache_stride_bytes;
            const int page_tile_offset =
                (seq_kv_tile_offset % BLOCK_KV) * kHeadDim + base_fetch_kv;
            #pragma unroll
            for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
                reg_kv_operands[k_block] = *reinterpret_cast<const i8x16_t*>(
                    page + page_tile_offset + k_block * K_TILE);
            }
            if (lane_idx < KV_TILE) {
                const auto* page_scales = kv_block_scales +
                    static_cast<int64_t>(kv_block_idx) * kv_scale_stride;
                lane_kv_scale = page_scales[seq_kv_tile_offset % BLOCK_KV + lane_idx];
            }
        }

        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        lane_kv_scale = __shfl_sync(0xffffffffffffffff, lane_kv_scale, lane_idx % KV_TILE);

        #pragma unroll
        for (int next_n = 0; next_n < kNextN; ++next_n) {
            float sum = 0.0f;
            if (tile_valid) {
                int32x4_t acc[Q_ITER];
                #pragma unroll
                for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
                    acc[q_iter] = {0, 0, 0, 0};
                }

                #pragma unroll
                for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
                    const auto& reg_kv_operand = reg_kv_operands[k_block];

                    #pragma unroll
                    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
                        builtin_i8_mmac(reg_kv_operand.front,
                                        reg_q_operand[next_n][q_iter][k_block].front,
                                        acc[q_iter]);
                        builtin_i8_mmac(reg_kv_operand.rear,
                                        reg_q_operand[next_n][q_iter][k_block].rear,
                                        acc[q_iter]);
                    }
                }

                #pragma unroll
                for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
                    #pragma unroll
                    for (int weight_idx = 0; weight_idx < 4; ++weight_idx) {
                        sum += fmaxf(static_cast<float>(acc[q_iter][weight_idx]), 0.0f) *
                            reg_weights[next_n][q_iter * 4 + weight_idx];
                    }
                }
                sum *= lane_kv_scale;
                #pragma unroll
                for (uint32_t shfl_idx = 16; shfl_idx <= 32; shfl_idx <<= 1) {
                    sum += __shfl_down_sync(0xffffffffffffffff, sum, shfl_idx);
                }
            }

            if (lane_idx < KV_TILE) {
                const int seq_kv_offset = seq_kv_tile_offset + lane_idx;
                const uint64_t base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;
                if (tile_valid && seq_kv_offset < context_len - (kNextN - next_n) + 1) {
                    logits[base_logits_offset + seq_kv_offset] = sum;
                } else if (seq_kv_offset < logits_stride) {
                    logits[base_logits_offset + seq_kv_offset] = -INFINITY;
                }
            }
        }
    }
}

template <typename Element, int kNextN = 1, int kNumHeads = 64, int kHeadDim = 128, int BLOCK_KV = 4,
          int kTokensPerWarp = 64, int kNumWarps = 4>
__attribute__((amdgpu_flat_work_group_size(1, 512))) __global__ void
paged_mqa_logits_int8_small_block(const Element* q, const Element* kv_block, const float* kv_block_scales,
                                  const float* weights, const int, const int, const uint64_t kv_cache_stride_bytes,
                                  const uint64_t logits_stride, const uint64_t block_table_stride,
                                  const int* context_lens, float* logits, const int* block_table, const int*) {
    const int& warp_idx = threadIdx.x / 64;
    const int& lane_idx = threadIdx.x % 64;
    const int& t_id = threadIdx.x;

    static constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;

    static constexpr int K_TILE = 64;
    static constexpr int Q_TILE = 16;
    static constexpr int KV_TILE = 16;
    // A second zero-padded tile hides small-page memory latency for H8 without reading extra Q or weights.
    static constexpr int Q_ITER = kNumHeads == 8 ? 2 : constexpr_ceil_div(kNumHeads, Q_TILE);
    static constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    static constexpr int PAGES_PER_WARP = kTokensPerWarp / BLOCK_KV;
    static constexpr int SUBPAGES_PER_TILE = KV_TILE / BLOCK_KV;
    static constexpr int Stages = kHeadDim / K_TILE;
    LIGHTOP_STATIC_ASSERT(std::is_same<Element, int8_t>::value, "Invalid INT8 element type");
    LIGHTOP_STATIC_ASSERT((BLOCK_KV == 4 || BLOCK_KV == 8) && kTokensPerWarp == 64, "Invalid small BLOCK_KV");

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];

    auto* smem_kv_block = reinterpret_cast<uint8_t*>(smem_buffer);

    const auto next_n = kNextN != 1 ? blockIdx.x % kNextN : 0;

    int q_idx = blockIdx.y;
    int start_kv_idx = blockIdx.x / kNextN * kNumWarps * PAGES_PER_WARP;
    int warp_kv_idx = start_kv_idx + warp_idx * PAGES_PER_WARP;
    int context_len = context_lens[q_idx];
    int num_kv = ceil_div(context_len, BLOCK_KV);
    const bool full_warp = warp_kv_idx + PAGES_PER_WARP <= num_kv;

    auto base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;
    auto base_seq_kv_offset = warp_kv_idx * BLOCK_KV;

    if (start_kv_idx >= num_kv) {
#pragma unroll
        for (int offset = 0; offset < kTokensPerWarp; offset += WARP_SIZE_GPU) {
            auto seq_kv_offset = base_seq_kv_offset + offset + lane_idx;
            if (seq_kv_offset < logits_stride) {
                logits[base_logits_offset + seq_kv_offset] = -INFINITY;
            }
        }
        return;
    }

    auto gQ = q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim;
    constexpr int kAlignmentQ = 16 / sizeof(uint8_t);
    constexpr int q_required_warps = constexpr_ceil_div(kNumHeads * kHeadDim, WARP_SIZE_GPU * kAlignmentQ);
    constexpr int q_load_warps = q_required_warps < kNumWarps ? q_required_warps : kNumWarps;
    constexpr int fetch_q_cnt = constexpr_ceil_div(kNumHeads * kHeadDim, q_load_warps * WARP_SIZE_GPU * kAlignmentQ);
    constexpr int fetch_q_stride = kAlignmentQ * q_load_warps * WARP_SIZE_GPU;

    if (warp_idx < q_load_warps) {
        const int q_t_id = warp_idx * WARP_SIZE_GPU + lane_idx;
#pragma unroll
        for (int i = 0; i < fetch_q_cnt; ++i) {
            auto pos = q_t_id * kAlignmentQ + i * fetch_q_stride;
            if (pos + kAlignmentQ <= kNumHeads * kHeadDim) {
                *reinterpret_cast<i8x16_t*>(&smem_kv_block[pos]) = *reinterpret_cast<const i8x16_t*>(&gQ[pos]);
            }
        }
    }

    auto gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;
    auto smem_weight = reinterpret_cast<float*>(smem_kv_block + kNumHeads * kHeadDim);
    if (warp_idx == 0 && lane_idx < kNumHeads) {
        smem_weight[lane_idx] = gW[lane_idx];
    }

    int kv_block_idx[PAGES_PER_WARP];
    uint64_t block_table_offset = q_idx * block_table_stride + warp_kv_idx;
    if (full_warp) {
#pragma unroll
        for (int i = 0; i < PAGES_PER_WARP; ++i) {
            kv_block_idx[i] = block_table[block_table_offset + i];
        }
    } else {
#pragma unroll
        for (int i = 0; i < PAGES_PER_WARP; ++i) {
            kv_block_idx[i] = warp_kv_idx + i < num_kv ? block_table[block_table_offset + i] : -1;
        }
    }

    const int kv_scale_stride = kv_cache_stride_bytes / sizeof(float);
    auto* smem_kv_scales = reinterpret_cast<float*>(smem_kv_block + kNumHeads * kHeadDim + kNumHeads * sizeof(float));
    const int lane_page_delta = lane_idx / BLOCK_KV;
    const int lane_row_in_page = lane_idx - lane_page_delta * BLOCK_KV;
    if constexpr (kNumHeads < Q_TILE) {
        const bool valid_page = full_warp || warp_kv_idx + lane_page_delta < num_kv;
        if (valid_page) {
            const int current_block_idx = block_table[block_table_offset + lane_page_delta];
            auto gKv_scales = kv_block_scales + current_block_idx * kv_scale_stride;
            smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = gKv_scales[lane_row_in_page];
        } else {
            smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = 0.0f;
        }
    } else {
        if (full_warp) {
            auto gKv_scales = kv_block_scales + kv_block_idx[lane_page_delta] * kv_scale_stride;
            smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = gKv_scales[lane_row_in_page];
        } else if (lane_page_delta < PAGES_PER_WARP && kv_block_idx[lane_page_delta] != -1) {
            auto gKv_scales = kv_block_scales + kv_block_idx[lane_page_delta] * kv_scale_stride;
            smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = gKv_scales[lane_row_in_page];
        } else {
            smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = 0.0f;
        }
    }

    constexpr int heads_cnt = Q_ITER;
    constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
    i8x16_t reg_q_operand[heads_cnt][K_BLOCK_MAX];

    __syncthreads();

    auto base_fetch_lds_Q = lane_idx % 16 * kHeadDim + lane_idx / 16 * 16;
#pragma unroll
    for (int i = 0; i < heads_cnt; ++i) {
#pragma unroll
        for (int j = 0; j < K_BLOCK_MAX; ++j) {
            auto offset = base_fetch_lds_Q + i * Q_TILE * kHeadDim + j * K_TILE;
            if constexpr (kNumHeads < Q_TILE) {
                reg_q_operand[i][j] = load_padded_q_operand<kNumHeads, Q_TILE, i8x16_t>(
                    smem_kv_block, offset, i * Q_TILE + lane_idx % Q_TILE);
            } else {
                reg_q_operand[i][j] = *reinterpret_cast<i8x16_t*>(&smem_kv_block[offset]);
            }
        }
    }

    float reg_weights[heads_cnt * 4];
#pragma unroll
    for (int j = 0; j < Q_ITER; ++j) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (kNumHeads < Q_TILE) {
                reg_weights[j * 4 + k] = load_padded_weight<kNumHeads, Q_TILE>(
                    smem_weight, j * Q_TILE + k * 4 + lane_idx / Q_TILE);
            } else {
                reg_weights[j * 4 + k] = smem_weight[j * 16 + k * 4 + lane_idx / 16];
            }
        }
    }

    float kv_scale[KV_ITER];
    const int logits_t_offset = warp_idx * kTokensPerWarp + lane_idx % KV_TILE;
#pragma unroll
    for (int i = 0; i < KV_ITER; ++i) {
        kv_scale[i] = smem_kv_scales[logits_t_offset + i * KV_TILE];
    }

    __syncthreads();

    if (warp_kv_idx >= num_kv) {
#pragma unroll
        for (int offset = 0; offset < kTokensPerWarp; offset += WARP_SIZE_GPU) {
            auto seq_kv_offset = base_seq_kv_offset + offset + lane_idx;
            if (seq_kv_offset < logits_stride) {
                logits[base_logits_offset + seq_kv_offset] = -INFINITY;
            }
        }
        return;
    }

    constexpr int kAlignmentKV = 16 / sizeof(uint8_t);
    constexpr int prefetch_kv_stage = KV_ITER >= 2 ? 2 : 1;
    constexpr int smem_kv_block_per_warp = prefetch_kv_stage * KV_TILE * kHeadDim;
    auto smem_warp_kv_start = smem_kv_block + warp_idx * smem_kv_block_per_warp;
    auto base_fetch_lds_KV = lane_idx % 16 * kHeadDim + lane_idx / 16 * 16;

    int32x4_t acc[Q_ITER][KV_ITER];
#pragma unroll
    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
#pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            acc[q_iter][kv_iter] = {0, 0, 0, 0};
        }
    }
    float sum_result[KV_ITER] = {0.f};
    i8x16_t reg_kv_operand[K_BLOCK_MAX];

    const auto& load_kv_tile_full = [&](const uint32_t& load_kv_iter, const uint32_t& smem_stage) {
        auto smem_stage_start = smem_warp_kv_start + smem_stage * KV_TILE * kHeadDim;
#pragma unroll
        for (int subpage = 0; subpage < SUBPAGES_PER_TILE; ++subpage) {
            const int page_delta = load_kv_iter * SUBPAGES_PER_TILE + subpage;
            const int current_block_idx = kv_block_idx[page_delta];
            auto gKv = kv_block + (int64_t)current_block_idx * BLOCK_KV * (kHeadDim + 4);

            long glob_kv_desc[2];
            glob_kv_desc[0] = *reinterpret_cast<const long*>(&gKv);
            glob_kv_desc[1] = (long)0x20000 << 32 | 0xFFFFFFFE;
            auto* src = reinterpret_cast<v4i*>(glob_kv_desc);

            constexpr int PAGE_LOAD_BYTES = BLOCK_KV == 4 ? 8 : 16;
            const int page_linear = lane_idx * PAGE_LOAD_BYTES;
            const int row_in_page = page_linear / kHeadDim;
            const int col_in_page = page_linear - row_in_page * kHeadDim;
            const int row_in_tile = subpage * BLOCK_KV + row_in_page;
            auto smem_ptr = smem_stage_start + row_in_tile * kHeadDim + col_in_page;
            if constexpr (BLOCK_KV == 4) {
#if defined(__gfx936__) || defined(__gfx938__)
                auto lds_ptr = smem_stage_start + subpage * BLOCK_KV * kHeadDim;
                buffer_load_lds_x2(src, lds_ptr, page_linear);
#else
                int8x8_t fetched = *reinterpret_cast<const int8x8_t*>(gKv + page_linear);
                *reinterpret_cast<int8x8_t*>(smem_ptr) = fetched;
#endif
            } else {
#if defined(__gfx936__) || defined(__gfx938__)
                auto lds_ptr = smem_stage_start + subpage * BLOCK_KV * kHeadDim;
                buffer_load_lds_x4(src, lds_ptr, page_linear);
#else
                i8x16_t fetched = *reinterpret_cast<const i8x16_t*>(gKv + page_linear);
                *reinterpret_cast<i8x16_t*>(smem_ptr) = fetched;
#endif
            }
        }
    };

    const auto& load_kv_tile_tail = [&](const uint32_t& load_kv_iter, const uint32_t& smem_stage) {
        auto smem_stage_start = smem_warp_kv_start + smem_stage * KV_TILE * kHeadDim;
#pragma unroll
        for (int subpage = 0; subpage < SUBPAGES_PER_TILE; ++subpage) {
            const int page_delta = load_kv_iter * SUBPAGES_PER_TILE + subpage;
            const int current_block_idx = kv_block_idx[page_delta];
            auto gKv =
                current_block_idx != -1 ? kv_block + (int64_t)current_block_idx * BLOCK_KV * (kHeadDim + 4) : kv_block;

            long glob_kv_desc[2];
            glob_kv_desc[0] = *reinterpret_cast<const long*>(&gKv);
            glob_kv_desc[1] = (long)0x20000 << 32 | 0xFFFFFFFE;
            auto* src = reinterpret_cast<v4i*>(glob_kv_desc);

            constexpr int PAGE_LOAD_BYTES = BLOCK_KV == 4 ? 8 : 16;
            const int page_linear = lane_idx * PAGE_LOAD_BYTES;
            const int row_in_page = page_linear / kHeadDim;
            const int col_in_page = page_linear - row_in_page * kHeadDim;
            const int row_in_tile = subpage * BLOCK_KV + row_in_page;
            auto smem_ptr = smem_stage_start + row_in_tile * kHeadDim + col_in_page;
            if constexpr (BLOCK_KV == 4) {
#if defined(__gfx936__) || defined(__gfx938__)
                int inner_warp_offset = current_block_idx != -1 ? page_linear : -1;
                auto lds_ptr = smem_stage_start + subpage * BLOCK_KV * kHeadDim;
                buffer_load_lds_x2(src, lds_ptr, inner_warp_offset);
#else
                int8x8_t fetched = {0};
                if (current_block_idx != -1) {
                    fetched = *reinterpret_cast<const int8x8_t*>(gKv + page_linear);
                }
                *reinterpret_cast<int8x8_t*>(smem_ptr) = fetched;
#endif
            } else {
#if defined(__gfx936__) || defined(__gfx938__)
                int inner_warp_offset = current_block_idx != -1 ? page_linear : -1;
                auto lds_ptr = smem_stage_start + subpage * BLOCK_KV * kHeadDim;
                buffer_load_lds_x4(src, lds_ptr, inner_warp_offset);
#else
                i8x16_t fetched;
                fetched.data = {0};
                if (current_block_idx != -1) {
                    fetched = *reinterpret_cast<const i8x16_t*>(gKv + page_linear);
                }
                *reinterpret_cast<i8x16_t*>(smem_ptr) = fetched;
#endif
            }
        }
    };

#pragma unroll
    for (uint32_t prefetch_iter = 0; prefetch_iter < prefetch_kv_stage; ++prefetch_iter) {
        if (full_warp) {
            load_kv_tile_full(prefetch_iter, prefetch_iter);
        } else {
            load_kv_tile_tail(prefetch_iter, prefetch_iter);
        }
    }

#pragma unroll
    for (uint32_t kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
        auto smem_stage_start = smem_warp_kv_start + (kv_iter % prefetch_kv_stage) * KV_TILE * kHeadDim;
        __builtin_amdgcn_sched_barrier(0);
        if (kv_iter + 1 < KV_ITER) {
            asm volatile("s_waitcnt vmcnt(%0)\n\t" ::"I"(SUBPAGES_PER_TILE));
        } else {
            asm volatile("s_waitcnt vmcnt(0)\n\t" :::);
        }
        __builtin_amdgcn_sched_barrier(0);

#pragma unroll
        for (uint32_t k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
            auto fetch_lds_kv = base_fetch_lds_KV + k_block * K_TILE;
            int lds_addr = reinterpret_cast<size_t>(smem_stage_start + fetch_lds_kv);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("\n ds_read_b128 %0 ,%1\n\t"
                         "s_waitcnt lgkmcnt(0) \n\t"
                         : "=v"(reg_kv_operand[k_block])
                         : "v"(lds_addr)
                         :);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (kv_iter + 1 < KV_ITER) {
            const uint32_t load_kv_iter = kv_iter + prefetch_kv_stage;
            const uint32_t load_stage = kv_iter % prefetch_kv_stage;
            if (load_kv_iter < KV_ITER) {
                if (full_warp) {
                    load_kv_tile_full(load_kv_iter, load_stage);
                } else {
                    load_kv_tile_tail(load_kv_iter, load_stage);
                }
            }
        }

#pragma unroll
        for (uint32_t k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
#pragma unroll
            for (int i = 0; i < Q_ITER; ++i) {
                builtin_i8_mmac(reg_kv_operand[k_block].front, reg_q_operand[i][k_block].front, acc[i][kv_iter]);
                builtin_i8_mmac(reg_kv_operand[k_block].rear, reg_q_operand[i][k_block].rear, acc[i][kv_iter]);
            }

            if (k_block == K_BLOCK_MAX - 1) {
                const auto& transform = [&](const uint32_t& j, const uint32_t& k, const int32_t& value) {
                    return fmaxf(static_cast<float>(value), 0.0f) * reg_weights[j * 4 + k];
                };

                auto& sum = sum_result[kv_iter];
                for (int j = 0; j < Q_ITER; ++j) {
                    for (int k = 0; k < 4; ++k) {
                        sum += transform(j, k, acc[j][kv_iter][k]);
                    }
                }

                sum *= kv_scale[kv_iter];

#pragma unroll
                for (uint32_t shfl_idx = 16, j = 0; j < 2; ++j, shfl_idx = shfl_idx << 1) {
                    sum += __shfl_down_sync(0xffffffffffffffff, sum, shfl_idx);
                }
            }
        }
    }

    auto* smem_write_back = reinterpret_cast<float*>(smem_warp_kv_start);
    if (lane_idx < KV_TILE) {
#pragma unroll
        for (int i = 0; i < KV_ITER; ++i) {
            smem_write_back[i * KV_TILE + lane_idx] = sum_result[i];
        }
    }
    __syncthreads();

    float permuted_result = smem_write_back[lane_idx];

    auto seq_kv_offset = base_seq_kv_offset + lane_idx;
    if (seq_kv_offset < context_len - (kNextN - next_n) + 1) {
        logits[base_logits_offset + seq_kv_offset] = permuted_result;
    } else {
        logits[base_logits_offset + seq_kv_offset] = -INFINITY;
    }
}

}
}
