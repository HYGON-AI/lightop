// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "paged_mqa_logits_impl.hpp"

namespace lightop {
namespace deep_gemm {

typedef uint8_t fp8_t;
typedef fp8_t fp8x2 __attribute__((ext_vector_type(2)));
typedef fp8_t fp8x4 __attribute__((ext_vector_type(4)));
typedef fp8_t fp8x8 __attribute__((ext_vector_type(8)));
typedef fp8_t fp8x16 __attribute__((ext_vector_type(16)));

union f8x16_t {
    fp8x16 data;
    struct {
        fp8x8 front;
        fp8x8 rear;
    };
};

typedef uint32_t v4u __attribute__((ext_vector_type(4)));

#define PAGED_MQA_FP8_WAITCNT(INSTRUCTION)                                                                            \
    do {                                                                                                               \
        __builtin_amdgcn_sched_barrier(0);                                                                             \
        asm volatile(INSTRUCTION ::: "memory");                                                                       \
        __builtin_amdgcn_sched_barrier(0);                                                                             \
    } while (false)

#define PAGED_MQA_FP8_WAIT_VMCNT_0() PAGED_MQA_FP8_WAITCNT("s_waitcnt vmcnt(0)\n\t")
#define PAGED_MQA_FP8_WAIT_VMCNT_1() PAGED_MQA_FP8_WAITCNT("s_waitcnt vmcnt(1)\n\t")
#define PAGED_MQA_FP8_WAIT_LGKMCNT_0() PAGED_MQA_FP8_WAITCNT("s_waitcnt lgkmcnt(0)\n\t")
#define PAGED_MQA_FP8_CTA_BARRIER()                                                                                    \
    do {                                                                                                               \
        __builtin_amdgcn_sched_barrier(0);                                                                             \
        asm volatile("s_barrier\n\t" ::: "memory");                                                                  \
        __builtin_amdgcn_sched_barrier(0);                                                                             \
    } while (false)

inline __device__ __forceinline__ v4u make_mls_128x16_b8_srsrc(const uint8_t* ptr, const uint32_t row_stride_bytes,
                                                               const uint32_t filtered_rows) {
    v4u srsrc = {};
    *reinterpret_cast<uint64_t*>(&srsrc) = reinterpret_cast<uint64_t>(ptr) & 0x0000ffffffffffffULL;
    srsrc[2] = row_stride_bytes;
    srsrc[3] = filtered_rows << 8;
    return srsrc;
}

inline __device__ __forceinline__ void matrix_load_128x16_b8_t(uint8_t* shared_addr, const v4u& srsrc) {
    #if defined(__gfx938__)
    const v4u uniform_srsrc = {static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(srsrc[0])),
                               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(srsrc[1])),
                               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(srsrc[2])),
                               static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(srsrc[3]))};
    const int lds_addr = __builtin_amdgcn_readfirstlane(static_cast<int>(reinterpret_cast<uintptr_t>(shared_addr)));
    const int soffset = lds_addr + static_cast<int>(0x80000000u);

    // readfirstlane is a VALU write to the SGPR descriptor immediately consumed by the VMEM-class MLS instruction.
    // AMD Vega 7nm and CDNA4 ISA section 4.5 require five wait states for this RAW hazard; section 12.5 defines
    // s_nop 4 as a five-cycle delay.  The reference flash-attention MLS wrapper uses the same sequence.
    asm volatile("s_nop 4\n\t"
                 "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n\t"
                 :
                 : "s"(uniform_srsrc), "s"(soffset)
                 : "memory");
    #else
    (void)shared_addr;
    (void)srsrc;
    #endif
}

inline __device__ __forceinline__ v4i ds_read_matrix_trans_b8(uint8_t* ptr) {
    v4i value = {};
    #if defined(__gfx938__)
    const int offset = __builtin_amdgcn_readfirstlane(static_cast<int>(reinterpret_cast<uintptr_t>(ptr)));
    asm volatile("s_add_u32 m0, %1, 0x80000000\n\t"
                 "s_nop 0\n\t"
                 "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 "
                 "row:0x3 col:0x1 alt:0x0\n\t"
                 : "=v"(value)
                 : "s"(offset)
                 : "memory");
    #else
    (void)ptr;
    #endif
    return value;
}

template<bool is_e4m3 = true>
inline __device__ __forceinline__ void builtin_fp8_mmac(const fp8x8& reg_a, const fp8x8& reg_b, fp32x4& reg_c) {
    #if defined(__gfx938__)
    if constexpr (is_e4m3) {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            *reinterpret_cast<const intx2*>(&reg_a), *reinterpret_cast<const intx2*>(&reg_b), reg_c, false, false);
    } else {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
            *reinterpret_cast<const intx2*>(&reg_a), *reinterpret_cast<const intx2*>(&reg_b), reg_c, false, false);
    }
    #else
    (void)reg_a;
    (void)reg_b;
    (void)reg_c;
    #endif
}

template<bool is_e4m3 = true>
inline __device__ __forceinline__ void builtin_fp8_mmac_mls(const fp8x8& reg_q, const fp8x8& reg_k, fp32x4& reg_c) {
    #if defined(__gfx938__)
    if constexpr (is_e4m3) {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            *reinterpret_cast<const intx2*>(&reg_q), *reinterpret_cast<const intx2*>(&reg_k), reg_c, true, false);
    } else {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
            *reinterpret_cast<const intx2*>(&reg_q), *reinterpret_cast<const intx2*>(&reg_k), reg_c, true, false);
    }
    #else
    (void)reg_q;
    (void)reg_k;
    (void)reg_c;
    #endif
}

template<int kDppCtrl>
inline __device__ __forceinline__ float fp32_mov_dpp(const float value) {
    union {
        float fp32;
        uint32_t bits;
    } data = {value};
    data.bits = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(data.bits, kDppCtrl, 0xf, 0xf, true));
    return data.fp32;
}

// gfx938 FP8 regular-page kernel. MLS and ds_read_matrix_trans load the Q/KV operands, while DPP moves handle three
// of the four 16-lane reduction stages. Only xor-4 remains on the LDS/DS-permute pipe.
template <typename Element, int kNextN = 1, int kNumHeads = 64, int kHeadDim = 128, int BLOCK_KV = 64, int kBatchSplit,
          int kNumWarps = 4, int kTokensPerWarp = BLOCK_KV>
__attribute__((amdgpu_flat_work_group_size(1, 512)))
__global__ void paged_mqa_logits_fp8(const Element* q, const Element* kv_block, const float* kv_block_scales,
                                     const float* weights, const int batch_size, const int num_kv_blocks,
                                     const uint64_t kv_cache_stride_bytes, const uint64_t logits_stride,
                                     const uint64_t block_table_stride, const int* context_lens, float* logits,
                                     const int* block_table, const int* schedule_meta) {
    constexpr int Q_TILE = 16;
    constexpr int KV_TILE = 16;
    constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    constexpr int PAGES_PER_WARP = kTokensPerWarp / BLOCK_KV;
    constexpr int PAGES_PER_CTA = kNumWarps * PAGES_PER_WARP;
    constexpr int kTokensPerCta = kNumWarps * kTokensPerWarp;
    constexpr int kMlsTileBytes = Q_TILE * kHeadDim;
    constexpr int kKvLdsBytes = kNumWarps * kMlsTileBytes;
    constexpr int kWeightLdsOffset = kKvLdsBytes;
    constexpr int kResultLdsOffset = kKvLdsBytes;
    constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    constexpr bool is_e4m3 = std::is_same<Element, at::Float8_e4m3fn>::value;

    LIGHTOP_STATIC_ASSERT(kHeadDim == 128, "FP8 MLS requires D128");
    LIGHTOP_STATIC_ASSERT(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64, "FP8 MLS requires regular pages");
    LIGHTOP_STATIC_ASSERT(kNumHeads == 8 || kNumHeads == 16 || kNumHeads == 32 || kNumHeads == 64,
                          "Invalid MLS head count");
    LIGHTOP_STATIC_ASSERT(kTokensPerWarp == 64 && kNumWarps == 4, "Invalid MLS CTA tiling");

    (void)batch_size;
    (void)num_kv_blocks;
    (void)schedule_meta;

    // LDS offset/lifetime map for the 9216-byte launch allocation:
    //   Q/weight phase: Q [0,8192), weights [8192,8448).
    //   metadata phase: block IDs [0,64), scales [0,1024).
    //   KV/result phase: four wave-private KV tiles [0,8192), result scratch [8192,9216).
    //
    // S_BARRIER synchronizes waves but does not drain wait counters.  Before every cross-wave phase transition below,
    // each producer therefore drains exactly the counters that can still own data in the reused LDS range. A global
    // value feeding an LDS store has a true dependency, so the compiler inserts vmcnt(0) at that ds_write consumer;
    // the explicit producer-side wait then drains only LGKM_CNT. Q MLS-only waves still drain VM_CNT explicitly.
    // Q/weight, block-ID, and scale LDS readers drain only LGKM_CNT before their corresponding reuse barriers.
    // The KV phase has only wave-private producers and consumers, so it requires waitcnt but no CTA barrier.

    const int warp_idx = threadIdx.x / WARP_SIZE_GPU;
    const int lane_idx = threadIdx.x % WARP_SIZE_GPU;
    const int t_id = threadIdx.x;
    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];

    const int next_n = kNextN != 1 ? blockIdx.x % kNextN : 0;
    const int q_idx = blockIdx.y;
    const int cta_idx = blockIdx.x / kNextN;
    const int context_len = context_lens[q_idx];
    const int num_kv = ceil_div(context_len, BLOCK_KV);
    const int cta_seq_kv_offset = cta_idx * kTokensPerCta;
    const uint64_t base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;

    if (cta_seq_kv_offset >= num_kv * BLOCK_KV) {
        const int seq_kv_offset = cta_seq_kv_offset + t_id;
        if (seq_kv_offset < logits_stride) {
            logits[base_logits_offset + seq_kv_offset] = -INFINITY;
        }
        return;
    }

    f8x16_t reg_q_operand[Q_ITER][2];
    float reg_weights[Q_ITER];
    const auto* gQ =
        reinterpret_cast<const uint8_t*>(q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim);
    constexpr int kPaddedHeads = Q_ITER * Q_TILE;
    auto* smem_weights = reinterpret_cast<float*>(smem_buffer + kWeightLdsOffset);
    const auto* gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;

    // VMEM issue order before this wait:
    //   wave 0: one Q MLS, then one weight load in each valid head lane;
    //   waves [1,Q_ITER): one Q MLS and no weight load;
    //   remaining waves: no request.
    // H8 wave 0's Q MLS uses nm_filter=8 and only lanes [0,8) load weights; padded lanes write an LDS zero without
    // issuing a dummy VMEM request. The weight global-to-LDS dependency drains wave 0's VM requests at ds_write;
    // each remaining Q producer wave uses vmcnt(0). Counts differ by wave and predicate, so vmcnt(N) is not legal.
    if (warp_idx < Q_ITER) {
        const auto q_srsrc =
            make_mls_128x16_b8_srsrc(gQ + warp_idx * kMlsTileBytes, kHeadDim, kNumHeads == 8 ? 8u : 0u);
        matrix_load_128x16_b8_t(smem_buffer + warp_idx * kMlsTileBytes, q_srsrc);
    }
    if (warp_idx == 0 && lane_idx < kPaddedHeads) {
        smem_weights[lane_idx] = lane_idx < kNumHeads ? gW[lane_idx] : 0.0f;
    }
    if (warp_idx == 0) {
        PAGED_MQA_FP8_WAIT_LGKMCNT_0();
    } else if (warp_idx < Q_ITER) {
        PAGED_MQA_FP8_WAIT_VMCNT_0();
    }
    PAGED_MQA_FP8_CTA_BARRIER();

    #pragma unroll
    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
        auto* q_tile = smem_buffer + q_iter * kMlsTileBytes;
        *reinterpret_cast<v4i*>(&reg_q_operand[q_iter][0]) = ds_read_matrix_trans_b8(q_tile);
        *reinterpret_cast<v4i*>(&reg_q_operand[q_iter][1]) = ds_read_matrix_trans_b8(q_tile + 1024);
        reg_weights[q_iter] = smem_weights[q_iter * Q_TILE + lane_idx % Q_TILE];
    }
    PAGED_MQA_FP8_WAIT_LGKMCNT_0();
    PAGED_MQA_FP8_CTA_BARRIER();

    // A single wave reads the CTA's contiguous block-table span. Lane i in wave 0 issues request i iff the logical
    // page exists; other waves issue none. The global value is consumed by the following LDS store, whose true data
    // dependency forces vmcnt(0); only wave 0 then drains the LDS store before CTA propagation.
    auto* smem_block_ids = reinterpret_cast<int*>(smem_buffer);
    const int cta_first_page = cta_seq_kv_offset / BLOCK_KV;
    if (warp_idx == 0 && lane_idx < PAGES_PER_CTA) {
        const int page_idx = cta_first_page + lane_idx;
        smem_block_ids[lane_idx] = page_idx < num_kv ? block_table[q_idx * block_table_stride + page_idx] : -1;
    }
    if (warp_idx == 0) {
        PAGED_MQA_FP8_WAIT_LGKMCNT_0();
    }
    PAGED_MQA_FP8_CTA_BARRIER();

    int kv_block_idx[PAGES_PER_WARP];
    #pragma unroll
    for (int page = 0; page < PAGES_PER_WARP; ++page) {
        kv_block_idx[page] = __builtin_amdgcn_readfirstlane(smem_block_ids[warp_idx * PAGES_PER_WARP + page]);
    }
    PAGED_MQA_FP8_WAIT_LGKMCNT_0();
    PAGED_MQA_FP8_CTA_BARRIER();

    // Each thread owns one of the CTA's 256 token scales. Valid pages issue one VMEM load per lane; invalid pages issue
    // none and write zero locally. The global value is consumed by the LDS store, which forces vmcnt(0) for a valid
    // wave; LGKM_CNT is then the only outstanding counter required before CTA propagation.
    auto* smem_kv_scales = reinterpret_cast<float*>(smem_buffer);
    const int lane_page_delta = lane_idx / BLOCK_KV;
    const int lane_row_in_page = lane_idx % BLOCK_KV;
    const int lane_block_idx = kv_block_idx[lane_page_delta];
    float lane_scale = 0.0f;
    if (lane_block_idx != -1) {
        const int kv_scale_stride = kv_cache_stride_bytes / sizeof(float);
        const auto* page_scales = kv_block_scales + static_cast<int64_t>(lane_block_idx) * kv_scale_stride;
        lane_scale = page_scales[lane_row_in_page];
    }
    smem_kv_scales[t_id] = lane_scale;
    PAGED_MQA_FP8_WAIT_LGKMCNT_0();
    PAGED_MQA_FP8_CTA_BARRIER();

    float reg_kv_scales[KV_ITER][4];
    const int token_group = lane_idx / Q_TILE;
    #pragma unroll
    for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
        #pragma unroll
        for (int component = 0; component < 4; ++component) {
            reg_kv_scales[kv_iter][component] =
                smem_kv_scales[warp_idx * kTokensPerWarp + kv_iter * KV_TILE + token_group * 4 + component];
        }
    }
    PAGED_MQA_FP8_WAIT_LGKMCNT_0();
    PAGED_MQA_FP8_CTA_BARRIER();

    auto* smem_results = reinterpret_cast<float*>(smem_buffer + kResultLdsOffset);

    // Prime KV stage 0. Each valid wave issues one MLS and an invalid wave issues none. Since validity comes from the
    // block table, vmcnt(0) is the only legal wait at the first DS consumer. Every wave consumes only its own tile.
    const int first_block_idx = kv_block_idx[0];
    if (first_block_idx != -1) {
        const auto* first_page =
            reinterpret_cast<const uint8_t*>(kv_block) + static_cast<int64_t>(first_block_idx) * kv_cache_stride_bytes;
        const auto first_kv_srsrc = make_mls_128x16_b8_srsrc(first_page, kHeadDim, 0);
        matrix_load_128x16_b8_t(smem_buffer + warp_idx * kMlsTileBytes, first_kv_srsrc);
    }
    PAGED_MQA_FP8_WAIT_VMCNT_0();

    #pragma unroll
    for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
        const int page_delta = kv_iter * KV_TILE / BLOCK_KV;
        const int current_block_idx = kv_block_idx[page_delta];
        const bool valid = current_block_idx != -1;
        f8x16_t reg_kv_operand[2] = {};
        if (valid) {
            auto* kv_tile = smem_buffer + warp_idx * kMlsTileBytes;
            *reinterpret_cast<v4i*>(&reg_kv_operand[0]) = ds_read_matrix_trans_b8(kv_tile);
            *reinterpret_cast<v4i*>(&reg_kv_operand[1]) = ds_read_matrix_trans_b8(kv_tile + 1024);
        }
        PAGED_MQA_FP8_WAIT_LGKMCNT_0();

        // Stage (kv_iter + 1) reuses this wave's 2048-byte tile after both current DS reads complete. Each wave issues
        // one MLS iff the next logical page is valid; the data-dependent request overlaps the current arithmetic and
        // is drained with vmcnt(0) immediately before the next iteration's DS consumer.
        const int next_kv_iter = kv_iter + 1;
        if (next_kv_iter < KV_ITER) {
            const int next_page_delta = next_kv_iter * KV_TILE / BLOCK_KV;
            const int next_row_in_page = next_kv_iter * KV_TILE % BLOCK_KV;
            const int next_block_idx = kv_block_idx[next_page_delta];
            if (next_block_idx != -1) {
                const auto* next_page = reinterpret_cast<const uint8_t*>(kv_block) +
                                        static_cast<int64_t>(next_block_idx) * kv_cache_stride_bytes;
                const auto next_kv_srsrc =
                    make_mls_128x16_b8_srsrc(next_page + next_row_in_page * kHeadDim, kHeadDim, 0);
                matrix_load_128x16_b8_t(smem_buffer + warp_idx * kMlsTileBytes, next_kv_srsrc);
            }
        }

        fp32x4 acc[Q_ITER];
        CLEAR_ACC(acc, Q_ITER);
        #pragma unroll
        for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
            builtin_fp8_mmac_mls<is_e4m3>(reg_q_operand[q_iter][0].front, reg_kv_operand[0].front, acc[q_iter]);
            builtin_fp8_mmac_mls<is_e4m3>(reg_q_operand[q_iter][0].rear, reg_kv_operand[0].rear, acc[q_iter]);
            builtin_fp8_mmac_mls<is_e4m3>(reg_q_operand[q_iter][1].front, reg_kv_operand[1].front, acc[q_iter]);
            builtin_fp8_mmac_mls<is_e4m3>(reg_q_operand[q_iter][1].rear, reg_kv_operand[1].rear, acc[q_iter]);
        }

        fp32x4 sums = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
            #pragma unroll
            for (int component = 0; component < 4; ++component) {
                sums[component] += fmaxf(acc[q_iter][component], 0.0f) * reg_weights[q_iter];
            }
        }

        #pragma unroll
        for (int component = 0; component < 4; ++component) {
            sums[component] += fp32_mov_dpp<0xb1>(sums[component]);
            sums[component] += fp32_mov_dpp<0x4e>(sums[component]);
            sums[component] += __shfl_xor(sums[component], 4, Q_TILE);
            sums[component] += fp32_mov_dpp<0x128>(sums[component]);
        }

        if (lane_idx % Q_TILE == 0) {
            #pragma unroll
            for (int component = 0; component < 4; ++component) {
                const int token_in_warp = token_group * 4 + component;
                smem_results[warp_idx * kTokensPerWarp + kv_iter * KV_TILE + token_in_warp] =
                    sums[component] * reg_kv_scales[kv_iter][component];
            }
        }

        // The next MLS has overlapped the current arithmetic. Its variable per-wave request count is drained at the
        // next true DS consumer. Result LDS is disjoint from every KV tile and is drained at its final consumer.
        if (next_kv_iter < KV_ITER) {
            PAGED_MQA_FP8_WAIT_VMCNT_0();
        }
    }

    const float result = smem_results[t_id];
    PAGED_MQA_FP8_WAIT_LGKMCNT_0();

    const int seq_kv_offset = cta_seq_kv_offset + t_id;
    if (seq_kv_offset < context_len - (kNextN - next_n) + 1) {
        logits[base_logits_offset + seq_kv_offset] = result;
    } else if (seq_kv_offset < logits_stride) {
        logits[base_logits_offset + seq_kv_offset] = -INFINITY;
    }
}

// Shared helper: compute effective clamped context length for logical row = req_idx * next_n + next_idx.
template <bool kIsNextN1>
__device__ __forceinline__ int fp8_mqa_effective_row_len(
    const int* __restrict__ context_lens,
    const int logical_row,
    const int next_n,
    const int logits_limit,
    const int max_table_tokens) {
    const int req_idx = kIsNextN1 ? logical_row : (logical_row / next_n);
    const int next_idx = kIsNextN1 ? 0 : (logical_row % next_n);
    const int raw = context_lens[req_idx];
    int clen = kIsNextN1 ? raw : (raw - (next_n - 1 - next_idx));
    if (clen < 0) clen = 0;
    if (clen > logits_limit) clen = logits_limit;
    if (clen > max_table_tokens) clen = max_table_tokens;
    return clen;
}

__device__ __forceinline__ int fp8_mqa_clamp_len(
    const int raw_len, const int logits_limit, const int max_table_tokens) {
    int clen = raw_len;
    if (clen < 0) clen = 0;
    if (clen > logits_limit) clen = logits_limit;
    if (clen > max_table_tokens) clen = max_table_tokens;
    return clen;
}

template <int BLOCK_KV>
__device__ __forceinline__ int fp8_mqa_num_kv(const int clen) {
    constexpr int kShift = (BLOCK_KV == 64) ? 6 : ((BLOCK_KV == 32) ? 5 : 4);
    return (clen > 0) ? ((clen + BLOCK_KV - 1) >> kShift) : 0;
}

// Safe MLS issue with required 5-cycle wait state after v_readfirstlane_b32 (VALU->SGPR->VMEM RAW hazard on gfx938).
inline __device__ __forceinline__ void matrix_load_128x16_b8_t_fast(uint8_t* shared_addr, const v4u& srsrc) {
    matrix_load_128x16_b8_t(shared_addr, srsrc);
}

// Compact SGPR-friendly page block storage: exactly PAGES_PER_WARP ints (1 for BKV=64, 2 for BKV=32, 4 for BKV=16).
template <int PAGES_PER_WARP>
struct Fp8PageBlks {
    int v[PAGES_PER_WARP];
    __device__ __forceinline__ int get(const int idx) const {
        if constexpr (PAGES_PER_WARP == 1) {
            (void)idx;
            return v[0];
        } else if constexpr (PAGES_PER_WARP == 2) {
            return (idx == 0) ? v[0] : v[1];
        } else {
            return (idx == 0) ? v[0] : ((idx == 1) ? v[1] : ((idx == 2) ? v[2] : v[3]));
        }
    }
};

// Fast native gfx938 builtin pair-read for 128x16 B8 MLS tiles (single m0 setup, back-to-back DS issue).
using fp8_mqa_lds_int_t = int __attribute__((address_space(3)));

inline __device__ __forceinline__ void ds_read_matrix_trans_b8_pair(
    uint8_t* ptr, f8x16_t& lo, f8x16_t& hi) {
    #if defined(__gfx938__)
    const uint32_t addr = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(reinterpret_cast<uintptr_t>(ptr))));
    auto* p = reinterpret_cast<fp8_mqa_lds_int_t*>(static_cast<uintptr_t>(addr));
    *reinterpret_cast<v4i*>(&lo) = __builtin_bit_cast(
        v4i, __builtin_hcu_ds_read_matrix_trans_format_i8(p, 0, 3, 1, 0));
    *reinterpret_cast<v4i*>(&hi) = __builtin_bit_cast(
        v4i, __builtin_hcu_ds_read_matrix_trans_format_i8(p, 1024, 3, 1, 0));
    #else
    (void)ptr;
    (void)lo;
    (void)hi;
    #endif
}

// Single-instruction native FP32 ReLU (avoids redundant v_max_f32 NaN canonicalization from fmaxf).
inline __device__ __forceinline__ float fp8_mqa_relu(float x) {
    #if defined(__gfx938__)
    float r;
    asm("v_max_f32 %0, 0, %1" : "=v"(r) : "v"(x));
    return r;
    #else
    return fmaxf(x, 0.0f);
    #endif
}

// Fused 16-lane Q-tile reduction using single-output v_add_f32_dpp + precomputed xor-4 bpermute address.
template <int kStage>
inline __device__ __forceinline__ float fp8_mqa_dpp_add_one(float v) {
    if constexpr (kStage == 0) {
        asm volatile("v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "+v"(v));
    } else if constexpr (kStage == 1) {
        asm volatile("v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "+v"(v));
    } else {
        asm volatile("v_add_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "+v"(v));
    }
    return v;
}

inline __device__ __forceinline__ void fp8_mqa_reduce_qtile(fp32x4& sums, const int xor4_addr) {
    #if defined(__gfx938__)
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_nop 1" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int c = 0; c < 4; ++c) sums[c] = fp8_mqa_dpp_add_one<0>(sums[c]);
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int c = 0; c < 4; ++c) sums[c] = fp8_mqa_dpp_add_one<1>(sums[c]);
    __builtin_amdgcn_sched_barrier(0);
    float peer[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        peer[c] = __int_as_float(__builtin_amdgcn_ds_bpermute(xor4_addr, __float_as_int(sums[c])));
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        sums[c] += peer[c];
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_nop 1" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int c = 0; c < 4; ++c) sums[c] = fp8_mqa_dpp_add_one<2>(sums[c]);
    __builtin_amdgcn_sched_barrier(0);
    #else
    (void)xor4_addr;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        sums[c] += __shfl_xor(sums[c], 1, 16);
        sums[c] += __shfl_xor(sums[c], 2, 16);
        sums[c] += __shfl_xor(sums[c], 4, 16);
        sums[c] += __shfl_xor(sums[c], 8, 16);
    }
    #endif
}

// Compute MMAC + ReLU + packed-F32x2 weighted head sum + 16-lane Q-tile reduction for one (row, kv_tile).
typedef float fp32x2 __attribute__((ext_vector_type(2)));

template <bool is_e4m3, int Q_ITER>
__device__ __forceinline__ fp32x4 fp8_mqa_score_tile(
    const f8x16_t (&reg_q)[Q_ITER][2],
    const float (&reg_w)[Q_ITER],
    const f8x16_t (&reg_kv)[2],
    const int xor4_addr) {
    fp32x4 acc[Q_ITER];
    CLEAR_ACC(acc, Q_ITER);
    // Interleave k-steps across q_iter to eliminate back-to-back MMAC RAW stalls on acc[q_iter] (zero extra VGPRs).
    #pragma unroll
    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
        builtin_fp8_mmac_mls<is_e4m3>(reg_q[q_iter][0].front, reg_kv[0].front, acc[q_iter]);
    }
    #pragma unroll
    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
        builtin_fp8_mmac_mls<is_e4m3>(reg_q[q_iter][0].rear, reg_kv[0].rear, acc[q_iter]);
    }
    #pragma unroll
    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
        builtin_fp8_mmac_mls<is_e4m3>(reg_q[q_iter][1].front, reg_kv[1].front, acc[q_iter]);
    }
    #pragma unroll
    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
        builtin_fp8_mmac_mls<is_e4m3>(reg_q[q_iter][1].rear, reg_kv[1].rear, acc[q_iter]);
    }
    if constexpr (Q_ITER == 1) {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_nop 4" : : "v"(acc[0]) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
    const fp32x2 w0 = {reg_w[0], reg_w[0]};
    fp32x2 a01 = {fp8_mqa_relu(acc[0][0]), fp8_mqa_relu(acc[0][1])};
    fp32x2 a23 = {fp8_mqa_relu(acc[0][2]), fp8_mqa_relu(acc[0][3])};
    fp32x2 sum01 = a01 * w0;
    fp32x2 sum23 = a23 * w0;
    #pragma unroll
    for (int q_iter = 1; q_iter < Q_ITER; ++q_iter) {
        __builtin_amdgcn_sched_barrier(0);
        const fp32x2 wq = {reg_w[q_iter], reg_w[q_iter]};
        fp32x2 b01 = {fp8_mqa_relu(acc[q_iter][0]), fp8_mqa_relu(acc[q_iter][1])};
        fp32x2 b23 = {fp8_mqa_relu(acc[q_iter][2]), fp8_mqa_relu(acc[q_iter][3])};
        sum01 = b01 * wq + sum01;
        sum23 = b23 * wq + sum23;
    }
    fp32x4 sums = {sum01[0], sum01[1], sum23[0], sum23[1]};
    fp8_mqa_reduce_qtile(sums, xor4_addr);
    return sums;
}

// Register-only transpose: pack lanes {0, 16, 32, 48}'s float4 sums into target 4-lane slot [4*slot .. 4*slot+3].
__device__ __forceinline__ void fp8_mqa_collect_tile(
    float4& my_out,
    const fp32x4& sums,
    const int target_slot,
    const int collect_slot,
    const int collect_src_addr) {
    const float v0 = sums[0];
    const float v1 = sums[1];
    const float v2 = sums[2];
    const float v3 = sums[3];
    const float s0 = __int_as_float(__builtin_amdgcn_ds_bpermute(collect_src_addr, __float_as_int(v0)));
    const float s1 = __int_as_float(__builtin_amdgcn_ds_bpermute(collect_src_addr, __float_as_int(v1)));
    const float s2 = __int_as_float(__builtin_amdgcn_ds_bpermute(collect_src_addr, __float_as_int(v2)));
    const float s3 = __int_as_float(__builtin_amdgcn_ds_bpermute(collect_src_addr, __float_as_int(v3)));
    if (collect_slot == target_slot) {
        my_out.x = s0;
        my_out.y = s1;
        my_out.z = s2;
        my_out.w = s3;
    }
}

// Coalesced float4 load of 64 token scales by lanes [0, 16) directly into 4 VGPRs (zero LDS, zero priv stack).
template <int BLOCK_KV, int PAGES_PER_WARP>
__device__ __forceinline__ float4 fp8_mqa_load_sc4(
    const float* __restrict__ kv_block_scales,
    const int64_t kv_scale_stride,
    const Fp8PageBlks<PAGES_PER_WARP>& blks,
    const int lane_idx) {
    float4 sc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane_idx < 16) {
        int blk;
        int vec_in_page;
        if constexpr (BLOCK_KV == 64) {
            blk = blks.v[0];
            vec_in_page = lane_idx;
        } else if constexpr (BLOCK_KV == 32) {
            blk = (lane_idx < 8) ? blks.v[0] : blks.v[1];
            vec_in_page = lane_idx & 7;
        } else {
            blk = (lane_idx < 4) ? blks.v[0]
                                 : ((lane_idx < 8) ? blks.v[1] : ((lane_idx < 12) ? blks.v[2] : blks.v[3]));
            vec_in_page = lane_idx & 3;
        }
        if (blk >= 0) {
            sc = reinterpret_cast<const float4*>(
                kv_block_scales + static_cast<int64_t>(blk) * kv_scale_stride)[vec_in_page];
        }
    }
    return sc;
}

template <int PAGES_PER_WARP>
__device__ __forceinline__ void fp8_mqa_load_page_blks(
    const int* __restrict__ block_table,
    const int64_t bt_row_base,
    const int wave_first_page,
    const int row_num_kv,
    Fp8PageBlks<PAGES_PER_WARP>& blks) {
    #pragma unroll
    for (int p = 0; p < PAGES_PER_WARP; ++p) {
        const int pg = wave_first_page + p;
        blks.v[p] = (pg < row_num_kv) ? __builtin_amdgcn_readfirstlane(block_table[bt_row_base + pg]) : -1;
    }
}

template <bool kCleanLogits>
__device__ __forceinline__ void fp8_mqa_store_vec4(
    float* __restrict__ logits,
    const int64_t row_base,
    const int tok4,
    const int rlen,
    const int logits_limit,
    const float4 out_v) {
    if (tok4 + 4 <= rlen) {
        *reinterpret_cast<float4*>(logits + row_base + tok4) = out_v;
    } else if (tok4 < rlen) {
        logits[row_base + tok4] = out_v.x;
        if (tok4 + 1 < rlen) {
            logits[row_base + tok4 + 1] = out_v.y;
        } else if constexpr (kCleanLogits) {
            if (tok4 + 1 < logits_limit) logits[row_base + tok4 + 1] = -INFINITY;
        }
        if (tok4 + 2 < rlen) {
            logits[row_base + tok4 + 2] = out_v.z;
        } else if constexpr (kCleanLogits) {
            if (tok4 + 2 < logits_limit) logits[row_base + tok4 + 2] = -INFINITY;
        }
        if (tok4 + 3 < rlen) {
            logits[row_base + tok4 + 3] = out_v.w;
        } else if constexpr (kCleanLogits) {
            if (tok4 + 3 < logits_limit) logits[row_base + tok4 + 3] = -INFINITY;
        }
    } else if constexpr (kCleanLogits) {
        if (tok4 + 4 <= logits_limit) {
            *reinterpret_cast<float4*>(logits + row_base + tok4) =
                make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (tok4 + c < logits_limit) logits[row_base + tok4 + c] = -INFINITY;
            }
        }
    }
}

// Parallel Q MLS + direct register weight load into 8 KiB LDS (zero smem_weights).
template <typename Element, int kNumHeads, int kGroupRows>
__device__ __forceinline__ void fp8_mqa_load_q_group(
    const Element* __restrict__ q,
    const float* __restrict__ weights,
    uint8_t* smem_buffer,
    const int group_first,
    const int valid_rows,
    const int warp_idx,
    const int lane_in_qtile,
    f8x16_t (&reg_q)[kGroupRows][constexpr_ceil_div(kNumHeads, 16)][2],
    float (&reg_w)[kGroupRows][constexpr_ceil_div(kNumHeads, 16)]) {
    constexpr int Q_TILE = 16;
    constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    constexpr int kHeadDim = 128;
    constexpr int kMlsTileBytes = Q_TILE * kHeadDim;

    if constexpr (Q_ITER == 1) {
        if (warp_idx < valid_rows) {
            const int64_t q_row = static_cast<int64_t>(group_first + warp_idx);
            const uint8_t* gQ =
                reinterpret_cast<const uint8_t*>(q) + q_row * static_cast<int64_t>(kNumHeads * kHeadDim);
            matrix_load_128x16_b8_t_fast(
                smem_buffer + warp_idx * kMlsTileBytes,
                make_mls_128x16_b8_srsrc(gQ, kHeadDim, kNumHeads == 8 ? 8u : 0u));
        }
        #pragma unroll
        for (int r = 0; r < kGroupRows; ++r) {
            if (r < valid_rows) {
                const float* gW = weights + static_cast<int64_t>(group_first + r) * kNumHeads;
                reg_w[r][0] = (lane_in_qtile < kNumHeads) ? gW[lane_in_qtile] : 0.0f;
            }
        }
        PAGED_MQA_FP8_WAIT_VMCNT_0();
        PAGED_MQA_FP8_CTA_BARRIER();
        #pragma unroll
        for (int r = 0; r < kGroupRows; ++r) {
            if (r < valid_rows) {
                ds_read_matrix_trans_b8_pair(
                    smem_buffer + r * kMlsTileBytes, reg_q[r][0][0], reg_q[r][0][1]);
            }
        }
        PAGED_MQA_FP8_WAIT_LGKMCNT_0();
        PAGED_MQA_FP8_CTA_BARRIER();
    } else if constexpr (Q_ITER == 2) {
        const int r_pass0 = warp_idx >> 1;
        const int qi_pass0 = warp_idx & 1;
        if (r_pass0 < valid_rows) {
            const int64_t q_row = static_cast<int64_t>(group_first + r_pass0);
            const uint8_t* gQ =
                reinterpret_cast<const uint8_t*>(q) + q_row * static_cast<int64_t>(kNumHeads * kHeadDim);
            matrix_load_128x16_b8_t_fast(
                smem_buffer + warp_idx * kMlsTileBytes,
                make_mls_128x16_b8_srsrc(gQ + qi_pass0 * kMlsTileBytes, kHeadDim, 0u));
        }
        #pragma unroll
        for (int r = 0; r < (kGroupRows >= 2 ? 2 : 1); ++r) {
            if (r < valid_rows) {
                const float* gW = weights + static_cast<int64_t>(group_first + r) * kNumHeads;
                reg_w[r][0] = gW[lane_in_qtile];
                reg_w[r][1] = gW[Q_TILE + lane_in_qtile];
            }
        }
        PAGED_MQA_FP8_WAIT_VMCNT_0();
        PAGED_MQA_FP8_CTA_BARRIER();
        #pragma unroll
        for (int r = 0; r < (kGroupRows >= 2 ? 2 : 1); ++r) {
            if (r < valid_rows) {
                ds_read_matrix_trans_b8_pair(
                    smem_buffer + (r * 2 + 0) * kMlsTileBytes, reg_q[r][0][0], reg_q[r][0][1]);
                ds_read_matrix_trans_b8_pair(
                    smem_buffer + (r * 2 + 1) * kMlsTileBytes, reg_q[r][1][0], reg_q[r][1][1]);
            }
        }
        PAGED_MQA_FP8_WAIT_LGKMCNT_0();
        PAGED_MQA_FP8_CTA_BARRIER();

        if constexpr (kGroupRows >= 3) {
            if (valid_rows >= 3) {
                if (warp_idx < 2) {
                    const int64_t q_row = static_cast<int64_t>(group_first + 2);
                    const uint8_t* gQ =
                        reinterpret_cast<const uint8_t*>(q) + q_row * static_cast<int64_t>(kNumHeads * kHeadDim);
                    matrix_load_128x16_b8_t_fast(
                        smem_buffer + warp_idx * kMlsTileBytes,
                        make_mls_128x16_b8_srsrc(gQ + warp_idx * kMlsTileBytes, kHeadDim, 0u));
                }
                const float* gW2 = weights + static_cast<int64_t>(group_first + 2) * kNumHeads;
                reg_w[2][0] = gW2[lane_in_qtile];
                reg_w[2][1] = gW2[Q_TILE + lane_in_qtile];
                PAGED_MQA_FP8_WAIT_VMCNT_0();
                PAGED_MQA_FP8_CTA_BARRIER();
                ds_read_matrix_trans_b8_pair(
                    smem_buffer + 0 * kMlsTileBytes, reg_q[2][0][0], reg_q[2][0][1]);
                ds_read_matrix_trans_b8_pair(
                    smem_buffer + 1 * kMlsTileBytes, reg_q[2][1][0], reg_q[2][1][1]);
                PAGED_MQA_FP8_WAIT_LGKMCNT_0();
                PAGED_MQA_FP8_CTA_BARRIER();
            }
        }
    } else {
        const int64_t q_row = static_cast<int64_t>(group_first);
        const uint8_t* gQ =
            reinterpret_cast<const uint8_t*>(q) + q_row * static_cast<int64_t>(kNumHeads * kHeadDim);
        const float* gW = weights + q_row * static_cast<int64_t>(kNumHeads);
        matrix_load_128x16_b8_t_fast(
            smem_buffer + warp_idx * kMlsTileBytes,
            make_mls_128x16_b8_srsrc(gQ + warp_idx * kMlsTileBytes, kHeadDim, 0u));
        #pragma unroll
        for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
            reg_w[0][q_iter] = gW[q_iter * Q_TILE + lane_in_qtile];
        }
        PAGED_MQA_FP8_WAIT_VMCNT_0();
        PAGED_MQA_FP8_CTA_BARRIER();
        #pragma unroll
        for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
            ds_read_matrix_trans_b8_pair(
                smem_buffer + q_iter * kMlsTileBytes, reg_q[0][q_iter][0], reg_q[0][q_iter][1]);
        }
        PAGED_MQA_FP8_WAIT_LGKMCNT_0();
        PAGED_MQA_FP8_CTA_BARRIER();
    }
}

// Fast exact unsigned 32-bit division using host-precomputed reciprocal (mul == 0 => exact power-of-2 shift).
__device__ __forceinline__ int fp8_mqa_fast_div(const int x, const uint32_t mul, const uint32_t shift) {
    if (mul == 0u) {
        return static_cast<int>(static_cast<uint32_t>(x) >> shift);
    }
    return static_cast<int>(__umulhi(static_cast<uint32_t>(x), mul) >> shift);
}

// gfx938 FP8 persistent + runtime-page-aware grouped regular-page kernel (v4.4).
// - 8 KiB LDS (zero wave_scratch, zero smem_weights) -> unlocks up to 8 CTAs/CU.
// - Two-level nested loop: outer per-group Q-load + tight inner chunk loop (zero barriers, zero SGPR spills, fits L1 I-Cache!).
// - Separate tight inner loops for single-row (~550 inst) vs multi-row (~1100 inst), zero dead fallback on native MTP (!kIsNextN1).
// - Single-read wave-parallel context_lens prologue for B<=64; contiguous streaming non-temporal -INFINITY sweep for clean_logits=True.
template <typename Element, bool kIsNextN1 = true, int kNumHeads = 32, int kHeadDim = 128, int BLOCK_KV = 64,
          int kGroupRows = 3, bool kCleanLogits = true, bool kWorkCentric1D = false>
__launch_bounds__(
    256,
    (kGroupRows == 1 && kNumHeads <= 32)
        ? 8
        : ((kGroupRows == 1 && kNumHeads == 64)
               ? (kWorkCentric1D ? 5 : 6)
               : ((kGroupRows == 2 && kNumHeads <= 16)
                      ? 8
                      : ((kGroupRows == 2 && (BLOCK_KV >= 32 || !kIsNextN1) && !kCleanLogits)
                             ? 6
                             : ((kGroupRows == 2 && !kCleanLogits)
                                    ? 5
                                    : ((kGroupRows == 3 && kNumHeads <= 16)
                                           ? (kWorkCentric1D ? 7 : 6)
                                           : ((kGroupRows == 3 && kNumHeads <= 32 &&
                                               (BLOCK_KV == 64 || !kIsNextN1) && !kCleanLogits && kWorkCentric1D)
                                                  ? 5
                                                  : 4)))))))
__global__ void paged_mqa_logits_fp8_persistent_grouped(
    const Element* __restrict__ q,
    const uint8_t* __restrict__ kv_block,
    const float* __restrict__ kv_block_scales,
    const float* __restrict__ weights,
    const int batch_size,
    const int next_n,
    const int block_table_cols,
    const uint64_t kv_cache_stride_bytes,
    const uint64_t logits_stride,
    const uint64_t block_table_stride,
    const int* __restrict__ context_lens,
    float* __restrict__ logits,
    const int* __restrict__ block_table,
    const uint32_t wc_div_mul,
    const uint32_t wc_div_shift) {
    constexpr int Q_TILE = 16;
    constexpr int KV_TILE = 16;
    constexpr int kNumWarps = 4;
    constexpr int kTokensPerWarp = 64;
    constexpr int kTokensPerCta = kNumWarps * kTokensPerWarp;
    constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    constexpr int PAGES_PER_WARP = kTokensPerWarp / BLOCK_KV;
    constexpr int kMlsTileBytes = Q_TILE * kHeadDim;
    constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    constexpr bool is_e4m3 = std::is_same<Element, at::Float8_e4m3fn>::value;

    LIGHTOP_STATIC_ASSERT(kHeadDim == 128, "FP8 MLS requires D128");
    LIGHTOP_STATIC_ASSERT(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64, "FP8 MLS requires regular pages");
    LIGHTOP_STATIC_ASSERT(kNumHeads == 8 || kNumHeads == 16 || kNumHeads == 32 || kNumHeads == 64,
                          "Invalid MLS head count");
    LIGHTOP_STATIC_ASSERT(kGroupRows == 1 || kGroupRows == 2 || kGroupRows == 3, "kGroupRows must be 1, 2, or 3");

    const int eff_next_n = kIsNextN1 ? 1 : next_n;
    const int total_rows = batch_size * eff_next_n;
    const int groups_per_req = kIsNextN1 ? 1 : ceil_div(eff_next_n, kGroupRows);
    const int num_groups = kIsNextN1 ? ceil_div(total_rows, kGroupRows) : (batch_size * groups_per_req);

    const int warp_idx = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane_idx = threadIdx.x & 63;
    const int t_id = threadIdx.x;
    const int lane_in_qtile = lane_idx & 15;
    const int xor4_addr = (lane_idx ^ 4) << 2;
    const int collect_src_addr = (lane_idx & 3) << 6;
    const int collect_slot = lane_idx >> 2;

    const int logits_limit = static_cast<int>(logits_stride);

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
    uint8_t* wave_kv_smem = smem_buffer + warp_idx * kMlsTileBytes;

    auto decode_group = [&](const int g_idx, const bool single_row_mode, int& out_first, int& out_vrows, int& out_req) {
        if constexpr (kIsNextN1) {
            const int eff_g = single_row_mode ? 1 : kGroupRows;
            out_first = g_idx * eff_g;
            out_vrows = (kGroupRows == 1 || single_row_mode) ? 1 : min(kGroupRows, total_rows - out_first);
            out_req = out_first;
        } else {
            const int req_id = (groups_per_req == 1) ? g_idx : (g_idx / groups_per_req);
            const int sub_g = (groups_per_req == 1) ? 0 : (g_idx - req_id * groups_per_req);
            out_first = req_id * eff_next_n + sub_g * kGroupRows;
            out_vrows = min(kGroupRows, eff_next_n - sub_g * kGroupRows);
            out_req = req_id;
        }
    };

    auto group_chunks_of = [&](const int g_idx, const bool single_row_mode) -> int {
        const int max_tbl_toks = block_table_cols * BLOCK_KV;
        int gf = 0, vr = 0, req_id = 0;
        decode_group(g_idx, single_row_mode, gf, vr, req_id);
        int g_max_len = 0;
        if constexpr (kIsNextN1) {
            #pragma unroll
            for (int r = 0; r < kGroupRows; ++r) {
                if (r < vr) {
                    const int cl = fp8_mqa_clamp_len(context_lens[gf + r], logits_limit, max_tbl_toks);
                    if (cl > g_max_len) g_max_len = cl;
                }
            }
        } else {
            const int last_next_idx = (gf + vr - 1) - req_id * eff_next_n;
            g_max_len = fp8_mqa_clamp_len(
                context_lens[req_id] - (eff_next_n - 1 - last_next_idx), logits_limit, max_tbl_toks);
        }
        return g_max_len > 0 ? ceil_div(g_max_len, kTokensPerCta) : 0;
    };

    const int init_group_idx = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
    const int cta_start = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.y));
    const int cta_stride = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.y));

    bool wc_single_row = false;
    int wc_eff_num_groups = num_groups;
    int wc_iter_begin = 0;
    int wc_iter_end = 0;
    int wc_cur_group = 0;
    int wc_group_end_iter = 0;
    int wc_cur_chunk = 0;

    if constexpr (kWorkCentric1D) {
        if constexpr (kGroupRows > 1 && kIsNextN1 && !kCleanLogits) {
            if (total_rows >= 2 && total_rows <= 256) {
                const int c0 = __builtin_amdgcn_readfirstlane(context_lens[0]);
                const int c1 = __builtin_amdgcn_readfirstlane(context_lens[1]);
                const int min_c = min(c0, c1);
                const int probe_page =
                    min_c > 0 ? min(((min_c - 1) >> 1) / BLOCK_KV, block_table_cols - 1) : 0;
                const int b0 = (min_c > 0) ? __builtin_amdgcn_readfirstlane(block_table[probe_page]) : -1;
                const int b1 =
                    (min_c > 0) ? __builtin_amdgcn_readfirstlane(block_table[block_table_stride + probe_page]) : -2;
                wc_single_row = !(b0 >= 0 && b0 == b1);
                if (wc_single_row) {
                    wc_eff_num_groups = total_rows;
                }
            }
        }

        const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
        const int cta_id = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));

        auto assign_lpt_range = [&](const int total_chunks) -> bool {
            if (total_chunks <= gdim) {
                if (cta_id >= total_chunks) return false;
                wc_iter_begin = cta_id;
                wc_iter_end = cta_id + 1;
                return true;
            }
            // Longest-Processing-Time-First (LPT): lower cta_ids (dispatched first round-robin across CUs) take base+1.
            const int base_per_cta = fp8_mqa_fast_div(total_chunks, wc_div_mul, wc_div_shift);
            const int rem = total_chunks - base_per_cta * gdim;
            wc_iter_begin = __builtin_amdgcn_readfirstlane(cta_id * base_per_cta + min(cta_id, rem));
            wc_iter_end = __builtin_amdgcn_readfirstlane(wc_iter_begin + base_per_cta + (cta_id < rem ? 1 : 0));
            return true;
        };

        if (wc_eff_num_groups <= 64) {
            int my_chunks = (lane_idx < wc_eff_num_groups) ? group_chunks_of(lane_idx, wc_single_row) : 0;
            int wc_pref = my_chunks;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                const int n = __shfl_up(wc_pref, d, 64);
                if (lane_idx >= d) wc_pref += n;
            }
            const int wc_total_chunks =
                (wc_eff_num_groups > 0)
                    ? __builtin_amdgcn_readfirstlane(__shfl(wc_pref, wc_eff_num_groups - 1, 64))
                    : 0;
            if (!assign_lpt_range(wc_total_chunks)) return;
            const uint64_t mask = __ballot(lane_idx < wc_eff_num_groups && wc_pref > wc_iter_begin);
            wc_cur_group = __builtin_amdgcn_readfirstlane(__ffsll(static_cast<long long>(mask)) - 1);
            const int prev_pref =
                wc_cur_group > 0 ? __builtin_amdgcn_readfirstlane(__shfl(wc_pref, wc_cur_group - 1, 64)) : 0;
            wc_group_end_iter = __builtin_amdgcn_readfirstlane(__shfl(wc_pref, wc_cur_group, 64));
            wc_cur_chunk = __builtin_amdgcn_readfirstlane(wc_iter_begin - prev_pref);
        } else {
            int my_chunks = (t_id < wc_eff_num_groups) ? group_chunks_of(t_id, wc_single_row) : 0;
            int w_pref = my_chunks;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                const int n = __shfl_up(w_pref, d, 64);
                if (lane_idx >= d) w_pref += n;
            }
            auto* smem_wt = reinterpret_cast<int*>(smem_buffer);
            if (lane_idx == 63) smem_wt[warp_idx] = w_pref;
            PAGED_MQA_FP8_WAIT_LGKMCNT_0();
            PAGED_MQA_FP8_CTA_BARRIER();

            const int wt0 = __builtin_amdgcn_readfirstlane(smem_wt[0]);
            const int wt1 = __builtin_amdgcn_readfirstlane(smem_wt[1]);
            const int wt2 = __builtin_amdgcn_readfirstlane(smem_wt[2]);
            const int wt3 = __builtin_amdgcn_readfirstlane(smem_wt[3]);
            const int wc_total_chunks = wt0 + wt1 + wt2 + wt3;
            PAGED_MQA_FP8_CTA_BARRIER();

            if (!assign_lpt_range(wc_total_chunks)) return;

            const int warp_base =
                (warp_idx >= 1 ? wt0 : 0) + (warp_idx >= 2 ? wt1 : 0) + (warp_idx >= 3 ? wt2 : 0);
            smem_wt[t_id] = warp_base + w_pref;
            PAGED_MQA_FP8_WAIT_LGKMCNT_0();
            PAGED_MQA_FP8_CTA_BARRIER();

            int lo = 0;
            int hi = wc_eff_num_groups;
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int mid = (lo + hi) >> 1;
                if (mid < wc_eff_num_groups && smem_wt[mid] <= wc_iter_begin) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            wc_cur_group = __builtin_amdgcn_readfirstlane(lo);
            const int prev_pref =
                wc_cur_group > 0 ? __builtin_amdgcn_readfirstlane(smem_wt[wc_cur_group - 1]) : 0;
            wc_group_end_iter = __builtin_amdgcn_readfirstlane(smem_wt[wc_cur_group]);
            wc_cur_chunk = __builtin_amdgcn_readfirstlane(wc_iter_begin - prev_pref);
            PAGED_MQA_FP8_CTA_BARRIER();
        }
    }

    int group_first = 0;
    int group_req_id = 0;
    int valid_rows = 0;
    int row_len[kGroupRows];
    int group_max_len = 0;
    int group_max_chunks = 0;

    f8x16_t reg_q_operand[kGroupRows][Q_ITER][2];
    float reg_weights[kGroupRows][Q_ITER];

    auto load_group_meta = [&](const int g_idx, const bool single_row_mode) {
        const int max_tbl_toks = block_table_cols * BLOCK_KV;
        decode_group(g_idx, single_row_mode, group_first, valid_rows, group_req_id);
        group_max_len = 0;
        if constexpr (kIsNextN1) {
            #pragma unroll
            for (int r = 0; r < kGroupRows; ++r) {
                int clen = 0;
                if (r < valid_rows) {
                    clen = fp8_mqa_clamp_len(
                        __builtin_amdgcn_readfirstlane(context_lens[group_first + r]),
                        logits_limit, max_tbl_toks);
                }
                row_len[r] = clen;
                if (clen > group_max_len) group_max_len = clen;
            }
        } else {
            const int raw_req_len = __builtin_amdgcn_readfirstlane(context_lens[group_req_id]);
            const int base_next = group_first - group_req_id * eff_next_n;
            #pragma unroll
            for (int r = 0; r < kGroupRows; ++r) {
                int clen = 0;
                if (r < valid_rows) {
                    clen = fp8_mqa_clamp_len(
                        raw_req_len - (eff_next_n - 1 - (base_next + r)), logits_limit, max_tbl_toks);
                }
                row_len[r] = clen;
                if (clen > group_max_len) group_max_len = clen;
            }
        }
        if constexpr (!kWorkCentric1D) {
            group_max_chunks = group_max_len > 0 ? ceil_div(group_max_len, kTokensPerCta) : 0;
        }
    };

    if constexpr (!kWorkCentric1D) {
        if (init_group_idx >= num_groups) return;
        load_group_meta(init_group_idx, false);
        if constexpr (!kCleanLogits) {
            if (cta_start >= group_max_chunks) return;
        }
        if (cta_start < group_max_chunks) {
            fp8_mqa_load_q_group<Element, kNumHeads, kGroupRows>(
                q, weights, smem_buffer, group_first, valid_rows, warp_idx, lane_in_qtile, reg_q_operand, reg_weights);
        }
    }

    // Two-level nested loop: outer per-group Q-load + tight inner chunk loop (zero Q-load, zero barriers, zero SGPR spills inside!).
    int cur_iter = kWorkCentric1D ? wc_iter_begin : 0;
    const int outer_end = kWorkCentric1D ? wc_iter_end : 1;
    const int chunk_step = kWorkCentric1D ? 1 : cta_stride;

    while (cur_iter < outer_end) {
        int chunk_begin = cta_start;
        int chunk_end = group_max_chunks;
        if constexpr (kWorkCentric1D) {
            load_group_meta(wc_cur_group, wc_single_row);
            fp8_mqa_load_q_group<Element, kNumHeads, kGroupRows>(
                q, weights, smem_buffer, group_first, valid_rows, warp_idx, lane_in_qtile, reg_q_operand, reg_weights);
            const int g_end_iter = min(outer_end, wc_group_end_iter);
            chunk_begin = wc_cur_chunk;
            chunk_end = wc_cur_chunk + (g_end_iter - cur_iter);
            cur_iter = g_end_iter;
            // Kill wc_cur_chunk and wc_group_end_iter before the inner chunk loop (frees 2 live SGPRs).
            wc_cur_chunk = 0;
        } else {
            cur_iter = outer_end;
        }

        // Dispatch ONCE per group between tight single-row inner loop (~550 inst) vs tight multi-row inner loop (~1100 inst).
        constexpr bool kMayBeSingleRow = (kGroupRows == 1) || kIsNextN1;
        if (kMayBeSingleRow && (kGroupRows == 1 || valid_rows == 1)) {
            if constexpr (kMayBeSingleRow) {
                const int64_t row_base = static_cast<int64_t>(group_first) * static_cast<int64_t>(logits_stride);
                const int64_t bt_row_base =
                    static_cast<int64_t>(kIsNextN1 ? group_first : group_req_id) *
                    static_cast<int64_t>(block_table_stride);
                const int r0_len = row_len[0];
                const int r0_nkv = fp8_mqa_num_kv<BLOCK_KV>(r0_len);

                bool has_pref = false;
                Fp8PageBlks<PAGES_PER_WARP> pref_blks;
                #pragma unroll
                for (int p = 0; p < PAGES_PER_WARP; ++p) pref_blks.v[p] = -1;
                float4 my_sc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                for (int chunk_idx = chunk_begin; chunk_idx < chunk_end; chunk_idx += chunk_step) {
                    const int wave_seq_kv_offset = chunk_idx * kTokensPerCta + warp_idx * kTokensPerWarp;
                    if (wave_seq_kv_offset >= r0_len) {
                        if constexpr (kCleanLogits) {
                            if (lane_idx < 16) {
                                const int tok4 = wave_seq_kv_offset + (lane_idx << 2);
                                const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                                if (tok4 + 4 <= logits_limit) {
                                    *reinterpret_cast<float4*>(logits + row_base + tok4) = neg_inf4;
                                } else {
                                    #pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        if (tok4 + c < logits_limit) logits[row_base + tok4 + c] = -INFINITY;
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    const int wave_first_page = wave_seq_kv_offset / BLOCK_KV;
                    Fp8PageBlks<PAGES_PER_WARP> cur_blks;
                    if (has_pref) {
                        cur_blks = pref_blks;
                        has_pref = false;
                    } else {
                        fp8_mqa_load_page_blks<PAGES_PER_WARP>(
                            block_table, bt_row_base, wave_first_page, r0_nkv, cur_blks);
                        if (cur_blks.v[0] >= 0) {
                            const uint8_t* first_page =
                                kv_block + static_cast<int64_t>(cur_blks.v[0]) * kv_cache_stride_bytes;
                            matrix_load_128x16_b8_t_fast(
                                wave_kv_smem, make_mls_128x16_b8_srsrc(first_page, kHeadDim, 0));
                        }
                        my_sc4 = fp8_mqa_load_sc4<BLOCK_KV, PAGES_PER_WARP>(
                            kv_block_scales, static_cast<int64_t>(kv_cache_stride_bytes >> 2), cur_blks, lane_idx);
                    }
                    PAGED_MQA_FP8_WAIT_VMCNT_0();

                    float4 my_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
                        const int cur_blk = cur_blks.get(kv_iter * KV_TILE / BLOCK_KV);
                        f8x16_t reg_kv_operand[2] = {};
                        if (cur_blk >= 0) {
                            ds_read_matrix_trans_b8_pair(wave_kv_smem, reg_kv_operand[0], reg_kv_operand[1]);
                        }
                        PAGED_MQA_FP8_WAIT_LGKMCNT_0();

                        const int next_kv_iter = kv_iter + 1;
                        if (next_kv_iter < KV_ITER) {
                            const int next_blk = cur_blks.get(next_kv_iter * KV_TILE / BLOCK_KV);
                            if (next_blk >= 0) {
                                const uint8_t* next_page =
                                    kv_block + static_cast<int64_t>(next_blk) * kv_cache_stride_bytes;
                                const int next_row_in_page = (next_kv_iter * KV_TILE) % BLOCK_KV;
                                matrix_load_128x16_b8_t_fast(
                                    wave_kv_smem,
                                    make_mls_128x16_b8_srsrc(next_page + next_row_in_page * kHeadDim, kHeadDim, 0));
                            }
                        } else if (chunk_idx + chunk_step < chunk_end) {
                            const int next_wave_seq =
                                (chunk_idx + chunk_step) * kTokensPerCta + warp_idx * kTokensPerWarp;
                            if (next_wave_seq < r0_len) {
                                fp8_mqa_load_page_blks<PAGES_PER_WARP>(
                                    block_table, bt_row_base, next_wave_seq / BLOCK_KV, r0_nkv, pref_blks);
                                if (pref_blks.v[0] >= 0) {
                                    const uint8_t* nf_page =
                                        kv_block + static_cast<int64_t>(pref_blks.v[0]) * kv_cache_stride_bytes;
                                    matrix_load_128x16_b8_t_fast(
                                        wave_kv_smem, make_mls_128x16_b8_srsrc(nf_page, kHeadDim, 0));
                                }
                                has_pref = true;
                            }
                        }

                        const fp32x4 sums = fp8_mqa_score_tile<is_e4m3, Q_ITER>(
                            reg_q_operand[0], reg_weights[0], reg_kv_operand, xor4_addr);
                        fp8_mqa_collect_tile(my_out, sums, kv_iter, collect_slot, collect_src_addr);

                        if (next_kv_iter < KV_ITER) {
                            PAGED_MQA_FP8_WAIT_VMCNT_0();
                        }
                    }

                    if (lane_idx < 16) {
                        my_out.x *= my_sc4.x;
                        my_out.y *= my_sc4.y;
                        my_out.z *= my_sc4.z;
                        my_out.w *= my_sc4.w;
                        fp8_mqa_store_vec4<kCleanLogits>(
                            logits, row_base, wave_seq_kv_offset + ((lane_idx & 15) << 2),
                            r0_len, logits_limit, my_out);
                    }
                    if (has_pref) {
                        my_sc4 = fp8_mqa_load_sc4<BLOCK_KV, PAGES_PER_WARP>(
                            kv_block_scales, static_cast<int64_t>(kv_cache_stride_bytes >> 2), pref_blks, lane_idx);
                    }
                }
            }
        } else {
            if constexpr (kGroupRows > 1) {
                bool has_pref = false;
                Fp8PageBlks<PAGES_PER_WARP> pref_blks;
                #pragma unroll
                for (int p = 0; p < PAGES_PER_WARP; ++p) pref_blks.v[p] = -1;
                float4 my_sc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                for (int chunk_idx = chunk_begin; chunk_idx < chunk_end; chunk_idx += chunk_step) {
                    const int wave_seq_kv_offset = chunk_idx * kTokensPerCta + warp_idx * kTokensPerWarp;
                    if (wave_seq_kv_offset >= group_max_len) {
                        if constexpr (kCleanLogits) {
                            if (lane_idx < 16) {
                                const int tok4 = wave_seq_kv_offset + (lane_idx << 2);
                                const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                                #pragma unroll
                                for (int r = 0; r < kGroupRows; ++r) {
                                    if (r < valid_rows) {
                                        const int64_t row_base = static_cast<int64_t>(group_first + r) *
                                                                 static_cast<int64_t>(logits_stride);
                                        if (tok4 + 4 <= logits_limit) {
                                            *reinterpret_cast<float4*>(logits + row_base + tok4) = neg_inf4;
                                        } else {
                                            #pragma unroll
                                            for (int c = 0; c < 4; ++c) {
                                                if (tok4 + c < logits_limit) logits[row_base + tok4 + c] = -INFINITY;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    const int wave_first_page = wave_seq_kv_offset / BLOCK_KV;
                    const bool arrived_pref = has_pref;
                    has_pref = false;
                    // For native MTP (!kIsNextN1), all rows in the group belong to the same request and share identical
                    // block_table entries on every chunk -> compile-time all_same_page=true (zero dead fallback code!).
                    bool all_same_page = (!kIsNextN1) ? true : arrived_pref;
                    Fp8PageBlks<PAGES_PER_WARP> shared_blks = pref_blks;

                    if (!arrived_pref) {
                        if constexpr (!kIsNextN1) {
                            const int64_t bt_row_base =
                                static_cast<int64_t>(group_req_id) * static_cast<int64_t>(block_table_stride);
                            fp8_mqa_load_page_blks<PAGES_PER_WARP>(
                                block_table, bt_row_base, wave_first_page, fp8_mqa_num_kv<BLOCK_KV>(group_max_len),
                                shared_blks);
                        } else {
                            all_same_page = true;
                            #pragma unroll
                            for (int p = 0; p < PAGES_PER_WARP; ++p) {
                                const int page_idx = wave_first_page + p;
                                int ref_blk = -1;
                                #pragma unroll
                                for (int r = 0; r < kGroupRows; ++r) {
                                    if (r < valid_rows && page_idx < fp8_mqa_num_kv<BLOCK_KV>(row_len[r])) {
                                        const int blk = __builtin_amdgcn_readfirstlane(block_table[
                                            static_cast<int64_t>(group_first + r) *
                                                static_cast<int64_t>(block_table_stride) +
                                            page_idx]);
                                        if (ref_blk < 0) ref_blk = blk;
                                        else if (blk != ref_blk) all_same_page = false;
                                    }
                                }
                                if (ref_blk < 0) all_same_page = false;
                                shared_blks.v[p] = ref_blk;
                            }
                        }
                    }

                    if (!kIsNextN1 || all_same_page) {
                        if (!arrived_pref) {
                            if (shared_blks.v[0] >= 0) {
                                const uint8_t* first_page =
                                    kv_block + static_cast<int64_t>(shared_blks.v[0]) * kv_cache_stride_bytes;
                                matrix_load_128x16_b8_t_fast(
                                    wave_kv_smem, make_mls_128x16_b8_srsrc(first_page, kHeadDim, 0));
                            }
                            my_sc4 = fp8_mqa_load_sc4<BLOCK_KV, PAGES_PER_WARP>(
                                kv_block_scales, static_cast<int64_t>(kv_cache_stride_bytes >> 2), shared_blks,
                                lane_idx);
                        }
                        PAGED_MQA_FP8_WAIT_VMCNT_0();

                        float4 my_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        #pragma unroll
                        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
                            const int cur_blk = shared_blks.get(kv_iter * KV_TILE / BLOCK_KV);
                            f8x16_t reg_kv_operand[2] = {};
                            if (cur_blk >= 0) {
                                ds_read_matrix_trans_b8_pair(wave_kv_smem, reg_kv_operand[0], reg_kv_operand[1]);
                            }
                            PAGED_MQA_FP8_WAIT_LGKMCNT_0();

                            const int next_kv_iter = kv_iter + 1;
                            if (next_kv_iter < KV_ITER) {
                                const int next_blk = shared_blks.get(next_kv_iter * KV_TILE / BLOCK_KV);
                                if (next_blk >= 0) {
                                    const uint8_t* next_page =
                                        kv_block + static_cast<int64_t>(next_blk) * kv_cache_stride_bytes;
                                    const int next_row_in_page = (next_kv_iter * KV_TILE) % BLOCK_KV;
                                    matrix_load_128x16_b8_t_fast(
                                        wave_kv_smem,
                                        make_mls_128x16_b8_srsrc(
                                            next_page + next_row_in_page * kHeadDim, kHeadDim, 0));
                                }
                            } else if (chunk_idx + chunk_step < chunk_end) {
                                const int next_wave_seq =
                                    (chunk_idx + chunk_step) * kTokensPerCta + warp_idx * kTokensPerWarp;
                                if (next_wave_seq < group_max_len) {
                                    const int next_first_page = next_wave_seq / BLOCK_KV;
                                    if constexpr (!kIsNextN1) {
                                        const int64_t bt_row_base =
                                            static_cast<int64_t>(group_req_id) *
                                            static_cast<int64_t>(block_table_stride);
                                        fp8_mqa_load_page_blks<PAGES_PER_WARP>(
                                            block_table, bt_row_base, next_first_page,
                                            fp8_mqa_num_kv<BLOCK_KV>(group_max_len), pref_blks);
                                        if (pref_blks.v[0] >= 0) {
                                            const uint8_t* nf_page =
                                                kv_block +
                                                static_cast<int64_t>(pref_blks.v[0]) * kv_cache_stride_bytes;
                                            matrix_load_128x16_b8_t_fast(
                                                wave_kv_smem, make_mls_128x16_b8_srsrc(nf_page, kHeadDim, 0));
                                        }
                                        has_pref = true;
                                    } else {
                                        Fp8PageBlks<PAGES_PER_WARP> next_blks;
                                        bool next_same = true;
                                        #pragma unroll
                                        for (int p = 0; p < PAGES_PER_WARP; ++p) {
                                            const int pg = next_first_page + p;
                                            int ref_b = -1;
                                            #pragma unroll
                                            for (int r = 0; r < kGroupRows; ++r) {
                                                if (r < valid_rows && pg < fp8_mqa_num_kv<BLOCK_KV>(row_len[r])) {
                                                    const int blk = __builtin_amdgcn_readfirstlane(block_table[
                                                        static_cast<int64_t>(group_first + r) *
                                                            static_cast<int64_t>(block_table_stride) +
                                                        pg]);
                                                    if (ref_b < 0) ref_b = blk;
                                                    else if (blk != ref_b) next_same = false;
                                                }
                                            }
                                            if (ref_b < 0) next_same = false;
                                            next_blks.v[p] = ref_b;
                                        }
                                        if (next_same) {
                                            pref_blks = next_blks;
                                            const uint8_t* nf_page =
                                                kv_block +
                                                static_cast<int64_t>(next_blks.v[0]) * kv_cache_stride_bytes;
                                            matrix_load_128x16_b8_t_fast(
                                                wave_kv_smem, make_mls_128x16_b8_srsrc(nf_page, kHeadDim, 0));
                                            has_pref = true;
                                        }
                                    }
                                }
                            }

                            #pragma unroll
                            for (int r = 0; r < kGroupRows; ++r) {
                                if (r < valid_rows) {
                                    const fp32x4 sums = fp8_mqa_score_tile<is_e4m3, Q_ITER>(
                                        reg_q_operand[r], reg_weights[r], reg_kv_operand, xor4_addr);
                                    fp8_mqa_collect_tile(my_out, sums, r * 4 + kv_iter, collect_slot, collect_src_addr);
                                }
                            }

                            if (next_kv_iter < KV_ITER) {
                                PAGED_MQA_FP8_WAIT_VMCNT_0();
                            }
                        }

                        const int sc_bcast_addr = (lane_idx & 15) << 2;
                        float4 sc4;
                        sc4.x = __int_as_float(__builtin_amdgcn_ds_bpermute(sc_bcast_addr, __float_as_int(my_sc4.x)));
                        sc4.y = __int_as_float(__builtin_amdgcn_ds_bpermute(sc_bcast_addr, __float_as_int(my_sc4.y)));
                        sc4.z = __int_as_float(__builtin_amdgcn_ds_bpermute(sc_bcast_addr, __float_as_int(my_sc4.z)));
                        sc4.w = __int_as_float(__builtin_amdgcn_ds_bpermute(sc_bcast_addr, __float_as_int(my_sc4.w)));

                        const int out_row = lane_idx >> 4;
                        if (out_row < valid_rows) {
                            const int out_row_len =
                                (out_row == 0)
                                    ? row_len[0]
                                    : ((kGroupRows >= 2 && out_row == 1)
                                           ? row_len[1]
                                           : ((kGroupRows >= 3 && out_row == 2) ? row_len[2] : 0));
                            my_out.x *= sc4.x;
                            my_out.y *= sc4.y;
                            my_out.z *= sc4.z;
                            my_out.w *= sc4.w;
                            const int64_t out_row_base =
                                static_cast<int64_t>(group_first + out_row) * static_cast<int64_t>(logits_stride);
                            fp8_mqa_store_vec4<kCleanLogits>(
                                logits, out_row_base, wave_seq_kv_offset + ((lane_idx & 15) << 2),
                                out_row_len, logits_limit, my_out);
                        }
                        if (has_pref) {
                            my_sc4 = fp8_mqa_load_sc4<BLOCK_KV, PAGES_PER_WARP>(
                                kv_block_scales, static_cast<int64_t>(kv_cache_stride_bytes >> 2), pref_blks, lane_idx);
                        }
                    } else if constexpr (kIsNextN1) {
                        // Rare per-row fallback for partially-shared RadixCache boundary chunks (only compiled on kIsNextN1).
                        #pragma unroll
                        for (int r = 0; r < kGroupRows; ++r) {
                            if (r >= valid_rows) continue;
                            const int64_t row_base =
                                static_cast<int64_t>(group_first + r) * static_cast<int64_t>(logits_stride);
                            if (wave_seq_kv_offset >= row_len[r]) {
                                if constexpr (kCleanLogits) {
                                    if (lane_idx < 16) {
                                        const int tok4 = wave_seq_kv_offset + (lane_idx << 2);
                                        const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                                        if (tok4 + 4 <= logits_limit) {
                                            *reinterpret_cast<float4*>(logits + row_base + tok4) = neg_inf4;
                                        } else {
                                            #pragma unroll
                                            for (int c = 0; c < 4; ++c) {
                                                if (tok4 + c < logits_limit) logits[row_base + tok4 + c] = -INFINITY;
                                            }
                                        }
                                    }
                                }
                                continue;
                            }

                            const int64_t r_bt_base =
                                static_cast<int64_t>(group_first + r) * static_cast<int64_t>(block_table_stride);
                            fp8_mqa_load_page_blks<PAGES_PER_WARP>(
                                block_table, r_bt_base, wave_first_page, fp8_mqa_num_kv<BLOCK_KV>(row_len[r]),
                                shared_blks);
                            if (shared_blks.v[0] >= 0) {
                                const uint8_t* first_page =
                                    kv_block + static_cast<int64_t>(shared_blks.v[0]) * kv_cache_stride_bytes;
                                matrix_load_128x16_b8_t_fast(
                                    wave_kv_smem, make_mls_128x16_b8_srsrc(first_page, kHeadDim, 0));
                            }
                            my_sc4 = fp8_mqa_load_sc4<BLOCK_KV, PAGES_PER_WARP>(
                                kv_block_scales, static_cast<int64_t>(kv_cache_stride_bytes >> 2), shared_blks,
                                lane_idx);
                            PAGED_MQA_FP8_WAIT_VMCNT_0();

                            float4 r_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            #pragma nounroll
                            for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
                                const int cur_blk = shared_blks.get(kv_iter * KV_TILE / BLOCK_KV);
                                f8x16_t reg_kv_operand[2] = {};
                                if (cur_blk >= 0) {
                                    ds_read_matrix_trans_b8_pair(wave_kv_smem, reg_kv_operand[0], reg_kv_operand[1]);
                                }
                                PAGED_MQA_FP8_WAIT_LGKMCNT_0();

                                const int next_kv_iter = kv_iter + 1;
                                if (next_kv_iter < KV_ITER) {
                                    const int next_blk = shared_blks.get(next_kv_iter * KV_TILE / BLOCK_KV);
                                    if (next_blk >= 0) {
                                        const uint8_t* next_page =
                                            kv_block + static_cast<int64_t>(next_blk) * kv_cache_stride_bytes;
                                        const int next_row_in_page = (next_kv_iter * KV_TILE) % BLOCK_KV;
                                        matrix_load_128x16_b8_t_fast(
                                            wave_kv_smem,
                                            make_mls_128x16_b8_srsrc(
                                                next_page + next_row_in_page * kHeadDim, kHeadDim, 0));
                                    }
                                }

                                const fp32x4 sums = fp8_mqa_score_tile<is_e4m3, Q_ITER>(
                                    reg_q_operand[r], reg_weights[r], reg_kv_operand, xor4_addr);
                                fp8_mqa_collect_tile(r_out, sums, kv_iter, collect_slot, collect_src_addr);

                                if (next_kv_iter < KV_ITER) {
                                    PAGED_MQA_FP8_WAIT_VMCNT_0();
                                }
                            }

                            if (lane_idx < 16) {
                                r_out.x *= my_sc4.x;
                                r_out.y *= my_sc4.y;
                                r_out.z *= my_sc4.z;
                                r_out.w *= my_sc4.w;
                                fp8_mqa_store_vec4<kCleanLogits>(
                                    logits, row_base, wave_seq_kv_offset + ((lane_idx & 15) << 2),
                                    row_len[r], logits_limit, r_out);
                            }
                        }
                    }
                }
            }
        }

        if constexpr (kWorkCentric1D) {
            if (cur_iter < outer_end) {
                PAGED_MQA_FP8_WAIT_VMCNT_0();
                PAGED_MQA_FP8_CTA_BARRIER();
                // cur_iter < outer_end implies g_end_iter == previous wc_group_end_iter == cur_iter.
                int next_end = cur_iter;
                while (next_end <= cur_iter && wc_cur_group + 1 < wc_eff_num_groups) {
                    ++wc_cur_group;
                    next_end += group_chunks_of(wc_cur_group, wc_single_row);
                }
                wc_group_end_iter = next_end;
            }
        }
    }

    // Contiguous sequential streaming non-temporal -INFINITY tail sweep (zero power-of-2 channel conflict, zero L2 RFO).
    if constexpr (kCleanLogits && !kWorkCentric1D) {
        const int total_chunks = ceil_div(logits_limit, kTokensPerCta);
        if (group_max_chunks < total_chunks) {
            const int tail_chunks = total_chunks - group_max_chunks;
            const int per_cta = ceil_div(tail_chunks, cta_stride);
            const int t_begin = group_max_chunks + cta_start * per_cta;
            const int t_end = min(total_chunks, t_begin + per_cta);
            const fp32x4 neg_inf4 = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int c = t_begin + warp_idx; c < t_end; c += 4) {
                const int tok4 = c * kTokensPerCta + (lane_idx << 2);
                #pragma unroll
                for (int r = 0; r < kGroupRows; ++r) {
                    if (r < valid_rows) {
                        const int64_t row_base =
                            static_cast<int64_t>(group_first + r) * static_cast<int64_t>(logits_stride);
                        if (tok4 + 4 <= logits_limit) {
                            __builtin_nontemporal_store(
                                neg_inf4, reinterpret_cast<fp32x4*>(logits + row_base + tok4));
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (tok4 + j < logits_limit) logits[row_base + tok4 + j] = -INFINITY;
                            }
                        }
                    }
                }
            }
        }
    }
}

// gfx938 FP8 schedule_meta-driven persistent kernel (v4.1).
template <typename Element, bool kIsNextN1 = true, int kNumHeads = 32, int kHeadDim = 128, int kGroupRows = 1>
__launch_bounds__(
    256,
    (kGroupRows == 1 && kNumHeads <= 32) ? 8 : ((kGroupRows == 1 && kNumHeads == 64) ? 6 : ((kGroupRows == 2 && kNumHeads <= 32) ? 6 : 5)))
__global__ void paged_mqa_logits_fp8_schedule_meta(
    const Element* __restrict__ q,
    const uint8_t* __restrict__ kv_block,
    const float* __restrict__ kv_block_scales,
    const float* __restrict__ weights,
    const int batch_size,
    const int next_n,
    const int block_table_cols,
    const uint64_t kv_cache_stride_bytes,
    const uint64_t logits_stride,
    const uint64_t block_table_stride,
    const int* __restrict__ context_lens,
    float* __restrict__ logits,
    const int* __restrict__ block_table,
    const int* __restrict__ schedule_meta) {
    constexpr int BLOCK_KV = 64;
    constexpr int Q_TILE = 16;
    constexpr int KV_TILE = 16;
    constexpr int kNumWarps = 4;
    constexpr int kTokensPerWarp = 64;
    constexpr int kTokensPerCta = kNumWarps * kTokensPerWarp;
    constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    constexpr int kMlsTileBytes = Q_TILE * kHeadDim;
    constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    constexpr bool is_e4m3 = std::is_same<Element, at::Float8_e4m3fn>::value;

    const int eff_next_n = kIsNextN1 ? 1 : next_n;
    const int sm_idx = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
    const int sub_idx = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.y));
    const int sub_stride = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.y));
    const int sub_g = kIsNextN1 ? 0 : __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.z));
    const int next_base = sub_g * kGroupRows;
    const int valid_rows = kIsNextN1 ? 1 : min(kGroupRows, eff_next_n - next_base);

    const int start_req = __builtin_amdgcn_readfirstlane(schedule_meta[sm_idx * 2]);
    const int start_split = __builtin_amdgcn_readfirstlane(schedule_meta[sm_idx * 2 + 1]);
    const int end_req = __builtin_amdgcn_readfirstlane(schedule_meta[(sm_idx + 1) * 2]);
    const int end_split = __builtin_amdgcn_readfirstlane(schedule_meta[(sm_idx + 1) * 2 + 1]);

    if (valid_rows <= 0 || start_req >= batch_size ||
        (start_req == end_req && start_split + sub_idx >= end_split)) {
        return;
    }

    const int warp_idx = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane_idx = threadIdx.x & 63;
    const int lane_in_qtile = lane_idx & 15;
    const int xor4_addr = (lane_idx ^ 4) << 2;
    const int collect_src_addr = (lane_idx & 3) << 6;
    const int collect_slot = lane_idx >> 2;
    const int logits_limit = static_cast<int>(logits_stride);
    const int max_table_tokens = block_table_cols * BLOCK_KV;

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
    uint8_t* wave_kv_smem = smem_buffer + warp_idx * kMlsTileBytes;

    f8x16_t reg_q_operand[kGroupRows][Q_ITER][2];
    float reg_weights[kGroupRows][Q_ITER];

    const int last_req = min(end_req, batch_size - 1);
    bool loaded_any = false;
    for (int req = start_req; req <= last_req; ++req) {
        if (req == end_req && end_split == 0) break;

        const int raw_len = __builtin_amdgcn_readfirstlane(context_lens[req]);
        int row_len[kGroupRows];
        int max_eff_len = 0;
        #pragma unroll
        for (int r = 0; r < kGroupRows; ++r) {
            int cl = 0;
            if (r < valid_rows) {
                cl = fp8_mqa_clamp_len(
                    kIsNextN1 ? raw_len : (raw_len - (eff_next_n - 1 - (next_base + r))),
                    logits_limit, max_table_tokens);
            }
            row_len[r] = cl;
            if (cl > max_eff_len) max_eff_len = cl;
        }
        const int total_splits = max_eff_len > 0 ? ceil_div(max_eff_len, kTokensPerCta) : 0;
        const int s_begin = (req == start_req) ? start_split : 0;
        const int s_end = (req == end_req) ? min(end_split, total_splits) : total_splits;
        if (s_begin + sub_idx >= s_end) continue;

        if (loaded_any) {
            PAGED_MQA_FP8_WAIT_VMCNT_0();
            PAGED_MQA_FP8_CTA_BARRIER();
        }
        loaded_any = true;

        const int group_first = req * eff_next_n + next_base;
        fp8_mqa_load_q_group<Element, kNumHeads, kGroupRows>(
            q, weights, smem_buffer, group_first, valid_rows, warp_idx, lane_in_qtile, reg_q_operand, reg_weights);

        const int row_num_kv = fp8_mqa_num_kv<BLOCK_KV>(max_eff_len);
        const int64_t bt_row_base = static_cast<int64_t>(req) * static_cast<int64_t>(block_table_stride);

        bool has_pref = false;
        Fp8PageBlks<1> pref_blk = {{-1}};
        float4 my_sc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int split = s_begin + sub_idx; split < s_end; split += sub_stride) {
            const int wave_seq_kv_offset = split * kTokensPerCta + warp_idx * kTokensPerWarp;
            if (wave_seq_kv_offset >= max_eff_len) continue;

            Fp8PageBlks<1> cur_blk;
            if (has_pref) {
                cur_blk = pref_blk;
                has_pref = false;
            } else {
                const int page_idx = wave_seq_kv_offset >> 6;
                cur_blk.v[0] = (page_idx < row_num_kv)
                                   ? __builtin_amdgcn_readfirstlane(block_table[bt_row_base + page_idx])
                                   : -1;
                if (cur_blk.v[0] >= 0) {
                    const uint8_t* first_page = kv_block + static_cast<int64_t>(cur_blk.v[0]) * kv_cache_stride_bytes;
                    matrix_load_128x16_b8_t_fast(wave_kv_smem, make_mls_128x16_b8_srsrc(first_page, kHeadDim, 0));
                }
                my_sc4 = fp8_mqa_load_sc4<BLOCK_KV, 1>(
                    kv_block_scales, static_cast<int64_t>(kv_cache_stride_bytes >> 2), cur_blk, lane_idx);
            }
            PAGED_MQA_FP8_WAIT_VMCNT_0();

            float4 my_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
                f8x16_t reg_kv_operand[2] = {};
                if (cur_blk.v[0] >= 0) {
                    ds_read_matrix_trans_b8_pair(wave_kv_smem, reg_kv_operand[0], reg_kv_operand[1]);
                }
                PAGED_MQA_FP8_WAIT_LGKMCNT_0();

                const int next_kv_iter = kv_iter + 1;
                if (next_kv_iter < KV_ITER) {
                    if (cur_blk.v[0] >= 0) {
                        const uint8_t* next_page =
                            kv_block + static_cast<int64_t>(cur_blk.v[0]) * kv_cache_stride_bytes;
                        matrix_load_128x16_b8_t_fast(
                            wave_kv_smem,
                            make_mls_128x16_b8_srsrc(next_page + next_kv_iter * KV_TILE * kHeadDim, kHeadDim, 0));
                    }
                } else {
                    const int next_split = split + sub_stride;
                    if (next_split < s_end) {
                        const int next_wave_seq = next_split * kTokensPerCta + warp_idx * kTokensPerWarp;
                        if (next_wave_seq < max_eff_len) {
                            const int npg = next_wave_seq >> 6;
                            pref_blk.v[0] = (npg < row_num_kv)
                                                ? __builtin_amdgcn_readfirstlane(block_table[bt_row_base + npg])
                                                : -1;
                            if (pref_blk.v[0] >= 0) {
                                const uint8_t* nf_page =
                                    kv_block + static_cast<int64_t>(pref_blk.v[0]) * kv_cache_stride_bytes;
                                matrix_load_128x16_b8_t_fast(
                                    wave_kv_smem, make_mls_128x16_b8_srsrc(nf_page, kHeadDim, 0));
                            }
                            has_pref = true;
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < kGroupRows; ++r) {
                    if (r < valid_rows) {
                        const fp32x4 sums = fp8_mqa_score_tile<is_e4m3, Q_ITER>(
                            reg_q_operand[r], reg_weights[r], reg_kv_operand, xor4_addr);
                        fp8_mqa_collect_tile(my_out, sums, r * 4 + kv_iter, collect_slot, collect_src_addr);
                    }
                }

                if (next_kv_iter < KV_ITER) {
                    PAGED_MQA_FP8_WAIT_VMCNT_0();
                }
            }

            if constexpr (kGroupRows == 1) {
                if (lane_idx < 16) {
                    my_out.x *= my_sc4.x;
                    my_out.y *= my_sc4.y;
                    my_out.z *= my_sc4.z;
                    my_out.w *= my_sc4.w;
                    const int64_t row_base =
                        static_cast<int64_t>(group_first) * static_cast<int64_t>(logits_stride);
                    fp8_mqa_store_vec4<false>(
                        logits, row_base, wave_seq_kv_offset + ((lane_idx & 15) << 2),
                        row_len[0], logits_limit, my_out);
                }
            } else {
                const int sc_bcast_addr = (lane_idx & 15) << 2;
                float4 sc4;
                sc4.x = __int_as_float(__builtin_amdgcn_ds_bpermute(sc_bcast_addr, __float_as_int(my_sc4.x)));
                sc4.y = __int_as_float(__builtin_amdgcn_ds_bpermute(sc_bcast_addr, __float_as_int(my_sc4.y)));
                sc4.z = __int_as_float(__builtin_amdgcn_ds_bpermute(sc_bcast_addr, __float_as_int(my_sc4.z)));
                sc4.w = __int_as_float(__builtin_amdgcn_ds_bpermute(sc_bcast_addr, __float_as_int(my_sc4.w)));
                const int out_row = lane_idx >> 4;
                if (out_row < valid_rows) {
                    const int out_row_len =
                        (out_row == 0)
                            ? row_len[0]
                            : ((kGroupRows >= 2 && out_row == 1)
                                   ? row_len[1]
                                   : ((kGroupRows >= 3 && out_row == 2) ? row_len[2] : 0));
                    my_out.x *= sc4.x;
                    my_out.y *= sc4.y;
                    my_out.z *= sc4.z;
                    my_out.w *= sc4.w;
                    const int64_t out_row_base =
                        static_cast<int64_t>(group_first + out_row) * static_cast<int64_t>(logits_stride);
                    fp8_mqa_store_vec4<false>(
                        logits, out_row_base, wave_seq_kv_offset + ((lane_idx & 15) << 2),
                        out_row_len, logits_limit, my_out);
                }
            }
            if (has_pref) {
                my_sc4 = fp8_mqa_load_sc4<BLOCK_KV, 1>(
                    kv_block_scales, static_cast<int64_t>(kv_cache_stride_bytes >> 2), pref_blk, lane_idx);
            }
        }
    }
}

#undef PAGED_MQA_FP8_CTA_BARRIER
#undef PAGED_MQA_FP8_WAIT_LGKMCNT_0
#undef PAGED_MQA_FP8_WAIT_VMCNT_1
#undef PAGED_MQA_FP8_WAIT_VMCNT_0
#undef PAGED_MQA_FP8_WAITCNT

template <typename Element, int kNextN = 1, int kNumHeads = 64, int kHeadDim = 128, int BLOCK_KV = 4,
          int kTokensPerWarp = 64, int kNumWarps = 4>
__attribute__((amdgpu_flat_work_group_size(1, 512)))
__global__ void paged_mqa_logits_fp8_small_block(
    const Element* q, const Element* kv_block, const float* kv_block_scales, const float* weights, const int batch_size,
    const int num_kv_blocks, const uint64_t kv_cache_stride_bytes, const uint64_t logits_stride,
    const uint64_t block_table_stride, const int* context_lens, float* logits, const int* block_table,
    const int* schedule_meta) {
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
    static constexpr int SUBPAGES_PER_TILE = KV_TILE / BLOCK_KV;
    static constexpr int Stages = kHeadDim / K_TILE;
    LIGHTOP_STATIC_ASSERT((BLOCK_KV == 4 || BLOCK_KV == 8) && kTokensPerWarp == 64, "Invalid small BLOCK_KV");

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];

    constexpr bool is_e4m3 = std::is_same<Element, at::Float8_e4m3fn>::value;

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
    constexpr int q_required_warps =
        constexpr_ceil_div(kNumHeads * kHeadDim, WARP_SIZE_GPU * kAlignmentQ);
    constexpr int q_load_warps = q_required_warps < kNumWarps ? q_required_warps : kNumWarps;
    constexpr int fetch_q_cnt =
        constexpr_ceil_div(kNumHeads * kHeadDim, q_load_warps * WARP_SIZE_GPU * kAlignmentQ);
    constexpr int fetch_q_stride = kAlignmentQ * q_load_warps * WARP_SIZE_GPU;

    if (warp_idx < q_load_warps) {
        const int q_t_id = warp_idx * WARP_SIZE_GPU + lane_idx;
        #pragma unroll
        for (int i = 0; i < fetch_q_cnt; ++i) {
            auto pos = q_t_id * kAlignmentQ + i * fetch_q_stride;
            if (pos + kAlignmentQ <= kNumHeads * kHeadDim) {
                *reinterpret_cast<f8x16_t*>(&smem_kv_block[pos]) = *reinterpret_cast<const f8x16_t*>(&gQ[pos]);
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
    auto* smem_kv_scales =
        reinterpret_cast<float*>(smem_kv_block + kNumHeads * kHeadDim + kNumHeads * sizeof(float));
    const int lane_page_delta = lane_idx / BLOCK_KV;
    const int lane_row_in_page = lane_idx - lane_page_delta * BLOCK_KV;
    if (full_warp) {
        auto gKv_scales = kv_block_scales + kv_block_idx[lane_page_delta] * kv_scale_stride;
        smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = gKv_scales[lane_row_in_page];
    } else if (lane_page_delta < PAGES_PER_WARP && kv_block_idx[lane_page_delta] != -1) {
        auto gKv_scales = kv_block_scales + kv_block_idx[lane_page_delta] * kv_scale_stride;
        smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = gKv_scales[lane_row_in_page];
    } else {
        smem_kv_scales[warp_idx * kTokensPerWarp + lane_idx] = 0.0f;
    }

    constexpr int heads_cnt = Q_ITER;
    constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
    f8x16_t reg_q_operand[heads_cnt][K_BLOCK_MAX];

    __syncthreads();

    auto base_fetch_lds_Q = lane_idx % 16 * kHeadDim + lane_idx / 16 * 16;
    #pragma unroll
    for (int i = 0; i < heads_cnt; ++i) {
        #pragma unroll
        for (int j = 0; j < K_BLOCK_MAX; ++j) {
            auto offset = base_fetch_lds_Q + i * Q_TILE * kHeadDim + j * K_TILE;
            if constexpr (kNumHeads < Q_TILE) {
                reg_q_operand[i][j] = load_padded_q_operand<kNumHeads, Q_TILE, f8x16_t>(
                    smem_kv_block, offset, i * Q_TILE + lane_idx % Q_TILE);
            } else {
                reg_q_operand[i][j] = *reinterpret_cast<f8x16_t*>(&smem_kv_block[offset]);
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

    fp32x4 acc[Q_ITER][KV_ITER];
    CLEAR_ACC_2D(acc, Q_ITER, KV_ITER);
    float sum_result[KV_ITER] = {0.f};
    f8x16_t reg_kv_operand[K_BLOCK_MAX];

    const auto& load_kv_tile_full = [&](const uint32_t& load_kv_iter, const uint32_t& smem_stage) {
        constexpr long stride = 0x0;
        auto smem_stage_start = smem_warp_kv_start + smem_stage * KV_TILE * kHeadDim;
        #pragma unroll
        for (int subpage = 0; subpage < SUBPAGES_PER_TILE; ++subpage) {
            const int page_delta = load_kv_iter * SUBPAGES_PER_TILE + subpage;
            const int current_block_idx = kv_block_idx[page_delta];
            auto gKv = kv_block + (int64_t)current_block_idx * BLOCK_KV * (kHeadDim + 4);

            long glob_kv_desc[2];
            glob_kv_desc[0] = *reinterpret_cast<const long*>(&gKv);
            glob_kv_desc[0] = glob_kv_desc[0] | stride << 48;
            glob_kv_desc[1] = (long) 0x20000 << 32 | 0xFFFFFFFE;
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
                fp8x8 fetched = *reinterpret_cast<const fp8x8*>(gKv + page_linear);
                *reinterpret_cast<fp8x8*>(smem_ptr) = fetched;
                #endif
            } else {
                #if defined(__gfx936__) || defined(__gfx938__)
                auto lds_ptr = smem_stage_start + subpage * BLOCK_KV * kHeadDim;
                buffer_load_lds_x4(src, lds_ptr, page_linear);
                #else
                f8x16_t fetched = *reinterpret_cast<const f8x16_t*>(gKv + page_linear);
                *reinterpret_cast<f8x16_t*>(smem_ptr) = fetched;
                #endif
            }
        }
    };

    const auto& load_kv_tile_tail = [&](const uint32_t& load_kv_iter, const uint32_t& smem_stage) {
        constexpr long stride = 0x0;
        auto smem_stage_start = smem_warp_kv_start + smem_stage * KV_TILE * kHeadDim;
        #pragma unroll
        for (int subpage = 0; subpage < SUBPAGES_PER_TILE; ++subpage) {
            const int page_delta = load_kv_iter * SUBPAGES_PER_TILE + subpage;
            const int current_block_idx = kv_block_idx[page_delta];
            auto gKv = current_block_idx != -1
                           ? kv_block + (int64_t)current_block_idx * BLOCK_KV * (kHeadDim + 4)
                           : kv_block;

            long glob_kv_desc[2];
            glob_kv_desc[0] = *reinterpret_cast<const long*>(&gKv);
            glob_kv_desc[0] = glob_kv_desc[0] | stride << 48;
            glob_kv_desc[1] = (long) 0x20000 << 32 | 0xFFFFFFFE;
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
                fp8x8 fetched = {0};
                if (current_block_idx != -1) {
                    fetched = *reinterpret_cast<const fp8x8*>(gKv + page_linear);
                }
                *reinterpret_cast<fp8x8*>(smem_ptr) = fetched;
                #endif
            } else {
                #if defined(__gfx936__) || defined(__gfx938__)
                int inner_warp_offset = current_block_idx != -1 ? page_linear : -1;
                auto lds_ptr = smem_stage_start + subpage * BLOCK_KV * kHeadDim;
                buffer_load_lds_x4(src, lds_ptr, inner_warp_offset);
                #else
                f8x16_t fetched;
                fetched.data = {0};
                if (current_block_idx != -1) {
                    fetched = *reinterpret_cast<const f8x16_t*>(gKv + page_linear);
                }
                *reinterpret_cast<f8x16_t*>(smem_ptr) = fetched;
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
            asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "I"(SUBPAGES_PER_TILE));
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
                builtin_fp8_mmac<is_e4m3>(
                    reg_kv_operand[k_block].front, reg_q_operand[i][k_block].front, acc[i][kv_iter]);
                builtin_fp8_mmac<is_e4m3>(
                    reg_kv_operand[k_block].rear, reg_q_operand[i][k_block].rear, acc[i][kv_iter]);
            }

            if (k_block == K_BLOCK_MAX - 1) {
                const auto& transform = [&](const uint32_t& j, const uint32_t& k, const float& f) {
                    return fmaxf(f, 0) * reg_weights[j * 4 + k];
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

} // namespace deep_gemm
} // namespace lightop
