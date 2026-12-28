// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace lightop::mqa_mxfp4 {
namespace {
using floatx4 = float __attribute__((ext_vector_type(4)));
using intx2 = int __attribute__((ext_vector_type(2)));

#if defined(__gfx946__)
constexpr int kFp4DenseSplit = 256;
constexpr int kFp4DenseTile = 16;
constexpr int kFp4DenseTilesPerWave = 4;
constexpr int kFp4DenseScaleRows = 16;

__device__ __forceinline__ floatx4 stage_dense_fp4_scales(
    unsigned* lds, unsigned scale_word, int wave, int lane, floatx4 acc) {
    const unsigned addr = static_cast<unsigned>(reinterpret_cast<uintptr_t>(lds + lane));
    const int scale_row = __builtin_amdgcn_readfirstlane(wave * kFp4DenseScaleRows);
    int mmac_m0;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(
        "ds_write_b32 %[addr], %[scales]\n\t"
        "s_lshl_b32 %[mmac_m0], %[row], 16\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_mov_b32 m0, 0\n\t"
        "s_nop 1\n\t"
        "ds_scale_copy_ds2buf %[addr], %[row] op_ctrl0:2\n\t"
        "s_or_b32 %[mmac_m0], %[mmac_m0], %[row]\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_mov_b32 m0, %[mmac_m0]\n\t"
        "s_nop 1"
        : "+v"(acc), [mmac_m0] "=&s"(mmac_m0)
        : [addr] "v"(addr), [scales] "v"(scale_word), [row] "s"(scale_row)
        : "memory", "m0", "scc");
    __builtin_amdgcn_sched_barrier(0);
    return acc;
}

template <int KRow, int QRow>
__device__ __forceinline__ floatx4 dense_fp4_tile_dot(
    intx2 k0, intx2 k1, const intx2 (&q)[2], floatx4 initial) {
    auto dot = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(
        k0, q[0], initial, false, false, KRow, QRow);
    dot = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(
        k1, q[1], dot, false, false, KRow + 2, QRow + 2);
    asm volatile("s_nop 3" : "+v"(dot) :: "memory");
    __builtin_amdgcn_sched_barrier(0);
    return dot;
}

template <int HT>
__device__ __forceinline__ float dense_fp4_head_sum(
    const floatx4* acc, const float (*weights)[4]) {
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int h = 0; h < HT; ++h) {
        s0 = fmaf(fmaxf(acc[h][0], 0.0f), weights[h][0], s0);
        s1 = fmaf(fmaxf(acc[h][1], 0.0f), weights[h][1], s1);
        s0 = fmaf(fmaxf(acc[h][2], 0.0f), weights[h][2], s0);
        s1 = fmaf(fmaxf(acc[h][3], 0.0f), weights[h][3], s1);
    }
    float s = s0 + s1;
    s += __shfl_xor(s, 16, 64);
    s += __shfl_xor(s, 32, 64);
    return s;
}

#endif

// The host pass needs the kernel signature to emit its launch stub.
__global__ __launch_bounds__(256, 1)
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(4)))
#endif
void mqa_causal_prefill(
    const uint8_t* __restrict__ q, const int32_t* __restrict__ q_scale,
    const uint8_t* __restrict__ k, const int32_t* __restrict__ k_scale,
    const float* __restrict__ weights, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ ends, float* __restrict__ out,
    int64_t k_rows, int64_t out_stride, int heads) {
#if defined(__gfx946__)
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    const int row = lane & 15;
    const int group = lane >> 4;
    const int query = blockIdx.y;
    const int64_t first = max(0, starts[query]);
    const int64_t begin = first + int64_t(blockIdx.x) * kFp4DenseSplit +
                          wave * (kFp4DenseTile * kFp4DenseTilesPerWave);
    const int64_t limit = first + out_stride;
    const int64_t last = ends[query] < k_rows ? ends[query] : k_rows;
    const int64_t end = last < limit ? last : limit;
    if (begin >= end) return;

    intx2 q_frag[2][2];
    float head_weights[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int head = h * 16 + row;
        const int64_t q_head = static_cast<int64_t>(query) * heads + head;
        const uint8_t* q_src = q + q_head * 64 + group * 8;
        const auto* q_pair = reinterpret_cast<const intx2*>(q_src);
        q_frag[h][0] = q_pair[0];
        q_frag[h][1] = q_pair[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            head_weights[h][j] = weights[static_cast<int64_t>(query) * heads + h * 16 + j * 4 + group];
    }

    __shared__ unsigned scale_lds[4][kFp4DenseScaleRows * 4];
    for (int tile = 0; tile < kFp4DenseTilesPerWave; tile += 2) {
        const int64_t start = begin + tile * kFp4DenseTile;
        if (start >= end) break;
        intx2 k0[2]{}, k1[2]{};
        unsigned k_words[2] = {0x7f7f7f7fu, 0x7f7f7f7fu};
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int64_t token = start + t * kFp4DenseTile + row;
            if (token < end) {
                const uint8_t* k_src = k + static_cast<int64_t>(token) * 64 + group * 8;
                const auto* k_pair = reinterpret_cast<const intx2*>(k_src);
                k0[t] = k_pair[0];
                k1[t] = k_pair[4];
                k_words[t] = static_cast<unsigned>(k_scale[token]);
            }
        }

        floatx4 acc[2][2]{};
#pragma unroll
        for (int h = 0; h < 2; h += 2) {
            const int64_t q_head = static_cast<int64_t>(query) * heads + h * 16 + row;
            const unsigned q_word0 = static_cast<unsigned>(q_scale[q_head]);
            const unsigned q_word1 = static_cast<unsigned>(q_scale[q_head + 16]);
            const unsigned word = group == 0 ? k_words[0] :
                                  group == 1 ? q_word0 :
                                  group == 2 ? k_words[1] : q_word1;
            const auto initial = stage_dense_fp4_scales(
                scale_lds[wave], word, wave, lane, acc[0][h]);
            acc[0][h] = dense_fp4_tile_dot<0, 4>(k0[0], k1[0], q_frag[h], initial);
            acc[1][h] = dense_fp4_tile_dot<8, 4>(k0[1], k1[1], q_frag[h], {});
            acc[0][h + 1] = dense_fp4_tile_dot<0, 12>(k0[0], k1[0], q_frag[h + 1], {});
            acc[1][h + 1] = dense_fp4_tile_dot<8, 12>(k0[1], k1[1], q_frag[h + 1], {});
        }

        // Both shuffles require all 64 lanes, even for a partial tile.
        const float sum0 = dense_fp4_head_sum<2>(acc[0], head_weights);
        const float sum1 = dense_fp4_head_sum<2>(acc[1], head_weights);
        const int64_t token0 = start + row;
        const int64_t token1 = token0 + kFp4DenseTile;
        if (group == 0) {
            const int64_t offset = int64_t(query) * out_stride + (token0 - first);
            if (token0 < end) out[offset] = sum0;
            if (token1 < end) out[offset + kFp4DenseTile] = sum1;
        }
    }
#endif
}

}  // namespace
}  // namespace lightop::mqa_mxfp4
