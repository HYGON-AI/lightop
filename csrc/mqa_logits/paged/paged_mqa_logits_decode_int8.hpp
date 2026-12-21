// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "paged_mqa_logits_int8_impl.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <type_traits>

namespace lightop::deep_gemm::decode_indexer {
using I8x8 = int8x8_t;
using I8x16 = int8x16_t;
using I32x4 = int32x4_t;
union alignas(16) Vec {
    I8x16 packed;
    I8x8 parts[2];
};

// Each lane loads two 16-byte channel fragments. Applying the same K-axis
// permutation to both INT8 dot operands leaves the integer sum unchanged.
// Keep the original head order, FP32 reductions and K-scale placement.
struct Query {
    Vec frag[2][2];
    float weights[2][4];
};

struct Key {
    Vec frag[2];
    float scale;
};

__device__ __forceinline__ void load_q(Query &q, const int8_t *values, const float *weights,
                                       int lane) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            q.frag[h][half].packed = *reinterpret_cast<const I8x16 *>(
                values + (h * 16 + lane % 16) * 128 + (lane / 16) * 16 + half * 64);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            q.weights[h][i] = weights[h * 16 + i * 4 + lane / 16];
    }
}

__device__ __forceinline__ Key load_k(const uint8_t *cache, int page, int offset, int lane) {
    const uint8_t *ptr = cache + int64_t(page) * (64 * 132);
    Key k;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        k.frag[half].packed =
            *reinterpret_cast<const I8x16 *>(ptr + offset * 128 + (lane / 16) * 16 + half * 64);
    }
    k.scale = reinterpret_cast<const float *>(ptr + 64 * 128)[offset];
    return k;
}

__device__ __forceinline__ float score(const Query &q, const Key &k) {
    I32x4 acc[2] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                builtin_i8_mmac(k.frag[half].parts[p], q.frag[h][half].parts[p], acc[h]);
            }
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sum += fmaxf(static_cast<float>(acc[h][j]), 0.0f) * q.weights[h][j];
    }
    sum *= k.scale;
    sum += __shfl_down(sum, 16, 64);
    sum += __shfl_down(sum, 32, 64);
    return sum;
}

template <int Rows, int Waves, int Tiles, bool Coalesced>
__global__ __launch_bounds__(64 * Waves) void indexer_logits_paged_int8_verify_kernel(
    const int8_t *__restrict__ q, const uint8_t *__restrict__ cache,
    const float *__restrict__ weights, const int32_t *__restrict__ lengths,
    const int32_t *__restrict__ table, float *__restrict__ output, int width, int output_stride,
    int table_columns, int64_t table_stride, int64_t cache_pages) {
    static_assert(Tiles % 4 == 0);
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    constexpr int Step = Waves * Tiles * 16;
    const int first = blockIdx.y * Rows;
    const int start = int(blockIdx.x) * Step + wave * Tiles * 16;
    const int step = Step * int(gridDim.x);
    int lens[Rows], longest = 0;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        lens[r] = min(width, lengths[first + r]);
        longest = max(longest, lens[r]);
    }
    if (start >= longest) return;
    Query queries[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        load_q(queries[r], q + (first + r) * 4096, weights + (first + r) * 32, lane);
    const int src = (lane % 16) * 4 + lane / 16;
    for (int base = start; base < longest; base += step) {
        int pages[Rows][Tiles / 4];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int p = 0; p < Tiles / 4; ++p) {
                int col = base + p * 64;
                int page = col < lens[r] && col / 64 < table_columns
                               ? table[int64_t(first + r) * table_stride + col / 64]
                               : -1;
                pages[r][p] = page >= 0 && page < cache_pages ? page : -1;
            }
        }
        Key keys[Tiles] = {};
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int p = 0; p < Tiles / 4; ++p) {
                int page = pages[r][p];
                if (page >= 0 && (r == 0 || page != pages[r - 1][p])) {
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        int off = t * 16 + (Coalesced ? lane / 4 : lane % 16);
                        keys[p * 4 + t] = load_k(cache, page, off, Coalesced ? (lane % 4) * 16 : lane);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                Key k = keys[t];
                if constexpr (Coalesced) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        I32x4 f = __builtin_bit_cast(I32x4, k.frag[h].packed);
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            f[j] = __shfl(f[j], src, 64);
                        k.frag[h].packed = __builtin_bit_cast(I8x16, f);
                    }
                    k.scale = __shfl(k.scale, src, 64);
                }
                float result = score(queries[r], k);
                int col = base + t * 16 + lane % 16;
                if (lane < 16 && col < lens[r])
                    output[int64_t(first + r) * output_stride + col] =
                        pages[r][t / 4] >= 0 ? result : -INFINITY;
            }
        }
    }
}

template <int Waves, int Tiles, bool RowsFirst>
__global__ __launch_bounds__(64 * Waves) void indexer_logits_paged_int8_sparse_kernel(
    const int8_t *__restrict__ q, const uint8_t *__restrict__ cache,
    const float *__restrict__ weights, const int32_t *__restrict__ lengths,
    const int32_t *__restrict__ table, float *__restrict__ output, int width, int output_stride,
    int table_columns, int64_t table_stride, int64_t cache_pages) {
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    constexpr int Step = Waves * Tiles * 16;
    const int row = RowsFirst ? blockIdx.x : blockIdx.y;
    const int col0 = RowsFirst ? blockIdx.y : blockIdx.x;
    const int step = Step * int(RowsFirst ? gridDim.y : gridDim.x);
    const int start = col0 * Step + wave * Tiles * 16;
    const int len = min(lengths[row], width);
    if (start >= len) return;
    const int *row_table = table + int64_t(row) * table_stride;
    auto *row_out = output + int64_t(row) * output_stride;
    Query query;
    load_q(query, q + row * 4096, weights + row * 32, lane);
    for (int base = start; base < len; base += step) {
        int phys[Tiles];
        // Four neighboring lanes fetch a 64-byte half-row. A wave-local
        // shuffle then produces the INT8 matrix fragments without an LDS copy.
        const int ax = lane / 4;
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int col = base + t * 16 + ax;
            phys[t] = (col < len && col / 8 < table_columns) ? row_table[col / 8] : -1;
        }
        Vec v[Tiles][2];
        float scales[Tiles];
        int valid[Tiles];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            int phys0 = phys[t];
            const int page = phys0 >> 3;
            int off0 = (phys0 & 7) * 8 + ax % 8;
            const bool good = phys0 >= 0 && page < cache_pages;
            valid[t] = good;
            v[t][0].packed = v[t][1].packed = {};
            scales[t] = 0.0f;
            if (good) {
                const uint8_t *ptr = cache + int64_t(page) * (64 * 132);
                const auto *row = reinterpret_cast<const I8x16 *>(ptr + off0 * 128);
                v[t][0].packed = row[lane % 4];
                v[t][1].packed = row[4 + lane % 4];
                scales[t] = reinterpret_cast<const float *>(ptr + 64 * 128)[off0];
            }
        }
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int src = (lane % 16) * 4 + lane / 16;
            Key key;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                I32x4 f = __builtin_bit_cast(I32x4, v[t][h].packed);
#pragma unroll
                for (int a = 0; a < 4; ++a)
                    f[a] = __shfl(f[a], src, 64);
                key.frag[h].packed = __builtin_bit_cast(I8x16, f);
            }
            key.scale = __shfl(scales[t], src, 64);
            int visible = __shfl(valid[t], src, 64);
            float result = score(query, key);
            int col = base + t * 16 + lane % 16;
            if (lane < 16 && col < len) row_out[col] = visible ? result : -INFINITY;
        }
    }
}

// Native INT8 verification uses six adjacent rows per request. Verify page
// equality on device nevertheless, so arbitrary independent rows remain safe.
inline bool launch_if_supported(const int8_t *q, const uint8_t *cache, const float *weights,
                                const int32_t *lengths, const int32_t *table, float *output,
                                int rows, int width, int output_stride, int table_columns,
                                int64_t table_stride, int64_t cache_pages, int table_block,
                                int num_cus, hipStream_t stream) {
    if (rows <= 0 || rows % 6 || rows > 192 || num_cus <= 0) return false;
    if (table_block == 64 && width >= 32768 && width <= 524288) {
        // Target 32 waves per CU. Partition physical K pages across waves
        // and stride on device over the rest of a captured maximum width.
        auto launch = [&](auto row_tag, auto wave_tag, auto coalesce) {
            constexpr int R = decltype(row_tag)::value;
            constexpr int W = decltype(wave_tag)::value;
            const int groups = rows / R;
            int blocks = std::min((width + 64 * W - 1) / (64 * W),
                                  (32 * num_cus + groups * W - 1) / (groups * W));
            indexer_logits_paged_int8_verify_kernel<R, W, 4, decltype(coalesce)::value>
                <<<dim3(blocks, groups), W * 64, 0, stream>>>(
                    q, cache, weights, lengths, table, output, width, output_stride, table_columns,
                    table_stride, cache_pages);
        };
        auto one = std::integral_constant<int, 1>{};
        auto two = std::integral_constant<int, 2>{};
        if (rows <= 42)
            launch(two, one, std::true_type{});
        else if (rows <= 72)
            launch(two, std::integral_constant<int, 4>{}, std::true_type{});
        else
            launch(std::integral_constant<int, 3>{}, one, std::false_type{});
        return true;
    }
    // Keep the general sparse kernel for one or two six-row requests,
    // where the tiled version does not consistently improve latency.
    if (table_block == 8 && width == 16384 && rows > 12) {
        auto launch = [&](auto tile_tag, auto rf) {
            constexpr bool RowsFirst = decltype(rf)::value;
            constexpr int T = decltype(tile_tag)::value;
            constexpr int columns = T * 4 * 16;
            indexer_logits_paged_int8_sparse_kernel<4, T, RowsFirst>
                <<<dim3(RowsFirst ? rows : (width + columns - 1) / columns,
                        RowsFirst ? (width + columns - 1) / columns : rows),
                   256, 0, stream>>>(q, cache, weights, lengths, table, output, width,
                                     output_stride, table_columns, table_stride, cache_pages);
        };
        if (rows <= 48)
            launch(std::integral_constant<int, 6>{}, std::true_type{});
        else if (rows > 144)
            launch(std::integral_constant<int, 6>{}, std::false_type{});
        else
            launch(std::integral_constant<int, 8>{}, std::true_type{});
        return true;
    }
    return false;
}
} // namespace lightop::deep_gemm::decode_indexer
