// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "paged_mqa_logits.h"
#include "paged_mqa_logits_prefill.h"
#include "paged_mqa_logits_impl.hpp"
#include "paged_mqa_logits_fp8_impl.hpp"
#include "paged_mqa_logits_int8_impl.hpp"

#include "hip/hip_runtime.h"
#include "hip/hip_fp16.h"
#include "ATen/Dispatch.h"
#include <ATen/hip/HIPContext.h>
#include <algorithm>
#include <type_traits>

#include "device_runtime.h"
#include "exception.h"
#include "utils.h"

#include <mutex>
#include <string_view>
#include <limits>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/core/DeviceGuard.h>
#include <hipcub/hipcub.hpp>
#include <unordered_map>

namespace lightop {
namespace deep_gemm {

#define USE_CLEAN_LOGITS 1

static std::string_view indexer_architecture(const hipDeviceProp_t& properties) {
    const std::string_view name(properties.gcnArchName);
    return name.substr(0, name.find(':'));
}

static bool supports_native_paged_int8(std::string_view architecture) {
    return architecture == "gfx936" || architecture == "gfx938" ||
           architecture == "gfx928" || architecture == "gfx92a";
}

static int get_gfx938_fp8_persistent_cus(int device_id) {
    static std::mutex cache_mutex;
    static std::unordered_map<int, int> cus_cache;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cus_cache.find(device_id);
        if (it != cus_cache.end()) {
            return it->second;
        }
    }
    hipDeviceProp_t prop{};
    int cus = 0;
    if (hipGetDeviceProperties(&prop, device_id) == hipSuccess &&
        indexer_architecture(prop) == "gfx938") {
        cus = prop.multiProcessorCount;
    }
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        cus_cache.emplace(device_id, cus);
    }
    return cus;
}

static inline void compute_fast_u32_div(uint32_t d, uint32_t& out_mul, uint32_t& out_shift) {
    if (d <= 1u) {
        out_mul = 0u;
        out_shift = 0u;
        return;
    }
    if ((d & (d - 1u)) == 0u) {
        uint32_t s = 0u;
        while ((1u << s) < d) ++s;
        out_mul = 0u;
        out_shift = s;
        return;
    }
    // s = floor(log2(d)) so 2^s < d < 2^(s+1) => 2^31 < ceil(2^(32+s)/d) < 2^32 (fits in uint32_t).
    uint32_t s = 0u;
    while ((1u << (s + 1u)) <= d) ++s;
    out_mul = static_cast<uint32_t>(((1ULL << (32u + s)) + d - 1ULL) / d);
    out_shift = s;
}

template <typename FP8_TYPE, bool kIsNextN1, int NUM_HEADS, int BLOCK_KV, int G, bool kClean>
static void launch_fp8_persistent_grouped_impl(
    const torch::Tensor& q,
    const uint8_t* kv_ptr,
    const float* kv_scales_ptr,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    torch::Tensor& logits,
    int batch_size,
    int next_n,
    int max_block_len,
    int max_chunk_size,
    int aligned_max_context_len,
    uint64_t kv_cache_stride_bytes,
    uint64_t block_table_stride,
    int fp8_persistent_cus,
    dim3 block,
    cudaStream_t stream) {
    if constexpr (BLOCK_KV >= 16) {
        // v4.2: 8 KiB LDS + exact 1x hardware occupancy persistent grid (zero Wave-2 drain bubble).
        constexpr int kPersistentSmem = 4 * 16 * 128;  // 8 KiB
        const int eff_next_n = kIsNextN1 ? 1 : next_n;
        const int total_rows = batch_size * eff_next_n;
        const int groups_per_req = kIsNextN1 ? 1 : ceil_div(eff_next_n, G);
        const int num_groups = kIsNextN1 ? ceil_div(total_rows, G) : (batch_size * groups_per_req);
        constexpr int kOcc =
            (G == 1 && NUM_HEADS <= 32)
                ? 8
                : ((G == 1 && NUM_HEADS == 64)
                       ? 5
                       : ((G == 2 && NUM_HEADS <= 16)
                              ? 8
                              : ((G == 2 && (BLOCK_KV >= 32 || !kIsNextN1))
                                     ? 6
                                     : ((G == 2)
                                            ? 5
                                            : ((G == 3 && NUM_HEADS <= 16)
                                                   ? 7
                                                   : ((G == 3 && (BLOCK_KV == 64 || !kIsNextN1)) ? 5 : 4))))));
        if constexpr (!kClean) {
            if (total_rows >= 2 && num_groups <= 256) {
                const int wc_target = kOcc * fp8_persistent_cus;
                const int max_eff_groups =
                    (G > 1 && kIsNextN1 && total_rows <= 256) ? total_rows : num_groups;
                const int64_t max_total_chunks =
                    static_cast<int64_t>(max_eff_groups) * static_cast<int64_t>(max_chunk_size);
                const int total_ctas = std::max<int>(
                    1, static_cast<int>(std::min<int64_t>(max_total_chunks, static_cast<int64_t>(wc_target))));
                uint32_t div_mul = 0u, div_shift = 0u;
                compute_fast_u32_div(static_cast<uint32_t>(total_ctas), div_mul, div_shift);
                const dim3 wc_grid = {static_cast<uint32_t>(total_ctas), 1u, 1u};
                paged_mqa_logits_fp8_persistent_grouped<FP8_TYPE, kIsNextN1, NUM_HEADS, 128, BLOCK_KV, G, false, true>
                    <<<wc_grid, block, kPersistentSmem, stream>>>(
                    reinterpret_cast<const FP8_TYPE*>(q.data_ptr()),
                    kv_ptr,
                    kv_scales_ptr,
                    weights.data_ptr<float>(),
                    batch_size,
                    next_n,
                    max_block_len,
                    kv_cache_stride_bytes,
                    aligned_max_context_len,
                    block_table_stride,
                    context_lens.data_ptr<int32_t>(),
                    logits.data_ptr<float>(),
                    block_table.data_ptr<int32_t>(),
                    div_mul,
                    div_shift);
                return;
            }
        }
        const int target_ctas = ((G == 1 && NUM_HEADS == 64) ? 6 : kOcc) * fp8_persistent_cus;
        const int ctas_per_group = std::min<int>(
            max_chunk_size,
            std::max<int>(8, ceil_div(target_ctas, num_groups)));
        const dim3 persistent_grid = {
            static_cast<uint32_t>(num_groups),
            static_cast<uint32_t>(ctas_per_group),
            1};
        paged_mqa_logits_fp8_persistent_grouped<FP8_TYPE, kIsNextN1, NUM_HEADS, 128, BLOCK_KV, G, kClean, false>
            <<<persistent_grid, block, kPersistentSmem, stream>>>(
            reinterpret_cast<const FP8_TYPE*>(q.data_ptr()),
            kv_ptr,
            kv_scales_ptr,
            weights.data_ptr<float>(),
            batch_size,
            next_n,
            max_block_len,
            kv_cache_stride_bytes,
            aligned_max_context_len,
            block_table_stride,
            context_lens.data_ptr<int32_t>(),
            logits.data_ptr<float>(),
            block_table.data_ptr<int32_t>(),
            0u,
            0u);
    }
}

namespace decode_indexer {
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
static bool launch_if_supported(const int8_t *q, const uint8_t *cache, const float *weights,
                                const int32_t *lengths, const int32_t *table, float *output,
                                int rows, int width, int output_stride, int table_columns,
                                int64_t table_stride, int64_t cache_pages, int table_block,
                                std::string_view architecture, int num_cus, hipStream_t stream) {
    // Specialize only the measured layouts. Width is the allocated logits
    // width, not the live context length of each request.
    constexpr int kVerifyRows = 6;
    constexpr int kBaseIndexPages = 1056;
    constexpr int kCandidateBlocks = 2048;
    if (rows <= 0 || rows % kVerifyRows || rows > 32 * kVerifyRows ||
        table_stride < table_columns || num_cus <= 0)
        return false;

    // Each of up to two extra 256-token verification pages adds four
    // 64-entry index pages for C1 and two for C2.
    const auto matches_pages = [table_columns](int base, int per_page) {
        return table_columns == base || table_columns == base + per_page ||
               table_columns == base + 2 * per_page;
    };
    constexpr int kC1Pages1M = (1 << 20) / 64;
    const bool long_verify = architecture == "gfx938" && num_cus == 64 &&
                             rows == 8 * kVerifyRows &&
                             (matches_pages(kC1Pages1M, 4) ||
                              matches_pages(kC1Pages1M / 2, 2));
    if (table_block == 64 && (matches_pages(kBaseIndexPages, 2) || long_verify) &&
        width == table_columns * 64) {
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
        if (long_verify || rows > 72)
            launch(std::integral_constant<int, 3>{}, one, std::false_type{});
        else if (rows <= 42)
            launch(two, one, std::true_type{});
        else
            launch(two, std::integral_constant<int, 4>{}, std::true_type{});
        return true;
    }
    // Keep the general sparse kernel for one or two six-row requests,
    // where the tiled version does not consistently improve latency.
    if (table_block == 8 && table_columns == kCandidateBlocks &&
        width == kCandidateBlocks * 8 && rows > 2 * kVerifyRows) {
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
}  // namespace decode_indexer

torch::Tensor indexer_logits_paged_int8(
    const torch::Tensor& q, const torch::Tensor& cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, int64_t max_context_len,
    int64_t table_block_size, const std::optional<torch::Tensor>& candidate_blocks,
    int64_t candidate_block_size, bool clean_logits,
    const std::optional<torch::Tensor>& cache_scales,
    const std::optional<torch::Tensor>& request_indices,
    const std::optional<torch::Tensor>& cand_lens) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kChar && q.dim() == 4 &&
                q.size(1) == 1 && q.size(3) == 128 && q.is_contiguous(),
                "Q must be contiguous HIP INT8 [rows,1,heads,128]");
    const int64_t rows = q.size(0), heads = q.size(2);
    TORCH_CHECK((heads == 16 || heads == 32 || heads == 64) && rows <= 65535,
                "supported heads=16/32/64, rows<=65535");
    const bool separated_cache = cache_scales.has_value();
    int64_t cache_pages = 0;
    int64_t storage_page = 1;
    int64_t cache_stride = 128;
    if (separated_cache) {
        TORCH_CHECK(cache.device() == q.device() && cache.dim() == 2 &&
                    cache.size(1) == 128 && cache.is_contiguous() &&
                    (cache.scalar_type() == at::kChar || cache.scalar_type() == at::kByte),
                    "separated K cache must be contiguous INT8 [N,128]");
        TORCH_CHECK(cache_scales->device() == q.device() && cache_scales->scalar_type() == at::kFloat &&
                    cache_scales->dim() == 1 && cache_scales->size(0) == cache.size(0) &&
                    cache_scales->is_contiguous(),
                    "separated cache_scales must be contiguous FP32 [N]");
        TORCH_CHECK(table_block_size == 1, "separated K cache requires table_block_size == 1");
        cache_pages = cache.size(0);
        storage_page = 1;
        cache_stride = 128;
    } else {
        TORCH_CHECK(cache.device() == q.device() && cache.dim() == 4 &&
                    cache.size(2) == 1 && cache.size(3) == 132 && cache.is_contiguous() &&
                    (cache.scalar_type() == at::kChar || cache.scalar_type() == at::kByte),
                    "K must be page-planar INT8+FP32 scales [pages,page_size,1,132]");
        TORCH_CHECK(cache.size(1) > 0 && cache.size(1) % 8 == 0,
                    "cache page size must be a positive multiple of eight");
        TORCH_CHECK(table_block_size > 0 && table_block_size <= INT_MAX && table_block_size % 8 == 0 &&
                    cache.size(1) <= INT_MAX / 132,
                    "unsupported page or table block size");
        cache_pages = cache.size(0);
        storage_page = cache.size(1);
        cache_stride = cache.size(1) * 132;
    }
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0,
                "indexed INT8 MQA requires 16-byte aligned Q and cache");
    TORCH_CHECK(weights.device() == q.device() && weights.scalar_type() == at::kFloat &&
                weights.dim() == 2 && weights.size(0) == rows && weights.size(1) == heads && weights.is_contiguous(),
                "weights must be contiguous FP32 [rows,heads] including Q scales");
    TORCH_CHECK(context_lens.device() == q.device() && context_lens.scalar_type() == at::kInt &&
                context_lens.numel() == rows && context_lens.is_contiguous(), "invalid lengths");
    if (request_indices) {
        TORCH_CHECK(request_indices->device() == q.device() && request_indices->scalar_type() == at::kInt &&
                    request_indices->numel() == rows && request_indices->is_contiguous(),
                    "request_indices must be contiguous int32 [rows]");
        TORCH_CHECK(block_table.device() == q.device() && block_table.scalar_type() == at::kInt &&
                    block_table.dim() == 2 && block_table.stride(1) == 1,
                    "block table must be int32 [num_reqs,pages] with contiguous columns");
    } else {
        TORCH_CHECK(block_table.device() == q.device() && block_table.scalar_type() == at::kInt &&
                    block_table.dim() == 2 && block_table.size(0) == rows && block_table.stride(1) == 1,
                    "block table must be int32 [rows,pages] with contiguous columns");
    }
    TORCH_CHECK(block_table.size(1) <= INT_MAX && max_context_len >= 0 &&
                max_context_len <= INT_MAX - 512 && rows * heads * 128 <= INT_MAX,
                "unsupported shape or block size");
    if (candidate_blocks) {
        TORCH_CHECK(candidate_blocks->device() == q.device() && candidate_blocks->scalar_type() == at::kInt &&
                    candidate_blocks->dim() == 2 && candidate_blocks->size(0) == rows && candidate_blocks->stride(1) == 1 &&
                    (candidate_block_size == 8 || candidate_block_size == 4) &&
                    max_context_len == candidate_blocks->size(1) * candidate_block_size,
                    "candidate blocks must be int32 [rows,M], candidate_block_size in {4,8}, width=M*block");
    }
    if (cand_lens) {
        TORCH_CHECK(cand_lens->device() == q.device() && cand_lens->scalar_type() == at::kInt &&
                    cand_lens->numel() == rows && cand_lens->is_contiguous(),
                    "cand_lens must be contiguous int32 [rows]");
    }
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());
    const auto& device_properties = *at::cuda::getDeviceProperties(q.get_device());
    const auto architecture = indexer_architecture(device_properties);
    TORCH_CHECK(supports_native_paged_int8(architecture),
                "INT8 Indexer MMAC requires gfx936/gfx938/gfx928/gfx92a");
    const int64_t stride = (max_context_len + 3) / 4 * 4;
    auto output = torch::empty({rows, stride}, weights.options());
    if (!rows || !max_context_len) return output.slice(1, 0, max_context_len);

    // Decode only consumes the valid prefix. Keep the general kernel for
    // clean logits, indirect tables and logical Prefill candidates.
    if (!separated_cache && cache_pages > 0 && storage_page == 64 && heads == 32 &&
        !candidate_blocks && !request_indices && !cand_lens && !clean_logits &&
        decode_indexer::launch_if_supported(
            q.data_ptr<int8_t>(), reinterpret_cast<const uint8_t*>(cache.data_ptr()),
            weights.data_ptr<float>(), context_lens.data_ptr<int32_t>(),
            block_table.data_ptr<int32_t>(), output.data_ptr<float>(), rows,
            max_context_len, stride, block_table.size(1), block_table.stride(0),
            cache_pages, table_block_size, architecture, device_properties.multiProcessorCount,
            at::hip::getCurrentHIPStream().stream())) {
        TORCH_CHECK(hipGetLastError() == hipSuccess, "Decode INT8 MQA launch failed");
        return output.slice(1, 0, max_context_len);
    }

    const float* scales_ptr = separated_cache ? cache_scales->data_ptr<float>() : nullptr;
    const int32_t* req_idx_ptr = request_indices ? request_indices->data_ptr<int32_t>() : nullptr;
    const int32_t* cand_len_ptr = cand_lens ? cand_lens->data_ptr<int32_t>() : nullptr;

    const auto launch = [&](auto head_tag, auto candidate_tag, auto table_tag, auto storage_tag, auto clean_tag, auto cblock_tag, auto sep_tag) {
        constexpr int H = decltype(head_tag)::value;
        constexpr bool C = decltype(candidate_tag)::value;
        constexpr int T = decltype(table_tag)::value;
        constexpr int S = decltype(storage_tag)::value;
        constexpr bool Clean = decltype(clean_tag)::value;
        constexpr int CB = decltype(cblock_tag)::value;
        constexpr bool Sep = decltype(sep_tag)::value;
        constexpr int Columns = !Sep && !C && T == 64 && S == 64 ? 512 : 256;
        int64_t blocks = (max_context_len + Columns - 1) / Columns;
        if constexpr (!Sep && !Clean && !C && T == 64 && S == 64) {
            const int64_t ctas_per_cu = device_properties.multiProcessorCount ? std::max<int64_t>(1, 4) : 1;
            const int64_t target_blocks = std::max<int64_t>(1, (int64_t(device_properties.multiProcessorCount) * ctas_per_cu + rows - 1) / rows);
            blocks = std::min(blocks, target_blocks);
        }
        const bool rows_first = rows > 65535 || (!C && !Sep && blocks > 65535);
        TORCH_CHECK(blocks <= 65535, "indexed INT8 MQA grid exceeded");
        const dim3 grid(static_cast<unsigned>(rows_first ? rows : blocks),
                        static_cast<unsigned>(rows_first ? blocks : rows));
        const auto stream = at::hip::getCurrentHIPStream().stream();
        const auto run = [&](auto rf_tag) {
            indexer_logits_paged_int8_kernel<H, C, T, S, Clean, decltype(rf_tag)::value, CB, Sep><<<grid, 256, 0, stream>>>(
                q.data_ptr<int8_t>(), reinterpret_cast<const uint8_t*>(cache.data_ptr()),
                weights.data_ptr<float>(), context_lens.data_ptr<int32_t>(),
                block_table.data_ptr<int32_t>(),
                C ? candidate_blocks->data_ptr<int32_t>() : nullptr,
                output.data_ptr<float>(), static_cast<int>(max_context_len), static_cast<int>(stride),
                static_cast<int>(block_table.size(1)), block_table.stride(0),
                C ? candidate_blocks->stride(0) : 0, C ? static_cast<int>(candidate_blocks->size(1)) : 0,
                static_cast<int>(table_block_size), static_cast<int>(candidate_block_size),
                static_cast<int>(storage_page), cache_pages, cache_stride,
                scales_ptr, req_idx_ptr, cand_len_ptr);
        };
        if (rows_first) run(std::true_type{});
        else run(std::false_type{});
    };

    const auto dispatch_pages = [&](auto h, auto c) {
        if (separated_cache) {
            auto run_sep = [&](auto cb) {
                if (clean_logits)
                    launch(h, c, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::true_type{}, cb, std::true_type{});
                else
                    launch(h, c, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::false_type{}, cb, std::true_type{});
            };
            if (candidate_block_size == 4) run_sep(std::integral_constant<int, 4>{});
            else run_sep(std::integral_constant<int, 8>{});
            return;
        }
        if (cache.size(1) == 64 && table_block_size == 64) {
            if (!decltype(c)::value && !clean_logits)
                launch(h, c, std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{}, std::false_type{}, std::integral_constant<int, 8>{}, std::false_type{});
            else
                launch(h, c, std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{}, std::true_type{}, std::integral_constant<int, 8>{}, std::false_type{});
        } else if (cache.size(1) == 64 && table_block_size == 8) {
            launch(h, c, std::integral_constant<int, 8>{}, std::integral_constant<int, 64>{}, std::true_type{}, std::integral_constant<int, 8>{}, std::false_type{});
        } else {
            launch(h, c, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::true_type{}, std::integral_constant<int, 8>{}, std::false_type{});
        }
    };
    const auto dispatch = [&](auto h) {
        if (candidate_blocks) dispatch_pages(h, std::true_type{});
        else dispatch_pages(h, std::false_type{});
    };
    if (heads == 16) dispatch(std::integral_constant<int, 16>{});
    else if (heads == 32) dispatch(std::integral_constant<int, 32>{});
    else dispatch(std::integral_constant<int, 64>{});
    TORCH_CHECK(hipGetLastError() == hipSuccess, "indexed INT8 MQA launch failed");
    return output.slice(1, 0, max_context_len);
}

#define DISPATCH_ALIGNED_BATCH(ALIGNED_BATCH, SMS) \
    case ALIGNED_BATCH: \
        paged_mqa_logits_metadata<ALIGNED_BATCH, split_kv, SMS><<<grid, block, 0, stream>>>( \
            batch_size, context_lens.data_ptr<int>(), schedule_metadata.data_ptr<int>()); \
        break;

#define DISPATCH_SMS(SMS_VAL) \
    switch (aligned_batch_size) { \
        DISPATCH_ALIGNED_BATCH(64, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(128, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(192, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(256, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(320, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(384, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(448, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(512, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(576, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(640, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(704, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(768, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(832, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(896, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(960, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(1024, SMS_VAL) \
        default: LIGHTOP_HOST_UNREACHABLE("unsupported aligned batch size\n"); \
    }

#define DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, ...)                  \
    [&]() {                                                         \
        if (next_n == 1) {                                          \
            constexpr int NEXT_N = 1;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 2) {                                   \
            constexpr int NEXT_N = 2;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 3) {                                   \
            constexpr int NEXT_N = 3;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 4) {                                   \
            constexpr int NEXT_N = 4;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 5) {                                   \
            constexpr int NEXT_N = 5;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported next_n size\n");      \
    }()

#define DISPATCH_NEXT_N(next_n, NEXT_N, ...)                        \
    [&]() {                                                         \
        if (next_n == 1) {                                          \
            constexpr int NEXT_N = 1;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 2) {                                   \
            constexpr int NEXT_N = 2;                               \
            grid.x *= next_n;                                       \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported next_n size\n");      \
    }()

#define DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, ...)               \
    [&]() {                                                         \
        if (num_heads == 8) {                                       \
            constexpr int NUM_HEADS = 8;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (num_heads == 16) {                               \
            constexpr int NUM_HEADS = 16;                           \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (num_heads == 32) {                               \
            constexpr int NUM_HEADS = 32;                           \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (num_heads == 64) {                               \
            constexpr int NUM_HEADS = 64;                           \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported head size\n");        \
    }()

#define DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, ...)                  \
    [&]() {                                                         \
        if (block_kv == 4) {                                        \
            constexpr int BLOCK_KV = 4;                             \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 8) {                                 \
            constexpr int BLOCK_KV = 8;                             \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 16) {                                \
            constexpr int BLOCK_KV = 16;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 32) {                                \
            constexpr int BLOCK_KV = 32;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 64) {                                \
            constexpr int BLOCK_KV = 64;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported block_kv size\n");    \
    }()

#define DISPATCH_FP8_REGULAR_BLOCK_KV(block_kv, BLOCK_KV, ...)      \
    [&]() {                                                         \
        if (block_kv == 16) {                                       \
            constexpr int BLOCK_KV = 16;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 32) {                                \
            constexpr int BLOCK_KV = 32;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 64) {                                \
            constexpr int BLOCK_KV = 64;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported block_kv size\n");    \
    }()

#define DISPATCH_FP8_TYPES(scalar_type, FP8_TYPE, ...)              \
    [&]() {                                                         \
        if (scalar_type == at::ScalarType::Float8_e4m3fn) {         \
            using FP8_TYPE = at::Float8_e4m3fn;                     \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (scalar_type == at::ScalarType::Float8_e5m2) {    \
            using FP8_TYPE = at::Float8_e5m2;                       \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported fp8 type\n");         \
    }()

int get_sms_info() {
    int device_id = 0;
    if (hipGetDevice(&device_id) != hipSuccess) {
        throw std::runtime_error("Failed to get current HIP device");
    }

    // The scheduler calls this for every metadata plan.  Device properties are
    // immutable for the lifetime of a worker, so do the HIP property query once
    // per device instead of paying it on every C1/C2/publish invocation.
    static std::mutex cache_mutex;
    static std::unordered_map<int, int> sms_cache;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto cached = sms_cache.find(device_id);
        if (cached != sms_cache.end()) {
            return cached->second;
        }
    }

    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, device_id) != hipSuccess) {
        throw std::runtime_error("Failed to get HIP device properties");
    }

    int num_cus = device_runtime->get_num_sms();
    int sms = 0;

    std::string arch(prop.gcnArchName);  

    if (arch.rfind("gfx936", 0) == 0 && num_cus == 80) {
        sms = 320;
    } 
    else if (arch.rfind("gfx938", 0) == 0 && num_cus == 64) {
        sms = 128;
    }
    else if (arch.rfind("gfx938", 0) == 0 && num_cus == 72) {
        sms = 144;
    }
    else if ((arch.rfind("gfx928", 0) == 0 || arch.rfind("gfx92a", 0) == 0) && num_cus == 120) {
        sms = 240;
    } else {
        std::cerr << "Unsupported device config: " << arch
                  << ", CU=" << num_cus << std::endl;
        throw std::runtime_error("Unsupported device configuration");
    }

    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        // Another worker thread may have filled the entry while this thread
        // queried the properties; both values are deterministic.
        sms_cache.emplace(device_id, sms);
    }
    return sms;
}

__global__ void paged_mqa_logits_metadata_segments(const int batch_size, const int split_kv,
                                                  const int* context_lens, uint64_t* segments) {
    const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < batch_size) {
        segments[row] = (uint64_t(context_lens[row]) + split_kv - 1) / split_kv;
    }
}

__global__ void paged_mqa_logits_metadata_boundaries(const int batch_size, const int num_sms,
                                                    const uint64_t* prefix_sum, int* schedule_metadata) {
    const int sm_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sm_idx > num_sms) return;
    const uint64_t total = prefix_sum[batch_size - 1];
    const uint64_t remainder = total % num_sms;
    const uint64_t boundary = uint64_t(sm_idx) * (total / num_sms) +
                             (uint64_t(sm_idx) < remainder ? uint64_t(sm_idx) : remainder);
    // upper_bound skips empty rows and maps exact row ends to the next live
    // row. In particular, boundary == total yields the (batch_size, 0) sentinel.
    int lo = 0, hi = batch_size;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (prefix_sum[mid] <= boundary) lo = mid + 1;
        else hi = mid;
    }
    const uint64_t previous = lo == 0 ? 0 : prefix_sum[lo - 1];
    // For nonnegative int32 lengths and split_kv >= 16, every row has at most
    // 2^27 splits. Q <= INT_MAX and the row-local split therefore fit int32,
    // while a uint64 prefix safely holds the total (< 2^58).
    schedule_metadata[sm_idx * 2] = lo;
    schedule_metadata[sm_idx * 2 + 1] = lo == batch_size ? 0 :
        static_cast<int>(boundary - previous);
}

torch::Tensor get_paged_mqa_logits_metadata(const torch::Tensor& context_lens, int block_kv, int num_sms) {
    TORCH_CHECK(context_lens.is_cuda() && context_lens.dim() == 1 &&
                context_lens.scalar_type() == torch::kInt32 && context_lens.is_contiguous(),
                "paged MQA metadata requires a contiguous GPU int32 vector");
    TORCH_CHECK(context_lens.numel() <= std::numeric_limits<int>::max(),
                "paged MQA metadata batch size exceeds int32 row indices");
    TORCH_CHECK(block_kv == 4 || block_kv == 8 || block_kv == 16 ||
                block_kv == 32 || block_kv == 64, "unsupported metadata block_kv size");
    const c10::DeviceGuard guard(context_lens.device());
    LIGHTOP_HOST_ASSERT(device_runtime->get_num_sms() == num_sms);
    const int batch_size = static_cast<int>(context_lens.numel());

    constexpr int num_math_warpgroups = 4;
    const int sms = get_sms_info();
    auto schedule_metadata = torch::empty({sms + 1, 2}, context_lens.options());
    const auto current_stream = at::cuda::getCurrentCUDAStream();
    const hipStream_t stream = current_stream;
    c10::cuda::CUDACachingAllocator::recordStream(context_lens.storage().data_ptr(), current_stream);
    if (batch_size == 0) {
        schedule_metadata.zero_();
        return schedule_metadata;
    }

    if (batch_size > 1024) {
        // Runtime-sized global prefixes remove the template/LDS batch limit.
        // Counts are uint64 throughout; the public plan still stores a row and
        // a row-local split in int32, rather than the potentially large total.
        const int64_t prefix_bytes = int64_t(batch_size) * sizeof(uint64_t);
        auto segments_storage = torch::empty({prefix_bytes}, context_lens.options().dtype(torch::kUInt8));
        auto prefix_storage = torch::empty({prefix_bytes}, context_lens.options().dtype(torch::kUInt8));
        auto* segments = reinterpret_cast<uint64_t*>(segments_storage.data_ptr<uint8_t>());
        auto* prefix = reinterpret_cast<uint64_t*>(prefix_storage.data_ptr<uint8_t>());
        size_t temporary_bytes = 0;
        auto status = hipcub::DeviceScan::InclusiveSum(
            nullptr, temporary_bytes, segments, prefix, batch_size, stream);
        TORCH_CHECK(status == hipSuccess, "paged MQA metadata scan sizing failed: ", hipGetErrorString(status));
        auto temporary = torch::empty(
            {static_cast<int64_t>(std::max<size_t>(temporary_bytes, 1))},
            context_lens.options().dtype(torch::kUInt8));
        constexpr int threads = 256;
        const dim3 segment_grid((int64_t(batch_size) + threads - 1) / threads);
        paged_mqa_logits_metadata_segments<<<segment_grid, threads, 0, stream>>>(
            batch_size, block_kv * num_math_warpgroups, context_lens.data_ptr<int32_t>(), segments);
        status = hipGetLastError();
        TORCH_CHECK(status == hipSuccess, "paged MQA metadata segment launch failed: ", hipGetErrorString(status));
        status = hipcub::DeviceScan::InclusiveSum(
            temporary.data_ptr<uint8_t>(), temporary_bytes, segments, prefix, batch_size, stream);
        TORCH_CHECK(status == hipSuccess, "paged MQA metadata scan failed: ", hipGetErrorString(status));
        const dim3 boundary_grid((sms + 1 + threads - 1) / threads);
        paged_mqa_logits_metadata_boundaries<<<boundary_grid, threads, 0, stream>>>(
            batch_size, sms, prefix, schedule_metadata.data_ptr<int32_t>());
        status = hipGetLastError();
        TORCH_CHECK(status == hipSuccess, "paged MQA metadata boundary launch failed: ", hipGetErrorString(status));
        // Scratch was allocated and used only on current_stream, so the Torch
        // allocator also preserves its lifetime during asynchronous execution
        // and graph capture. No host read of lengths or scan totals is needed.
        return schedule_metadata;
    }

    // Preserve the single-wave small-batch path. Its prefix is static LDS;
    // requesting dynamic LDS as well would reserve the same capacity twice.
    const int aligned_batch_size = align(batch_size, 64);
    dim3 grid = {1, 1, 1};
    dim3 block = {WARP_SIZE_GPU, 1, 1};

    DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
        constexpr int split_kv = BLOCK_KV * num_math_warpgroups;
        switch (sms) {
            case 128:  DISPATCH_SMS(128)  break;
            case 144:  DISPATCH_SMS(144)  break;
            case 320: DISPATCH_SMS(320) break;
            case 240: DISPATCH_SMS(240) break;
            default: LIGHTOP_HOST_UNREACHABLE("unsupported SMS value\n");
        }
    });
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "paged MQA metadata launch failed: ", hipGetErrorString(status));

    return schedule_metadata;
}

torch::Tensor paged_mqa_logits(const torch::Tensor& q,
                               const torch::Tensor& fused_kv_cache,
                               const torch::Tensor& weights,
                               const torch::Tensor& context_lens,
                               const torch::Tensor& block_table,
                               std::optional<torch::Tensor>& schedule_meta,
                               const int& max_context_len,
                               const bool& clean_logits,
                               const bool& is_prefill) {
    // Keep dense INT8 behind the established public API. This specialization
    // reads the same page-planar cache and reuses Q across two physical pages.
    // Use the native path on supported MMAC architectures. Keep legacy
    // dispatch for other architectures, layouts, next-N groups and head counts.
    if (!is_prefill && q.is_cuda() && q.dim() == 4 && q.scalar_type() == at::kChar &&
        q.size(1) == 1 && q.size(3) == 128 && q.size(0) <= 65535 &&
        (q.size(2) == 16 || q.size(2) == 32 || q.size(2) == 64) &&
        q.is_contiguous() && fused_kv_cache.dim() == 4 &&
        fused_kv_cache.scalar_type() == at::kChar &&
        fused_kv_cache.size(1) == 64 && fused_kv_cache.size(2) == 1 &&
        fused_kv_cache.size(3) == 132 && fused_kv_cache.is_contiguous() &&
        reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(fused_kv_cache.data_ptr()) % 16 == 0) {
        const auto& properties = *at::cuda::getDeviceProperties(q.get_device());
        if (supports_native_paged_int8(indexer_architecture(properties))) {
            return indexer_logits_paged_int8(
                q, fused_kv_cache, weights, context_lens, block_table,
                max_context_len, 64, std::nullopt, 8, clean_logits);
        }
    }
    if (is_prefill) {
        return paged_mqa_logits_prefill(q, fused_kv_cache, weights, context_lens, block_table,
                                        schedule_meta, max_context_len, clean_logits);
    }

    // Declare these variables explicitly to avoid mis-binding in kernel launch lambdas
    int batch_size, next_n, num_heads, head_dim;
    int num_kv_blocks, block_kv, num_heads_kv, head_dim_with_sf;
    bool use_meta = schedule_meta.has_value();

    std::tie(batch_size, next_n, num_heads, head_dim) = get_shape<4>(q);
    std::tie(num_kv_blocks, block_kv, num_heads_kv, head_dim_with_sf) = get_shape<4>(fused_kv_cache);
    const auto& [batch_size_] = get_shape<1>(context_lens);
    const auto& [batch_size_next_n, num_heads_] = get_shape<2>(weights);
    const auto& [batch_size__, max_block_len] = get_shape<2>(block_table);
    const auto& num_sms = device_runtime->get_num_sms();
    const auto& kv_cache_stride_bytes = fused_kv_cache.stride(0);
    const auto& block_table_stride = block_table.stride(0);

    if (use_meta) {
        unsigned int BW_SMS = get_sms_info();
        auto& schedule_meta_ = schedule_meta.value();
        const auto& [schedule_meta_size, meta_info_size] = get_shape<2>(schedule_meta_);
        LIGHTOP_HOST_ASSERT(schedule_meta_.is_contiguous());
        LIGHTOP_HOST_ASSERT(schedule_meta_size == BW_SMS + 1 and meta_info_size == 2);
        LIGHTOP_HOST_ASSERT(schedule_meta_.scalar_type() == torch::kInt32);
    }

    LIGHTOP_HOST_ASSERT(batch_size == batch_size_ and batch_size == batch_size__);
    LIGHTOP_HOST_ASSERT(batch_size_next_n == batch_size * next_n);
    LIGHTOP_HOST_ASSERT(num_heads == num_heads_ and num_heads_kv == 1);

    LIGHTOP_HOST_ASSERT(next_n >= 1 and next_n <= 5);
    LIGHTOP_HOST_ASSERT(block_kv == 4 or block_kv == 8 or block_kv == 16 or block_kv == 32 or block_kv == 64);

    LIGHTOP_HOST_ASSERT(q.is_contiguous());
    LIGHTOP_HOST_ASSERT(kv_cache_stride_bytes % sizeof(float) == 0);
    LIGHTOP_HOST_ASSERT(fused_kv_cache.stride(1) == head_dim_with_sf);
    LIGHTOP_HOST_ASSERT(fused_kv_cache.stride(2) == head_dim_with_sf);
    LIGHTOP_HOST_ASSERT(fused_kv_cache.stride(3) == 1);
    LIGHTOP_HOST_ASSERT(weights.is_contiguous());
    LIGHTOP_HOST_ASSERT(context_lens.is_contiguous());
    LIGHTOP_HOST_ASSERT(block_table.stride(1) == 1);

    LIGHTOP_HOST_ASSERT(weights.scalar_type() == torch::kFloat);
    LIGHTOP_HOST_ASSERT(context_lens.scalar_type() == torch::kInt32);
    LIGHTOP_HOST_ASSERT(block_table.scalar_type() == torch::kInt32);

    torch::Tensor kv_cache_scales;
    torch::Tensor kv_cache;
    const bool q_is_fp8 = q.scalar_type() == torch::kFloat8_e4m3fn || q.scalar_type() == torch::kFloat8_e5m2;
    const bool kv_is_fp8 = fused_kv_cache.scalar_type() == torch::kByte;
    const bool q_is_int8 = q.scalar_type() == torch::kInt8;
    const bool kv_is_int8 = fused_kv_cache.scalar_type() == torch::kInt8;
    const bool kv_is_quantized = kv_is_fp8 || kv_is_int8;
    const bool use_bf16_q_fp8_kv = kv_is_fp8 && q.scalar_type() == torch::kBFloat16;
    const bool fp8_native_fast = kv_is_fp8 && q_is_fp8 && block_kv >= 16;

    if (kv_is_quantized) {
        LIGHTOP_HOST_ASSERT(head_dim_with_sf == head_dim + static_cast<int>(sizeof(float)));
        LIGHTOP_HOST_ASSERT(kv_is_int8 ? q_is_int8 : (q_is_fp8 || q.scalar_type() == torch::kBFloat16));
        if (!fp8_native_fast) {
            const auto kv_dtype = kv_is_int8 ? torch::kInt8 : torch::kFloat8_e4m3fn;

            kv_cache = torch::from_blob(
                fused_kv_cache.data_ptr(),
                {num_kv_blocks, block_kv, head_dim},
                {kv_cache_stride_bytes, head_dim, 1},
                torch::TensorOptions().dtype(kv_dtype)
            );

            kv_cache_scales = torch::from_blob(
                reinterpret_cast<uint8_t*>(fused_kv_cache.data_ptr()) + block_kv * head_dim,
                {num_kv_blocks, block_kv},
                {kv_cache_stride_bytes / static_cast<int>(sizeof(float)), 1},
                torch::TensorOptions().dtype(torch::kFloat32)
            );
        }
    } else {
        LIGHTOP_HOST_ASSERT(!q_is_fp8 && !q_is_int8);
        LIGHTOP_HOST_ASSERT(fused_kv_cache.scalar_type() == torch::kFloat16 ||
                            fused_kv_cache.scalar_type() == torch::kBFloat16);
        kv_cache = torch::from_blob(
            fused_kv_cache.data_ptr(),
            {num_kv_blocks, block_kv, head_dim},
            {kv_cache_stride_bytes, head_dim, 1},
            torch::TensorOptions().dtype(torch::kFloat16)
        );
    }

    constexpr int num_math_warp_groups = 4;
    constexpr int mmac_row_tile = 16;
    constexpr int kTokensPerWarp = 64;
    constexpr int kTokensPerCta = kTokensPerWarp * num_math_warp_groups;

    const int aligned_max_context_len = block_kv < mmac_row_tile ?
        align(max_context_len, kTokensPerCta) : align(max_context_len, block_kv);

    // Allocate output
    torch::Tensor logits;
    if (clean_logits) {
        #if USE_CLEAN_LOGITS
        logits = torch::empty({batch_size * next_n, aligned_max_context_len}, q.options().dtype(torch::kFloat));
        #else
        constexpr float neg_inf = -std::numeric_limits<float>::infinity();
        logits = torch::full({batch_size * next_n, aligned_max_context_len}, neg_inf, q.options().dtype(torch::kFloat));
        #endif
    } else {
        logits = torch::empty({batch_size * next_n, aligned_max_context_len}, q.options().dtype(torch::kFloat));
    }
    if (aligned_max_context_len != max_context_len) {
        logits = logits.slice(-1, 0, max_context_len);
    }

    // Calculate shared memory size
    constexpr int num_q_stages = 1, num_kv_stages = 1;

    constexpr int smem_q_size_per_stage = 0;
    constexpr int aligned_smem_weight_size_per_stage = 0;
    constexpr int smem_q_pipe_size = num_q_stages * (smem_q_size_per_stage + aligned_smem_weight_size_per_stage);

    // for fp8: prefetch_seq_kv_stage = 2, k_tile = 64;
    // for fp16: prefetch_seq_kv_stage = 1, k_tile = 32;
    // smem_per_warp = prefetch_seq_kv_stage * head_dim * seq_kv_tile(16) * sizeof(T) = 32 * head_dim
    const int smem_kv_pipe_size = num_kv_stages * num_math_warp_groups * 32 * head_dim;
    const int smem_q_cache_size = num_heads * head_dim * static_cast<int>(q.element_size());
    // The BF16/FP16 kernels reuse the Q cache for weights when a full four-wave H64 Q tile fills LDS. Quantized-Q
    // kernels retain Q, weights, and scales together until all three have been consumed.
    const bool weights_reuse_q_cache = !q_is_fp8 && !q_is_int8 && num_heads >= mmac_row_tile * num_math_warp_groups;
    const int smem_weight_cache_size =
        weights_reuse_q_cache ? 0 : num_heads * static_cast<int>(sizeof(float));
    const int smem_scale_cache_size =
        (q_is_fp8 || q_is_int8) ? num_math_warp_groups * 64 * static_cast<int>(sizeof(float)) : 0;
    const int smem_cache_size = smem_q_cache_size + smem_weight_cache_size + smem_scale_cache_size;

    const int smem_size = smem_q_pipe_size +
        (block_kv < 16 ? (smem_kv_pipe_size > smem_cache_size ? smem_kv_pipe_size : smem_cache_size)
                       : smem_kv_pipe_size);
    // The regular native-FP8 kernel reuses the first 8 KiB for Q, metadata, scales, and wave-private KV tiles. Its
    // 1 KiB result scratch starts at offset 8 KiB, so no LDS above 9 KiB is addressable by this kernel.
    constexpr int fp8_regular_tile_smem_size = num_math_warp_groups * mmac_row_tile * 128 * sizeof(uint8_t);
    constexpr int fp8_regular_result_smem_size = kTokensPerCta * static_cast<int>(sizeof(float));
    constexpr int fp8_regular_smem_size = fp8_regular_tile_smem_size + fp8_regular_result_smem_size;
    const int max_chunk_size = ceil_div(max_context_len, kTokensPerCta);

    // Dispatch implementation
    dim3 grid = {(uint32_t)max_chunk_size, (uint32_t)batch_size, 1};
    const dim3 multi_next_grid = {(uint32_t)max_chunk_size, (uint32_t)batch_size, 1};
    const auto make_multi_next_legacy_grid = [&](int dispatched_next_n) {
        return dim3{(uint32_t)(max_chunk_size * dispatched_next_n), (uint32_t)batch_size, 1};
    };
    dim3 block = {(uint32_t)(num_math_warp_groups * WARP_SIZE_GPU), 1, 1};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (!kv_is_quantized) {
        AT_DISPATCH_FLOATING_TYPES_AND2(
                at::ScalarType::Half,
                at::ScalarType::BFloat16,
                q.scalar_type(),
                "paged_mqa_float16",
                ([&] {
                    DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
                        DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, [&] {
                            const dim3 legacy_grid = make_multi_next_legacy_grid(NEXT_N);
                            DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                                constexpr bool kPageMajor = BLOCK_KV >= 16;
                                constexpr bool kSmallHead = NUM_HEADS <= 16;
                                constexpr bool kUseRegKv =
                                    kPageMajor && kSmallHead && (NEXT_N == 3 || NEXT_N == 4);
                                constexpr bool kUseLdsKv =
                                    kPageMajor && NEXT_N >= 2 && (NEXT_N <= 3 || kSmallHead);
                                // The one-CTA multi-next launch regresses stably for
                                // N2/H64, so this new optimization keeps that shape
                                // on the pre-existing legacy path.
                                constexpr bool kN2WideHeadNeedsLegacy =
                                    NEXT_N == 2 && NUM_HEADS == 64;
                                constexpr bool kUseLdsKvMultiNext =
                                    kUseLdsKv && !kN2WideHeadNeedsLegacy;

                                if constexpr (kUseRegKv) {
                                    dim3 multi_next_block = {(uint32_t)(4 * WARP_SIZE_GPU), 1, 1};
                                    paged_mqa_logits_multi_next_reg_qw<
                                        scalar_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV, true>
                                        <<<multi_next_grid, multi_next_block, 0, stream>>>(
                                            reinterpret_cast<scalar_t*>(q.data_ptr()),
                                            reinterpret_cast<scalar_t*>(kv_cache.data_ptr()),
                                            weights.data_ptr<float>(), batch_size,
                                            num_kv_blocks, kv_cache_stride_bytes, aligned_max_context_len,
                                            block_table_stride, context_lens.data_ptr<int32_t>(),
                                            logits.data_ptr<float>(),
                                            block_table.data_ptr<int32_t>(),
                                            use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                                } else if constexpr (kUseLdsKvMultiNext) {
                                    dim3 multi_next_block = {(uint32_t)(4 * WARP_SIZE_GPU), 1, 1};
                                    constexpr int multi_next_smem_size = 4 * 16 * 128 * sizeof(scalar_t);
                                    paged_mqa_logits_multi_next_reg_qw<
                                        scalar_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV>
                                        <<<multi_next_grid, multi_next_block, multi_next_smem_size, stream>>>(
                                            reinterpret_cast<scalar_t*>(q.data_ptr()),
                                            reinterpret_cast<scalar_t*>(kv_cache.data_ptr()),
                                            weights.data_ptr<float>(), batch_size,
                                            num_kv_blocks, kv_cache_stride_bytes, aligned_max_context_len,
                                            block_table_stride, context_lens.data_ptr<int32_t>(),
                                            logits.data_ptr<float>(),
                                            block_table.data_ptr<int32_t>(),
                                            use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                                } else if constexpr (BLOCK_KV < 16) {
                                    paged_mqa_logits_small_block<
                                        scalar_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV,
                                        kTokensPerWarp, num_math_warp_groups><<<legacy_grid, block, smem_size, stream>>>(
                                        reinterpret_cast<scalar_t*>(q.data_ptr()),
                                        reinterpret_cast<scalar_t*>(kv_cache.data_ptr()),
                                        weights.data_ptr<float>(), batch_size,
                                        num_kv_blocks, kv_cache_stride_bytes, aligned_max_context_len,
                                        block_table_stride, context_lens.data_ptr<int32_t>(),
                                        logits.data_ptr<float>(),
                                        block_table.data_ptr<int32_t>(),
                                        use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                                } else {
                                    constexpr int split_kv = BLOCK_KV * 4;
                                    paged_mqa_logits<
                                        scalar_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV, split_kv,
                                        num_math_warp_groups, kTokensPerWarp><<<legacy_grid, block, smem_size, stream>>>(
                                        reinterpret_cast<scalar_t*>(q.data_ptr()),
                                        reinterpret_cast<scalar_t*>(kv_cache.data_ptr()),
                                        weights.data_ptr<float>(), batch_size,
                                        num_kv_blocks, kv_cache_stride_bytes, aligned_max_context_len,
                                        block_table_stride, context_lens.data_ptr<int32_t>(),
                                        logits.data_ptr<float>(),
                                        block_table.data_ptr<int32_t>(),
                                        use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                                }
                            });
                        });
                    });
                })
        );
    } else if (use_bf16_q_fp8_kv) {
        const int bf16_fp8_num_kv_stages = num_heads == 64 ? 2 : 1;
        const int bf16_fp8_raw_kv_smem_size = bf16_fp8_num_kv_stages * num_math_warp_groups * mmac_row_tile * head_dim;
        const int bf16_fp8_q_smem_size = num_heads * head_dim * static_cast<int>(sizeof(at::BFloat16));
        const int bf16_fp8_cache_smem_size = num_heads >= mmac_row_tile * num_math_warp_groups
                                                 ? bf16_fp8_q_smem_size
                                                 : bf16_fp8_q_smem_size + smem_weight_cache_size;
        const int bf16_fp8_smem_size =
            bf16_fp8_raw_kv_smem_size > bf16_fp8_cache_smem_size ? bf16_fp8_raw_kv_smem_size : bf16_fp8_cache_smem_size;

        DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
            DISPATCH_NEXT_N(next_n, NEXT_N, [&] {
                DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                    if constexpr (BLOCK_KV < 16) {
                        paged_mqa_logits_bf16_fp8_kv_small_block<NEXT_N, NUM_HEADS, BLOCK_KV,
                                                                 kTokensPerWarp, num_math_warp_groups>
                            <<<grid, block, bf16_fp8_smem_size, stream>>>(
                                reinterpret_cast<at::BFloat16*>(q.data_ptr()),
                                reinterpret_cast<uint8_t*>(kv_cache.data_ptr()), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), kv_cache_stride_bytes, aligned_max_context_len,
                                block_table_stride, context_lens.data_ptr<int32_t>(), logits.data_ptr<float>(),
                                block_table.data_ptr<int32_t>());
                    } else {
                        paged_mqa_logits_bf16_fp8_kv<NEXT_N, NUM_HEADS, BLOCK_KV, num_math_warp_groups,
                                                     kTokensPerWarp>
                            <<<grid, block, bf16_fp8_smem_size, stream>>>(
                                reinterpret_cast<at::BFloat16*>(q.data_ptr()),
                                reinterpret_cast<uint8_t*>(kv_cache.data_ptr()), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), kv_cache_stride_bytes, aligned_max_context_len,
                                block_table_stride, context_lens.data_ptr<int32_t>(), logits.data_ptr<float>(),
                                block_table.data_ptr<int32_t>());
                    }
                });
            });
        });
    } else if (kv_is_int8) {
        DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
            DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, [&] {
                const dim3 legacy_grid = make_multi_next_legacy_grid(NEXT_N);
                DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                    // N1 remains on the unchanged legacy kernel.  Page-major H8/H16
                    // multi-next cases use Register-QW: it loads every KV tile once
                    // and reuses it for every next query without LDS Q/weight reads.
                    // B4/B8 and H32/H64 retain their established kernels.
                    constexpr bool kUseRegisterQwMultiNextKernel =
                        NEXT_N >= 2 && BLOCK_KV >= 16 && NUM_HEADS <= 16;
                    if constexpr (kUseRegisterQwMultiNextKernel) {
                        dim3 multi_next_block = {(uint32_t)(4 * WARP_SIZE_GPU), 1, 1};
                        paged_mqa_logits_int8_multi_next_reg_qw<int8_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV>
                            <<<multi_next_grid, multi_next_block, 0, stream>>>(
                                q.data_ptr<int8_t>(), kv_cache.data_ptr<int8_t>(), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                                logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), nullptr);
                    } else if constexpr (BLOCK_KV < 16) {
                        paged_mqa_logits_int8_small_block<
                            int8_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV, kTokensPerWarp, num_math_warp_groups>
                            <<<legacy_grid, block, smem_size, stream>>>(
                                q.data_ptr<int8_t>(), kv_cache.data_ptr<int8_t>(), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                                logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), nullptr);
                    } else {
                        constexpr int split_kv = BLOCK_KV * num_math_warp_groups;
                        paged_mqa_logits_int8<
                            int8_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV, split_kv, num_math_warp_groups, kTokensPerWarp>
                            <<<legacy_grid, block, smem_size, stream>>>(
                                q.data_ptr<int8_t>(), kv_cache.data_ptr<int8_t>(), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                                logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), nullptr);
                    }
                });
            });
        });
    } else {
        const uint8_t* fp8_kv_ptr = reinterpret_cast<const uint8_t*>(fused_kv_cache.data_ptr());
        const float* fp8_kv_scales_ptr = reinterpret_cast<const float*>(fp8_kv_ptr + block_kv * head_dim);
        const int fp8_persistent_cus =
            (block_kv >= 16 && batch_size > 0 && max_chunk_size > 0)
                ? get_gfx938_fp8_persistent_cus(q.get_device())
                : 0;
        if (fp8_persistent_cus > 0 && block_kv >= 16) {
            DISPATCH_FP8_TYPES(q.scalar_type(), FP8_TYPE, [&] {
                DISPATCH_FP8_REGULAR_BLOCK_KV(block_kv, BLOCK_KV, [&] {
                    DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                        auto dispatch_n = [&](auto is_n1_tag) {
                            constexpr bool kIsNextN1 = decltype(is_n1_tag)::value;
                            if (use_meta && !clean_logits && BLOCK_KV == 64) {
                                if constexpr (BLOCK_KV == 64) {
                                    constexpr int kSchedSmem = 4 * 16 * 128;  // 8 KiB
                                    const int num_sched_sms = static_cast<int>(schedule_meta.value().size(0)) - 1;
                                    auto launch_sched = [&](auto g_tag) {
                                        constexpr int kG = decltype(g_tag)::value;
                                        constexpr int kSubSplits =
                                            (kG == 1) ? 4 : ((kG == 2) ? 6 : 5);
                                        const int groups_z = kIsNextN1 ? 1 : ceil_div(next_n, kG);
                                        const dim3 sched_grid = {
                                            static_cast<uint32_t>(std::max<int>(1, num_sched_sms)),
                                            static_cast<uint32_t>(kSubSplits),
                                            static_cast<uint32_t>(groups_z)};
                                        paged_mqa_logits_fp8_schedule_meta<FP8_TYPE, kIsNextN1, NUM_HEADS, 128, kG>
                                            <<<sched_grid, block, kSchedSmem, stream>>>(
                                            reinterpret_cast<const FP8_TYPE*>(q.data_ptr()),
                                            fp8_kv_ptr,
                                            fp8_kv_scales_ptr,
                                            weights.data_ptr<float>(),
                                            batch_size,
                                            next_n,
                                            max_block_len,
                                            kv_cache_stride_bytes,
                                            aligned_max_context_len,
                                            block_table_stride,
                                            context_lens.data_ptr<int32_t>(),
                                            logits.data_ptr<float>(),
                                            block_table.data_ptr<int32_t>(),
                                            schedule_meta.value().data_ptr<int32_t>());
                                    };
                                    if constexpr (kIsNextN1 || NUM_HEADS == 64) {
                                        launch_sched(std::integral_constant<int, 1>{});
                                    } else if (next_n == 2 || next_n == 4) {
                                        launch_sched(std::integral_constant<int, 2>{});
                                    } else {
                                        launch_sched(std::integral_constant<int, 3>{});
                                    }
                                }
                            } else {
                                const int total_rows = batch_size * (kIsNextN1 ? 1 : next_n);
                                auto dispatch_group = [&](auto clean_tag) {
                                    constexpr bool kClean = decltype(clean_tag)::value;
                                    if constexpr (NUM_HEADS == 64) {
                                        launch_fp8_persistent_grouped_impl<FP8_TYPE, kIsNextN1, NUM_HEADS, BLOCK_KV, 1, kClean>(
                                            q, fp8_kv_ptr, fp8_kv_scales_ptr, weights, context_lens, block_table,
                                            logits, batch_size, next_n, max_block_len, max_chunk_size,
                                            aligned_max_context_len, kv_cache_stride_bytes, block_table_stride,
                                            fp8_persistent_cus, block, stream);
                                    } else {
                                        if constexpr (kIsNextN1 && !kClean) {
                                            if (static_cast<int64_t>(total_rows) * static_cast<int64_t>(max_chunk_size) <=
                                                static_cast<int64_t>(8 * fp8_persistent_cus)) {
                                                // Single-Wave Full-Materialization: entire upper-bound workload fits in <=1 wave of 8-wave/SIMD G=1 2D.
                                                const dim3 sw_grid = {
                                                    static_cast<uint32_t>(total_rows),
                                                    static_cast<uint32_t>(max_chunk_size),
                                                    1u};
                                                paged_mqa_logits_fp8_persistent_grouped<FP8_TYPE, true, NUM_HEADS, 128, BLOCK_KV, 1, false, false>
                                                    <<<sw_grid, block, 4 * 16 * 128, stream>>>(
                                                    reinterpret_cast<const FP8_TYPE*>(q.data_ptr()),
                                                    fp8_kv_ptr,
                                                    fp8_kv_scales_ptr,
                                                    weights.data_ptr<float>(),
                                                    batch_size,
                                                    next_n,
                                                    max_block_len,
                                                    kv_cache_stride_bytes,
                                                    aligned_max_context_len,
                                                    block_table_stride,
                                                    context_lens.data_ptr<int32_t>(),
                                                    logits.data_ptr<float>(),
                                                    block_table.data_ptr<int32_t>(),
                                                    0u,
                                                    0u);
                                                return;
                                            }
                                        }
                                        if (total_rows == 1 || (kClean && kIsNextN1)) {
                                            launch_fp8_persistent_grouped_impl<FP8_TYPE, kIsNextN1, NUM_HEADS, BLOCK_KV, 1, kClean>(
                                                q, fp8_kv_ptr, fp8_kv_scales_ptr, weights, context_lens, block_table,
                                                logits, batch_size, next_n, max_block_len, max_chunk_size,
                                                aligned_max_context_len, kv_cache_stride_bytes, block_table_stride,
                                                fp8_persistent_cus, block, stream);
                                        } else if (next_n == 2 || next_n == 4 || total_rows == 2 || total_rows == 4) {
                                            launch_fp8_persistent_grouped_impl<FP8_TYPE, kIsNextN1, NUM_HEADS, BLOCK_KV, 2, kClean>(
                                                q, fp8_kv_ptr, fp8_kv_scales_ptr, weights, context_lens, block_table,
                                                logits, batch_size, next_n, max_block_len, max_chunk_size,
                                                aligned_max_context_len, kv_cache_stride_bytes, block_table_stride,
                                                fp8_persistent_cus, block, stream);
                                        } else {
                                            launch_fp8_persistent_grouped_impl<FP8_TYPE, kIsNextN1, NUM_HEADS, BLOCK_KV, 3, kClean>(
                                                q, fp8_kv_ptr, fp8_kv_scales_ptr, weights, context_lens, block_table,
                                                logits, batch_size, next_n, max_block_len, max_chunk_size,
                                                aligned_max_context_len, kv_cache_stride_bytes, block_table_stride,
                                                fp8_persistent_cus, block, stream);
                                        }
                                    }
                                };
                                if (clean_logits) {
                                    dispatch_group(std::true_type{});
                                } else {
                                    dispatch_group(std::false_type{});
                                }
                            }
                        };
                        if (next_n == 1) {
                            dispatch_n(std::true_type{});
                        } else {
                            dispatch_n(std::false_type{});
                        }
                    });
                });
            });
        } else {
            DISPATCH_FP8_TYPES(q.scalar_type(), FP8_TYPE, [&] {
                DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
                    DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, [&] {
                        const dim3 legacy_grid = make_multi_next_legacy_grid(NEXT_N);
                        DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                            if constexpr (BLOCK_KV < 16) {
                                paged_mqa_logits_fp8_small_block<
                                    FP8_TYPE, NEXT_N, NUM_HEADS, 128, BLOCK_KV,
                                    kTokensPerWarp, num_math_warp_groups><<<legacy_grid, block, smem_size, stream>>>(
                                    reinterpret_cast<FP8_TYPE*>(q.data_ptr()),
                                    reinterpret_cast<const FP8_TYPE*>(fp8_kv_ptr),
                                    fp8_kv_scales_ptr, weights.data_ptr<float>(),
                                    batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                    aligned_max_context_len, block_table_stride,
                                    context_lens.data_ptr<int32_t>(), logits.data_ptr<float>(),
                                    block_table.data_ptr<int32_t>(),
                                    use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                            } else {
                                constexpr int split_kv = BLOCK_KV * 4;
                                paged_mqa_logits_fp8<
                                    FP8_TYPE, NEXT_N, NUM_HEADS, 128, BLOCK_KV, split_kv,
                                    num_math_warp_groups, kTokensPerWarp>
                                    <<<legacy_grid, block, fp8_regular_smem_size, stream>>>(
                                    reinterpret_cast<FP8_TYPE*>(q.data_ptr()),
                                    reinterpret_cast<const FP8_TYPE*>(fp8_kv_ptr),
                                    fp8_kv_scales_ptr, weights.data_ptr<float>(),
                                    batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                    aligned_max_context_len, block_table_stride,
                                    context_lens.data_ptr<int32_t>(), logits.data_ptr<float>(),
                                    block_table.data_ptr<int32_t>(),
                                    use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                            }
                        });
                    });
                });
            });
        }
    }

    hipError_t result = hipGetLastError();
    if (result != hipSuccess) {
        printf("launch compute logits kernel error: %d\n", (int)result);
    }

    return logits;
}

}
}

namespace lightop {
namespace deep_gemm {
namespace {

// The MMAC and subgroup layout below require gfx936 wave64. Cache the
// hardware check per host thread/device, including when called via lightop.op.
void require_paged_index_device(int device) {
    static thread_local int checked = -1;
    if (device != checked) {
        hipDeviceProp_t prop{};
        TORCH_CHECK(hipGetDeviceProperties(&prop, device) == hipSuccess, "cannot read paged index device");
        const std::string_view name(prop.gcnArchName);
        TORCH_CHECK(name.substr(0, name.find(':')) == "gfx936" && prop.warpSize == 64,
                    "native paged INT8 index requires gfx936 wave64");
        checked = device;
    }
}

__device__ __forceinline__ int64_t load_index(const void* base, bool wide, int64_t offset) {
    return wide ? static_cast<const int64_t*>(base)[offset] : static_cast<const int32_t*>(base)[offset];
}

// LightOp's paged INT8 MMAC maps one wave to 16 physical keys and 16 heads.
// H32 uses the same mapping twice, gathering rows from its ratio-4 token
// table and reading K and scale through separate (possibly interleaved) views.
template<typename TableIndex, int QueriesPerWave, bool Aligned = false>
__global__ void request_paged_mqa_logits_int8_kernel(
        const int8_t* __restrict__ q, const int8_t* __restrict__ keys, const float* __restrict__ scales,
        const float* __restrict__ weights, const void* positions, bool wide_pos, const void* requests,
        bool wide_req, const bool* __restrict__ valid, const TableIndex* __restrict__ table,
        int64_t num_requests, int64_t table_stride, int64_t slots, int64_t key_stride, int64_t scale_stride,
        int width, int batch, float* __restrict__ scores, int32_t* __restrict__ lengths) {
    const int first_row = (blockIdx.z * gridDim.y + blockIdx.y) * QueriesPerWave;
    if (first_row >= batch) return;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int token = lane % 16, part = lane / 16;
    constexpr int kKeysPerBlock = Aligned ? 16 : 64;
    const int first = blockIdx.x * kKeysPerBlock + wave * 16;
    const int col = first + token;
    const int64_t last = int64_t(width) * 4 - 1;
    int length[QueriesPerWave] = {};
    int64_t request[QueriesPerWave];
    int64_t slot[QueriesPerWave];
    bool any_active = false;
#pragma unroll
    for (int query = 0; query < QueriesPerWave; ++query) {
        const int row = first_row + query;
        request[query] = -1;
        slot[query] = -1;
        if (row >= batch) continue;
        const int64_t req = load_index(requests, wide_req, row);
        const int64_t pos = load_index(positions, wide_pos, row);
        request[query] = req;
        length[query] = valid[row] && req >= 0 && req < num_requests && pos >= 0
            ? static_cast<int>(((pos < last ? pos : last) + 1) / 4) : 0;
        if (blockIdx.x == 0 && threadIdx.x == 0) lengths[row] = length[query];
        any_active |= first < length[query];
        if (col >= length[query]) continue;
        // A shorter first row cannot supply a slot for later visible columns.
        if (query > 0 && req == request[0] && col < length[0]) {
            slot[query] = slot[0];
        } else {
            const int64_t raw = table[req * table_stride + int64_t(col) * 4 + 3];
            const int64_t physical = raw >= 0 ? raw / 4 : -1;
            slot[query] = physical >= 0 && physical < slots ? physical : -1;
        }
    }
    // The selector masks by length, so there is no need to write the suffix.
    if (!any_active) return;

    int32x4_t dots[QueriesPerWave][2] = {};
#pragma unroll
    for (int stage = 0; stage < 2; ++stage) {
        const int segment = stage * 64 + part * 16;
        i8x16_t first_key = {};
        if (slot[0] >= 0) {
            const auto* row = keys + slot[0] * key_stride + segment;
            if constexpr (Aligned)
                __builtin_memcpy(&first_key, __builtin_assume_aligned(row, 4), sizeof(first_key));
            else
                __builtin_memcpy(&first_key, row, sizeof(first_key));
        }
#pragma unroll
        for (int query = 0; query < QueriesPerWave; ++query) {
            if (first >= length[query]) continue;
            i8x16_t key = first_key;
            if (query > 0 && slot[query] != slot[0]) {
                key = {};
                if (slot[query] >= 0)
                    __builtin_memcpy(&key, keys + slot[query] * key_stride + segment, sizeof(key));
            }
            const int64_t row_offset = int64_t(first_row + query) * 4096;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                i8x16_t operand;
                const auto* qtile = q + row_offset + (half * 16 + token) * 128 + segment;
                if constexpr (Aligned)
                    __builtin_memcpy(&operand, __builtin_assume_aligned(qtile, 16), sizeof(operand));
                else
                    __builtin_memcpy(&operand, qtile, sizeof(operand));
                builtin_i8_mmac(key.front, operand.front, dots[query][half]);
                builtin_i8_mmac(key.rear, operand.rear, dots[query][half]);
            }
        }
    }
    // The ordinary paged epilogue reduces four partial sums. The ratio-4 path shares the
    // head-by-head FP32 FMA order with prefill, including at Top256 ties.
#pragma unroll
    for (int query = 0; query < QueriesPerWave; ++query) {
        if (first >= length[query]) continue;
        const int row = first_row + query;
        float sum = 0.f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int item = 0; item < 4; ++item) {
#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    int dot = __shfl(dots[query][half][item], group * 16 + token, 64);
                    float w = weights[row * 32 + half * 16 + item * 4 + group];
                    sum = fmaf(fmaxf(static_cast<float>(dot), 0.f), w, sum);
                }
            }
        }
        if (part == 0 && col < length[query]) {
            scores[int64_t(row) * width + col] =
                slot[query] >= 0 ? sum * scales[slot[query] * scale_stride] : -INFINITY;
        }
    }
}

// The selector already sorts logical IDs. Compact holes in that order, with
// the padding on the left as in the prefill Top256 contract.
__global__ void paged_filter_top256_kernel(
        const int64_t* ids, const float* scores, const int32_t* lengths, int width, int64_t* output) {
    int row=blockIdx.x, lane=threadIdx.x;
    bool keep[4];
    int64_t ids_local[4];
    uint64_t masks[4];
    int count=0;
#pragma unroll
    for(int i=0;i<4;++i) {
        int64_t id=ids[int64_t(row)*256+i*64+lane];
        ids_local[i]=id;
        keep[i]=id>=0 && id<lengths[row] && id<width && scores[int64_t(row)*width+id]!=-INFINITY;
        masks[i]=__ballot(keep[i]);
        count+=__popcll(masks[i]);
    }
    int dest=256-count;
#pragma unroll
    for(int i=0;i<4;++i) {
        const int j=i*64+lane;
        if(j<256-count) output[int64_t(row)*256+j]=-1;
        if(keep[i]) {
            int prefix=__popcll(masks[i]&((uint64_t(1)<<lane)-1));
            output[int64_t(row)*256+dest+prefix]=ids_local[i];
        }
        dest+=__popcll(masks[i]);
    }
}

template<typename T>
__global__ void exact_rms_squares_kernel(const T* x, float* squares, int64_t n) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) {float v=static_cast<float>(x[i]); squares[i]=v*v;}
}

template<typename T>
__global__ void exact_rms_output_kernel(const T* x, const float* mean, T* out,
                                            int cols, int64_t n, float eps) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) {
        float inverse=static_cast<float>(1.0/sqrt(static_cast<double>(mean[i/cols]+eps)));
        out[i]=static_cast<T>(static_cast<float>(x[i])*inverse);
    }
}

} // namespace

torch::Tensor filter_paged_top256(const torch::Tensor& ids, const torch::Tensor& scores,
                                   const torch::Tensor& lengths) {
    TORCH_CHECK(ids.is_cuda() && ids.dim()==2 && ids.size(1)==256 && ids.is_contiguous() &&
                ids.scalar_type()==at::kLong && scores.device()==ids.device() &&
                scores.dim()==2 && scores.size(0)==ids.size(0) && scores.is_contiguous() &&
                scores.scalar_type()==at::kFloat && lengths.device()==ids.device() &&
                lengths.dim()==1 && lengths.size(0)==ids.size(0) && lengths.is_contiguous() &&
                lengths.scalar_type()==at::kInt, "invalid paged Top256 inputs");
    const c10::DeviceGuard guard(ids.device());
    require_paged_index_device(ids.get_device());
    auto output=torch::empty_like(ids);
    if (ids.size(0)) paged_filter_top256_kernel<<<ids.size(0),64,0,at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int64_t>(),scores.data_ptr<float>(),lengths.data_ptr<int32_t>(),
        scores.size(1),output.data_ptr<int64_t>());
    TORCH_CHECK(hipGetLastError()==hipSuccess,"paged Top256 filter launch failed");
    return output;
}

torch::Tensor exact_rms_norm(const torch::Tensor& x, double eps) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.is_contiguous() && x.size(1)>0 &&
                (x.scalar_type()==at::kFloat || x.scalar_type()==at::kBFloat16), "invalid exact RMS input");
    const c10::DeviceGuard guard(x.device());
    require_paged_index_device(x.get_device());
    auto out=torch::empty_like(x);
    if (!x.numel()) return out;
    auto squares=torch::empty(x.sizes(),x.options().dtype(at::kFloat));
    auto stream=at::cuda::getCurrentCUDAStream();
    const auto grid=(x.numel()+255)/256;
    auto apply=[&](auto ptr) {
        exact_rms_squares_kernel<<<grid,256,0,stream>>>(ptr,squares.data_ptr<float>(),x.numel());
        auto means=squares.mean(-1,true);
        using value_type=std::remove_pointer_t<decltype(ptr)>;
        exact_rms_output_kernel<<<grid,256,0,stream>>>(ptr,means.data_ptr<float>(),out.data_ptr<value_type>(),
                                                          x.size(1),x.numel(),static_cast<float>(eps));
    };
    if(x.scalar_type()==at::kFloat) apply(x.data_ptr<float>()); else apply(x.data_ptr<at::BFloat16>());
    TORCH_CHECK(hipGetLastError()==hipSuccess,"exact RMS launch failed");
    return out;
}

namespace {
__device__ __forceinline__ float paged_persistent_score(
        const i8x16_t (&key)[2], const i8x16_t (&query)[2][2],
        const float* weights, int token) {
    int32x4_t dot[2] = {};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            builtin_i8_mmac(key[s].front, query[s][h].front, dot[h]);
            builtin_i8_mmac(key[s].rear, query[s][h].rear, dot[h]);
        }
    }
    float sum = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int d = __shfl(dot[h][i], g * 16 + token, 64);
                sum = fmaf(fmaxf(float(d), 0.f), weights[h * 16 + i * 4 + g], sum);
            }
        }
    }
    return sum;
}

template <int V, class Id>
__global__ void request_paged_mqa_logits_int8_persistent_kernel(
        const int8_t* __restrict__ q, const int8_t* __restrict__ keys,
        const float* __restrict__ scales, const float* __restrict__ weights,
        const void* pos, bool pos64, const void* req, bool req64, const bool* valid,
        const Id* table, int64_t nreq, int64_t pitch, int64_t slots, int64_t ks, int64_t ss,
        int width, float* scores, int* lengths) {
    const int row = blockIdx.y * V;
    const int lane = threadIdx.x & 63, token = lane & 15, part = lane >> 4;
    const int begin = blockIdx.x * 64 + (threadIdx.x >> 6) * 16;
    int length[V], limit = 0;
    int64_t request[V], common = -1;
    bool share = true;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int64_t r = load_index(req, req64, row + i), p = load_index(pos, pos64, row + i);
        const int64_t last = int64_t(width) * 4 - 1;
        const int n = valid[row + i] && r >= 0 && r < nreq && p >= 0
            ? int(((p < last ? p : last) + 1) / 4) : 0;
        if (!blockIdx.x && !threadIdx.x) lengths[row + i] = n;
        length[i] = n;
        request[i] = r;
        if (n) {
            if (common < 0) common = r;
            share &= (r == common);
            limit = n > limit ? n : limit;
        }
    }
    if (begin >= limit) return;
    i8x16_t query[V][2][2];
#pragma unroll
    for (int i = 0; i < V; ++i) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int off = (h * 16 + token) * 128 + s * 64 + part * 16;
                __builtin_memcpy(&query[i][s][h], q + int64_t(row + i) * 4096 + off, 16);
            }
        }
    }
    // Nonlinear groups can appear in padded graphs. Keep all request decisions
    // on device and handle such groups one row at a time, without aliasing K.
    for (int pass = 0; pass < (share ? 1 : V); ++pass) {
        const int end = share ? limit : length[pass];
        const int64_t r = share ? common : request[pass];
        for (int first = begin; first < end; first += gridDim.x * 64) {
            const int col = first + token;
            const int64_t raw = col < end ? table[r * pitch + int64_t(col) * 4 + 3] : -1;
            const int64_t slot = raw >= 0 ? raw / 4 : -1;
            const bool keep = slot >= 0 && slot < slots;
            i8x16_t key[2] = {};
            if (keep) {
                const auto* k = keys + slot * ks + part * 16;
                __builtin_memcpy(key, k, 16);
                __builtin_memcpy(key + 1, k + 64, 16);
            }
            const float scale = keep ? scales[slot * ss] : 0.f;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (!share && i != pass) continue;
                float sum = paged_persistent_score(key, query[i], weights + (row + i) * 32, token);
                if (!part && col < length[i])
                    scores[int64_t(row + i) * width + col] = keep ? sum * scale : -INFINITY;
            }
        }
    }
}
}  // namespace

std::vector<torch::Tensor> request_paged_mqa_logits_int8(
        const torch::Tensor& q, const torch::Tensor& keys, const torch::Tensor& scales,
        const torch::Tensor& weights, const torch::Tensor& positions, const torch::Tensor& requests,
        const torch::Tensor& valid, const torch::Tensor& table, int64_t width,
        int64_t persistent_group_size, int64_t persistent_blocks) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type()==at::kChar && q.dim()==3 && q.size(1)==32 &&
                q.size(2)==128 && q.is_contiguous(), "expected contiguous INT8 queries [B,32,128]");
    const int64_t batch=q.size(0);
    TORCH_CHECK(batch>0 && batch<=std::numeric_limits<int32_t>::max()/256 && width>0 && width<=std::numeric_limits<int32_t>::max()/4,
                "unsupported paged index batch or width");
    for (const auto* v : {&keys,&scales,&weights,&positions,&requests,&valid,&table})
        TORCH_CHECK(v->device()==q.device(), "paged MQA operands must share one GPU");
    TORCH_CHECK(keys.scalar_type()==at::kChar && keys.dim()==2 && keys.size(1)==128 &&
                keys.stride(1)==1 && keys.stride(0)>=128 && scales.scalar_type()==at::kFloat &&
                scales.dim()==1 && scales.size(0)==keys.size(0) && scales.stride(0)>0,
                "expected strided INT8 keys and FP32 row scales");
    TORCH_CHECK(weights.scalar_type()==at::kFloat && weights.dim()==2 && weights.size(0)==batch &&
                weights.size(1)==32 && weights.is_contiguous(), "invalid paged index weights");
    auto integer=[](const torch::Tensor& t){return t.scalar_type()==at::kInt || t.scalar_type()==at::kLong;};
    TORCH_CHECK(integer(positions) && integer(requests) && valid.scalar_type()==at::kBool &&
                integer(table) && table.dim()==2 && table.size(1)>=width*4 && table.stride(1)==1 &&
                table.stride(0)>=width*4, "invalid paged positions, request table or lengths");
    for (const auto* v : {&positions,&requests,&valid})
        TORCH_CHECK(v->dim()==1 && v->size(0)==batch && v->is_contiguous(),"invalid paged batch metadata");
    const c10::DeviceGuard guard(q.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(q.get_device())->warpSize == 64,
                "paged INT8 index requires wave64 for dot-product reductions");
    auto scores=torch::empty({batch,width},q.options().dtype(at::kFloat));
    auto lengths=torch::empty({batch},q.options().dtype(at::kInt));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (persistent_group_size != 0) {
        require_paged_index_device(q.get_device());
        TORCH_CHECK((persistent_group_size == 1 || persistent_group_size == 5) &&
                    batch % persistent_group_size == 0 &&
                    batch / persistent_group_size <= 65535,
                    "persistent_group_size must be 1 or 5 and divide batch");
        const int64_t blocks = persistent_blocks > 0
            ? persistent_blocks : (persistent_group_size == 5 ? 80 : 160);
        TORCH_CHECK(blocks > 0 && blocks <= 4096, "persistent_blocks must be in [1, 4096]");
        const dim3 grid(std::min<int64_t>(blocks, (width + 63) / 64), batch / persistent_group_size);
        auto launch_persistent = [&](auto table_ptr, auto group) {
            request_paged_mqa_logits_int8_persistent_kernel<decltype(group)::value>
                <<<grid, 256, 0, stream>>>(
                    q.data_ptr<int8_t>(), keys.data_ptr<int8_t>(), scales.data_ptr<float>(),
                    weights.data_ptr<float>(), positions.data_ptr(),
                    positions.scalar_type() == at::kLong, requests.data_ptr(),
                    requests.scalar_type() == at::kLong, valid.data_ptr<bool>(), table_ptr,
                    table.size(0), table.stride(0), keys.size(0), keys.stride(0),
                    scales.stride(0), width, scores.data_ptr<float>(), lengths.data_ptr<int32_t>());
        };
        auto dispatch_persistent = [&](auto table_ptr) {
            if (persistent_group_size == 5)
                launch_persistent(table_ptr, std::integral_constant<int, 5>{});
            else
                launch_persistent(table_ptr, std::integral_constant<int, 1>{});
        };
        if (table.scalar_type() == at::kInt)
            dispatch_persistent(table.data_ptr<int32_t>());
        else
            dispatch_persistent(table.data_ptr<int64_t>());
        TORCH_CHECK(hipGetLastError() == hipSuccess, "persistent request paged MQA launch failed");
        return {scores, lengths};
    }
    auto launch = [&](auto table_ptr, auto queries_per_wave, auto aligned) {
        constexpr int queries = decltype(queries_per_wave)::value;
        constexpr int threads = decltype(aligned)::value ? 64 : 256;
        constexpr int tile = threads / 4;
        const int64_t groups = (batch + queries - 1) / queries;
        const int grid_rows = static_cast<int>(std::min<int64_t>(groups, 65535));
        const dim3 grid((width + tile - 1) / tile, grid_rows, (groups + grid_rows - 1) / grid_rows);
        using Index = std::remove_cv_t<std::remove_pointer_t<decltype(table_ptr)>>;
        request_paged_mqa_logits_int8_kernel<Index, queries, decltype(aligned)::value>
            <<<grid, threads, 0, stream>>>(
                q.data_ptr<int8_t>(), keys.data_ptr<int8_t>(), scales.data_ptr<float>(),
                weights.data_ptr<float>(), positions.data_ptr(), positions.scalar_type() == at::kLong,
                requests.data_ptr(), requests.scalar_type() == at::kLong, valid.data_ptr<bool>(),
                table_ptr, table.size(0), table.stride(0), keys.size(0), keys.stride(0),
                scales.stride(0), width, batch, scores.data_ptr<float>(), lengths.data_ptr<int32_t>());
    };
    // Within each group the kernel reuses keys only for matching visible slots.
    const bool pair = width >= 4096 && (batch == 5 || batch == 10);
    const bool five = width >= 4096 && (batch == 20 || batch == 40 || batch == 60 || batch == 80);
    auto dispatch = [&](auto table_ptr) {
        if (five && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(keys.data_ptr()) % 4 == 0 && keys.stride(0) % 4 == 0) {
            launch(table_ptr, std::integral_constant<int, 5>{}, std::true_type{});
        } else if (five) {
            launch(table_ptr, std::integral_constant<int, 5>{}, std::false_type{});
        } else if (pair) {
            launch(table_ptr, std::integral_constant<int, 2>{}, std::false_type{});
        } else {
            launch(table_ptr, std::integral_constant<int, 1>{}, std::false_type{});
        }
    };
    if (table.scalar_type() == at::kInt)
        dispatch(table.data_ptr<int32_t>());
    else
        dispatch(table.data_ptr<int64_t>());
    TORCH_CHECK(hipGetLastError() == hipSuccess, "request paged MQA launch failed");
    return {scores, lengths};
}

namespace {

template <typename TableIndex>
__global__ void gather_paged_index_rows_kernel(
    const int8_t* keys, const float* scales, const TableIndex* table,
    const void* requests, bool requests_wide, const int32_t* lengths,
    c10::BFloat16* output, int64_t rows, int64_t key_stride,
    int64_t scale_stride, int64_t table_stride, int64_t request_count,
    int64_t batch, int64_t first, int64_t count) {
    constexpr int64_t width = 128;
    const int64_t entry = static_cast<int64_t>(blockIdx.x) * 2 + threadIdx.x / width;
    if (entry >= batch * count) return;
    const int64_t row = entry / count;
    const int64_t col = first + entry % count;
    const int64_t request = max(int64_t{0},
                                min(load_index(requests, requests_wide, row), request_count - 1));
    int64_t key = col < lengths[row] ? table[request * table_stride + col * 4 + 3] >> 2 : 0;
    if (key < 0) key += rows;
    const int64_t lane = threadIdx.x % width;
    const float value = key >= 0 && key < rows
        ? static_cast<float>(keys[key * key_stride + lane]) * scales[key * scale_stride]
        : 0.0f;
    output[entry * width + lane] = c10::BFloat16(value);
}

} // namespace

at::Tensor gather_paged_index_rows(
    const at::Tensor& keys, const at::Tensor& scales, const at::Tensor& table,
    const at::Tensor& requests, const at::Tensor& lengths, int64_t first, int64_t count) {
    TORCH_CHECK(keys.is_cuda() && keys.scalar_type() == at::kChar && keys.dim() == 2 &&
                keys.size(1) == 128 && keys.stride(1) == 1 && keys.stride(0) >= 128,
                "expected row-major INT8 keys [rows, 128]");
    for (const auto* tensor : {&keys, &scales, &table, &requests, &lengths}) {
        TORCH_CHECK(tensor->device() == keys.device() && !tensor->is_neg(),
                    "paged index operands must share a device and must not be negative views");
    }
    TORCH_CHECK(scales.scalar_type() == at::kFloat && scales.dim() == 1 &&
                scales.size(0) == keys.size(0) && scales.stride(0) > 0,
                "expected one FP32 scale per key");
    TORCH_CHECK(table.dim() == 2 && table.size(0) > 0 && table.stride(1) == 1 &&
                (table.scalar_type() == at::kInt || table.scalar_type() == at::kLong),
                "expected row-major INT32 or INT64 request table");
    TORCH_CHECK(first >= 0 && first <= table.size(1) / 4 &&
                count >= 0 && count <= table.size(1) / 4 - first,
                "requested logical key range is outside the table");
    TORCH_CHECK(requests.dim() == 1 && requests.is_contiguous() &&
                (requests.scalar_type() == at::kInt || requests.scalar_type() == at::kLong) &&
                lengths.sizes() == requests.sizes() && lengths.is_contiguous() &&
                lengths.scalar_type() == at::kInt,
                "expected contiguous INT32 or INT64 requests and INT32 lengths");
    const c10::DeviceGuard guard(keys.device());
    auto output = at::empty({requests.numel(), count, 128}, keys.options().dtype(at::kBFloat16));
    if (!output.numel()) return output;
    const int64_t blocks = (output.numel() / 128 + 1) / 2;
    TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "too many key rows to gather");
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto launch = [&](const auto* table_data) {
        gather_paged_index_rows_kernel<<<blocks, 256, 0, stream>>>(
            keys.data_ptr<int8_t>(), scales.data_ptr<float>(), table_data,
            requests.data_ptr(), requests.scalar_type() == at::kLong, lengths.data_ptr<int32_t>(),
            output.data_ptr<c10::BFloat16>(), keys.size(0), keys.stride(0), scales.stride(0),
            table.stride(0), table.size(0), requests.numel(), first, count);
    };
    if (table.scalar_type() == at::kInt) {
        launch(table.data_ptr<int32_t>());
    } else {
        launch(table.data_ptr<int64_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace deep_gemm
} // namespace lightop
