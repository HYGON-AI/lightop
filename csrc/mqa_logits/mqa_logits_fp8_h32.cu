// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "mqa_logits_api.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstring>
#include <limits>
#include <type_traits>

namespace lightop::mqa_fp8_h32 {
namespace {
constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr int kKeysPerWave = 16;
constexpr int kWave = 64;
constexpr int kWavesPerBlock = 4;

using bf16x4 = short __attribute__((ext_vector_type(4)));
using floatx4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ short fp8_to_bf16_bits(unsigned bits) {
    const unsigned exp = (bits >> 3) & 15;
    const unsigned frac = bits & 7;
    unsigned result = 0;
    if (exp != 0) {
        result = exp == 15 && frac == 7 ? 0x7fc0 : ((exp + 120) << 7) | (frac << 4);
    } else if (frac >= 4) {
        result = (120 << 7) | ((frac - 4) << 5);
    } else if (frac >= 2) {
        result = (119 << 7) | ((frac - 2) << 6);
    } else if (frac == 1) {
        result = 118 << 7;
    }
    return static_cast<short>(result | ((bits & 128) << 8));
}

__device__ __forceinline__ bf16x4 load_fp8x4(const uint8_t* src) {
    return {fp8_to_bf16_bits(src[0]), fp8_to_bf16_bits(src[1]),
            fp8_to_bf16_bits(src[2]), fp8_to_bf16_bits(src[3])};
}

struct RaggedKeys {
    const uint8_t* data;
    const float* scales;
    const int32_t* starts;
    const int32_t* ends;
};

struct PagedKeys {
    const uint8_t* data;
    const int32_t* lengths;
    const int32_t* table;
    int64_t page_stride;
    int64_t pages;
    int table_width;
    int page_size;
    int next_n;
    bool lengths_per_row;
};

template <typename Keys>
__global__ void mqa_logits(
    const uint8_t* queries, const float* weights, Keys keys, float* output,
    int columns, int blocks_per_row) {
#if defined(__gfx938__)
    const int lane = threadIdx.x % kWave;
    const int key_lane = lane % kKeysPerWave;
    const int head_group = lane / kKeysPerWave;
    const int64_t query = blockIdx.x / blocks_per_row;
    const int64_t pos = static_cast<int64_t>(blockIdx.x % blocks_per_row) *
                        (kKeysPerWave * kWavesPerBlock) +
                        threadIdx.x / kWave * kKeysPerWave + key_lane;
    bool valid = pos < columns;
    float scale = 0;
    const uint8_t* key = nullptr;
    int slot = 0;

    if constexpr (std::is_same_v<Keys, PagedKeys>) {
        const int64_t request = query / keys.next_n;
        const int64_t length = keys.lengths_per_row ? keys.lengths[query] :
            static_cast<int64_t>(keys.lengths[request]) - keys.next_n + query % keys.next_n + 1;
        const int64_t page_id = pos / keys.page_size;
        valid = valid && pos < length && page_id < keys.table_width;
        const int physical = valid ? keys.table[request * keys.table_width + page_id] : -1;
        valid = valid && physical >= 0 && physical < keys.pages;
        if (valid) {
            const uint8_t* page = keys.data + physical * keys.page_stride;
            slot = pos % keys.page_size;
            key = page + (slot / 16) * (16 * kDim) + (slot % 16) * 16;
            scale = reinterpret_cast<const float*>(page + keys.page_size * kDim)[slot];
        }
    } else {
        valid = valid && pos >= keys.starts[query] && pos < keys.ends[query];
        if (valid) {
            key = keys.data + pos * kDim;
            scale = keys.scales[pos];
        }
    }

    float score = -INFINITY;
    if (__ballot(valid)) {
        const uint8_t* q = queries + (query * kHeads + key_lane) * kDim;
        floatx4 acc[2] = {};
#pragma unroll
        for (int k = 0; k < kDim / 16; ++k) {
            bf16x4 kv = {};
            if (valid) {
                if constexpr (std::is_same_v<Keys, PagedKeys>) {
                    kv = load_fp8x4(key + k * 256 + head_group * 4);
                } else {
                    kv = load_fp8x4(key + k * 16 + head_group * 4);
                }
            }
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const auto qv = load_fp8x4(q + pair * 16 * kDim + k * 16 + head_group * 4);
                acc[pair] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
                    kv, qv, acc[pair], false, false);
            }
        }

        float sum = 0;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
            for (int elem = 0; elem < 4; ++elem) {
                const int head = pair * 16 + elem * 4 + head_group;
                float value = acc[pair][elem];
                if constexpr (std::is_same_v<Keys, RaggedKeys>) {
                    // vLLM materializes each head score in BF16 before applying
                    // the per-key scale and ReLU. Decode keeps the FP32 dot.
                    value = static_cast<float>(c10::BFloat16(value)) * scale;
                }
                const float relu = value < 0 ? 0 : value;
                sum += relu * weights[query * kHeads + head];
            }
        }
        sum += __shfl_xor(sum, 16, kWave);
        sum += __shfl_xor(sum, 32, kWave);
        if constexpr (std::is_same_v<Keys, PagedKeys>) {
            sum *= scale;
        }
        if (valid) score = sum;
    }

    if (lane < kKeysPerWave && pos < columns) {
        output[query * columns + pos] = score;
    }
#else
    __builtin_trap();
#endif
}

void require_tensor(const at::Tensor& tensor, const at::Tensor& q, at::ScalarType dtype,
                    const char* name) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == q.device() && tensor.scalar_type() == dtype,
                name, " must have dtype ", dtype, " and be on the query device");
}

template <typename Keys>
torch::Tensor launch(const at::Tensor& q, const at::Tensor& weights, Keys keys,
                     int64_t rows, int64_t columns) {
    TORCH_CHECK(columns >= 0 && columns <= std::numeric_limits<int>::max(),
                "FP8 H32 MQA output width must fit an int32");
    const auto* arch = at::cuda::getDeviceProperties(q.get_device())->gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx938", 6) == 0, "FP8 H32 MQA requires gfx938");
    auto logits = at::empty({rows, columns}, q.options().dtype(at::kFloat));
    if (logits.numel() == 0) return logits;

    const int blocks_per_row = (columns + kKeysPerWave * kWavesPerBlock - 1) /
                               (kKeysPerWave * kWavesPerBlock);
    TORCH_CHECK(rows <= std::numeric_limits<int>::max() / blocks_per_row,
                "FP8 H32 MQA launch grid is too large");
    const auto stream = at::cuda::getCurrentCUDAStream(q.get_device());
    mqa_logits<<<rows * blocks_per_row, kWavesPerBlock * kWave, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q.const_data_ptr()), weights.const_data_ptr<float>(),
        keys, logits.mutable_data_ptr<float>(), static_cast<int>(columns), blocks_per_row);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
}
} // namespace

torch::Tensor fp8_mqa_logits_bf16_scores(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& weights,
    const at::Tensor& starts, const at::Tensor& ends, const at::Tensor& scales) {
    require_tensor(q, q, at::kFloat8_e4m3fn, "q");
    require_tensor(k, q, at::kFloat8_e4m3fn, "k");
    require_tensor(weights, q, at::kFloat, "weights");
    require_tensor(starts, q, at::kInt, "starts");
    require_tensor(ends, q, at::kInt, "ends");
    require_tensor(scales, q, at::kFloat, "scales");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads && q.size(2) == kDim &&
                k.dim() == 2 && k.size(1) == kDim &&
                weights.sizes() == at::IntArrayRef({q.size(0), kHeads}) &&
                starts.sizes() == at::IntArrayRef({q.size(0)}) && starts.sizes() == ends.sizes() &&
                scales.sizes() == at::IntArrayRef({k.size(0)}),
                "FP8 ragged MQA requires q [Q,32,128], k [K,128], weights [Q,32], "
                "starts/ends [Q] and scales [K]");

    const c10::cuda::CUDAGuard guard(q.device());
    const auto keys = k.contiguous();
    const auto gains = scales.contiguous();
    const auto lo = starts.contiguous();
    const auto hi = ends.contiguous();
    const RaggedKeys inputs{reinterpret_cast<const uint8_t*>(keys.const_data_ptr()),
                            gains.const_data_ptr<float>(), lo.const_data_ptr<int32_t>(),
                            hi.const_data_ptr<int32_t>()};
    return launch(q.contiguous(), weights.contiguous(), inputs, q.size(0), k.size(0));
}

torch::Tensor fp8_paged_mqa_logits_ps16(
    const at::Tensor& q, const at::Tensor& cache, const at::Tensor& weights,
    const at::Tensor& lengths, const at::Tensor& table, int64_t columns) {
    require_tensor(q, q, at::kFloat8_e4m3fn, "q");
    require_tensor(cache, q, at::kByte, "cache");
    require_tensor(weights, q, at::kFloat, "weights");
    require_tensor(lengths, q, at::kInt, "lengths");
    require_tensor(table, q, at::kInt, "table");

    TORCH_CHECK(q.dim() == 4 && q.size(1) > 0 && q.size(1) <= std::numeric_limits<int>::max() &&
                q.size(2) == kHeads && q.size(3) == kDim &&
                cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == kDim + 4 &&
                table.dim() == 2 && table.size(0) == q.size(0) &&
                table.size(1) <= std::numeric_limits<int>::max(),
                "PS16 MQA requires q [B,N,32,128], cache [P,S,1,132] and table [B,T]");
    const int64_t page = cache.size(1);
    const int64_t page_stride = cache.stride(0);
    const int64_t rows = q.numel() / (kHeads * kDim);
    TORCH_CHECK(page > 0 && page <= std::numeric_limits<int>::max() / (kDim + 4) &&
                page % 16 == 0 && cache.stride(1) == kDim + 4 && cache.stride(3) == 1 &&
                page_stride % 4 == 0 && cache.storage_offset() % 4 == 0 &&
                (cache.size(0) <= 1 || page_stride >= page * (kDim + 4)),
                "PS16 MQA requires nonoverlapping aligned pages in a pitched byte cache");
    TORCH_CHECK(weights.sizes() == at::IntArrayRef({rows, kHeads}) &&
                (lengths.sizes() == at::IntArrayRef({q.size(0)}) ||
                 lengths.sizes() == at::IntArrayRef({rows}) ||
                 lengths.sizes() == at::IntArrayRef({q.size(0), q.size(1)})),
                "PS16 MQA requires weights [B*N,32] and lengths [B], [B*N] or [B,N]");

    const c10::cuda::CUDAGuard guard(q.device());
    const auto lens = lengths.contiguous();
    const auto block_table = table.contiguous();
    const PagedKeys inputs{cache.const_data_ptr<uint8_t>(), lens.const_data_ptr<int32_t>(),
                           block_table.const_data_ptr<int32_t>(), page_stride, cache.size(0),
                           static_cast<int>(table.size(1)), static_cast<int>(page),
                           static_cast<int>(q.size(1)), lengths.numel() == rows};
    return launch(q.contiguous(), weights.contiguous(), inputs, rows, columns);
}
} // namespace lightop::mqa_fp8_h32
