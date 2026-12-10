// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "dsv41_mqa_prep.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cstdint>
#include <type_traits>

namespace lightop::fp4_mqa {
namespace {

__device__ __forceinline__ int64_t index_value(const void* p, bool wide, int64_t i) {
    return wide ? static_cast<const int64_t*>(p)[i] : static_cast<const int32_t*>(p)[i];
}

// A 32-lane subgroup owns one 128-channel row. Rotation is rounded once to
// BF16, as in the existing indexed RoPE; quantization then happens only once.
__global__ void indexed_rope_int8_kernel(
    const at::BFloat16* input, const float* frequencies, const void* positions,
    bool wide_positions, int64_t frequency_rows, int64_t rows, int heads,
    const at::BFloat16* raw_weights, float weight_scale,
    int8_t* output, float* scales, float* weights,
    uint8_t* cache, int64_t cache_pages, int64_t cache_stride,
    const void* locations, bool wide_locations, int page_size, int ratio,
    const at::BFloat16* norm_weight, float epsilon) {
    const int64_t row = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int column = lane * 4;
    const int64_t position = index_value(positions, wide_positions, row / heads) & ~int64_t(ratio - 1);
    if (position < 0 || position >= frequency_rows) return;
    float values[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) values[j] = float(input[row * 128 + column + j]);
    if (norm_weight) {
        float squares = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) squares += values[j] * values[j];
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            squares += __shfl_xor(squares, offset, 32);
        const float inverse_rms = rsqrtf(squares * (1.f / 128.f) + epsilon);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            values[j] = float(at::BFloat16(float(norm_weight[column + j]) * (values[j] * inverse_rms)));
    }
    if (column >= 64) {
        const float* f = frequencies + position * 64 + column - 64;
        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
            #pragma clang fp contract(off)
            const float re = values[j], im = values[j + 1];
            values[j] = float(at::BFloat16(re * f[j] - im * f[j + 1]));
            values[j + 1] = float(at::BFloat16(fmaf(im, f[j], re * f[j + 1])));
        }
    }
    float maximum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) maximum = fmaxf(maximum, fabsf(values[j]));
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
    const float scale = fmaxf(maximum, 1.e-6f) / 127.f;
    int8_t* destination = output ? output + row * 128 : nullptr;
    float* scale_destination = scales ? scales + row : nullptr;
    if (cache) {
        const int64_t slot = index_value(locations, wide_locations, row);
        if (slot <= 0 || slot >= cache_pages * page_size) return;
        uint8_t* page = cache + (slot / page_size) * cache_stride;
        destination = reinterpret_cast<int8_t*>(page) + (slot % page_size) * 128;
        scale_destination = reinterpret_cast<float*>(page + page_size * 128) + slot % page_size;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        destination[column + j] = static_cast<int8_t>(fminf(127.f, fmaxf(-127.f, nearbyintf(values[j] / scale))));
    if (lane == 0) {
        *scale_destination = scale;
        if (weights) {
            // Match the head-weight multiplication's BF16 rounding before
            // absorbing Q's positive scale into the FP32 scorer weight.
            weights[row] = float(at::BFloat16(float(raw_weights[row]) * weight_scale)) * scale;
        }
    }
}

// Eight lanes copy one aligned 128-byte key with dwordx4 transport. A block
// handles 32 rows instead of four; this amortizes CTA scheduling for long
// Prefill gathers. Retain the original byte path for small or unaligned input.
template <bool Vectorized>
__global__ void indexer_gather_keys_int8_kernel(
    const uint8_t* cache, const void* slots, bool wide, int8_t* output,
    float* scales, int64_t rows, int64_t pages, int page_size, int64_t stride) {
    constexpr int LanesPerRow = Vectorized ? 8 : 64;
    constexpr int RowsPerBlock = 256 / LanesPerRow;
    const int64_t row = int64_t(blockIdx.x) * RowsPerBlock + threadIdx.x / LanesPerRow;
    if (row >= rows) return;
    const int lane = threadIdx.x % LanesPerRow;
    const int64_t slot = index_value(slots, wide, row);
    const bool valid = slot >= 0 && slot < pages * page_size;
    const uint8_t* page = valid ? cache + (slot / page_size) * stride : cache;
    if constexpr (Vectorized) {
        uint4 value = {};
        if (valid)
            value = *reinterpret_cast<const uint4*>(page + (slot % page_size) * 128 + lane * 16);
        *reinterpret_cast<uint4*>(output + row * 128 + lane * 16) = value;
    } else {
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            output[row * 128 + lane + j * 64] = valid ? reinterpret_cast<const int8_t*>(page)[(slot % page_size) * 128 + lane + j * 64] : 0;
    }
    if (lane == 0)
        scales[row] = valid ? reinterpret_cast<const float*>(page + page_size * 128)[slot % page_size] : 0.f;
}

__global__ void query_lens_kernel(
    const int32_t* starts, const int32_t* lengths, int32_t* out,
    int64_t batch, int64_t cp_size, int64_t cp_rank) {
    const int64_t request = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (request >= batch) return;
    const int64_t start = starts[request];
    const int64_t end = start + lengths[request];
    const int64_t shift = cp_size - 1 - cp_rank;
    out[request] = static_cast<int32_t>((end + shift) / cp_size -
                                        (start + shift) / cp_size);
}

template <typename SeqLength, int Ratio>
__global__ void prefill_metadata_kernel(
    const SeqLength* seq_lens, const int32_t* q_lens,
    const int64_t* positions, const int64_t* req_pool_indices,
    const int32_t* req_to_token, int64_t request_stride,
    int32_t* ks, int32_t* ke, int32_t* compress_lens, int64_t* slots) {
    const int request = blockIdx.y;
    __shared__ int64_t query_start;
    __shared__ int64_t key_start;
    __shared__ int64_t query_length;
    __shared__ int64_t key_length;
    __shared__ int64_t pool_request;
    if (threadIdx.x == 0) {
        int64_t query_prefix = 0;
        int64_t key_prefix = 0;
        for (int previous = 0; previous < request; ++previous) {
            query_prefix += q_lens[previous];
            key_prefix += static_cast<int64_t>(seq_lens[previous]) / Ratio;
        }
        query_start = query_prefix;
        key_start = key_prefix;
        query_length = q_lens[request];
        key_length = static_cast<int64_t>(seq_lens[request]) / Ratio;
        pool_request = req_pool_indices[request];
    }
    __syncthreads();
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < query_length) {
        const int64_t row = query_start + index;
        const int64_t visible = (positions[row] + 1) / Ratio;
        ks[row] = static_cast<int32_t>(key_start);
        ke[row] = static_cast<int32_t>(key_start + visible);
        compress_lens[row] = static_cast<int32_t>(visible);
    }
    if (index < key_length) {
        const int64_t address = pool_request * request_stride + index * Ratio;
        const int32_t mapped = req_to_token[address];
        // A hole (SGLang uses -1) must survive the compression ratio: C++
        // truncation would turn -1 / 2 into 0 and silently point at page 0.
        // Floor division keeps the sentinel negative, matching the reference.
        slots[key_start + index] =
            mapped < 0 ? (static_cast<int64_t>(mapped) - (Ratio - 1)) / Ratio
                       : static_cast<int64_t>(mapped) / Ratio;
    }
}

__global__ void gather_index_k_fp4_kernel(
    const uint8_t* cache, const int64_t* slots,
    uint8_t* payload, uint32_t* scales,
    int64_t length, int64_t page_size, int64_t page_stride,
    int64_t num_slots) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.x / 64;
    if (row >= length) return;
    const int column = threadIdx.x % 64;
    const int64_t slot = slots[row];
    // Validate before any pointer arithmetic: a negative slot reads before the
    // cache base, an out-of-range slot reads past the last page.
    const bool valid = slot >= 0 && slot < num_slots;
    if (!valid) {  // no load at all; zeros keep the flat contract
        payload[row * 64 + column] = static_cast<uint8_t>(0);
        if (column == 0) scales[row] = 0u;
        return;
    }
    const int64_t page = slot / page_size;
    const int64_t offset = slot % page_size;
    const int64_t base = page * page_stride;
    payload[row * 64 + column] = cache[base + offset * 64 + column];
    if (column == 0) {
        const uint8_t* source = cache + base + page_size * 64 + offset * 4;
        scales[row] = static_cast<uint32_t>(source[0]) |
                      (static_cast<uint32_t>(source[1]) << 8) |
                      (static_cast<uint32_t>(source[2]) << 16) |
                      (static_cast<uint32_t>(source[3]) << 24);
    }
}

}  // namespace

torch::Tensor dsv41_mqa_query_lens(
    const torch::Tensor& extend_start_loc, const torch::Tensor& extend_seq_lens,
    int64_t cp_size, int64_t cp_rank) {
    TORCH_CHECK(extend_start_loc.is_cuda() &&
                extend_start_loc.scalar_type() == at::kInt &&
                extend_start_loc.dim() == 1 && extend_start_loc.is_contiguous(),
                "extend_start_loc must be contiguous int32 [B] on HIP");
    TORCH_CHECK(extend_seq_lens.is_cuda() &&
                extend_seq_lens.device() == extend_start_loc.device() &&
                extend_seq_lens.scalar_type() == at::kInt &&
                extend_seq_lens.dim() == 1 &&
                extend_seq_lens.size(0) == extend_start_loc.size(0) &&
                extend_seq_lens.is_contiguous(),
                "extend_seq_lens must be contiguous int32 [B] on the same device");
    TORCH_CHECK(cp_size > 0 && cp_size <= INT_MAX && cp_rank >= 0 && cp_rank < cp_size,
                "CP size/rank must satisfy 0 <= rank < size <= INT_MAX");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(extend_start_loc.device());
    auto out = torch::empty_like(extend_seq_lens);
    const int64_t batch = extend_start_loc.size(0);
    TORCH_CHECK(batch <= INT_MAX, "batch exceeds query layout launch limits");
    if (batch == 0) return out;
    const auto stream = at::hip::getCurrentHIPStream();
    query_lens_kernel<<<(batch + 255) / 256, 256, 0, stream>>>(
        extend_start_loc.data_ptr<int32_t>(), extend_seq_lens.data_ptr<int32_t>(),
        out.data_ptr<int32_t>(), batch, cp_size, cp_rank);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "DSV41 query layout kernel launch failed");
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
dsv41_mqa_prefill_metadata(
    const torch::Tensor& seq_lens, const torch::Tensor& q_lens,
    const torch::Tensor& positions, const torch::Tensor& req_pool_indices,
    const torch::Tensor& req_to_token, int64_t ratio,
    int64_t num_k_slots, int64_t max_request_work) {
    TORCH_CHECK(positions.is_cuda() && positions.scalar_type() == at::kLong &&
                positions.dim() == 1 && positions.is_contiguous(),
                "positions must be contiguous int64 [T] on HIP");
    TORCH_CHECK(seq_lens.is_cuda() && seq_lens.device() == positions.device() &&
                (seq_lens.scalar_type() == at::kInt || seq_lens.scalar_type() == at::kLong) &&
                seq_lens.dim() == 1 && seq_lens.is_contiguous(),
                "seq_lens must be contiguous int32/int64 [B] on the same device");
    const int64_t batch = seq_lens.size(0);
    const int64_t tokens = positions.size(0);
    TORCH_CHECK(q_lens.is_cuda() && q_lens.device() == positions.device() &&
                q_lens.scalar_type() == at::kInt && q_lens.dim() == 1 &&
                q_lens.size(0) == batch && q_lens.is_contiguous(),
                "q_lens must be contiguous int32 [B] on the same device");
    TORCH_CHECK(req_pool_indices.is_cuda() &&
                req_pool_indices.device() == positions.device() &&
                req_pool_indices.scalar_type() == at::kLong &&
                req_pool_indices.dim() == 1 && req_pool_indices.size(0) == batch &&
                req_pool_indices.is_contiguous(),
                "req_pool_indices must be contiguous int64 [B] on the same device");
    TORCH_CHECK(req_to_token.is_cuda() && req_to_token.device() == positions.device() &&
                req_to_token.scalar_type() == at::kInt && req_to_token.dim() == 2 &&
                req_to_token.is_contiguous(),
                "req_to_token must be contiguous int32 [capacity,width] on the same device");
    TORCH_CHECK(ratio == 1 || ratio == 2, "ratio must be 1 or 2");
    TORCH_CHECK(batch <= 65535 && tokens <= INT_MAX &&
                num_k_slots >= 0 && num_k_slots <= INT_MAX / 64,
                "shape exceeds metadata or MQA buffer offset limits");
    TORCH_CHECK(max_request_work >= 0 && max_request_work <= INT_MAX &&
                (max_request_work > 0 || (tokens == 0 && num_k_slots == 0)) &&
                (batch > 0 || (tokens == 0 && num_k_slots == 0)),
                "max_request_work/batch must cover nonempty outputs");
    TORCH_CHECK(num_k_slots == 0 || req_to_token.size(1) > 0,
                "req_to_token width must be positive for nonempty slots");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(positions.device());
    auto ks = torch::empty({tokens}, positions.options().dtype(at::kInt));
    auto ke = torch::empty_like(ks);
    auto compress_lens = torch::empty_like(ks);
    auto slots = torch::empty({num_k_slots}, positions.options().dtype(at::kLong));
    if (batch == 0 || max_request_work == 0) return {ks, ke, compress_lens, slots};
    const auto stream = at::hip::getCurrentHIPStream();
    const dim3 grid((max_request_work + 255) / 256, batch);
    const auto launch = [&](auto* lengths, auto ratio_value) {
        constexpr int kRatio = decltype(ratio_value)::value;
        using SeqLength = std::remove_pointer_t<decltype(lengths)>;
        prefill_metadata_kernel<SeqLength, kRatio><<<grid, 256, 0, stream>>>(
            lengths, q_lens.data_ptr<int32_t>(), positions.data_ptr<int64_t>(),
            req_pool_indices.data_ptr<int64_t>(), req_to_token.data_ptr<int32_t>(),
            req_to_token.stride(0), ks.data_ptr<int32_t>(), ke.data_ptr<int32_t>(),
            compress_lens.data_ptr<int32_t>(), slots.data_ptr<int64_t>());
    };
    if (seq_lens.scalar_type() == at::kInt) {
        if (ratio == 1) launch(seq_lens.data_ptr<int32_t>(), std::integral_constant<int, 1>{});
        else launch(seq_lens.data_ptr<int32_t>(), std::integral_constant<int, 2>{});
    } else {
        if (ratio == 1) launch(seq_lens.data_ptr<int64_t>(), std::integral_constant<int, 1>{});
        else launch(seq_lens.data_ptr<int64_t>(), std::integral_constant<int, 2>{});
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "DSV41 prefill metadata kernel launch failed");
    return {ks, ke, compress_lens, slots};
}

std::tuple<torch::Tensor, torch::Tensor> dsv41_gather_index_k_fp4(
    const torch::Tensor& cache, const torch::Tensor& slots, int64_t page_size) {
    TORCH_CHECK(page_size > 0 && page_size <= INT_MAX / 68,
                "page_size must be positive and fit page byte offsets");
    TORCH_CHECK(cache.is_cuda() && cache.scalar_type() == at::kByte &&
                cache.dim() == 2 && cache.size(1) == page_size * 68 &&
                cache.stride(1) == 1 && cache.stride(0) >= cache.size(1),
                "cache must be uint8 [pages,page_size*68] with contiguous page rows on HIP");
    TORCH_CHECK(slots.is_cuda() && slots.device() == cache.device() &&
                slots.scalar_type() == at::kLong && slots.dim() == 1 &&
                slots.is_contiguous(),
                "slots must be contiguous int64 [L] on the cache device");
    const int64_t length = slots.size(0);
    TORCH_CHECK(length <= INT_MAX / 64, "length exceeds MQA buffer offset limits");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(cache.device());
    auto payload = torch::empty({length, 64}, cache.options().dtype(at::kChar));
    auto scales = torch::empty({length}, cache.options().dtype(at::kInt));
    if (length == 0) return {payload, scales};
    const auto stream = at::hip::getCurrentHIPStream();
    gather_index_k_fp4_kernel<<<(length + 3) / 4, 256, 0, stream>>>(
        cache.data_ptr<uint8_t>(), slots.data_ptr<int64_t>(),
        reinterpret_cast<uint8_t*>(payload.data_ptr<int8_t>()),
        reinterpret_cast<uint32_t*>(scales.data_ptr<int32_t>()),
        length, page_size, cache.stride(0), cache.size(0) * page_size);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "DSV41 FP4 gather kernel launch failed");
    return {payload, scales};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> dsv41_indexer_rope_int8(
    const torch::Tensor& input, const torch::Tensor& frequencies,
    const torch::Tensor& positions, const std::optional<torch::Tensor>& raw_weights,
    double weight_scale, const std::optional<torch::Tensor>& cache,
    const std::optional<torch::Tensor>& locations, int64_t page_size, int64_t ratio,
    const std::optional<torch::Tensor>& norm_weight, double epsilon) {
    TORCH_CHECK(ratio == 1 || ratio == 2, "ratio must be one or two");
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kBFloat16 &&
                input.dim() == 3 && input.size(2) == 128 && input.is_contiguous(),
                "input must be contiguous HIP BF16 [T,H,128]");
    TORCH_CHECK(input.size(1) > 0 && input.size(1) <= 128, "invalid head count");
    TORCH_CHECK(frequencies.device() == input.device() && frequencies.scalar_type() == at::kComplexFloat &&
                frequencies.dim() == 2 && frequencies.size(1) == 32 && frequencies.is_contiguous(),
                "frequencies must be complex64 [P,32] on the input device");
    const auto indices_ok = [&](const torch::Tensor& t) {
        return t.device() == input.device() && t.dim() == 1 && t.size(0) == input.size(0) &&
               t.is_contiguous() && (t.scalar_type() == at::kInt || t.scalar_type() == at::kLong);
    };
    TORCH_CHECK(indices_ok(positions), "positions must be contiguous int32/int64 [T]");
    TORCH_CHECK(cache.has_value() == locations.has_value(), "cache and locations must be supplied together");
    if (norm_weight) {
        TORCH_CHECK(input.size(1) == 1 && norm_weight->device() == input.device() &&
                    norm_weight->scalar_type() == at::kBFloat16 && norm_weight->is_contiguous() &&
                    norm_weight->dim() == 1 && norm_weight->numel() == 128 && epsilon > 0,
                    "optional K RMSNorm needs BF16 [128] weight and positive epsilon");
    }
    if (raw_weights) {
        TORCH_CHECK(!cache && raw_weights->device() == input.device() &&
                    raw_weights->scalar_type() == at::kBFloat16 && raw_weights->dim() == 2 &&
                    raw_weights->size(0) == input.size(0) && raw_weights->size(1) == input.size(1) &&
                    raw_weights->is_contiguous(), "raw weights must be contiguous BF16 [T,H], query mode only");
    }
    if (cache) {
        TORCH_CHECK(input.size(1) == 1 && page_size > 0 && page_size <= INT_MAX / 132 &&
                    cache->device() == input.device() && cache->dim() == 2 &&
                    (cache->scalar_type() == at::kByte || cache->scalar_type() == at::kChar) &&
                    cache->is_contiguous() && cache->size(1) == page_size * 132 && indices_ok(*locations),
                    "K mode requires H=1, contiguous 132-byte page-planar cache, and integer locations");
    }
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(input.device());
    auto payload = cache ? torch::empty({0}, input.options().dtype(at::kChar))
                         : torch::empty(input.sizes(), input.options().dtype(at::kChar));
    auto scales = cache ? torch::empty({0}, input.options().dtype(at::kFloat))
                        : torch::empty({input.size(0), input.size(1)}, input.options().dtype(at::kFloat));
    auto weights = raw_weights ? torch::empty_like(scales) : torch::empty({0}, scales.options());
    const int64_t rows = input.size(0) * input.size(1);
    TORCH_CHECK(rows <= int64_t(INT_MAX) * 8, "too many rows");
    if (rows) {
        indexed_rope_int8_kernel<<<(rows + 7) / 8, 256, 0, at::hip::getCurrentHIPStream()>>>(
            input.data_ptr<at::BFloat16>(), reinterpret_cast<const float*>(frequencies.data_ptr()),
            positions.data_ptr(), positions.scalar_type() == at::kLong, frequencies.size(0), rows, input.size(1),
            raw_weights ? raw_weights->data_ptr<at::BFloat16>() : nullptr, float(weight_scale),
            cache ? nullptr : payload.data_ptr<int8_t>(), cache ? nullptr : scales.data_ptr<float>(),
            raw_weights ? weights.data_ptr<float>() : nullptr,
            cache ? reinterpret_cast<uint8_t*>(cache->data_ptr()) : nullptr,
            cache ? cache->size(0) : 0, cache ? cache->stride(0) : 0,
            locations ? locations->data_ptr() : nullptr, locations && locations->scalar_type() == at::kLong, page_size, ratio,
            norm_weight ? norm_weight->data_ptr<at::BFloat16>() : nullptr, float(epsilon));
        TORCH_CHECK(hipGetLastError() == hipSuccess, "direct INT8 RoPE preparation launch failed");
    }
    return {payload, scales, weights};
}

std::tuple<torch::Tensor, torch::Tensor> dsv41_gather_index_k_int8(
    const torch::Tensor& cache, const torch::Tensor& slots, int64_t page_size) {
    TORCH_CHECK(page_size > 0 && page_size <= INT_MAX / 132 && cache.is_cuda() &&
                cache.dim() == 2 && cache.is_contiguous() && cache.size(1) == page_size * 132 &&
                (cache.scalar_type() == at::kByte || cache.scalar_type() == at::kChar),
                "cache must be contiguous page-planar INT8+FP32 scales");
    TORCH_CHECK(slots.device() == cache.device() && slots.dim() == 1 && slots.is_contiguous() &&
                (slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong),
                "slots must be contiguous int32/int64 on the cache device");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(cache.device());
    auto payload = torch::empty({slots.numel(), 128}, cache.options().dtype(at::kChar));
    auto scales = torch::empty({slots.numel()}, cache.options().dtype(at::kFloat));
    if (slots.numel()) {
        const auto launch = [&](auto vectorized) {
            constexpr bool Vectorized = decltype(vectorized)::value;
            constexpr int RowsPerBlock = Vectorized ? 32 : 4;
            indexer_gather_keys_int8_kernel<Vectorized>
                <<<(slots.numel() + RowsPerBlock - 1) / RowsPerBlock, 256, 0, at::hip::getCurrentHIPStream()>>>(
                    reinterpret_cast<const uint8_t*>(cache.data_ptr()), slots.data_ptr(), slots.scalar_type() == at::kLong,
                    payload.data_ptr<int8_t>(), scales.data_ptr<float>(), slots.numel(), cache.size(0), page_size, cache.stride(0));
        };
        if (slots.numel() >= 32 &&
            (reinterpret_cast<uintptr_t>(cache.data_ptr()) & 15) == 0 && (cache.stride(0) & 15) == 0)
            launch(std::true_type{});
        else
            launch(std::false_type{});
        TORCH_CHECK(hipGetLastError() == hipSuccess, "INT8 index-K gather launch failed");
    }
    return {payload, scales};
}
}  // namespace lightop::fp4_mqa
