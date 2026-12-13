#include <c10/cuda/CUDAException.h>
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "../mqa_logits_api.h"
#include "auto.hpp"
#include "../memory.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <limits>
#include <cstring>

namespace lightop::mqa_bf16 {
namespace {
using lightop::mqa_beta::ByteRows;

void check_tensor(const torch::Tensor &t, const torch::Tensor &q, at::ScalarType dtype,
                  const char *name) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == q.device(), "mqa_logits BF16: ", name,
                " must be on Q's CUDA/HIP device");
    TORCH_CHECK(t.scalar_type() == dtype, "mqa_logits BF16: ", name, " must have dtype ", dtype,
                ", got ", t.scalar_type());
}

ByteRows tensor_rows(const torch::Tensor &t, int64_t rows, int64_t stride, int64_t width,
                     const char *name) {
    const uint64_t bytes = t.element_size();
    const uint64_t limit = uint64_t(std::numeric_limits<int64_t>::max()) / bytes;
    TORCH_CHECK(rows > 0 && width > 0 && stride >= width && uint64_t(width) <= limit &&
                    uint64_t(rows - 1) <= (limit - width) / uint64_t(stride),
                "mqa_logits BF16: ", name, " address span exceeds signed 64-bit range");
    const uint64_t address = reinterpret_cast<uintptr_t>(t.data_ptr());
    TORCH_CHECK((address & 3) == 0, "mqa_logits BF16: ", name,
                " requires 4-byte pointer alignment");
    const ByteRows result{address, uint64_t(rows), uint64_t(rows == 1 ? width : stride) * bytes,
                          uint64_t(width) * bytes};
    TORCH_CHECK(lightop::mqa_beta::valid_rows(result), "mqa_logits BF16: ", name,
                " address span overflows");
    return result;
}

void check_disjoint(const ByteRows &out, const ByteRows &input, const char *name) {
    TORCH_CHECK(!lightop::mqa_beta::rows_overlap(out, input), "mqa_logits BF16: D_out overlaps ",
                name);
}
} // namespace

torch::optional<torch::Tensor> mqa_logits_bf16(
    const torch::Tensor &Q, const torch::Tensor &K, const torch::Tensor &weights,
    const torch::Tensor &ks, const torch::Tensor &ke, int m, int n, int h, int d,
    const torch::optional<torch::Tensor> &kv_scale, bool clean_logits,
    const torch::optional<torch::Tensor> &out) {
    TORCH_CHECK(Q.defined() && Q.is_cuda(), "mqa_logits BF16 requires CUDA/HIP Q");
    TORCH_CHECK(Q.scalar_type() == at::kBFloat16, "mqa_logits BF16 requires BF16 Q/K dtype");
    const c10::cuda::CUDAGuard guard(Q.device());
    const auto *prop = at::cuda::getDeviceProperties(Q.get_device());
    if ((std::strncmp(prop->gcnArchName, "gfx936", 6) != 0 &&
         std::strncmp(prop->gcnArchName, "gfx938", 6) != 0) || prop->warpSize != 64)
        return torch::nullopt;
    check_tensor(K, Q, at::kBFloat16, "K");
    check_tensor(weights, Q, at::kFloat, "weights");
    check_tensor(ks, Q, at::kInt, "ks");
    check_tensor(ke, Q, at::kInt, "ke");
    TORCH_CHECK(m >= 0 && n >= 0 && h >= 1 && h <= 128 && !(h & (h - 1)) && d == 128,
                "mqa_logits BF16 requires M,N>=0, D=128 and power-of-two H in [1,128]");
    TORCH_CHECK(Q.dim() == 3 && Q.size(0) == m && Q.size(1) == h && Q.size(2) == d &&
                    K.dim() == 2 && K.size(0) == n && K.size(1) == d,
                "mqa_logits BF16: explicit M/N/H/D must match Q and K shapes");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == m && weights.size(1) == h,
                "mqa_logits BF16: weights must have shape [M,H]");
    TORCH_CHECK(ks.dim() == 1 && ke.dim() == 1 && ks.numel() >= m && ke.numel() >= m &&
                    ks.is_contiguous() && ke.is_contiguous(),
                "mqa_logits BF16: ks/ke must be contiguous int32 vectors with at least M elements");
    TORCH_CHECK(!kv_scale.has_value() || !kv_scale->defined(),
                "mqa_logits BF16 does not accept kv_scale");
    torch::Tensor result;
    if (out.has_value() && out->defined()) {
        check_tensor(*out, Q, at::kFloat, "D_out");
        TORCH_CHECK(out->dim() == 2 && out->size(0) >= m && out->size(1) >= n,
                    "mqa_logits BF16: D_out must cover [M,N]");
        result =
            (out->size(0) == m && out->size(1) == n) ? *out : out->slice(0, 0, m).slice(1, 0, n);
    } else {
        result = torch::empty({m, n}, Q.options().dtype(at::kFloat));
    }
    if (!m || !n)
        return result;
    TORCH_CHECK(Q.stride(2) == 1 && Q.stride(1) == 128 && Q.stride(0) == int64_t(h) * 128 &&
                    K.stride(1) == 1 && K.stride(0) == 128,
                "mqa_logits BF16: Q/K require contiguous D=128 layout; got strides ", Q.strides(),
                " and ", K.strides());
    TORCH_CHECK(weights.stride(1) == 1 && weights.stride(0) >= h && result.stride(1) == 1 &&
                    result.stride(0) >= n,
                "mqa_logits BF16: weights/D_out need contiguous columns and nonoverlapping rows; "
                "got strides ",
                weights.strides(), " and ", result.strides());
    TORCH_CHECK((reinterpret_cast<uintptr_t>(Q.data_ptr()) & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(K.data_ptr()) & 15) == 0,
                "mqa_logits BF16: Q/K require 16-byte pointer alignment");
    const auto output_rows = tensor_rows(result, m, result.stride(0), n, "D_out");
    check_disjoint(output_rows, tensor_rows(Q, m, int64_t(h) * 128, int64_t(h) * 128, "Q"), "Q");
    check_disjoint(output_rows, tensor_rows(K, n, 128, 128, "K"), "K");
    check_disjoint(output_rows, tensor_rows(weights, m, weights.stride(0), h, "weights"),
                   "weights");
    check_disjoint(output_rows, tensor_rows(ks, 1, m, m, "ks"), "ks");
    check_disjoint(output_rows, tensor_rows(ke, 1, m, m, "ke"), "ke");
    // Match FP8's checked maximum weight-row span.
    const int64_t weight_rows = std::min(m, 64);
    TORCH_CHECK(weight_rows <= 1 ||
                    weights.stride(0) <= (int64_t(UINT32_MAX) / 4 - h) / (weight_rows - 1),
                "mqa_logits BF16: weights CTA span must fit the 32-bit buffer offset");
    MqaBf16Params p{};
    p.q = static_cast<const uint8_t *>(Q.data_ptr());
    p.kv = static_cast<const uint8_t *>(K.data_ptr());
    p.weights = weights.data_ptr<float>();
    p.out = result.data_ptr<float>();
    p.m = m;
    p.n = n;
    p.h = h;
    p.d = d;
    // MqaParams strides are in tensor elements, including BF16 Q/K.
    p.q_stride_m = Q.stride(0);
    p.q_stride_h = Q.stride(1);
    p.kv_stride_n = K.stride(0);
    p.kv_scale = nullptr;
    p.weights_stride_m = weights.stride(0);
    p.out_stride_m = result.stride(0);
    p.ks = ks.data_ptr<int32_t>();
    p.ke = ke.data_ptr<int32_t>();
    p.clean_logits = clean_logits;
    const auto stream = at::cuda::getCurrentCUDAStream(Q.get_device());
    auto status = launch(p, resolve(p), stream, prop->maxGridSize[0], prop->maxGridSize[1]);
    TORCH_CHECK(status == hipSuccess,
                "mqa_logits BF16 launch/configuration failed: ", hipGetErrorString(status));
    return result;
}
} // namespace lightop::mqa_bf16

namespace lightop::mqa_bf16 {
namespace {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
using IndexAccumulator = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float index_add(float a, float b) {
    float result;
    asm("v_add_f32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return result;
}

__device__ __forceinline__ float index_weight(float dot, float weight) {
    float result;
    const float positive = dot < 0.f ? 0.f : dot;
    asm("v_mul_f32 %0, %1, %2" : "=v"(result) : "v"(positive), "v"(weight));
    return result;
}

__device__ __forceinline__ float index_head_sum(float low, float high) {
    const float low8 = __shfl_down(low, 8, 16);
    const float high8 = __shfl_down(high, 8, 16);
    const float partial = index_add(index_add(index_add(low, low8), high), high8);
    const float p2 = __shfl_down(partial, 2, 16);
    const float p4 = __shfl_down(partial, 4, 16);
    const float p6 = __shfl_down(partial, 6, 16);
    const float half = index_add(index_add(index_add(partial, p2), p4), p6);
    return index_add(half, __shfl_down(half, 1, 16));
}

using PackedDimensions = uint16_t __attribute__((vector_size(8)));

template<bool PackKeys>
__global__ void pack_mqa_dense_rows(const uint16_t* input, PackedDimensions* output) {
    const int packet = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = packet % 64;
    const int segment = packet / 64 % 8;
    const int tile = packet / 512;
    const int member = PackKeys ? (lane % 4) * 4 + (lane % 16) / 4 : lane % 16;
    const uint16_t* src = input + (tile * 16 + member) * 128;
    PackedDimensions values;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        values[j] = src[segment * 16 + j * 4 + lane / 16];
    }
    output[packet] = values;
}

__device__ __forceinline__ float dense_bf16_to_float(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

__global__ void dense_ordered_mqa_packed_kernel(
        const PackedDimensions* __restrict__ queries, const PackedDimensions* __restrict__ keys,
        const float* weights, const int* lengths, float* scores, int width) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int first_column = blockIdx.x * 64;
    const int length = min(width, max(0, lengths[row]));
    float* output = scores + int64_t(row) * width + first_column;
    if (first_column >= length) {
        if (threadIdx.x < 64) output[threadIdx.x] = -INFINITY;
        return;
    }
    const auto* query = queries + row * 1024 + lane;
    const auto* key = keys + (blockIdx.x * 4 + wave) * 512 + lane;
    IndexAccumulator low = {}, high = {};
    #pragma unroll
    for (int segment = 0; segment < 8; ++segment) {
        const PackedDimensions q_low = query[segment * 64];
        const PackedDimensions q_high = query[512 + segment * 64];
        const PackedDimensions k = key[segment * 64];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float key_value = dense_bf16_to_float(k[j]);
            low = __builtin_amdgcn_mmac_f32_16x16x4f32(dense_bf16_to_float(q_low[j]), key_value, low);
            high = __builtin_amdgcn_mmac_f32_16x16x4f32(dense_bf16_to_float(q_high[j]), key_value, high);
        }
    }
    const int head = lane % 16;
    const float low_weight = weights[row * 32 + head];
    const float high_weight = weights[row * 32 + head + 16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float value = index_head_sum(index_weight(low[j], low_weight), index_weight(high[j], high_weight));
        const int column = wave * 16 + (lane / 16) * 4 + j;
        if (head == 0) output[column] = first_column + column < length ? value : -INFINITY;
    }
}

template<bool Candidates>
__device__ __forceinline__ int64_t index_position(const int* blocks, int64_t offset, int col) {
    if constexpr (Candidates) {
        const int block = blocks[offset + col / 8];
        return block >= 0 ? int64_t(block) * 8 + col % 8 : -1;
    }
    return col;
}

struct DecodeRequestRows {
    const void* requests;
    const void* positions;
    const bool* valid;
    int* lengths;
    int rows;
    bool long_requests;
    bool long_positions;

    __device__ __forceinline__ int request(int batch) const {
        int64_t r = long_requests ? static_cast<const int64_t*>(requests)[batch] : static_cast<const int*>(requests)[batch];
        return r < 0 ? 0 : (r >= rows ? rows - 1 : static_cast<int>(r));
    }

    __device__ __forceinline__ int length(int batch, int width) const {
        if (!valid[batch]) return 0;
        const int64_t p = long_positions ? static_cast<const int64_t*>(positions)[batch] : static_cast<const int*>(positions)[batch];
        if (p < 0) return 0;
        const int64_t length = p / 4 + (p % 4 == 3);
        return length < width ? static_cast<int>(length) : width;
    }
};

template<bool FromRequest>
__device__ __forceinline__ int64_t physical_key(
    const int* slots, int64_t row_offset, int64_t logical) {
    if constexpr (FromRequest) {
        const int slot = slots[row_offset + logical * 4 + 3];
        return slot < 0 ? -1 : slot / 4;
    }
    return slots[row_offset + logical];
}

template<bool Paged, bool Candidates, bool RowInt8, bool FromRequest = false>
__global__ void paged_mqa_logits_bf16_ordered_kernel(
    const uint16_t* q, const uint16_t* k, const float* weights, const int* lengths,
    const int* slots, const int* blocks, float* output, int width, int key_count,
    int logical_capacity, int64_t slot_stride, int64_t block_stride, DecodeRequestRows request_rows) {
    constexpr int Tile = 64;
    __shared__ uint16_t query_tile[32][132];
    __shared__ uint16_t key_tile[Tile][132];
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;
    const int first = blockIdx.x * Tile;
    int bound;
    int64_t slot_offset = int64_t(row) * slot_stride;
    if constexpr (FromRequest) {
        bound = request_rows.length(row, width);
        slot_offset = int64_t(request_rows.request(row)) * slot_stride;
        if (tid == 0 && first == 0) request_rows.lengths[row] = bound;
    } else {
        bound = min(lengths[row], logical_capacity);
    }
    const int64_t block_offset = int64_t(row) * block_stride;
    float* row_out = output + int64_t(row) * width;
    if (!Candidates && first >= bound) {
        if (tid < Tile && first + tid < width) row_out[first + tid] = -INFINITY;
        return;
    }
    for (int t = tid; t < 32 * 32; t += 256) {
        const int head = t / 32, d = t % 32 * 4;
        *reinterpret_cast<uint64_t*>(&query_tile[head][d]) =
            *reinterpret_cast<const uint64_t*>(q + (int64_t(row) * 32 + head) * 128 + d);
    }
    for (int t = tid; t < Tile * 32; t += 256) {
        const int c = t / 32, d = t % 32 * 4;
        const int col = first + c;
        const int64_t logical = col < width ? index_position<Candidates>(blocks, block_offset, col) : -1;
        int64_t physical = logical;
        if constexpr (Paged) {
            physical = logical >= 0 && logical < bound ? physical_key<FromRequest>(slots, slot_offset, logical) : -1;
        }
        uint64_t bits = 0;
        if (logical >= 0 && logical < bound && physical >= 0 && physical < key_count) {
            if constexpr (RowInt8) {
                const auto* row_ptr = reinterpret_cast<const int8_t*>(k) + physical * 132;
                const float scale = *reinterpret_cast<const float*>(row_ptr + 128);
                const uint32_t values = *reinterpret_cast<const uint32_t*>(row_ptr + d);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto quantized = static_cast<int8_t>(values >> (j * 8));
                    const c10::BFloat16 value(static_cast<float>(quantized) * scale);
                    bits |= uint64_t(value.x) << (j * 16);
                }
            } else {
                bits = *reinterpret_cast<const uint64_t*>(k + physical * 128 + d);
            }
        }
        *reinterpret_cast<uint64_t*>(&key_tile[c][d]) = bits;
    }
    __syncthreads();
    IndexAccumulator low = {}, high = {};
    const int head = lane % 16;
    const int column = wave * 16 + (lane % 4) * 4 + head / 4;
    for (int d = lane / 16; d < 128; d += 4) {
        const float qa = __uint_as_float(uint32_t(query_tile[head][d]) << 16);
        const float qb = __uint_as_float(uint32_t(query_tile[head + 16][d]) << 16);
        const float key = __uint_as_float(uint32_t(key_tile[column][d]) << 16);
        low = __builtin_amdgcn_mmac_f32_16x16x4f32(qa, key, low);
        high = __builtin_amdgcn_mmac_f32_16x16x4f32(qb, key, high);
    }
    const float wa = weights[int64_t(row) * 32 + head];
    const float wb = weights[int64_t(row) * 32 + head + 16];
    for (int j = 0; j < 4; ++j) {
        const float value = index_head_sum(index_weight(low[j], wa), index_weight(high[j], wb));
        const int col = first + wave * 16 + lane / 16 * 4 + j;
        if (head == 0 && col < width) {
            const int64_t logical = index_position<Candidates>(blocks, block_offset, col);
            bool valid = logical >= 0 && logical < bound;
            if constexpr (Paged) {
                const int slot = valid ? physical_key<FromRequest>(slots, slot_offset, logical) : -1;
                valid = slot >= 0 && slot < key_count;
            }
            row_out[col] = valid ? value : -INFINITY;
        }
    }
    return;
}
#endif
}

torch::Tensor pack_ordered_mqa_keys(const torch::Tensor& k) {
    TORCH_CHECK(k.is_cuda() && k.scalar_type() == at::kBFloat16 && k.dim() == 2 &&
                (k.size(0) == 8192 || k.size(0) == 16384) && k.size(1) == 128 &&
                k.is_contiguous() && reinterpret_cast<uintptr_t>(k.data_ptr()) % 8 == 0,
                "expected contiguous, aligned BF16 MQA keys");
    const c10::cuda::CUDAGuard guard(k.device());
    TORCH_CHECK(std::string(at::cuda::getDeviceProperties(k.get_device())->gcnArchName).substr(0,6) == "gfx936",
                "packed ordered MQA keys require gfx936");
    auto result = torch::empty_like(k);
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
    pack_mqa_dense_rows<true><<<k.numel() / 1024, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const uint16_t*>(k.data_ptr()), static_cast<PackedDimensions*>(result.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
    return result;
}

torch::Tensor ordered_mqa_logits(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& weights,
    const torch::Tensor& lengths, int64_t width, const std::optional<torch::Tensor>& slots,
    const std::optional<torch::Tensor>& blocks, const std::optional<torch::Tensor>& packed_keys) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 &&
                q.size(1) == 32 && q.size(2) == 128 && q.is_contiguous(),
                "ordered_mqa_logits requires contiguous BF16 Q [rows,32,128]");
    const int64_t rows = q.size(0);
    const bool row_int8 = k.scalar_type() == at::kChar;
    TORCH_CHECK(!row_int8 || (slots && !packed_keys && !blocks),
                "packed INT8 rows require a physical-slot table");
    check_tensor(k, q, row_int8 ? at::kChar : at::kBFloat16, "k");
    check_tensor(weights, q, at::kFloat, "weights");
    check_tensor(lengths, q, at::kInt, "lengths");
    TORCH_CHECK(k.dim() == 2 && k.size(1) == (row_int8 ? 132 : 128) && k.is_contiguous() &&
                weights.dim() == 2 && weights.size(0) == rows && weights.size(1) == 32 && weights.is_contiguous() &&
                lengths.dim() == 1 && lengths.numel() == rows && lengths.is_contiguous(),
                "ordered_mqa_logits expects K [keys,128], weights [rows,32], lengths [rows]");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) % 8) == 0 &&
                (reinterpret_cast<uintptr_t>(k.data_ptr()) % (row_int8 ? 4 : 8)) == 0, "unaligned Q/K");
    for (const auto* table : {&slots, &blocks}) {
        if (!table->has_value()) continue;
        const auto& t = table->value();
        check_tensor(t, q, at::kInt, "index table");
        TORCH_CHECK(t.dim() == 2 && t.size(0) == rows && t.stride(1) == 1,
                    "index tables must be int32 [rows,columns] with unit column stride");
    }
    const int64_t logical = slots ? slots->size(1) : k.size(0);
    constexpr int64_t limit = std::numeric_limits<int>::max();
    TORCH_CHECK(width >= 0 && width <= limit - 64 && logical <= limit && k.size(0) <= limit &&
                (blocks ? width / 8 + (width % 8 != 0) <= blocks->size(1) : width <= logical),
                "invalid logical width, KV capacity or candidate table width");
    const c10::cuda::CUDAGuard device_guard(q.device());
    const auto* prop = at::cuda::getDeviceProperties(q.get_device());
    TORCH_CHECK(std::string(prop->gcnArchName).substr(0,6) == "gfx936" && rows <= prop->maxGridSize[1],
                "ordered_mqa_logits requires gfx936 and a supported row count");
    if (packed_keys) {
        check_tensor(*packed_keys, q, at::kBFloat16, "packed_keys");
        TORCH_CHECK(!slots && !blocks && rows == 256 && (width == 8192 || width == 16384) &&
                    k.size(0) == width && packed_keys->sizes() == k.sizes() && packed_keys->is_contiguous() &&
                    reinterpret_cast<uintptr_t>(packed_keys->data_ptr()) % 8 == 0, "invalid packed MQA keys");
    }
    auto out = torch::empty({rows,width}, q.options().dtype(at::kFloat));
    if (!out.numel()) return out;
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
    if (!slots && !blocks && rows == 256 && (width == 8192 || width == 16384) && width == k.size(0)) {
        auto packed_q = torch::empty_like(q);
        auto packed_k = packed_keys ? *packed_keys : pack_ordered_mqa_keys(k);
        auto stream = at::cuda::getCurrentCUDAStream(q.get_device());
        pack_mqa_dense_rows<false><<<q.numel() / 1024, 256, 0, stream>>>(
            static_cast<const uint16_t*>(q.data_ptr()), static_cast<PackedDimensions*>(packed_q.data_ptr()));
        dense_ordered_mqa_packed_kernel<<<dim3(width / 64, rows), 256, 0, stream>>>(
            static_cast<const PackedDimensions*>(packed_q.data_ptr()), static_cast<const PackedDimensions*>(packed_k.data_ptr()),
            weights.data_ptr<float>(), lengths.data_ptr<int>(), out.data_ptr<float>(), width);
        const auto status = hipGetLastError();
        TORCH_CHECK(status == hipSuccess, hipGetErrorString(status));
        return out;
    }
    auto launch = [&](auto paged, auto candidate, auto int8_rows) {
        const dim3 grid((width + 63) / 64, rows);
        paged_mqa_logits_bf16_ordered_kernel<decltype(paged)::value, decltype(candidate)::value, decltype(int8_rows)::value>
            <<<grid, 256, 0, at::cuda::getCurrentCUDAStream(q.get_device())>>>(
                static_cast<const uint16_t*>(q.data_ptr()), static_cast<const uint16_t*>(k.data_ptr()),
                weights.data_ptr<float>(), lengths.data_ptr<int>(),
                slots ? slots->data_ptr<int>() : nullptr, blocks ? blocks->data_ptr<int>() : nullptr,
                out.data_ptr<float>(), width, k.size(0), logical,
                slots ? slots->stride(0) : 0, blocks ? blocks->stride(0) : 0, {});
    };
    if (row_int8) {
        launch(std::true_type{}, std::false_type{}, std::true_type{});
    } else if (slots) {
        if (blocks) launch(std::true_type{}, std::true_type{}, std::false_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{});
    } else if (blocks) launch(std::false_type{}, std::true_type{}, std::false_type{});
    else launch(std::false_type{}, std::false_type{}, std::false_type{});
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, hipGetErrorString(status));
#endif
    return out;
}
std::vector<torch::Tensor> decode_request_paged_mqa_logits(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& weights,
    const torch::Tensor& positions, const torch::Tensor& requests, const torch::Tensor& valid,
    const torch::Tensor& table, int64_t width) {
    const int64_t rows = q.size(0);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 &&
                q.size(1) == 32 && q.size(2) == 128 && q.is_contiguous() &&
                reinterpret_cast<uintptr_t>(q.data_ptr()) % 8 == 0 && rows >= 1 && rows <= 4,
                "request paged MQA requires contiguous, aligned BF16 Q [1..4,32,128]");
    check_tensor(k, q, at::kChar, "k");
    check_tensor(weights, q, at::kFloat, "weights");
    check_tensor(valid, q, at::kBool, "valid");
    check_tensor(table, q, at::kInt, "request table");
    for (const auto* t : {&positions, &requests}) {
        TORCH_CHECK(t->device() == q.device() && (t->scalar_type() == at::kLong || t->scalar_type() == at::kInt)
                    && t->dim() == 1 && t->numel() == rows && t->is_contiguous(), "invalid position or request row");
    }
    constexpr int64_t limit = std::numeric_limits<int>::max();
    TORCH_CHECK(k.dim() == 2 && k.size(1) == 132 && k.size(0) <= limit && k.is_contiguous() &&
                reinterpret_cast<uintptr_t>(k.data_ptr()) % 4 == 0, "expected contiguous aligned INT8 K [keys,132]");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == rows && weights.size(1) == 32 && weights.is_contiguous()
                && valid.dim() == 1 && valid.numel() == rows && valid.is_contiguous(), "invalid gate or validity mask");
    TORCH_CHECK(width > 0 && width <= limit - 1280 && table.dim() == 2 && table.size(0) >= 1 &&
                table.size(0) <= limit && table.size(1) / 4 >= width && table.stride(1) == 1,
                "invalid request table or logical width");
    const c10::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(std::string(at::cuda::getDeviceProperties(q.get_device())->gcnArchName).substr(0, 6) == "gfx936",
                "request paged MQA requires gfx936");
    auto scores = torch::empty({rows, width}, q.options().dtype(at::kFloat));
    auto lengths = torch::empty({rows}, q.options().dtype(at::kInt));
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
    DecodeRequestRows state{requests.data_ptr(), positions.data_ptr(), valid.data_ptr<bool>(), lengths.data_ptr<int>(),
                            static_cast<int>(table.size(0)), requests.scalar_type() == at::kLong,
                            positions.scalar_type() == at::kLong};
    paged_mqa_logits_bf16_ordered_kernel<true, false, true, true>
        <<<dim3((width + 63) / 64, rows), 256, 0, at::cuda::getCurrentCUDAStream(q.get_device())>>>(
            static_cast<const uint16_t*>(q.data_ptr()), static_cast<const uint16_t*>(k.data_ptr()),
            weights.data_ptr<float>(), nullptr, table.data_ptr<int>(), nullptr, scores.data_ptr<float>(), width,
            k.size(0), width, table.stride(0), 0, state);
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, hipGetErrorString(status));
#endif
    return {scores, lengths};
}
}
