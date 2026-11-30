// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef HIP_ENABLE_WARP_SYNC_BUILTINS
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#endif
#include "paged_mqa_logits.h"
#include "paged_mqa_logits_int8_impl.hpp"
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAException.h>
#include <limits>
#include <string_view>

namespace lightop {
namespace deep_gemm {
namespace {

// The MMAC and subgroup layout below require gfx936 wave64. Cache the
// hardware check per host thread/device, including when called via lightop.op.
void require_x3_index_device(int device) {
    static thread_local int checked = -1;
    if (device != checked) {
        hipDeviceProp_t prop{};
        TORCH_CHECK(hipGetDeviceProperties(&prop, device) == hipSuccess, "cannot read X3 index device");
        const std::string_view name(prop.gcnArchName);
        TORCH_CHECK(name.substr(0, name.find(':')) == "gfx936" && prop.warpSize == 64,
                    "X3 native paged INT8 index requires gfx936 wave64");
        checked = device;
    }
}

__device__ __forceinline__ int64_t load_index(const void* base, bool wide, int64_t offset) {
    return wide ? static_cast<const int64_t*>(base)[offset] : static_cast<const int32_t*>(base)[offset];
}

// LightOp's paged INT8 MMAC maps one wave to 16 physical keys and 16 heads.
// X3 uses the same mapping twice for H32, gathering rows from its ratio-4 token
// table and reading K and scale through separate (possibly interleaved) views.
template<typename TableIndex>
__global__ void x3_paged_mqa_logits_int8_kernel(
        const int8_t* __restrict__ q, const int8_t* __restrict__ keys, const float* __restrict__ scales,
        const float* __restrict__ weights, const void* positions, bool wide_pos, const void* requests,
        bool wide_req, const bool* __restrict__ valid, const TableIndex* __restrict__ table,
        int64_t num_requests, int64_t table_stride, int64_t slots, int64_t key_stride, int64_t scale_stride,
        int width, int batch, float* __restrict__ scores, int32_t* __restrict__ lengths) {
    const int row = blockIdx.z * gridDim.y + blockIdx.y;
    if (row >= batch) return;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int token = lane % 16, part = lane / 16;
    const int first = blockIdx.x * 64 + wave * 16;
    const int64_t req = load_index(requests, wide_req, row);
    const int64_t pos = load_index(positions, wide_pos, row);
    const int64_t last = int64_t(width) * 4 - 1;
    const int length = valid[row] && req >= 0 && req < num_requests && pos >= 0
        ? static_cast<int>(((pos < last ? pos : last) + 1) / 4) : 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) lengths[row] = length;
    // The selector masks by length; the suffix in scores is unspecified.
    if (first >= length) return;
    const int col = first + token;
    const int64_t raw = col < length ? table[req * table_stride + int64_t(col) * 4 + 3] : -1;
    const int64_t slot = raw >= 0 ? raw / 4 : -1;
    const bool keep = slot >= 0 && slot < slots;

    int32x4_t dots[2] = {};
#pragma unroll
    for (int stage = 0; stage < 2; ++stage) {
        const int segment = stage * 64 + part * 16;
        i8x16_t key = {};
        if (keep) __builtin_memcpy(&key, keys + slot * key_stride + segment, sizeof(key));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            i8x16_t query;
            __builtin_memcpy(&query, q + int64_t(row) * 4096 + (half * 16 + token) * 128 + segment, sizeof(query));
            builtin_i8_mmac(key.front, query.front, dots[half]);
            builtin_i8_mmac(key.rear, query.rear, dots[half]);
        }
    }
    // The ordinary paged epilogue reduces four partial sums. X3 shares the
    // head-by-head FP32 FMA order with prefill, including at Top256 ties.
    float sum = 0.f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int item = 0; item < 4; ++item) {
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                int dot = __shfl(dots[half][item], group * 16 + token, 64);
                float w = weights[row * 32 + half * 16 + item * 4 + group];
                sum = fmaf(fmaxf(static_cast<float>(dot), 0.f), w, sum);
            }
        }
    }
    if (part == 0 && col < length) {
        scores[int64_t(row) * width + col] = keep ? sum * scales[slot * scale_stride] : -INFINITY;
    }
}

// The selector already sorts logical IDs. Compact holes in that order, with
// the padding on the left as in the prefill Top256 contract.
__global__ void x3_paged_filter_top256_kernel(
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
__global__ void x3_index_rms_squares_kernel(const T* x, float* squares, int64_t n) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) {float v=static_cast<float>(x[i]); squares[i]=v*v;}
}

template<typename T>
__global__ void x3_index_rms_output_kernel(const T* x, const float* mean, T* out,
                                            int cols, int64_t n, float eps) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) {
        float inverse=static_cast<float>(1.0/sqrt(static_cast<double>(mean[i/cols]+eps)));
        out[i]=static_cast<T>(static_cast<float>(x[i])*inverse);
    }
}

} // namespace

torch::Tensor x3_filter_paged_top256(const torch::Tensor& ids, const torch::Tensor& scores,
                                   const torch::Tensor& lengths) {
    TORCH_CHECK(ids.is_cuda() && ids.dim()==2 && ids.size(1)==256 && ids.is_contiguous() &&
                ids.scalar_type()==at::kLong && scores.device()==ids.device() &&
                scores.dim()==2 && scores.size(0)==ids.size(0) && scores.is_contiguous() &&
                scores.scalar_type()==at::kFloat && lengths.device()==ids.device() &&
                lengths.dim()==1 && lengths.size(0)==ids.size(0) && lengths.is_contiguous() &&
                lengths.scalar_type()==at::kInt, "invalid X3 Top256 inputs");
    const c10::DeviceGuard guard(ids.device());
    require_x3_index_device(ids.get_device());
    auto output=torch::empty_like(ids);
    if (ids.size(0)) x3_paged_filter_top256_kernel<<<ids.size(0),64,0,at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int64_t>(),scores.data_ptr<float>(),lengths.data_ptr<int32_t>(),
        scores.size(1),output.data_ptr<int64_t>());
    TORCH_CHECK(hipGetLastError()==hipSuccess,"X3 Top256 filter launch failed");
    return output;
}

torch::Tensor x3_index_rms(const torch::Tensor& x, double eps) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.is_contiguous() && x.size(1)>0 &&
                (x.scalar_type()==at::kFloat || x.scalar_type()==at::kBFloat16), "invalid X3 index RMS input");
    const c10::DeviceGuard guard(x.device());
    require_x3_index_device(x.get_device());
    auto out=torch::empty_like(x);
    if (!x.numel()) return out;
    auto squares=torch::empty(x.sizes(),x.options().dtype(at::kFloat));
    auto stream=at::cuda::getCurrentCUDAStream();
    const auto grid=(x.numel()+255)/256;
    auto apply=[&](auto ptr) {
        x3_index_rms_squares_kernel<<<grid,256,0,stream>>>(ptr,squares.data_ptr<float>(),x.numel());
        auto means=squares.mean(-1,true);
        using value_type=std::remove_pointer_t<decltype(ptr)>;
        x3_index_rms_output_kernel<<<grid,256,0,stream>>>(ptr,means.data_ptr<float>(),out.data_ptr<value_type>(),
                                                          x.size(1),x.numel(),static_cast<float>(eps));
    };
    if(x.scalar_type()==at::kFloat) apply(x.data_ptr<float>()); else apply(x.data_ptr<at::BFloat16>());
    TORCH_CHECK(hipGetLastError()==hipSuccess,"X3 index RMS launch failed");
    return out;
}

std::vector<torch::Tensor> x3_paged_mqa_logits_int8(
        const torch::Tensor& q, const torch::Tensor& keys, const torch::Tensor& scales,
        const torch::Tensor& weights, const torch::Tensor& positions, const torch::Tensor& requests,
        const torch::Tensor& valid, const torch::Tensor& table, int64_t width) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type()==at::kChar && q.dim()==3 && q.size(1)==32 &&
                q.size(2)==128 && q.is_contiguous(), "expected contiguous INT8 queries [B,32,128]");
    const int64_t batch=q.size(0);
    TORCH_CHECK(batch>0 && batch<=std::numeric_limits<int32_t>::max()/256 && width>0 && width<=std::numeric_limits<int32_t>::max()/4,
                "unsupported X3 index batch or width");
    for (const auto* v : {&keys,&scales,&weights,&positions,&requests,&valid,&table})
        TORCH_CHECK(v->device()==q.device(), "X3 MQA operands must share one GPU");
    TORCH_CHECK(keys.scalar_type()==at::kChar && keys.dim()==2 && keys.size(1)==128 &&
                keys.stride(1)==1 && keys.stride(0)>=128 && scales.scalar_type()==at::kFloat &&
                scales.dim()==1 && scales.size(0)==keys.size(0) && scales.stride(0)>0,
                "expected strided INT8 keys and FP32 row scales");
    TORCH_CHECK(weights.scalar_type()==at::kFloat && weights.dim()==2 && weights.size(0)==batch &&
                weights.size(1)==32 && weights.is_contiguous(), "invalid X3 index weights");
    auto integer=[](const torch::Tensor& t){return t.scalar_type()==at::kInt || t.scalar_type()==at::kLong;};
    TORCH_CHECK(integer(positions) && integer(requests) && valid.scalar_type()==at::kBool &&
                integer(table) && table.dim()==2 && table.size(1)>=width*4 && table.stride(1)==1 &&
                table.stride(0)>=width*4, "invalid X3 positions, request table or lengths");
    for (const auto* v : {&positions,&requests,&valid})
        TORCH_CHECK(v->dim()==1 && v->size(0)==batch && v->is_contiguous(),"invalid X3 batch metadata");
    const c10::DeviceGuard guard(q.device());
    require_x3_index_device(q.get_device());
    auto scores=torch::empty({batch,width},q.options().dtype(at::kFloat));
    auto lengths=torch::empty({batch},q.options().dtype(at::kInt));
    const int grid_rows=static_cast<int>(std::min<int64_t>(batch,65535));
    const dim3 grid((width+63)/64,grid_rows,(batch+grid_rows-1)/grid_rows);
    auto stream=at::cuda::getCurrentCUDAStream();
    auto launch=[&](auto table_ptr) {
        x3_paged_mqa_logits_int8_kernel<<<grid,256,0,stream>>>(
            q.data_ptr<int8_t>(), keys.data_ptr<int8_t>(), scales.data_ptr<float>(), weights.data_ptr<float>(),
            positions.data_ptr(), positions.scalar_type()==at::kLong, requests.data_ptr(),
            requests.scalar_type()==at::kLong, valid.data_ptr<bool>(), table_ptr,table.size(0),table.stride(0),
            keys.size(0),keys.stride(0),scales.stride(0),width,batch,scores.data_ptr<float>(),lengths.data_ptr<int32_t>());
    };
    if(table.scalar_type()==at::kInt) launch(table.data_ptr<int32_t>()); else launch(table.data_ptr<int64_t>());
    TORCH_CHECK(hipGetLastError()==hipSuccess, "X3 paged MQA launch failed");
    return {scores,lengths};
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
