// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/AccumulateType.h>
#include <ATen/cuda/detail/IndexUtils.cuh>
#include <ATen/cuda/detail/TensorInfo.cuh>
#include <c10/cuda/CUDAMathCompat.h>

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <ATen/native/cuda/Loops.cuh>

#include "hip/hip_fp16.h"
#include "hip/hip_bf16.h"
#include "hip/hip_runtime.h"

#include "../include/reduce.h"

namespace at {
namespace native {
    using bf16_t = __hip_bfloat16;

    static __device__ inline uint16_t f32_to_bf16(float f){
  
        uint32_t u = *(uint32_t*)(&f);
        u += 0x7fff + ((u >> 16) & 1); 
        return u>>16;
    
    }

    // Warp级别的reduce操作
    template <typename T>
    __inline__ __device__ T warp_reduce_max(T val) {
        for (int offset = C10_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            T other = WARP_SHFL_DOWN(val, offset);
            val = (val > other) ? val : other;
        }
        return val;
    }

    template <typename T>
    __inline__ __device__ T warp_reduce_min(T val) {
        for (int offset = C10_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            T other = WARP_SHFL_DOWN(val, offset);
            val = (val < other) ? val : other;
        }
        return val;
    }

    // 前向量化kernel：bf16 -> int8 (非对称量化) 适用于bs<=1024
    template<int VEC = 8, int HEADN = 10>
    __global__ void __launch_bounds__(1024) quantize_int8_small_kernel(
        const bf16_t* __restrict__ input,          // [bs_seq, head_num, head_dim]
        int8_t* __restrict__ output,               // [bs_seq, head_num, head_dim]
        bf16_t* __restrict__ scale_zero,           // [bs_seq, head_num, 2]
        const int bs_seq,
        const int head_num,
        const int head_dim
    ) {
        const int batch_idx = blockIdx.x;
        int tid = threadIdx.x;
        int warp_id = tid / C10_WARP_SIZE;
        int lane_id = tid % C10_WARP_SIZE;
    
        const bf16_t* input_ptr = input + batch_idx * head_num * head_dim + warp_id * head_dim;
        int8_t* output_ptr = output + batch_idx * head_num * head_dim + warp_id * head_dim;
        bf16_t* scale_zero_ptr = scale_zero + batch_idx * head_num * 2 + warp_id * 2;
        
        float input_val = float(input_ptr[lane_id]);
        float local_max = input_val;
        float local_min = input_val;
  
        // Warp内reduce 找最大和最小值
        local_max = warp_reduce_max(local_max);
        local_min = warp_reduce_min(local_min);

        // 只有线程0拿到最大和最小值
        local_max = __shfl_sync(0xffffffffffffffff, local_max, 0);
        local_min = __shfl_sync(0xffffffffffffffff, local_min, 0);


        float scale = (local_max - local_min) / 255.0f;
        scale = fmaxf(scale, 1e-8f);  // 防止除0
        int zero = int(-local_min / scale);
        float q_tmp_data = int(input_val / scale) + zero; //待验证 是否需要中转int32舍去尾数
        q_tmp_data = fminf(fmaxf(q_tmp_data, 0.0f), 255.0f);
        int8_t q_data = static_cast<int8_t>(static_cast<int>(q_tmp_data) - 128);


        //写回数据
        output_ptr[lane_id] = q_data;
        if(lane_id == 0){
            scale_zero_ptr[0] = f32_to_bf16(scale);
            scale_zero_ptr[1] = f32_to_bf16(zero);
        }
        
    }

    // 针对大shape m>1024
    template<int WARP_SIZE = 4, int VEC = 8>
    __global__ void __launch_bounds__(1024) quantize_int8_large_kernel(
        const bf16_t* __restrict__ input,          // [bs_seq, head_num, head_dim]
        int8_t* __restrict__ output,               // [bs_seq, head_num, head_dim]
        bf16_t* __restrict__ scale_zero,           // [bs_seq, head_num, 2]
        const int bs_seq,
        const int head_num,
        const int bs_head,                         // bs_head = bs_seq*head_num
        const int head_dim
    ) {
        //using vec_bf16_8 = __attribute__((__vector_size__(8 * sizeof(uint16_t)))) unsigned short;
        using bf16_8 = __attribute__((__vector_size__(VEC * sizeof(uint16_t)))) unsigned short;
        using int8_8 = __attribute__((__vector_size__(VEC * sizeof(int8_t)))) int8_t;
        const int bidx = blockIdx.x;
        int tid = threadIdx.x;
        int warp_id = tid / C10_WARP_SIZE; 
        int lane_id = tid % C10_WARP_SIZE;
        constexpr int thread_dim = 64/VEC;  //64/vec=8  64个元素在8个线程里面
        constexpr int WARP_DIM = WARP_SIZE * 64;
        using float_8 = __attribute__((__vector_size__(thread_dim * sizeof(float)))) float;
        int dim_id = tid / thread_dim;
        int dim_lane_id = tid % thread_dim;
        
        // if(bidx * WARP_DIM * VEC + tid * VEC > bs_head*head_dim) //加了后能保证精度 但会造成线程束分化
        //     return;

        const bf16_t* input_ptr = input + bidx * WARP_DIM * VEC + tid * VEC;
        int8_t* output_ptr = output + bidx * WARP_DIM * VEC + tid * VEC;
        bf16_t* scale_zero_ptr = scale_zero +  bidx * WARP_DIM * VEC / 64 * 2 + (tid * VEC / 64) * 2;
        __shared__ float s_max[WARP_SIZE*64/thread_dim][thread_dim + 2];
        __shared__ float s_min[WARP_SIZE*64/thread_dim][thread_dim + 2];
        const bf16_8 input_vec = *reinterpret_cast<const bf16_8*>(input_ptr);
        const bf16_t* input_vec8 = reinterpret_cast<const bf16_t*>(&input_vec);
        int8_8 output_vec8;

        // bf16_t local_max = input_vec8[0];
        // bf16_t local_min = input_vec8[0];
        // // 30%的性能提升
        // for(int i = 1; i < VEC; i++){
        //     local_max = local_max > input_vec8[i] ? local_max : input_vec8[i];
        //     local_min = local_min < input_vec8[i] ? local_min : input_vec8[i];
        // }
        // // 拷贝到lds 34%的提升
        // s_max[dim_id][dim_lane_id+2] = float(local_max);
        // s_min[dim_id][dim_lane_id+2] = float(local_min);
        // __syncthreads();

    /////////////////////////
        

        float local_max = input_vec8[0];
        float local_min = input_vec8[0];
        // 30%的性能提升
        for(int i = 1; i < VEC; i++){
            local_max = local_max > float(input_vec8[i]) ? local_max : float(input_vec8[i]);
            local_min = local_min < float(input_vec8[i]) ? local_min : float(input_vec8[i]);
        }

        // 拷贝到lds 34%的提升  max和min合并成一个fp32_2来处理 尝试后没提升
        s_max[dim_id][dim_lane_id+2] = local_max;
        s_min[dim_id][dim_lane_id+2] = local_min;
        __syncthreads();


        // 计算head_dim维度最大和最小值 7%的提升
        // if(dim_lane_id == 0){
        //     s_max[dim_id][0] = s_max[dim_id][2];
        //     s_min[dim_id][1] = s_min[dim_id][2];
        //     for(int i = 1; i < thread_dim; i++){
        //         s_max[dim_id][0] = s_max[dim_id][i+2] > s_max[dim_id][0] ? s_max[dim_id][i+2] : s_max[dim_id][0];
        //         s_min[dim_id][1] = s_min[dim_id][i+2] < s_min[dim_id][1] ? s_min[dim_id][i+2] : s_min[dim_id][1];
        //     }
        // }

        if(dim_lane_id == 0){
            float_8 max_vec8 = *(float_8*)(&s_max[dim_id][2]);
            float_8 min_vec8 = *(float_8*)(&s_min[dim_id][2]);

            s_max[dim_id][0] = max_vec8[0];
            s_min[dim_id][1] = min_vec8[0];
            for(int i = 1; i < thread_dim; i++){
                s_max[dim_id][0] = max_vec8[i] > s_max[dim_id][0] ? max_vec8[i] : s_max[dim_id][0];
                s_min[dim_id][1] = min_vec8[i] < s_min[dim_id][1] ? min_vec8[i] : s_min[dim_id][1];
            }
        }
        __syncthreads();

        float val_max = s_max[dim_id][0];
        float val_min = s_min[dim_id][1];
        float scale = (val_max - val_min) / 255.0f;
        scale = fmaxf(scale, 1e-8f);  // 防止除0
        int zero = int(-val_min / scale);

        #pragma unroll
        for(int i = 0; i < VEC; i++){
            float q_tmp_data = float(input_vec8[i]);

            q_tmp_data = int(q_tmp_data / scale) + zero; //待验证 是否需要中转int32舍去尾数
            q_tmp_data = fminf(fmaxf(q_tmp_data, 0.0f), 255.0f);
            output_vec8[i] = static_cast<int8_t>(static_cast<int>(q_tmp_data) - 128);

        }
        *reinterpret_cast<int8_8*>(output_ptr) = output_vec8;

        if(dim_lane_id == 0){
            scale_zero_ptr[0] = f32_to_bf16(scale);
            scale_zero_ptr[1] = f32_to_bf16(zero);
        }
    }

    // 反向反量化kernel：int8 -> bf16 small
    template<int VEC = 8>
    __global__ void __launch_bounds__(1024) dequantize_int8_kernel(
        const int8_t* __restrict__ input,          // [bs_seq, head_num, head_dim]
        const bf16_t* __restrict__ scale_zero,     // [bs_seq, head_num, 2]
        bf16_t* __restrict__ output,               // [bs_seq, head_num, head_dim]
        const int bs_seq,
        const int head_num,
        const int head_dim
    ) {
        const int batch_idx = blockIdx.x;
        int tid = threadIdx.x;
        int warp_id = tid / C10_WARP_SIZE;
        int lane_id = tid % C10_WARP_SIZE;

        const int8_t* input_ptr = input + batch_idx * head_num * head_dim + warp_id * head_dim;
        bf16_t* output_ptr = output + batch_idx * head_num * head_dim + warp_id * head_dim;
        const bf16_t* scale_zero_ptr = scale_zero + batch_idx * head_num * 2 + warp_id * 2;

        int8_t input_data = input_ptr[lane_id];
        bf16_t scale = scale_zero_ptr[0];
        bf16_t zero = scale_zero_ptr[1];
        float tmp_out = (int(input_data) + 128 - int(zero)) * float(scale);
        bf16_t outptut_data = f32_to_bf16(tmp_out);

        output_ptr[lane_id] = outptut_data;
    }

    template<int WARP_SIZE = 4, int VEC = 8>
    __global__ void __launch_bounds__(1024) dequantize_int8_large_kernel(
        const int8_t* __restrict__ input,          // [bs_seq, head_num, head_dim]
        const bf16_t* __restrict__ scale_zero,     // [bs_seq, head_num, 2]
        bf16_t* __restrict__ output,               // [bs_seq, head_num, head_dim]
        const int bs_seq,
        const int head_num,
        const int bs_head,
        const int head_dim
    ) {
        using bf16_8 = __attribute__((__vector_size__(VEC * sizeof(uint16_t)))) unsigned short;
        using bf16_2 = __attribute__((__vector_size__(2 * sizeof(uint16_t)))) unsigned short;
        using int8_8 = __attribute__((__vector_size__(VEC * sizeof(int8_t)))) int8_t;
        const int bidx = blockIdx.x;
        int tid = threadIdx.x;
        int warp_id = tid / C10_WARP_SIZE; 
        int lane_id = tid % C10_WARP_SIZE;
        constexpr int thread_dim = 64/VEC;  //64/vec=8  64个元素在4个线程里面
        constexpr int WARP_DIM = WARP_SIZE * 64;
        int dim_id = tid / thread_dim;
        int dim_lane_id = tid % thread_dim;
    
        const int8_t* input_ptr = input + bidx * WARP_DIM * VEC + tid * VEC;
        bf16_t* output_ptr = output + bidx * WARP_DIM * VEC + tid * VEC;

//////////////////////////////////////////////////////////////////////////////////////////////////////
        const bf16_t* scale_zero_ptr = scale_zero +  bidx * WARP_DIM * VEC / 64 * 2;
        constexpr int scale_size = WARP_DIM * VEC / 64 * 2;
        __shared__ bf16_t s_scale_zero[scale_size];  // 256 * 8 / 64 * 2 = 16

        for(int i = tid * VEC; i < scale_size; i += WARP_DIM * VEC){
            *(bf16_8*)(s_scale_zero + i) = *(bf16_8*)(scale_zero_ptr + i);
        }
        __syncthreads();
        bf16_t reg_scale_zero[2];
        *(bf16_2*)(reg_scale_zero) = *(bf16_2*)(s_scale_zero + tid * VEC / 64 * 2);

        const int8_8 input_vec8 = *reinterpret_cast<const int8_8*>(input_ptr);
        bf16_8 output_vec8;
        #pragma unroll
        for(int i = 0; i < VEC; i++){
            float tmp_out = (int(input_vec8[i]) + 128 - int(reg_scale_zero[1])) * float(reg_scale_zero[0]);
            output_vec8[i] = f32_to_bf16(tmp_out);
        }
        *reinterpret_cast<bf16_8*>(output_ptr) = output_vec8;
///////////////////////////////////////////////////////////////////////////////////////////
        // const bf16_t* scale_zero_ptr = scale_zero +  bidx * WARP_DIM * VEC / 64 * 2 + (tid * VEC / 64) * 2;
        // const int8_8 input_vec8 = *reinterpret_cast<const int8_8*>(input_ptr);
        // bf16_8 output_vec8;
        // // 拷贝时间 10%
        // const bf16_t scale = scale_zero_ptr[0];
        // const bf16_t zero = scale_zero_ptr[1];
        // #pragma unroll
        // for(int i = 0; i < VEC; i++){
        //     float tmp_out = (int(input_vec8[i]) + 128 - int(zero)) * float(scale);
        //     //float tmp_out = int(input_vec8[i] + 128 - zero) * float(scale);
        //     output_vec8[i] = f32_to_bf16(tmp_out);
        // }
        // *reinterpret_cast<bf16_8*>(output_ptr) = output_vec8;
    }

    // Python绑定：前向量化
    void destindex_copy_quantize_int8_cuda(
        const torch::Tensor& input,           // [bs_seq, head_num, head_dim], bf16
        torch::Tensor& scale_zero,             // [bs_seq, head_num, 2], bf16
        torch::Tensor& output                // [bs_seq, head_num, head_dim], int8
    ) {
        auto device = input.device();
        auto stream = at::cuda::getCurrentCUDAStream();

        int bs_seq = input.size(0);
        int head_num = input.size(1);
        int head_dim = input.size(2);
        int bs_head = bs_seq * head_num;

        // dim3 grid(bs_seq);
        // dim3 block(head_num*64);
        // quantize_int8_asym_kernel<8><<<grid, block, 0, stream>>>(
        //     reinterpret_cast<const bf16_t*>(input.data_ptr()),
        //     output.data_ptr<int8_t>(),
        //     reinterpret_cast<bf16_t*>(scale_zero.data_ptr()),
        //     bs_seq,
        //     head_num,
        //     head_dim
        // );

        constexpr int WARP_SIZE = 4;
        constexpr int VEC = 16;  // 16更快
        int grid_num = (bs_head*head_dim + WARP_SIZE * 64 * VEC - 1) / (WARP_SIZE * 64*VEC);
        dim3 grid(grid_num);
        dim3 block(WARP_SIZE * 64);
        quantize_int8_large_kernel<WARP_SIZE, VEC><<<grid, block, 0, stream>>>(
            reinterpret_cast<const bf16_t*>(input.data_ptr()),
            output.data_ptr<int8_t>(),
            reinterpret_cast<bf16_t*>(scale_zero.data_ptr()),
            bs_seq,
            head_num,
            bs_head,
            head_dim
        );

    }

    // Python绑定：反向反量化
    void destindex_dequantize_int8_cuda(
        const torch::Tensor& input,           // [bs_seq, head_num, head_dim], int8
        const torch::Tensor& scale_zero,      // [bs_seq, head_num, 2], bf16
        torch::Tensor& output                 // [bs_seq, head_num, head_dim], bf16
    ) {
        auto device = input.device();
        auto stream = at::cuda::getCurrentCUDAStream();

        int bs_seq = input.size(0);
        int head_num = input.size(1);
        int head_dim = input.size(2);
        int bs_head = bs_seq * head_num;

        // dim3 grid(bs_seq);
        // dim3 block(head_num*64);
        // dequantize_int8_kernel<8><<<grid, block, 0, stream>>>(
        //     input.data_ptr<int8_t>(),
        //     reinterpret_cast<const bf16_t*>(scale_zero.data_ptr()),
        //     reinterpret_cast<bf16_t*>(output.data_ptr()),
        //     bs_seq,
        //     head_num,
        //     head_dim
        // );

        constexpr int WARP_SIZE = 4;
        constexpr int VEC = 8;
        int grid_num = (bs_head*head_dim + WARP_SIZE * 64 * VEC - 1) / (WARP_SIZE * 64 * VEC);
        dim3 grid(grid_num);
        dim3 block(WARP_SIZE * 64);
        dequantize_int8_large_kernel<WARP_SIZE, VEC><<<grid, block, 0, stream>>>(
            input.data_ptr<int8_t>(),
            reinterpret_cast<const bf16_t*>(scale_zero.data_ptr()),
            reinterpret_cast<bf16_t*>(output.data_ptr()),
            bs_seq,
            head_num,
            bs_head,
            head_dim
        );
    }


template <typename SlotT>
__global__ void store_paged_index_int8_128_kernel(
    const uint16_t* __restrict__ src,
    int8_t* __restrict__ dst_q,
    float* __restrict__ dst_s,
    const SlotT* __restrict__ slots,
    const uint8_t* __restrict__ valid,
    int rows,
    int64_t src_stride,
    int64_t dst_stride) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (row >= rows) return;
    if (!valid[row]) return;
    const int64_t slot = static_cast<int64_t>(slots[row]);
    if (slot < 0) return;

    const uint16_t* srow = src + static_cast<int64_t>(row) * src_stride + lane * 2;
    uint32_t packed = *reinterpret_cast<const uint32_t*>(srow);
    uint32_t u0 = (packed & 0xFFFFu) << 16;
    uint32_t u1 = (packed & 0xFFFF0000u);
    float x0 = __uint_as_float(u0);
    float x1 = __uint_as_float(u1);

    float amax = fmaxf(fabsf(x0), fabsf(x1));
    #pragma unroll
    for (int d = 32; d > 0; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, d));
    }
    amax = fmaxf(amax, 1.0e-10f);
    float scale = amax / 127.0f;
    float inv_scale = 127.0f / amax;

    float v0 = x0 * inv_scale;
    float v1 = x1 * inv_scale;
    float r0 = (v0 >= 0.0f) ? floorf(v0 + 0.5f) : ceilf(v0 - 0.5f);
    float r1 = (v1 >= 0.0f) ? floorf(v1 + 0.5f) : ceilf(v1 - 0.5f);
    int8_t q0 = static_cast<int8_t>(fminf(fmaxf(r0, -127.0f), 127.0f));
    int8_t q1 = static_cast<int8_t>(fminf(fmaxf(r1, -127.0f), 127.0f));
    uint16_t qpack = static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
                     (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
    *reinterpret_cast<uint16_t*>(dst_q + slot * dst_stride + lane * 2) = qpack;
    if (lane == 0) dst_s[slot] = scale;
#else
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    if (!valid[row]) return;
    const int64_t slot = static_cast<int64_t>(slots[row]);
    if (slot < 0) return;
    const uint16_t* srow = src + static_cast<int64_t>(row) * src_stride + lane * 4;
    float vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = static_cast<uint32_t>(srow[i]) << 16;
        vals[i] = __uint_as_float(u);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    }
    amax = fmaxf(amax, 1.0e-10f);
    float scale = amax / 127.0f;
    float inv_scale = 127.0f / amax;
    int8_t* drow = dst_q + slot * dst_stride + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = vals[i] * inv_scale;
        float r = (v >= 0.0f) ? floorf(v + 0.5f) : ceilf(v - 0.5f);
        drow[i] = static_cast<int8_t>(fminf(fmaxf(r, -127.0f), 127.0f));
    }
    if (lane == 0) dst_s[slot] = scale;
#endif
}

void store_paged_index_int8(
    const torch::Tensor& values,
    torch::Tensor& dst_q,
    torch::Tensor& dst_s,
    const torch::Tensor& slots,
    const torch::Tensor& valid) {
    TORCH_CHECK(values.is_cuda() && dst_q.is_cuda() && dst_s.is_cuda() && slots.is_cuda() && valid.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(values.scalar_type() == at::kBFloat16 && values.dim() == 2 && values.size(1) == 128 && values.stride(1) == 1,
                "values must be row-contiguous BF16 [M, 128]");
    TORCH_CHECK(dst_q.scalar_type() == at::kChar && dst_q.dim() == 2 && dst_q.size(1) == 128 && dst_q.stride(1) == 1,
                "dst_q must be row-contiguous int8 [N, 128]");
    TORCH_CHECK(dst_s.scalar_type() == at::kFloat && dst_s.dim() == 1 && dst_s.is_contiguous(),
                "dst_s must be contiguous float32 [N]");
    const int64_t rows = values.size(0);
    if (rows == 0) return;
    TORCH_CHECK(slots.dim() == 1 && slots.size(0) == rows && slots.is_contiguous(),
                "slots must be contiguous 1D");
    TORCH_CHECK(valid.dim() == 1 && valid.size(0) == rows && valid.is_contiguous() &&
                (valid.scalar_type() == at::kBool || valid.scalar_type() == at::kByte),
                "valid must be contiguous bool/uint8 1D");
    auto stream = at::cuda::getCurrentCUDAStream();
    const int grid = static_cast<int>((rows + 3) / 4);
    const uint8_t* valid_ptr = reinterpret_cast<const uint8_t*>(valid.data_ptr());
    if (slots.scalar_type() == at::kLong) {
        store_paged_index_int8_128_kernel<int64_t><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(values.data_ptr()),
            dst_q.data_ptr<int8_t>(),
            dst_s.data_ptr<float>(),
            slots.data_ptr<int64_t>(),
            valid_ptr,
            static_cast<int>(rows),
            values.stride(0),
            dst_q.stride(0));
    } else {
        TORCH_CHECK(slots.scalar_type() == at::kInt, "slots must be int32 or int64");
        store_paged_index_int8_128_kernel<int32_t><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(values.data_ptr()),
            dst_q.data_ptr<int8_t>(),
            dst_s.data_ptr<float>(),
            slots.data_ptr<int32_t>(),
            valid_ptr,
            static_cast<int>(rows),
            values.stride(0),
            dst_q.stride(0));
    }
}

} // namespace native
} // namespace at

