// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hipcub/hipcub.hpp>
#include <hip/hip_fp16.h>

namespace lightop::mqa_int8 {
static __global__ __launch_bounds__(256) void gather_mqa_uniform_sample(
    const uint4* keys, const float* scales, uint4* sampled_keys,
    float* sampled_scales, int count, int stride, int center) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < count*8) { uint4 value;__builtin_memcpy(&value,keys+int64_t(center+(i/8)*stride)*8+i%8,sizeof(value));sampled_keys[i]=value; }
    if (i < count) sampled_scales[i] = scales[center+i*stride];
}
static __global__ void mqa_sample_bounds(const int* starts, const int* ends,
    int* sample_starts, int* sample_ends, int rows, int count, int stride, int center) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row < rows) {
        const int begin = max(0,min(count,(starts[row]-center+stride-1)/stride));
        const int end = max(begin,min(count,max(0,(ends[row]-center+stride-1)/stride)));
        sample_starts[row] = begin;
        sample_ends[row] = end;
    }
}
template<bool Parallel>
static __global__ __launch_bounds__(256) void mqa_sample_histogram_gate(
    const float* scores, const int* starts, const int* ends,
    const int* sample_starts, const int* sample_ends, int samples, int target,
    float* gates, int* counts) {
    using FloatReduce = hipcub::BlockReduce<float,256>;
    using IntReduce = hipcub::BlockReduce<int,256>;
    using IntScan = hipcub::BlockScan<int,256>;
    __shared__ union { FloatReduce::TempStorage f; IntReduce::TempStorage i; IntScan::TempStorage scan; } temporary;
    __shared__ int selected_bin;
    __shared__ int histogram[2048];
    __shared__ float reference;
    __shared__ int count;
    const int tid=threadIdx.x, row=blockIdx.x;
    const int begin=sample_starts[row],end=sample_ends[row];
    const float* input=scores+int64_t(row)*samples;
    for(int bin=tid;bin<2048;bin+=256) histogram[bin]=0;
    const float first=tid<samples && tid>=begin && tid<end && isfinite(input[tid]) ? input[tid] : -__builtin_inff();
    const float ref=FloatReduce(temporary.f).Reduce(first,hipcub::Max());
    if(tid==0) reference=isfinite(ref)?ref:0.f;
    __syncthreads();
    int local=0;
    for(int i=begin+tid;i<end;i+=256) {
        const float value=input[i];
        if(isfinite(value)) {
            const uint32_t half=__half_as_ushort(__float2half_rd(value-reference));
            const uint32_t ordered=half&0x8000u?(~half&65535u):(half^0x8000u);
            atomicAdd(histogram+(ordered>>5),1);++local;
        }
    }
    const int total=IntReduce(temporary.i).Sum(local);
    if(tid==0) count=total;
    __syncthreads();
    const int visible=ends[row]-starts[row];
    const bool eligible=visible>target && count>=16;
    if constexpr (Parallel) {
        if(eligible) {
            const int rank=max(1,min(count,int((int64_t(count)*target*17/16+visible-1)/visible)));
            int bins[8],local_sum=0;
#pragma unroll
            for(int j=0;j<8;++j){bins[j]=histogram[2047-tid*8-j];local_sum+=bins[j];}
            int inclusive;
            IntScan(temporary.scan).InclusiveSum(local_sum,inclusive);
            __syncthreads();
            int cumulative=inclusive-local_sum;
            if(cumulative<rank && inclusive>=rank) {
                for(int j=0;j<8;++j){cumulative+=bins[j];if(cumulative>=rank){selected_bin=2047-tid*8-j;break;}}
            }
            __syncthreads();
        }
    }
    if(tid==0) {
        float gate=__builtin_inff();
        if(eligible) {
            int chosen=0;
            if constexpr (Parallel) chosen=selected_bin;
            else {
                const int rank=max(1,min(count,int((int64_t(count)*target*17/16+visible-1)/visible)));
                int cumulative=0;
                for(int bin=2047;bin>=0;--bin){cumulative+=histogram[bin];if(cumulative>=rank){chosen=bin;break;}}
            }
            const uint32_t ordered=uint32_t(chosen)<<5;
            const uint16_t half=ordered&0x8000u?ordered^0x8000u:(~ordered&65535u);
            gate=reference+__half2float(__ushort_as_half(half));
        }
        gates[row]=gate;
        counts[row]=isfinite(gate)?0:(1<<28);
    }
}
} // namespace lightop::mqa_int8
