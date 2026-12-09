// SPDX-License-Identifier: Apache-2.0
// Ported from GLM-XT xt-operators-current/operators/xt_csa_prefix_pool.hip
// Source SHA256: d8f6697eec571f8a1d9cd1a1e74994097179274278bbe5501e5b2469dede2554
// Batch=1 also writes the index cache; the old wrapper used a second launch.
#include "../include/glm_xt_csa.h"
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <climits>
#include <cfloat>
namespace lightop::glm_xt_csa {
namespace prefix_detail {
using bf=uint16_t;
template<class T,int N> using vec=T __attribute__((ext_vector_type(N)));
__device__ inline float cvt(bf v){return __uint_as_float(uint32_t(v)<<16);}
__device__ inline vec<bf,2> pair(float a,float b) {
    unsigned r;
    #if defined(__gfx938__)
    asm("v_cvt_pk_bf16_f32 %0, %1, %2":"=v"(r):"v"(a),"v"(b));
#else
    auto round=[](float x) { unsigned u=__float_as_uint(x); return bf((u+0x7fffu+((u>>16)&1u))>>16); };
    r=unsigned(round(a))|(unsigned(round(b))<<16);
#endif
    return __builtin_bit_cast(vec<bf,2>,r);
}
template<int D,int V,int W,bool STREAM>
__device__ __forceinline__ void pool_row(const bf*kv,const bf*gate,const float*ape,
                                        const float*norm,bf*out,int row,int lane,float eps) {
    constexpr int ITER=D/(V*W);
    vec<float,V> value[ITER];
    float squares=0;
    #pragma unroll
    for(int i=0;i<ITER;i++){
        int col=(i*W+lane)*V;
        vec<bf,V> x[4],g[4];
        vec<float,V> bias[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            int chan=j/2*D+col;
            int at=((2*row+j)*2*D+chan);
            auto xv=reinterpret_cast<const vec<bf,V>*>(kv+at);
            auto gv=reinterpret_cast<const vec<bf,V>*>(gate+at);
            if constexpr(STREAM){x[j]=__builtin_nontemporal_load(xv);g[j]=__builtin_nontemporal_load(gv);}
            else{x[j]=*xv;g[j]=*gv;}
            bias[j]=*reinterpret_cast<const vec<float,V>*>(ape+(j%2)*2*D+chan);
        }
        float f[V];
        #pragma unroll
        for(int v=0;v<V;v++){
            float y[4],p[4];
            #pragma unroll
            for(int j=0;j<4;j++)y[j]=cvt(g[j][v])+bias[j][v];
            float mx=fmaxf(fmaxf(y[0],y[1]),fmaxf(y[2],y[3]));
            #pragma unroll
            for(int j=0;j<4;j++)p[j]=__builtin_amdgcn_exp2f((y[j]-mx)*1.4426950408889634f);
            float z=(p[0]+p[1])+(p[2]+p[3]);
            float weighted=(p[0]*cvt(x[0][v])+p[1]*cvt(x[1][v]))+(p[2]*cvt(x[2][v])+p[3]*cvt(x[3][v]));
            f[v]=weighted*__builtin_amdgcn_rcpf(z);
        }
        #pragma unroll
        for(int v=0;v<V;v+=2){
            auto u=pair(f[v],f[v+1]);
            float a=cvt(u[0]),b=cvt(u[1]);
            value[i][v]=a;value[i][v+1]=b;
            squares+=a*a;squares+=b*b;
        }
    }
    #pragma unroll
    for(int n=W/2;n;n/=2)squares+=__shfl_xor(squares,n,W);
    float inv=__builtin_amdgcn_rsqf(squares/D+eps);
    #pragma unroll
    for(int i=0;i<ITER;i++){
        int col=(i*W+lane)*V;
        auto w=*reinterpret_cast<const vec<float,V>*>(norm+col);
        vec<bf,V> result;
        #pragma unroll
        for(int v=0;v<V;v+=2){
            auto u=pair(value[i][v]*inv*w[v],value[i][v+1]*inv*w[v+1]);
            result[v]=u[0];result[v+1]=u[1];
        }
        auto dst=reinterpret_cast<vec<bf,V>*>(out+row*D+col);
        if constexpr(STREAM)__builtin_nontemporal_store(result,dst);else *dst=result;
    }
    return;
}

// Assign whole workgroups to either MLA or indexer KV while sharing one launch.
template<int Threads,int MainLanes,bool IncludeIndex>
__global__ __launch_bounds__(Threads) void cache_prefill(
    const bf* main_kv,const bf* main_gate,const float* main_ape,const float* main_norm,
    const bf* index_kv,const bf* index_gate,const float* index_ape,const float* index_norm,
    bf* main_cache,bf* index_cache,int tokens,int blocks,int first,int main_stride,int index_stride,float eps) {
    int batch=blockIdx.y;
    constexpr int main_rows=Threads/MainLanes;
    int main_tiles=(blocks+main_rows-1)/main_rows;
    if(blockIdx.x<main_tiles){
        int row=blockIdx.x*main_rows+threadIdx.x/MainLanes;
        if(row<blocks)pool_row<512,8,MainLanes,true>(
            main_kv+batch*tokens*1024,main_gate+batch*tokens*1024,main_ape,main_norm,
            main_cache+(int64_t(batch)*main_stride+tokens+first)*512,row,threadIdx.x%MainLanes,eps);
    }else if constexpr(IncludeIndex){
        constexpr int index_lanes=16;
        int row=(blockIdx.x-main_tiles)*(Threads/index_lanes)+threadIdx.x/index_lanes;
        if(row<blocks)pool_row<128,8,index_lanes,true>(
            index_kv+batch*tokens*256,index_gate+batch*tokens*256,index_ape,index_norm,
            index_cache+(int64_t(batch)*index_stride+first)*128,row,threadIdx.x%index_lanes,eps);
    }
    return;
}

template<int Threads,int MainLanes,bool IncludeIndex>
static void launch_cache(
    const bf* main_kv,const bf* main_gate,const float* main_ape,const float* main_norm,
    const bf* index_kv,const bf* index_gate,const float* index_ape,const float* index_norm,
    bf* main_cache,bf* index_cache,int batch,int tokens,int blocks,int first,
    int main_stride,int index_stride,float eps,hipStream_t stream){
    constexpr int main_rows=Threads/MainLanes;
    constexpr int index_rows=Threads/16;
    int tiles=(blocks+main_rows-1)/main_rows;
    if constexpr(IncludeIndex)tiles+=(blocks+index_rows-1)/index_rows;
    cache_prefill<Threads,MainLanes,IncludeIndex><<<dim3(tiles,batch),Threads,0,stream>>>(
        main_kv,main_gate,main_ape,main_norm,index_kv,index_gate,index_ape,index_norm,
        main_cache,index_cache,tokens,blocks,first,main_stride,index_stride,eps);
    return;
}

int launch_prefill_cache(
    const bf* main_kv,const bf* main_gate,const float* main_ape,const float* main_norm,
    const bf* index_kv,const bf* index_gate,const float* index_ape,const float* index_norm,
    bf* main_cache,bf* index_cache,int batch,int tokens,int blocks,int first,
    int main_stride,int index_stride,float eps,hipStream_t stream){
    if(tokens!=2*blocks+2 || blocks<1 || first<1 || main_stride<tokens+first+blocks || index_stride<first+blocks)
        return hipErrorInvalidValue;
    if(batch==1){
        launch_cache<64,64,true>(main_kv,main_gate,main_ape,main_norm,index_kv,index_gate,index_ape,index_norm,
                                  main_cache,index_cache,batch,tokens,blocks,first,main_stride,index_stride,eps,stream);
    }else if(batch==4){
        launch_cache<256,64,true>(main_kv,main_gate,main_ape,main_norm,index_kv,index_gate,index_ape,index_norm,
                                  main_cache,index_cache,batch,tokens,blocks,first,main_stride,index_stride,eps,stream);
    }else if(batch==2 || batch==8){
        launch_cache<256,32,true>(main_kv,main_gate,main_ape,main_norm,index_kv,index_gate,index_ape,index_norm,
                                  main_cache,index_cache,batch,tokens,blocks,first,main_stride,index_stride,eps,stream);
    }else{
        return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

} // namespace prefix_detail
void prefix_cache(const at::Tensor& main_kv,const at::Tensor& main_gate,
 const at::Tensor& main_ape,const at::Tensor& main_norm,
 const at::Tensor& index_kv,const at::Tensor& index_gate,
 const at::Tensor& index_ape,const at::Tensor& index_norm,
 at::Tensor main_cache,at::Tensor index_cache,int64_t first,double eps) {
  TORCH_CHECK(main_kv.is_cuda() && main_kv.dim()==3,"prefix CSA requires HIP [B,T,1024]");
  const c10::cuda::CUDAGuard guard(main_kv.device());
  hipDeviceProp_t prop{};
  TORCH_CHECK(hipGetDeviceProperties(&prop,main_kv.get_device())==hipSuccess &&
    std::strncmp(prop.gcnArchName,"gfx938",6)==0,"prefix CSA native requires gfx938");
  auto batch=main_kv.size(0), tokens=main_kv.size(1), blocks=(tokens-2)/2;
  TORCH_CHECK((batch==1 || batch==2 || batch==4 || batch==8) && tokens>=4 &&
    tokens%2==0 && first>=1 && first+tokens+blocks<=INT_MAX &&
    batch*tokens*1024<=INT_MAX,"invalid prefix CSA geometry");
  TORCH_CHECK(std::isfinite(eps) && eps>0 && eps<=FLT_MAX,"invalid prefix CSA epsilon");
  auto check=[&](const at::Tensor& t,at::ScalarType dtype,at::IntArrayRef shape) {
    TORCH_CHECK(t.device()==main_kv.device() && t.scalar_type()==dtype &&
      t.sizes()==shape && t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr())%32==0,
      "incompatible prefix CSA tensor metadata");
    TORCH_CHECK(!at::GradMode::is_enabled() || !t.requires_grad(),"prefix CSA native is inference-only");
  };
  check(main_kv,at::kBFloat16,{batch,tokens,1024});check(main_gate,at::kBFloat16,{batch,tokens,1024});
  check(index_kv,at::kBFloat16,{batch,tokens,256});check(index_gate,at::kBFloat16,{batch,tokens,256});
  check(main_ape,at::kFloat,{2,1024});check(main_norm,at::kFloat,{512});
  check(index_ape,at::kFloat,{2,256});check(index_norm,at::kFloat,{128});
  TORCH_CHECK(main_cache.dim()==3 && index_cache.dim()==3 &&
    main_cache.size(1)>=tokens+first+blocks && index_cache.size(1)>=first+blocks &&
    main_cache.size(1)<=INT_MAX && index_cache.size(1)<=INT_MAX,"prefix CSA cache too small");
  check(main_cache,at::kBFloat16,{batch,main_cache.size(1),512});
  check(index_cache,at::kBFloat16,{batch,index_cache.size(1),128});
  at::assert_no_overlap(main_cache,index_cache);
  for(const auto& input : {main_kv,main_gate,index_kv,index_gate,main_ape,main_norm,index_ape,index_norm}) {
    at::assert_no_overlap(main_cache,input);at::assert_no_overlap(index_cache,input);
  }
  int rc=prefix_detail::launch_prefill_cache(
    reinterpret_cast<const uint16_t*>(main_kv.data_ptr()),reinterpret_cast<const uint16_t*>(main_gate.data_ptr()),main_ape.data_ptr<float>(),main_norm.data_ptr<float>(),
    reinterpret_cast<const uint16_t*>(index_kv.data_ptr()),reinterpret_cast<const uint16_t*>(index_gate.data_ptr()),index_ape.data_ptr<float>(),index_norm.data_ptr<float>(),
    reinterpret_cast<uint16_t*>(main_cache.data_ptr()),reinterpret_cast<uint16_t*>(index_cache.data_ptr()),
    batch,tokens,blocks,first,main_cache.size(1),index_cache.size(1),eps,at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(rc==hipSuccess,"prefix CSA HIP launch failed: ",hipGetErrorString(static_cast<hipError_t>(rc)));
}
} // namespace lightop::glm_xt_csa
