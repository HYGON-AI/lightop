// SPDX-License-Identifier: Apache-2.0
// HIP tiled Sparse MLA port; does not load or patch the old FlashMLA .so.
#include "../include/glm_xt_sparse.h"
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>
#include <climits>
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
namespace lightop::glm_xt_sparse::tiled {
// Source xt_sparse_mla_tiled.hip SHA256 1e7dcf5bad37658d14e11ea05e9a3e8dab2c513a53130128ac984a4cd910a7a1
// BF16 sparse MLA for 16 heads, D=512. Load each selected KV once into LDS
// and use it both for QK and PV. Each CTA returns one normalized partial row.

using bf=uint16_t;
using b4=bf __attribute__((ext_vector_type(4)));
using b8=bf __attribute__((ext_vector_type(8)));
using h4=__bf16 __attribute__((ext_vector_type(4)));
using f4=float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ f4 contract(b4 a,b4 b,f4 c) {
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        __builtin_bit_cast(h4,a),__builtin_bit_cast(h4,b),c,false,false);
}
__device__ __forceinline__ bf round_bf(float x) {
    unsigned u=__float_as_uint(x);
    return (u+0x7fffu+((u>>16)&1u))>>16;
}
template<bool Max>
__device__ __forceinline__ float reduce16(float x) {
    #pragma unroll
    for(int delta=8;delta;delta/=2) {
        float v=__shfl_xor(x,delta,16);
        if constexpr(Max) x=fmaxf(x,v); else x+=v;
    }
    return x;
}

template<int Waves,int Tiles,int Pad>
__global__ __launch_bounds__(Waves*64)
void tiled_mla(const bf* __restrict__ q,const bf* __restrict__ kv,const int* __restrict__ ids,
               bf* __restrict__ part,float* __restrict__ lse,int slots,int splits,bool logical) {
    constexpr int K=16*Tiles,DGroups=Waves/Tiles,Acc=32/Waves;
    __shared__ __align__(16) bf key[K][512+Pad];
    __shared__ f4 partial[Waves][64];
    __shared__ __align__(16) bf prob[Tiles][16][16];
    __shared__ int valid[K];
    const int tid=threadIdx.x,w=tid/64,lane=tid%64,r=lane%16,g=lane/16;
    const int work=blockIdx.x,seq=work%8,split=(work/8)%splits,row=seq*6+work/(8*splits);
    const int span=1024/splits,tile=w%Tiles,dim_group=w/Tiles;
    const bf* query=q+(row*16+r)*512;
    b4 qfrag[32/DGroups];
    #pragma unroll
    for(int i=0;i<32/DGroups;++i)
        qfrag[i]=*reinterpret_cast<const b4*>(query+(i*DGroups+dim_group)*16+g*4);
    f4 acc[Acc]={},maximum={-INFINITY,-INFINITY,-INFINITY,-INFINITY},den={};
    for(int base=0;base<span;base+=K) {
        for(int t=w;t<K;t+=Waves) {
            int id=logical?ids[row*1027+3+split*span+base+t]:ids[work*span+base+t];
            if(logical) id=(id>=0 && id<slots) ? seq*slots+id : -1;
            bool ok=id>=0 && id<8*slots;
            b8 v={};
            if(ok) v=*reinterpret_cast<const b8*>(kv+int64_t(id)*512+lane*8);
            *reinterpret_cast<b8*>(&key[t][lane*8])=v;
            if(!lane) valid[t]=ok;
        }
        __syncthreads();
        f4 dot={};
        #pragma unroll
        for(int i=0;i<32/DGroups;++i) {
            b4 k=*reinterpret_cast<const b4*>(&key[tile*16+r][(i*DGroups+dim_group)*16+g*4]);
            dot=contract(k,qfrag[i],dot);
        }
        partial[w][lane]=dot;
        __syncthreads();
        f4 scores[Tiles];
        #pragma unroll
        for(int t=0;t<Tiles;++t) {
            f4 s=partial[t][lane];
            #pragma unroll
            for(int j=1;j<DGroups;++j) s+=partial[t+j*Tiles][lane];
            #pragma unroll
            for(int j=0;j<4;++j) scores[t][j]=valid[16*t+r] ? s[j]*0.06375981416f : -INFINITY;
        }
        #pragma unroll
        for(int j=0;j<4;++j) {
            float top=scores[0][j];
            #pragma unroll
            for(int t=1;t<Tiles;++t) top=fmaxf(top,scores[t][j]);
            top=fmaxf(maximum[j],reduce16<true>(top));
            float safe=isfinite(top)?top:0.f;
            float down=__builtin_amdgcn_exp2f(maximum[j]-safe), local=0;
            #pragma unroll
            for(int t=0;t<Tiles;++t) {
                const float p=__builtin_amdgcn_exp2f(scores[t][j]-safe);
                local+=p;
                if(w==t) prob[t][4*j+g][r]=round_bf(p);
            }
            maximum[j]=top;
            den[j]=den[j]*down+reduce16<false>(local);
            #pragma unroll
            for(int i=0;i<Acc;++i) acc[i][j]*=down;
        }
        __syncthreads();
        #pragma unroll
        for(int t=0;t<Tiles;++t) {
            b4 p=*reinterpret_cast<const b4*>(&prob[t][r][g*4]);
            #pragma unroll
            for(int i=0;i<Acc;++i) {
                b4 v;
                #pragma unroll
                for(int j=0;j<4;++j) v[j]=key[t*16+g*4+j][(i*Waves+w)*16+r];
                acc[i]=contract(v,p,acc[i]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<4;++j) {
        int h=g+4*j;
        if(!w && !r) lse[work*16+h]=den[j]>0 ? (maximum[j]+log2f(den[j]))*0.69314718056f : -INFINITY;
        const float inv=den[j]>0 ? __builtin_amdgcn_rcpf(den[j]) : 0.f;
        #pragma unroll
        for(int i=0;i<Acc;++i) part[(work*16+h)*512+(i*Waves+w)*16+r]=round_bf(acc[i][j]*inv);
    }
}

int run(const bf*q,const bf*kv,const int*ids,bf*out,float*lse,
                   int slots,int splits,int config,int logical,hipStream_t stream) {
    if(splits!=2 && splits!=4 && splits!=8 && splits!=16 && splits!=32) return hipErrorInvalidValue;
    #define LAUNCH(ID,W,T,P) case ID: hipLaunchKernelGGL((tiled_mla<W,T,P>),dim3(48*splits),dim3(64*W),0,stream,q,kv,ids,out,lse,slots,splits,logical);break
    switch(config) {
        LAUNCH(0,4,2,8); LAUNCH(1,4,2,0); LAUNCH(2,4,1,8);
        LAUNCH(3,8,2,8); LAUNCH(4,8,1,8); LAUNCH(5,2,2,8);
        default:return hipErrorInvalidValue;
    }
    #undef LAUNCH
    return hipGetLastError();
}
}
namespace lightop::glm_xt_sparse::merge {
// Source xt_sparse_mla_merge.hip SHA256 c8df8e6e0aecba7f5b9d48e7a6a0bd754805f2e12625e002a35c571958f5df10

using bf=uint16_t;
using v8=bf __attribute__((ext_vector_type(8)));
__device__ inline float fp(bf x){return __uint_as_float(uint32_t(x)<<16);}
__device__ inline bf tobf(float x){
    unsigned u=__float_as_uint(x);return (u+0x7fff+((u>>16)&1))>>16;
}
template<int W,int S,bool RAW,bool TOKEN_FIRST=false>
__global__ __launch_bounds__(64*W) void merge(const bf* __restrict__ q,const bf* __restrict__ kv,
  const int* __restrict__ ids,const bf* __restrict__ values,const float* __restrict__ lse,
  const float* sink,bf*out,int slots) {
    int row=blockIdx.y,head=blockIdx.x*W+threadIdx.x/64,lane=threadIdx.x%64;
    int64_t base=(int64_t(row)*16+head)*512+lane*8;
    v8 raw[3];
    float logit[3];
    float mx=sink[head];
    if(mx==INFINITY){
        *reinterpret_cast<v8*>(out+base)=v8{};
        return;
    }
    if constexpr(RAW){
        v8 query=*reinterpret_cast<const v8*>(q+base);
        #pragma unroll
        for(int j=0;j<3;j++){
            int id=ids[row*1027+j];
            bool valid=id>=0 && id<slots;
            int at=(row/6)*slots+(valid?id:0);
            raw[j]=valid ? *reinterpret_cast<const v8*>(kv+int64_t(at)*512+lane*8) : v8{};
            float dot=0;
            #pragma unroll
            for(int v=0;v<8;v++)dot+=fp(query[v])*fp(raw[j][v]);
            #pragma unroll
            for(int step=32;step;step/=2)dot+=__shfl_xor(dot,step);
            logit[j]=valid ? dot*0.04419417382415922f : -INFINITY;
            mx=fmaxf(mx,logit[j]);
        }
    }
    float logs[S];
    #pragma unroll
    for(int i=0;i<S;i++){
        int src=TOKEN_FIRST?((row%6)*S+i)*8+row/6:row*S+i;
        logs[i]=lse[src*16+head];
        if(!isfinite(logs[i]))logs[i]=-INFINITY;
        mx=fmaxf(mx,logs[i]);
    }
    if(mx==-INFINITY){
        *reinterpret_cast<v8*>(out+base)=v8{};
        return;
    }
    float den=__builtin_amdgcn_exp2f((sink[head]-mx)*1.4426950408889634f);
    float sum[8]={};
    if constexpr(RAW){
        #pragma unroll
        for(int j=0;j<3;j++){
            float weight=__builtin_amdgcn_exp2f((logit[j]-mx)*1.4426950408889634f);
            den+=weight;
            #pragma unroll
            for(int v=0;v<8;v++)sum[v]+=fp(raw[j][v])*weight;
        }
    }
    #pragma unroll
    for(int i=0;i<S;i++){
        float weight=__builtin_amdgcn_exp2f((logs[i]-mx)*1.4426950408889634f);
        den+=weight;
        if(weight>0){
            int src=TOKEN_FIRST?((row%6)*S+i)*8+row/6:row*S+i;
            v8 part=*reinterpret_cast<const v8*>(values+(int64_t(src)*16+head)*512+lane*8);
            #pragma unroll
            for(int v=0;v<8;v++)sum[v]+=fp(part[v])*weight;
        }
    }
    v8 result;
    #pragma unroll
    for(int v=0;v<8;v++)result[v]=tobf(sum[v]/den);
    *reinterpret_cast<v8*>(out+base)=result;
    return;
}
int run(const bf*q,const bf*kv,const int*ids,const bf*values,const float*lse,
             const float*sink,bf*out,int slots,int splits,int waves,int raw,hipStream_t stream) {
#define CALL(W,S,R) merge<W,S,R><<<dim3(16/W,48),64*W,0,stream>>>(q,kv,ids,values,lse,sink,out,slots)
#define N(W,S) case S: if(raw){CALL(W,S,true);}else{CALL(W,S,false);}break
#define W(W) case W: switch(splits){N(W,2);N(W,4);N(W,8);N(W,16);default:return hipErrorInvalidValue;}break
    if(waves==9 && splits==4 && raw){
        merge<1,4,true,true><<<dim3(16,48),64,0,stream>>>(q,kv,ids,values,lse,sink,out,slots);
        return hipGetLastError();
    }
    if(waves==9 && splits==8 && raw){
        merge<1,8,true,true><<<dim3(16,48),64,0,stream>>>(q,kv,ids,values,lse,sink,out,slots);
        return hipGetLastError();
    }
    if(waves==9 && splits==2 && raw){
        merge<1,2,true,true><<<dim3(16,48),64,0,stream>>>(q,kv,ids,values,lse,sink,out,slots);
        return hipGetLastError();
    }
    switch(waves){W(1);W(2);W(4);default:return hipErrorInvalidValue;}
    return hipGetLastError();
}
}
#endif
namespace lightop::glm_xt_sparse {
at::Tensor forward(const at::Tensor& q,const at::Tensor& kv,const at::Tensor& ids,const at::Tensor& sink) {
 TORCH_CHECK(q.is_cuda() && q.scalar_type()==at::kBFloat16 && q.sizes()==at::IntArrayRef({8,6,16,512}),
  "native Sparse MLA requires HIP BF16 Q [8,6,16,512]");
 const c10::cuda::CUDAGuard guard(q.device());
 hipDeviceProp_t prop{};
 TORCH_CHECK(hipGetDeviceProperties(&prop,q.get_device())==hipSuccess &&
  std::strncmp(prop.gcnArchName,"gfx938",6)==0,"native Sparse MLA requires gfx938");
 TORCH_CHECK(kv.dim()==3 && kv.size(0)==8 && kv.size(2)==512 && kv.size(1)>0 &&
  kv.numel()*2<=INT_MAX,"native Sparse MLA KV geometry unsupported");
 auto check=[&](const at::Tensor& t,at::ScalarType dtype,at::IntArrayRef shape) {
  TORCH_CHECK(t.device()==q.device() && t.scalar_type()==dtype && t.sizes()==shape &&
   t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr())%32==0,"incompatible native Sparse MLA tensor metadata");
  TORCH_CHECK(!at::GradMode::is_enabled() || !t.requires_grad(),"native Sparse MLA is inference-only");
 };
 check(q,at::kBFloat16,{8,6,16,512});check(kv,at::kBFloat16,{8,kv.size(1),512});
 check(ids,at::kInt,{8,6,1027});check(sink,at::kFloat,{16});
 auto output=at::empty_like(q);
 constexpr int splits=4;
 auto part=at::empty({48*splits,16,512},q.options());
 auto lse=at::empty({48*splits,16},sink.options());
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
 auto stream=at::cuda::getCurrentCUDAStream();
 const auto* qp=reinterpret_cast<const uint16_t*>(q.data_ptr());
 const auto* kp=reinterpret_cast<const uint16_t*>(kv.data_ptr());
 auto* pp=reinterpret_cast<uint16_t*>(part.data_ptr());
 int rc=tiled::run(qp,kp,ids.data_ptr<int>(),pp,lse.data_ptr<float>(),kv.size(1),splits,0,1,stream);
 TORCH_CHECK(rc==hipSuccess,"Sparse MLA tiled launch failed: ",hipGetErrorString(static_cast<hipError_t>(rc)));
 rc=merge::run(qp,kp,ids.data_ptr<int>(),pp,lse.data_ptr<float>(),sink.data_ptr<float>(),
  reinterpret_cast<uint16_t*>(output.data_ptr()),kv.size(1),splits,9,1,stream);
 TORCH_CHECK(rc==hipSuccess,"Sparse MLA merge launch failed: ",hipGetErrorString(static_cast<hipError_t>(rc)));
#endif
 return output;
}
} // namespace lightop::glm_xt_sparse
