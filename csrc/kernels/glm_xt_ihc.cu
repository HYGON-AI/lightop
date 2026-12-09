// SPDX-License-Identifier: Apache-2.0
// Adapted from user-supplied GLM-XT/xt-operators-current/operators/.
// ihc_pre_fused.hip SHA256 02faf25e396a67f017bf9fb12eb64bc520187a3b6a948552f76ab28a0f7d6115
// ihc_post_vec.hip SHA256 ada4179631802a05f356ba24b802a1aedb3110395f3f7d0b62561a49553674c9
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include <ATen/core/grad_mode.h>
#include "../include/glm_xt_ihc.h"
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#pragma clang fp contract(off)
namespace lightop::glm_xt_ihc {
namespace detail {
// One workgroup owns a token. It keeps the four residual streams in registers,
// computes gate projections and RMS in parallel, then emits both iHC-pre outputs.

using F4 = float __attribute__((ext_vector_type(4)));

__device__ inline float widen(uint16_t u) {
    return __uint_as_float(uint32_t(u) << 16);
}

__device__ inline uint16_t narrow(float f) {
    uint32_t u=__float_as_uint(f);
    if ((u&0x7fffffffU)>0x7f800000U) return (u>>16)|64;
    return (u+0x7fffU+((u>>16)&1U))>>16;
}

template<int Threads>
__global__ void ihc_pre_one_block(const uint16_t* __restrict__ residual,
                                  const float* __restrict__ weight,
                                  const float* __restrict__ scale,
                                  const float* __restrict__ bias,
                                  uint16_t* __restrict__ layer, float* __restrict__ post,
                                  float rms_eps, float hc_eps, float magnitude) {
    constexpr int D=7168;
    constexpr int width=4*D;
    constexpr int waves=Threads/64;
    constexpr int per_stream=D/Threads;
    int t=blockIdx.x;
    int lane=threadIdx.x%64;
    int wave=threadIdx.x/64;
    uint16_t saved[4][per_stream];
    float acc[9]={};
    #pragma unroll
    for(int stream=0; stream<4; ++stream) {
        #pragma unroll
        for(int i=0; i<per_stream; ++i) {
            int feature=stream*D+i*Threads+threadIdx.x;
            uint16_t u=residual[size_t(t)*width+feature];
            saved[stream][i]=u;
            float x=widen(u);
            const F4 a=*reinterpret_cast<const F4*>(weight+8*feature);
            const F4 b=*reinterpret_cast<const F4*>(weight+8*feature+4);
            #pragma unroll
            for(int j=0;j<4;++j) {
                acc[j]=fmaf(x,a[j],acc[j]);
                acc[4+j]=fmaf(x,b[j],acc[4+j]);
            }
            acc[8]=fmaf(x,x,acc[8]);
        }
    }
    __shared__ float partial[9][waves];
    __shared__ float pre[4];
    #pragma unroll
    for(int j=0; j<9; ++j) {
        #pragma unroll
        for(int stride=32; stride>0; stride>>=1)
            acc[j]+=__shfl_down(acc[j],stride,64);
        if (lane==0) partial[j][wave]=acc[j];
    }
    __syncthreads();
    if(threadIdx.x<8) {
        int g=threadIdx.x;
        float sum=0.f, squares=0.f;
        #pragma unroll
        for(int i=0;i<waves;++i) { sum+=partial[g][i]; squares+=partial[8][i]; }
        float inv=rsqrtf(squares/width+rms_eps);
        float gate=1.f/(1.f+expf(-(sum*inv*scale[g/4]+bias[g])));
        if(g<4) pre[g]=gate+hc_eps;
        else post[t*4+g-4]=magnitude*gate;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<per_stream;++i) {
        float y=0.f;
        #pragma unroll
        for(int stream=0;stream<4;++stream) y+=pre[stream]*widen(saved[stream][i]);
        layer[size_t(t)*D+i*Threads+threadIdx.x]=narrow(y);
    }
}

int launch_pre(const uint16_t* r,const float* w,const float* scale,const float* b,
                                uint16_t* layer,float* post,int t,int threads,
                                float rms_eps,float hc_eps,float magnitude,hipStream_t stream) {
    #define CASE(B) case B: ihc_pre_one_block<B><<<t,B,0,stream>>>(r,w,scale,b,layer,post,rms_eps,hc_eps,magnitude); break
    switch(threads) { CASE(128);CASE(256);CASE(512);CASE(1024); default:return hipErrorInvalidValue; }
    #undef CASE
    return hipGetLastError();
}
// Vectorized four-stream BF16 residual update on gfx938.

template<int N> using U16 = uint16_t __attribute__((ext_vector_type(N)));

__device__ inline float unpack_bf16(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}

__device__ inline uint16_t pack_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) return (u >> 16) | 64;
    return (u + 0x7fffU + ((u >> 16) & 1U)) >> 16;
}

template<int V, int Threads, bool Clamped>
__global__ void ihc_post_vec(const uint16_t* __restrict__ x, const uint16_t* __restrict__ r,
                             const float* __restrict__ mix, uint16_t* __restrict__ y, float limit) {
    constexpr int D = 7168;
    int token = blockIdx.y;
    int d = (blockIdx.x * Threads + threadIdx.x) * V;
    if (d >= D) return;
    U16<V> input = *reinterpret_cast<const U16<V>*>(x + token*D + d);
    #pragma unroll
    for (int h=0; h<4; ++h) {
        size_t off = (size_t(token)*4 + h)*D + d;
        U16<V> residual = *reinterpret_cast<const U16<V>*>(r + off);
        float g = mix[token*4+h];
        U16<V> result;
        #pragma unroll
        for (int i=0; i<V; ++i) {
            uint16_t v = pack_bf16(unpack_bf16(residual[i]) + g * unpack_bf16(input[i]));
            if constexpr (Clamped) {
                float z = unpack_bf16(v);
                float a = fabsf(z);
                if (a >= limit / 128.f || (a > 0.f && a < limit * FLT_MIN)) {
                    v = pack_bf16(limit*tanhf(z/limit));
                }
            }
            result[i] = v;
        }
        *reinterpret_cast<U16<V>*>(y+off) = result;
    }
}

template<int V, int Threads>
void launch(const uint16_t* x, const uint16_t* r, const float* p, uint16_t* y,
            int tokens, float limit, hipStream_t stream) {
    dim3 grid((7168 + Threads * V - 1)/(Threads*V),tokens);
    if (limit > 0)
        ihc_post_vec<V,Threads,true><<<grid,Threads,0,stream>>>(x,r,p,y,limit);
    else
        ihc_post_vec<V,Threads,false><<<grid,Threads,0,stream>>>(x,r,p,y,limit);
}

int launch_post(const uint16_t* x, const uint16_t* r, const float* p,
                              uint16_t* y, int tokens, int vec, int threads,
                              float limit, hipStream_t stream) {
    #define CASE(V,T) case V*1000+T: launch<V,T>(x,r,p,y,tokens,limit,stream); break
    switch(vec*1000+threads) {
        CASE(4,64); CASE(8,64); CASE(16,64);
        CASE(4,128); CASE(8,128); CASE(16,128);
        CASE(4,256); CASE(8,256); CASE(16,256);
        default: return hipErrorInvalidValue;
    }
    #undef CASE
    return hipGetLastError();
}
} // namespace detail

namespace {
void check(const at::Tensor& value, const at::Tensor& reference,
           at::ScalarType dtype, at::IntArrayRef shape) {
  TORCH_CHECK(value.device() == reference.device() && value.scalar_type() == dtype &&
              value.sizes() == shape && value.is_contiguous() &&
              reinterpret_cast<uintptr_t>(value.data_ptr()) % 32 == 0,
              "iHC native tensor has incompatible device, dtype, shape or alignment");
  TORCH_CHECK(!at::GradMode::is_enabled() || !value.requires_grad(),
              "iHC native execution is inference-only");
}
void check_device(const at::Tensor& value) {
  hipDeviceProp_t properties{};
  TORCH_CHECK(hipGetDeviceProperties(&properties, value.get_device()) == hipSuccess,
              "cannot query HCU properties");
  TORCH_CHECK(std::strncmp(properties.gcnArchName, "gfx938", 6) == 0,
              "iHC native execution requires gfx938");
}
void checked_launch(int status) {
  TORCH_CHECK(status == hipSuccess, "iHC HIP launch failed: ",
              hipGetErrorString(static_cast<hipError_t>(status)));
}
}

std::vector<at::Tensor> pre(const at::Tensor& residual, const at::Tensor& weight,
                          const at::Tensor& scale, const at::Tensor& bias,
                          double rms_eps, double hc_eps, double magnitude) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 2 && residual.size(1) == 28672,
              "iHC residual must be HIP [tokens,28672]");
  const c10::cuda::CUDAGuard guard(residual.device());
  check_device(residual);
  const int64_t tokens = residual.size(0);
  TORCH_CHECK(tokens <= INT_MAX / 4, "iHC token count exceeds native indexing");
  check(residual, residual, at::kBFloat16, {tokens, 28672});
  check(weight, residual, at::kFloat, {28672, 8});
  TORCH_CHECK(scale.dim() == 1 && scale.numel() >= 2 && bias.dim() == 1 && bias.numel() >= 8,
              "iHC requires at least two scales and eight biases");
  check(scale, residual, at::kFloat, scale.sizes());
  check(bias, residual, at::kFloat, bias.sizes());
  TORCH_CHECK(std::isfinite(rms_eps) && rms_eps > 0 && rms_eps <= FLT_MAX &&
              std::isfinite(hc_eps) && hc_eps >= 0 && hc_eps <= FLT_MAX &&
              std::isfinite(magnitude) && magnitude >= 0 && magnitude <= FLT_MAX,
              "invalid iHC coefficients");
  auto output = at::empty({tokens, 7168}, residual.options());
  auto post = at::empty({tokens, 4}, residual.options().dtype(at::kFloat));
  if (tokens != 0) {
    checked_launch(detail::launch_pre(
        reinterpret_cast<const uint16_t*>(residual.data_ptr<at::BFloat16>()),
        weight.data_ptr<float>(), scale.data_ptr<float>(), bias.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
        post.data_ptr<float>(), tokens, 256, rms_eps, hc_eps, magnitude,
        at::cuda::getCurrentCUDAStream()));
  }
  return {output, post};
}

at::Tensor post(const at::Tensor& hidden, const at::Tensor& residual,
                const at::Tensor& gates, double limit) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 2 && residual.size(1) == 28672,
              "iHC residual must be HIP [tokens,28672]");
  const c10::cuda::CUDAGuard guard(residual.device());
  check_device(residual);
  const int64_t tokens = residual.size(0);
  TORCH_CHECK(tokens <= INT_MAX / 4, "iHC token count exceeds native indexing");
  check(residual, residual, at::kBFloat16, {tokens, 28672});
  check(hidden, residual, at::kBFloat16, {tokens, 7168});
  check(gates, residual, at::kFloat, {tokens, 4});
  TORCH_CHECK(std::isfinite(limit) && limit >= 0 && limit <= FLT_MAX,
              "native iHC limit must be zero or finite and positive");
  auto output = at::empty_like(residual);
  if (tokens != 0) {
    checked_launch(detail::launch_post(
        reinterpret_cast<const uint16_t*>(hidden.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint16_t*>(residual.data_ptr<at::BFloat16>()),
        gates.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
        tokens, 8, 128, limit, at::cuda::getCurrentCUDAStream()));
  }
  return output;
}
} // namespace lightop::glm_xt_ihc
