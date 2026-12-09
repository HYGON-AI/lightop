// SPDX-License-Identifier: Apache-2.0
// Adapted from supplied csa_compress_wave.hip; SHA256 abf1145b37c4a07f1c7ad276e77ec02c128ab80f72b5d074b80a11e33441a617
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include <ATen/core/grad_mode.h>
#include "../include/glm_xt_csa.h"
#include <cmath>
#include <cfloat>
#include <algorithm>
#include <cstdint>
#include <climits>
#include <cstring>
#pragma clang fp contract(off)
namespace lightop::glm_xt_csa {
namespace detail {
// Ratio-2 overlap on projected BF16 KV/gate. Each subgroup reduces one row.

using bf = uint16_t;
template<typename T, int V>
using Vec = T __attribute__((ext_vector_type(V)));

__device__ inline float fp32(bf x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ inline bf bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

// Pack two FP32 lanes with the native gfx938 BF16 rounding instruction.
__device__ inline Vec<bf,2> pack_bf16(float a, float b) {
#if defined(__gfx938__)
    uint32_t result;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return __builtin_bit_cast(Vec<bf,2>, result);
#else
    return Vec<bf,2>{bf16(a),bf16(b)};
#endif
}

template<int D, int V, int W, int THREADS, bool FAST_PREFILL=false>
__global__ __launch_bounds__(THREADS) void compress(const bf* __restrict__ kv, const bf* __restrict__ gate,
                         const float* __restrict__ ape, const float* __restrict__ norm,
                         bf* __restrict__ out, int T, int M, int origin, int first, float eps) {
    constexpr int iterations = D / (V * W);
    if constexpr (FAST_PREFILL) {
        M = 16384;
        T = 32768;
        first = 0;
        origin = 0;
    }
    int group = blockIdx.x * (THREADS / W) + threadIdx.x / W;
    if (group >= M) return;
    int lane = threadIdx.x % W;
    int row = 2 * (first + group) - origin - 2;
    float pooled[iterations][V];
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        int d = (i * W + lane) * V;
        Vec<bf, V> vals[4], logits[4];
        Vec<float, V> bias[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int n = row + s;
            int half = (s / 2) * D;
            int address = ((blockIdx.y * T + n) * 2 * D) + half + d;
            if (n >= 0) {
                auto vp=reinterpret_cast<const Vec<bf,V>*>(kv + address);
                auto gp=reinterpret_cast<const Vec<bf,V>*>(gate + address);
                if constexpr (FAST_PREFILL) {
                    vals[s] = __builtin_nontemporal_load(vp);
                    logits[s] = __builtin_nontemporal_load(gp);
                } else {
                    vals[s] = *vp;
                    logits[s] = *gp;
                }
            } else {
                vals[s] = Vec<bf,V>{};
                logits[s] = Vec<bf,V>(bf(0xff80));
            }
            bias[s] = *reinterpret_cast<const Vec<float,V>*>(ape + (s % 2) * 2 * D + half + d);
        }
        float unrounded[V];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            float g[4], p[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) g[s] = fp32(logits[s][v]) + bias[s][v];
            float mx = fmaxf(fmaxf(g[0],g[1]), fmaxf(g[2],g[3]));
            #pragma unroll
            for (int s = 0; s < 4; ++s)
                p[s] = __builtin_amdgcn_exp2f((g[s] - mx) * 1.4426950408889634f);
            float num = (p[0]*fp32(vals[0][v]) + p[1]*fp32(vals[1][v])) +
                        (p[2]*fp32(vals[2][v]) + p[3]*fp32(vals[3][v]));
            float den = (p[0]+p[1]) + (p[2]+p[3]);
            unrounded[v] = num * __builtin_amdgcn_rcpf(den);
        }
        if constexpr (FAST_PREFILL && V >= 2) {
            #pragma unroll
            for (int v = 0; v < V; v += 2) {
                auto pair = pack_bf16(unrounded[v], unrounded[v+1]);
                float a = fp32(pair[0]), b = fp32(pair[1]);
                sum += a*a;
                sum += b*b;
                pooled[i][v] = a;
                pooled[i][v+1] = b;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                float x = fp32(bf16(unrounded[v]));
                pooled[i][v] = x;
                sum += x*x;
            }
        }
    }
    #pragma unroll
    for (int step = (W < 64 ? W : 64)/2; step > 0; step >>= 1)
        sum += __shfl_xor(sum, step, W < 64 ? W : 64);
    if constexpr (W > 64) {
        static_assert(THREADS == W, "one CTA cooperates on one group");
        __shared__ float wave_sums[W/64];
        if ((lane & 63) == 0) wave_sums[lane / 64] = sum;
        __syncthreads();
        sum = 0;
        #pragma unroll
        for (int wave=0; wave<W/64; ++wave) sum += wave_sums[wave];
    }
    float inv = __builtin_amdgcn_rsqf(sum/D + eps);
    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        int d = (i * W + lane) * V;
        auto w = *reinterpret_cast<const Vec<float,V>*>(norm + d);
        Vec<bf,V> result;
        if constexpr (FAST_PREFILL && V >= 2) {
            #pragma unroll
            for (int v = 0; v < V; v += 2) {
                auto pair = pack_bf16(pooled[i][v] * inv * w[v], pooled[i][v+1] * inv * w[v+1]);
                result[v] = pair[0];
                result[v+1] = pair[1];
            }
        } else {
            #pragma unroll
            for (int v = 0; v < V; ++v) result[v] = bf16(pooled[i][v] * inv * w[v]);
        }
        auto dest = reinterpret_cast<Vec<bf,V>*>(out + (blockIdx.y * M + group) * D + d);
        if constexpr (FAST_PREFILL) __builtin_nontemporal_store(result,dest);
        else *dest = result;
    }
}

int launch(const bf* kv, const bf* gate, const float* ape, const float* weight,
                      bf* out, int B, int T, int D, int M, int origin, int first, float eps,
                      int variant, hipStream_t stream) {
#define CASE(ID, DIM, V, W, TH) case ID: \
    if (D != DIM) return hipErrorInvalidValue; \
    compress<DIM,V,W,TH><<<dim3((M + TH/W - 1)/(TH/W), B), TH, 0, stream>>>( \
        kv,gate,ape,weight,out,T,M,origin,first,eps); break
#define PREFILL_CASE(ID, DIM, V, W, TH) case ID: \
    if (D != DIM || M != 16384 || T != 32768 || first || origin) return hipErrorInvalidValue; \
    compress<DIM,V,W,TH,true><<<dim3(M / (TH/W), B), TH, 0, stream>>>( \
        kv,gate,ape,weight,out,T,M,origin,first,eps); break
    switch (variant) {
        CASE(0,128,2,64,64); CASE(1,128,2,64,256); CASE(2,128,4,32,64);
        CASE(3,128,4,32,256); CASE(4,128,8,16,64); CASE(5,128,8,16,256);
        CASE(6,512,2,64,64); CASE(7,512,2,64,256); CASE(8,512,4,64,64);
        CASE(9,512,4,64,256); CASE(10,512,8,64,64); CASE(11,512,8,64,256);
        CASE(12,128,1,128,128); CASE(13,512,1,512,512); CASE(14,512,2,256,256);
        CASE(15,512,4,128,128); CASE(16,512,8,32,64); CASE(17,512,16,32,64);
        PREFILL_CASE(42,128,8,16,64); PREFILL_CASE(43,512,8,32,64);
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

} // namespace detail

at::Tensor compress(const at::Tensor& kv, const at::Tensor& gate,
                    const at::Tensor& ape, const at::Tensor& weight,
                    double eps, int64_t origin, int64_t first, int64_t blocks) {
  TORCH_CHECK(kv.is_cuda() && kv.dim() == 3 && kv.scalar_type() == at::kBFloat16,
              "CSA native kv must be HIP BF16 [batch,tokens,2*dim]");
  const c10::cuda::CUDAGuard guard(kv.device());
  hipDeviceProp_t properties{};
  TORCH_CHECK(hipGetDeviceProperties(&properties, kv.get_device()) == hipSuccess &&
              std::strncmp(properties.gcnArchName,"gfx938",6) == 0,
              "CSA native execution requires gfx938");
  const auto batch=kv.size(0), tokens=kv.size(1), dim=kv.size(2)/2;
  TORCH_CHECK((dim==128 || dim==512) && kv.size(2)==2*dim && kv.numel()<=INT_MAX,
              "unsupported native CSA geometry");
  TORCH_CHECK(origin>=0 && first>=0 && blocks>=0 && first+blocks<=INT_MAX/2 &&
              origin<=INT_MAX && 2*(first+blocks)-origin<=tokens &&
              (blocks==0 || origin<=std::max(int64_t(0),2*first-2)),
              "CSA input does not cover blocks and overlap halo");
  TORCH_CHECK(std::isfinite(eps) && eps>0 && eps<=FLT_MAX,"invalid CSA epsilon");
  auto check=[&](const at::Tensor& t,at::ScalarType dtype,at::IntArrayRef shape) {
    TORCH_CHECK(t.device()==kv.device() && t.scalar_type()==dtype &&
                t.sizes()==shape && t.is_contiguous() &&
                reinterpret_cast<uintptr_t>(t.data_ptr())%32==0,
                "CSA native tensor has incompatible metadata or alignment");
    TORCH_CHECK(!at::GradMode::is_enabled() || !t.requires_grad(),
                "CSA native execution is inference-only");
  };
  check(kv,at::kBFloat16,{batch,tokens,2*dim});
  check(gate,at::kBFloat16,{batch,tokens,2*dim});
  check(ape,at::kFloat,{2,2*dim});check(weight,at::kFloat,{dim});
  auto output=at::empty({batch,blocks,dim},kv.options());
  if(batch && blocks) {
    int rc=detail::launch(
      reinterpret_cast<const uint16_t*>(kv.data_ptr<at::BFloat16>()),
      reinterpret_cast<const uint16_t*>(gate.data_ptr<at::BFloat16>()),
      ape.data_ptr<float>(),weight.data_ptr<float>(),
      reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
      batch,tokens,dim,blocks,origin,first,eps,dim==128?4:16,
      at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(rc==hipSuccess,"CSA HIP launch failed: ",hipGetErrorString(static_cast<hipError_t>(rc)));
  }
  return output;
}
} // namespace lightop::glm_xt_csa
