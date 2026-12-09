// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// LightOp host adapter for the bundled FlashKDA K1 and BV64 K2 templates.
#include "../include/glm_xt_kda.h"
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>
#include <climits>
#include <cfloat>
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
#include "glm_xt_kda/fwd_launch_impl.cuh"
#endif

namespace lightop::glm_xt_kda {
std::vector<at::Tensor> forward(const at::Tensor& q,const at::Tensor& k,
 const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,
 const at::Tensor& a_log,const at::Tensor& bias,const at::Tensor& initial,
 double scale,double lower_bound) {
 TORCH_CHECK(q.is_cuda() && q.dim()==4 && q.scalar_type()==at::kBFloat16,
   "KDA native Q must be HIP BF16 [B,T,H,128]");
 const c10::cuda::CUDAGuard guard(q.device());
 hipDeviceProp_t prop{};
 TORCH_CHECK(hipGetDeviceProperties(&prop,q.get_device())==hipSuccess &&
   std::strncmp(prop.gcnArchName,"gfx938",6)==0,"KDA native requires gfx938");
 auto b=q.size(0),t=q.size(1),h=q.size(2);
 TORCH_CHECK(b>0 && t>0 && h>0 && q.size(3)==128 && b*t*h*128*2<=INT_MAX,
   "unsupported native KDA geometry");
 TORCH_CHECK(std::isfinite(scale) && std::abs(scale)<=FLT_MAX && std::isfinite(lower_bound) &&
   lower_bound<0 && lower_bound>=-5.,"native KDA scale/bounded gate outside supported range");
 auto check=[&](const at::Tensor& x,at::ScalarType dtype,at::IntArrayRef shape) {
   TORCH_CHECK(x.device()==q.device() && x.scalar_type()==dtype && x.sizes()==shape &&
    x.is_contiguous() && reinterpret_cast<uintptr_t>(x.data_ptr())%16==0,"incompatible native KDA tensor metadata");
   TORCH_CHECK(!at::GradMode::is_enabled() || !x.requires_grad(),"native KDA is inference-only");
 };
 for(const auto& x:{q,k,v,g})check(x,at::kBFloat16,{b,t,h,128});
 check(beta,at::kBFloat16,{b,t,h});check(a_log,at::kFloat,{h});check(bias,at::kFloat,{h,128});
 check(initial,at::kFloat,{b,h,128,128});
 auto output=at::empty_like(v);auto final=at::empty_like(initial);
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
 using C=lightop::glm_xt_kda_detail::bf16_t;
 namespace detail=lightop::glm_xt_kda_detail;
 auto layout=detail::WorkspaceLayout<128>::fixed(h,t,b);
 auto workspace=at::empty({int64_t(layout.required_bytes())},q.options().dtype(at::kByte));
 auto stream=at::cuda::getCurrentCUDAStream();
 detail::launch_detail::launch_k1<C,false>(reinterpret_cast<const C*>(q.data_ptr()),
  reinterpret_cast<const C*>(k.data_ptr()),reinterpret_cast<const C*>(g.data_ptr()),
  reinterpret_cast<const C*>(beta.data_ptr()),scale,workspace.data_ptr(),layout.record_stride,
  b*t,h,b,nullptr,a_log.data_ptr<float>(),bias.data_ptr<float>(),lower_bound*1.4426950408889634,stream);
 TORCH_CHECK(hipGetLastError()==hipSuccess,"KDA K1 launch failed");
 detail::launch_detail::launch_bv64<C,float,detail::Rounding::RNE,true,true,false,false>(
  reinterpret_cast<const C*>(v.data_ptr()),reinterpret_cast<const C*>(beta.data_ptr()),
  initial.data_ptr(),final.data_ptr(),reinterpret_cast<C*>(output.data_ptr()),workspace.data_ptr(),
  layout.record_stride,b*t,h,b,nullptr,nullptr,nullptr,detail::SrRngArgs{},detail::CpSegArgs{},stream);
 auto rc=hipGetLastError();
 TORCH_CHECK(rc==hipSuccess,"KDA K2 launch failed: ",hipGetErrorString(rc));
#endif
 return {output,final};
}
} // namespace lightop::glm_xt_kda
