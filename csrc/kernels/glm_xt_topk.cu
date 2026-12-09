// SPDX-License-Identifier: Apache-2.0
#include "../include/glm_xt_topk.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <rocprim/block/block_radix_sort.hpp>
#include <rocprim/block/block_sort.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <climits>

#define XT_SORT_KIND 3
#define XT_FAST_EXACT 3
#define XT_POOL_SPARSE_RANK 1
namespace lightop::glm_xt_topk {
namespace width51264 {
#define XT_SCORE_WIDTH 51264
#include "glm_xt_topk/gather.h"
#include "glm_xt_topk/finish.h"
int run(const float* scores, const int* lengths, float* pivots, uint64_t* keys,
        int* counts, int* out, int rows, hipStream_t stream) {
  int rc = xt_sample_verify_scores(scores,lengths,pivots,counts,rows,stream);
  if(rc != hipSuccess) return rc;
  rc = gather_row_pool_rows(scores,lengths,pivots,keys,counts,rows,4,stream);
  if(rc != hipSuccess) return rc;
  dense_rows<512,false,true><<<rows,512,0,stream>>>(scores,lengths,keys,counts,out,0,4096);
  return hipGetLastError();
}
#undef XT_SCORE_WIDTH
} // namespace width51264
namespace width65600 {
#define XT_SCORE_WIDTH 65600
#include "glm_xt_topk/gather.h"
#include "glm_xt_topk/finish.h"
int run(const float* scores, const int* lengths, float* pivots, uint64_t* keys,
        int* counts, int* out, int rows, hipStream_t stream) {
  int rc = xt_sample_verify_128k(scores,lengths,pivots,counts,rows,stream);
  if(rc != hipSuccess) return rc;
  rc = gather_row_pool_rows(scores,lengths,pivots,keys,counts,rows,4,stream);
  if(rc != hipSuccess) return rc;
  dense_rows<512,false,true><<<rows,512,0,stream>>>(scores,lengths,keys,counts,out,0,4096);
  return hipGetLastError();
}
#undef XT_SCORE_WIDTH
} // namespace width65600
namespace width66048 {
#define XT_SCORE_WIDTH 66048
#include "glm_xt_topk/gather.h"
#include "glm_xt_topk/finish.h"
int run(const float* scores, const int* lengths, float* pivots, uint64_t* keys,
        int* counts, int* out, int rows, hipStream_t stream) {
  int rc = xt_sample_verify_scores(scores,lengths,pivots,counts,rows,stream);
  if(rc != hipSuccess) return rc;
  rc = gather_row_pool_rows(scores,lengths,pivots,keys,counts,rows,4,stream);
  if(rc != hipSuccess) return rc;
  dense_rows<512,false,true><<<rows,512,0,stream>>>(scores,lengths,keys,counts,out,0,4096);
  return hipGetLastError();
}
#undef XT_SCORE_WIDTH
} // namespace width66048

at::Tensor select(const at::Tensor& scores, const at::Tensor& lengths) {
  TORCH_CHECK(scores.is_cuda() && scores.dim()==2 && scores.scalar_type()==at::kFloat,
              "Top1024 scores must be HIP FP32 [rows,width]");
  const c10::cuda::CUDAGuard guard(scores.device());
  hipDeviceProp_t properties{};
  TORCH_CHECK(hipGetDeviceProperties(&properties,scores.get_device())==hipSuccess &&
              std::strncmp(properties.gcnArchName,"gfx938",6)==0,
              "Top1024 native execution requires gfx938");
  const auto rows=scores.size(0), columns=scores.size(1), width=scores.stride(0);
  TORCH_CHECK(rows<=32767 && rows*width<=INT_MAX && scores.stride(1)==1 &&
              ((width==51264 && columns==width) || (width==65600 && columns==width) ||
               (width==66048 && (columns==65536 || columns==width))) &&
              reinterpret_cast<uintptr_t>(scores.data_ptr())%32==0,
              "unsupported native Top1024 layout");
  TORCH_CHECK(lengths.device()==scores.device() && lengths.scalar_type()==at::kInt &&
              lengths.dim()==1 && lengths.numel()==rows && lengths.is_contiguous(),
              "Top1024 lengths must be same-device contiguous INT32 [rows]");
  TORCH_CHECK(!at::GradMode::is_enabled() || !scores.requires_grad(),
              "Top1024 native execution is inference-only");
  auto output=at::empty({rows,1024},lengths.options());
  if(!rows) return output;
  auto pivots=at::empty({rows},scores.options());
  auto keys=at::empty({rows,4096},scores.options().dtype(at::kLong));
  auto counts=at::empty({rows},lengths.options());
  auto stream=at::cuda::getCurrentCUDAStream();
  int rc;
#define RUN(W) case W: rc=width##W::run(scores.data_ptr<float>(),lengths.data_ptr<int>(),pivots.data_ptr<float>(),reinterpret_cast<uint64_t*>(keys.data_ptr<int64_t>()),counts.data_ptr<int>(),output.data_ptr<int>(),rows,stream);break
  switch(width) { RUN(51264); RUN(65600); RUN(66048); default: rc=hipErrorInvalidValue; }
#undef RUN
  TORCH_CHECK(rc==hipSuccess,"Top1024 HIP launch failed: ",hipGetErrorString(static_cast<hipError_t>(rc)));
  return output;
}
} // namespace lightop::glm_xt_topk
