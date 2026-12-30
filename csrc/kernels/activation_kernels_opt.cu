// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>



namespace at {
namespace native {

using bfloat16 = at::BFloat16;

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&),
          bool act_first>
__device__ __forceinline__ scalar_t compute(const scalar_t& x,
                                            const scalar_t& y) {
  return act_first ? ACT_FN(x) * y : x * ACT_FN(y);
}
// Activation and gating kernel template.
template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&),
          bool act_first>
__global__ void act_and_mul_kernel(
    scalar_t* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., 2, d]
    const int d) {
  const int64_t token_idx = blockIdx.x;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    const scalar_t x = input[token_idx * 2 * d + idx];
    const scalar_t y = input[token_idx * 2 * d + d + idx];
    out[token_idx * d + idx] = compute<scalar_t, ACT_FN, act_first>(x, y);
  }
}

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&), int VEC,
          bool act_first>
__global__ void act_and_mul_kernel_opt1(
    scalar_t* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., 2, d]
    const int d) {
  using VecType = at::native::memory::aligned_vector<scalar_t, VEC>;
  const int64_t token_idx= blockIdx.x;
  int idx = threadIdx.x * VEC;
  if (idx < d) {
    const int64_t x_index = token_idx * 2 * d + idx;
    const int64_t y_index = token_idx * d + idx;
    VecType* x1 = (VecType*)(input + x_index);
    VecType* x2 = (VecType*)(input + x_index + d);
    VecType* y = (VecType*)(out + y_index);
    scalar_t r_x1[VEC];
    scalar_t r_x2[VEC];
    scalar_t r_y[VEC];
    *(VecType*)r_x1 = *x1;
    *(VecType*)r_x2 = *x2;
#pragma unroll
    for (int i = 0; i < VEC; i++) {
      r_y[i] = ACT_FN(r_x1[i]) * r_x2[i];
    }
    *y = *(VecType*)r_y;
  }
}

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&), int VEC,
          bool act_first>
__global__ void act_and_mul_kernel_opt2(
    scalar_t* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., 2, d]
    const int d) {
  using VecType = at::native::memory::aligned_vector<scalar_t, VEC>;
  const int64_t token_idx = blockIdx.x;
  int idx = threadIdx.x * VEC;

  for (; idx < d; idx += blockDim.x * VEC) {
    const int64_t x_index = token_idx * 2 * d + idx;
    const int64_t y_index = token_idx * d + idx;
    VecType* x1 = (VecType*)(input + x_index);
    VecType* x2 = (VecType*)(input + x_index + d);
    VecType* y = (VecType*)(out + y_index);

    scalar_t r_x1[VEC];
    scalar_t r_x2[VEC];
    scalar_t r_y[VEC];
    *(VecType*)r_x1 = *x1;
    *(VecType*)r_x2 = *x2;
#pragma unroll
    for (int i = 0; i < VEC; i++) {
      r_y[i] = ACT_FN(r_x1[i]) * r_x2[i];
    }
    *y = *(VecType*)r_y;
  }
}

// 一个block处理 blockDim.x * VEC 个元素
template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&), int VEC,
          bool act_first>
__global__ void act_and_mul_kernel_opt3(
    scalar_t* __restrict__ out,          
    const scalar_t* __restrict__ input,  
    const int64_t total_elements,        
    const int d) {
  using VecType = at::native::memory::aligned_vector<scalar_t, VEC>;
  
  int64_t global_idx = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
  int64_t stride = gridDim.x * blockDim.x * VEC;

  for (; global_idx < total_elements; global_idx += stride) {
    const int64_t token_idx = global_idx / d;
    const int64_t idx = global_idx % d; 
    const int64_t x_index = token_idx * 2 * d + idx;
    const int64_t y_index = global_idx; 

    VecType* x1 = (VecType*)(input + x_index);
    VecType* x2 = (VecType*)(input + x_index + d);
    VecType* y = (VecType*)(out + y_index);

    scalar_t r_x1[VEC];
    scalar_t r_x2[VEC];
    scalar_t r_y[VEC];
    *(VecType*)r_x1 = *x1;
    *(VecType*)r_x2 = *x2;
#pragma unroll
    for (int i = 0; i < VEC; i++) {
      r_y[i] = ACT_FN(r_x1[i]) * r_x2[i];
    }
    *y = *(VecType*)r_y;
  }
}

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&), int VEC,
          bool act_first>
__global__ void act_and_mul_kernel_opt4(
    scalar_t* __restrict__ out,          
    const scalar_t* __restrict__ input,  
    const int d) {
  using VecType = at::native::memory::aligned_vector<scalar_t, VEC>;
  
  const int64_t token_idx = blockIdx.y;
  int64_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
  int64_t stride = gridDim.x * blockDim.x * VEC;

  for (; idx < d; idx += stride) {
    const int64_t x_index = token_idx * 2 * d + idx;
    const int64_t y_index = token_idx * d + idx; 

    VecType* x1 = (VecType*)(input + x_index);
    VecType* x2 = (VecType*)(input + x_index + d);
    VecType* y = (VecType*)(out + y_index);

    scalar_t r_x1[VEC];
    scalar_t r_x2[VEC];
    scalar_t r_y[VEC];
    *(VecType*)r_x1 = *x1;
    *(VecType*)r_x2 = *x2;
#pragma unroll
    for (int i = 0; i < VEC; i++) {
      r_y[i] = ACT_FN(r_x1[i]) * r_x2[i];
    }
    *y = *(VecType*)r_y;
  }
}
template<typename scalar_t> 
static __device__ inline void from_float(scalar_t &out ,float f){
  if constexpr(!std::is_same<scalar_t, uint16_t>::value){
    out=f;
  }
  else{
    uint32_t u = *(uint32_t*)(&f);
    u += 0x8000; 
    out = u>>16;
  }
}
template<typename scalar_t> 
static __device__ inline float to_float(scalar_t in){
  if constexpr(!std::is_same<scalar_t, uint16_t>::value){
    return in;
  }
  else{
    union{
        uint32_t int32;
        float    fp32;
    } u = {uint32_t(in) << 16};
    return u.fp32;
  }
}

template <typename T>
__device__ __forceinline__ T silu_kernel(const T& x) {
  float x_float = (float)x;
  constexpr float LOG2E = 1.44269504088896340736f;
  return (T)(x_float / (1.0f + __builtin_amdgcn_exp2f(-x_float * LOG2E)));
}

template <>
__device__ __forceinline__ bfloat16 silu_kernel<bfloat16>(const bfloat16& x) {
  float x_f32 = to_float(x);
  constexpr float LOG2E = 1.44269504088896340736f;
  float silu_f32 = (x_f32 / (1.0f + __builtin_amdgcn_exp2f(-x_f32 * LOG2E)));
  bfloat16 out_u16;
  from_float(out_u16, silu_f32);
  return out_u16;
}
// template <>
// __device__ __forceinline__ bfloat16 silu_kernel<bfloat16>(const bfloat16& x) {
//   float x_f32 = to_float(x);
//   float silu_f32 = (x_f32 / (1.0f + __expf(-x_f32)));
//   bfloat16 out_u16;
//   from_float(out_u16, silu_f32);
//   return out_u16;
// }
// template <>
// __device__ __forceinline__ bfloat16 silu_kernel<bfloat16>(const bfloat16& x) {
//   #if defined(__gfx938__)
//   short x_short = reinterpret_cast<const short&>(x);
//   float x_f32 = __builtin_hcu_cvt_f32_bf16(x_short, false, 0, false);
//   #else
//   float x_f32 = (float)x;
//   #endif

//   constexpr float LOG2E = 1.44269504088896340736f;
//   float silu_f32 = (x_f32 / (1.0f + __builtin_amdgcn_exp2f(-x_f32 * LOG2E)));
//   // printf("in");
//   #if defined(__gfx938__)
//   short silu_short = __builtin_hcu_cvt_bf16_f32(silu_f32, false, false);
//   return *(bfloat16*)&silu_short;
//   #else
//   return (bfloat16)silu_f32;
//   #endif
// }


template <typename T>
__device__ __forceinline__ T gelu_kernel(const T& x) {
  // Equivalent to PyTorch GELU with 'none' approximation.
  // Refer to:
  // https://github.com/pytorch/pytorch/blob/8ac9b20d4b090c213799e81acf48a55ea8d437d6/aten/src/ATen/native/cuda/ActivationGeluKernel.cu#L36-L38
  const float f = (float)x;
  constexpr float ALPHA = M_SQRT1_2;
  return (T)(f * 0.5f * (1.0f + std::erf(f * ALPHA)));
}

template <typename T>
__device__ __forceinline__ T gelu_tanh_kernel(const T& x) {
  // Equivalent to PyTorch GELU with 'tanh' approximation.
  // Refer to:
  // https://github.com/pytorch/pytorch/blob/8ac9b20d4b090c213799e81acf48a55ea8d437d6/aten/src/ATen/native/cuda/ActivationGeluKernel.cu#L25-L30
  const float f = (float)x;
  constexpr float BETA = M_SQRT2 * M_2_SQRTPI * 0.5f;
  constexpr float KAPPA = 0.044715;
  float x_cube = f * f * f;
  float inner = BETA * (f + KAPPA * x_cube);
  return (T)(0.5f * f * (1.0f + std::tanhf(inner)));
}


// Standalone activations share their functors with the generic gated
// kernels. They write the activation directly, before any multiplication.
template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&), int VEC>
__global__ void act_elementwise_kernel(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const int64_t n) {
  using VecType = at::native::memory::aligned_vector<scalar_t, VEC>;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x * VEC;
  for (int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * VEC;
       idx < n;
       idx += stride) {
    if (idx + VEC <= n) {
      const VecType in_vec = *reinterpret_cast<const VecType*>(input + idx);
      VecType out_vec;
      #pragma unroll
      for (int i = 0; i < VEC; ++i) {
        out_vec.val[i] = ACT_FN(in_vec.val[i]);
      }
      *reinterpret_cast<VecType*>(out + idx) = out_vec;
    } else {
      #pragma unroll
      for (int i = 0; i < VEC; ++i) {
        const int64_t j = idx + i;
        if (j < n) {
          out[j] = ACT_FN(input[j]);
        }
      }
    }
  }
}

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&)>
__global__ void act_elementwise_scalar_kernel(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const int64_t n) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < n;
       idx += stride) {
    out[idx] = ACT_FN(input[idx]);
  }
}

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&)>
void launch_act_elementwise(
    const scalar_t* input,
    scalar_t* output,
    int64_t n,
    cudaStream_t stream) {
  constexpr int kBlock = 256;
  constexpr int kVec = sizeof(scalar_t) == 2 ? 8 : 4;
  constexpr int64_t kMaxGrid = 2147483647LL;
  const int64_t vec_bytes = (int64_t)kVec * sizeof(scalar_t);
  const bool aligned =
      reinterpret_cast<std::uintptr_t>(input) % vec_bytes == 0 &&
      reinterpret_cast<std::uintptr_t>(output) % vec_bytes == 0;
  if (aligned) {
    const int64_t elements_per_block = (int64_t)kBlock * kVec;
    int64_t blocks = (n + elements_per_block - 1) / elements_per_block;
    if (blocks > kMaxGrid) {
      blocks = kMaxGrid;
    }
    act_elementwise_kernel<scalar_t, ACT_FN, kVec><<<(int)blocks, kBlock, 0, stream>>>(
        output, input, n);
  } else {
    int64_t blocks = (n + kBlock - 1) / kBlock;
    if (blocks > kMaxGrid) {
      blocks = kMaxGrid;
    }
    act_elementwise_scalar_kernel<scalar_t, ACT_FN><<<(int)blocks, kBlock, 0, stream>>>(
        output, input, n);
  }
}

void check_act_elementwise_tensors(
    const torch::Tensor& input,
    const torch::Tensor& output,
    const char* op_name) {
  TORCH_CHECK(input.is_cuda(), op_name, ": input must be CUDA/HIP tensor");
  TORCH_CHECK(output.is_cuda(), op_name, ": output must be CUDA/HIP tensor");
  TORCH_CHECK(input.is_contiguous(), op_name, ": input must be contiguous");
  TORCH_CHECK(output.is_contiguous(), op_name, ": output must be contiguous");
  TORCH_CHECK(input.sizes() == output.sizes(), op_name, ": shape mismatch");
  TORCH_CHECK(
      input.scalar_type() == output.scalar_type(),
      op_name, ": dtype mismatch between input and output");
  TORCH_CHECK(
      input.device() == output.device(),
      op_name, ": input and output must live on the same device");
  TORCH_CHECK(
      input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16 ||
          input.scalar_type() == at::kFloat,
      op_name, ": only float16/bfloat16/float32 are supported");
}

void silu_opt_impl(const torch::Tensor& input, torch::Tensor& output) {
  check_act_elementwise_tensors(input, output, "silu_opt");
  const int64_t n = input.numel();
  if (n == 0) {
    return;
  }
  const at::cuda::OptionalCUDAGuard device_guard(input.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      input.scalar_type(), "silu_opt", [&] {
        launch_act_elementwise<scalar_t, silu_kernel<scalar_t>>(
            input.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            n,
            stream);
      });
}

void gelu_opt_impl(
    const torch::Tensor& input,
    torch::Tensor& output,
    bool use_tanh) {
  check_act_elementwise_tensors(input, output, "gelu_opt");
  const int64_t n = input.numel();
  if (n == 0) {
    return;
  }
  const at::cuda::OptionalCUDAGuard device_guard(input.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (use_tanh) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input.scalar_type(), "gelu_opt_tanh", [&] {
          launch_act_elementwise<scalar_t, gelu_tanh_kernel<scalar_t>>(
              input.data_ptr<scalar_t>(),
              output.data_ptr<scalar_t>(),
              n,
              stream);
        });
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        input.scalar_type(), "gelu_opt_none", [&] {
          launch_act_elementwise<scalar_t, gelu_kernel<scalar_t>>(
              input.data_ptr<scalar_t>(),
              output.data_ptr<scalar_t>(),
              n,
              stream);
        });
  }
}

namespace {
// A contiguous slice can still start partway through an aligned vector.
// Rows up to 512 elements use two elements per load. Wider rows use eight.
bool can_vectorize_gate(const Tensor& input, const Tensor& out, int64_t d) {
  if (d % 8 != 0 || d > 32768) return false;
  const auto alignment = (d <= 512 ? 2 : 8) * input.element_size();
  return reinterpret_cast<std::uintptr_t>(input.data_ptr()) % alignment == 0 &&
         reinterpret_cast<std::uintptr_t>(out.data_ptr()) % alignment == 0;
}

#ifdef USE_ROCM
bool supports_wide_bf16_gate(int device) {
  const auto* arch = at::cuda::getDeviceProperties(device)->gcnArchName;
  return std::strncmp(arch, "gfx936", 6) == 0 || std::strncmp(arch, "gfx938", 6) == 0;
}

// Preserve the two BF16 roundings of silu_kernel<bfloat16>(gate) * up.
__device__ __forceinline__ bfloat16 silu_bf16_wide(bfloat16 gate) {
  constexpr float log2e = 1.44269504088896340736f;
  const float a = static_cast<float>(gate);
  const float denom = 1.0f + __builtin_amdgcn_exp2f(-a * log2e);

  // Keep the reciprocal normal even for large finite denominators. One
  // residual correction matters near BF16 midpoints (e.g. gate = 5.9375).
  const float x = a * 0.25f;
  const float y = denom * 0.25f;
  const float r = __builtin_amdgcn_rcpf(y);
  const float q = x * r;
  const float corrected = __builtin_fmaf(__builtin_fmaf(-q, y, x), r, q);
  // Preserve signed zero and +inf when the residual would be undefined.
  const float act = (q == 0.0f || q == __builtin_inff()) ? q : corrected;

  // Round the activation to nearest-even. The following BF16 multiply
  // handles NaNs and rounds the final result using the usual ATen operator.
  const auto bits = __float_as_uint(act);
  const auto rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
  return bfloat16(static_cast<uint16_t>(rounded), bfloat16::from_bits());
}

using Bf16Pack = at::native::memory::aligned_vector<bfloat16, 8>;

__global__ void silu_mul_bf16_wide(Bf16Pack* __restrict__ out,
                                   const Bf16Pack* __restrict__ input,
                                   int row_packs) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= row_packs) return;
  const int row = blockIdx.y * row_packs;
  auto gate = input[2 * row + col];
  const auto up = input[2 * row + row_packs + col];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    gate.val[i] = silu_bf16_wide(gate.val[i]) * up.val[i];
  }
  out[row + col] = gate;
}
#endif
}  // namespace

#define LAUNCH_ACTIVATION_GATE_KERNEL(KERNEL, ACT_FIRST)                       \
  int d = input.size(-1) / 2;                                                  \
  int64_t num_tokens = input.numel() / input.size(-1);                         \
  dim3 grid(num_tokens);                                                       \
  dim3 block(std::min((int)d, 1024));                                          \
  if (num_tokens == 0) {                                                       \
    return;                                                                    \
  }                                                                            \
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));            \
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();                \
  AT_DISPATCH_FLOATING_TYPES_AND2(                                             \
      at::ScalarType::Half,                                                    \
      at::ScalarType::BFloat16,                                                \
      input.scalar_type(), "act_and_mul_kernel", [&] {                         \
        if (can_vectorize_gate(input, out, d)) {                               \
          if (d <= 512) {                                                      \
            act_and_mul_kernel_opt1<scalar_t, KERNEL<scalar_t>, 2, ACT_FIRST>  \
                <<<grid, 256, 0, stream>>>(out.data_ptr<scalar_t>(),           \
                                           input.data_ptr<scalar_t>(), d);     \
          } else if (d <= 1024) {                                              \
            act_and_mul_kernel_opt1<scalar_t, KERNEL<scalar_t>, 8, ACT_FIRST>  \
                <<<grid, 128, 0, stream>>>(out.data_ptr<scalar_t>(),           \
                                           input.data_ptr<scalar_t>(), d);     \
          } else if (d <= 2048) {                                              \
            act_and_mul_kernel_opt1<scalar_t, KERNEL<scalar_t>, 8, ACT_FIRST>  \
                <<<grid, 256, 0, stream>>>(out.data_ptr<scalar_t>(),           \
                                           input.data_ptr<scalar_t>(), d);     \
          } else if (d <= 4096) {                                              \
            act_and_mul_kernel_opt1<scalar_t, KERNEL<scalar_t>, 8, ACT_FIRST>  \
                <<<grid, 512, 0, stream>>>(out.data_ptr<scalar_t>(),           \
                                           input.data_ptr<scalar_t>(), d);     \
          } else {                                                             \
            if (num_tokens <= 1024){\
              constexpr int VEC = 8;                                           \
              constexpr int threads_per_block = 512;                          \
              int64_t elements_per_block = threads_per_block * VEC;            \
              int64_t blocks_x = (d + elements_per_block - 1) / elements_per_block; \
              dim3 grid(blocks_x, num_tokens);                            \
              dim3 block(threads_per_block);                              \
              act_and_mul_kernel_opt4<scalar_t, KERNEL<scalar_t>, VEC, ACT_FIRST> \
                  <<<grid, block, 0, stream>>>(out.data_ptr<scalar_t>(),\
                                                         input.data_ptr<scalar_t>(),\
                                                         d);                   \
            } else {                                                           \
              act_and_mul_kernel_opt2<scalar_t, KERNEL<scalar_t>, 8, ACT_FIRST>\
                  <<<grid, 1024, 0, stream>>>(out.data_ptr<scalar_t>(),        \
                                              input.data_ptr<scalar_t>(), d);  \
            }                                                                  \
          }                                                                    \
        } else {                                                               \
          act_and_mul_kernel<scalar_t, KERNEL<scalar_t>, ACT_FIRST>            \
              <<<grid, block, 0, stream>>>(out.data_ptr<scalar_t>(),           \
                                           input.data_ptr<scalar_t>(), d);     \
        }                                                                      \
      });

void silu_and_mul_opt(torch::Tensor& out, torch::Tensor& input) {
#ifdef USE_ROCM
  if (input.numel() == 0) return;
  const int64_t width = input.size(-1) / 2;
  const int64_t rows = input.numel() / input.size(-1);
  // Use two-wave blocks for wide rows. Small batches can run faster
  // on the original path, and grid.y can index at most 65535 rows.
  if (input.scalar_type() == at::kBFloat16 && width > 4096 &&
      rows >= 64 && rows <= 65535 && input.is_cuda() &&
      can_vectorize_gate(input, out, width) && supports_wide_bf16_gate(input.get_device())) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    constexpr int threads = 128;
    const int packs = static_cast<int>(width / 8);
    const dim3 grid((packs + threads - 1) / threads, rows);
    silu_mul_bf16_wide<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<Bf16Pack*>(out.data_ptr<bfloat16>()),
        reinterpret_cast<const Bf16Pack*>(input.data_ptr<bfloat16>()), packs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#endif
  LAUNCH_ACTIVATION_GATE_KERNEL(silu_kernel, true);
}

void gelu_and_mul_opt(torch::Tensor& out,   
                  torch::Tensor& input) 
{
  LAUNCH_ACTIVATION_GATE_KERNEL(gelu_kernel, true);
}
void gelu_tanh_and_mul_opt(torch::Tensor& out,  
                       torch::Tensor& input) 
{
  LAUNCH_ACTIVATION_GATE_KERNEL(gelu_tanh_kernel, true);
}

torch::Tensor silu_opt(const torch::Tensor& input) {
  auto output = torch::empty_like(input);
  silu_opt_impl(input, output);
  return output;
}

torch::Tensor silu_opt_out(const torch::Tensor& input, torch::Tensor& output) {
  silu_opt_impl(input, output);
  return output;
}

torch::Tensor gelu_opt(
    const torch::Tensor& input,
    c10::string_view approximate) {
  const bool use_tanh = (approximate == "tanh");
  TORCH_CHECK(
      approximate == "none" || use_tanh,
      "gelu_opt: approximate must be none|tanh");
  auto output = torch::empty_like(input);
  gelu_opt_impl(input, output, use_tanh);
  return output;
}

torch::Tensor gelu_opt_out(
    const torch::Tensor& input,
    torch::Tensor& output,
    c10::string_view approximate) {
  const bool use_tanh = (approximate == "tanh");
  TORCH_CHECK(
      approximate == "none" || use_tanh,
      "gelu_opt: approximate must be none|tanh");
  gelu_opt_impl(input, output, use_tanh);
  return output;
}

}  
}


