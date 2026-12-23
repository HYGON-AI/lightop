// SPDX-License-Identifier: Apache-2.0
// Vectorized gfx938 wave64/block soft-clamp SwiGLU (limit * tanh(x / limit))
// + BF16 rounding + per-token symmetric INT8 quantization for 2D BF16 inputs.
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float rcp_fast(float d) {
  return __builtin_amdgcn_rcpf(d);
}

__device__ __forceinline__ float soften_safe_rcp(
    uint16_t x, float limit, float inv_limit) {
  // Branchless soft-clamp limit * tanh(v / limit):
  // - For |v/limit| < 1/64, Taylor series preserves sub-1e-4 values to <1e-8 rel err.
  // - Otherwise e = exp2(-2*log2e*|u|) is in (0, 1], never overflows (even at +/-Inf).
  const float v = __uint_as_float(static_cast<uint32_t>(x) << 16);
  const float u = v * inv_limit;
  const float au = fabsf(u);
  const float e = __builtin_amdgcn_exp2f(-2.8853900817779268f * au);
  const float t = (1.0f - e) * rcp_fast(1.0f + e);
  const float big = copysignf(limit * t, v);
  const float small = v * fmaf(-(u * u), 0.3333333432674408f, 1.0f);
  return (au < 0.015625f) ? small : big;
}

__device__ __forceinline__ float round_bf16(float x) {
  const uint32_t u = __float_as_uint(x);
  return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

__device__ __forceinline__ float wave_reduce_max(float mx) {
#pragma unroll
  for (int step = 32; step >= 16; step >>= 1) {
    mx = fmaxf(mx, __shfl_xor(mx, step, 64));
  }
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0x128, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0x124, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0x4e, 15, 15, true)));
  mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                     __float_as_uint(mx), 0xb1, 15, 15, true)));
  return mx;
}

__device__ __forceinline__ float eval_soft_swiglu_bf16(
    uint16_t gate_bits, uint16_t up_bits, float limit, float inv_limit) {
  const float g = soften_safe_rcp(gate_bits, limit, inv_limit);
  const float u = soften_safe_rcp(up_bits, limit, inv_limit);
  const float sig =
      g * rcp_fast(1.0f + __builtin_amdgcn_exp2f(-1.4426950408889634f * g));
  return round_bf16(sig * u);
}

// 1 wave64 per row, 4 rows per block (256 threads, zero LDS / __syncthreads).
// Used for OutWidth <= 4096 (Packs <= 512, at most 8 items/lane).
template <int OutWidth>
__global__ __launch_bounds__(256) void soft_clamp_swiglu_quant_wave4_kernel(
    const B8 *__restrict__ input,
    Q8 *__restrict__ out,
    float *__restrict__ scales,
    int rows,
    float limit,
    float inv_limit) {
  constexpr int Packs = OutWidth / 8;
  constexpr int FullIters = Packs / 64;
  constexpr int TailLanes = Packs % 64;
  constexpr int Items = FullIters + (TailLanes > 0 ? 1 : 0);

  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + wave;
  if (row >= rows) {
    return;
  }

  const int64_t pos = row * Packs;
  float a[Items][8];
  float mx = 0.0f;

#pragma unroll
  for (int i = 0; i < FullIters; ++i) {
    const int64_t offset = 2 * pos + i * 64 + lane;
    const B8 gate = input[offset];
    const B8 up = input[offset + Packs];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float val = eval_soft_swiglu_bf16(gate[j], up[j], limit, inv_limit);
      a[i][j] = val;
      mx = fmaxf(mx, fabsf(val));
    }
  }
  if constexpr (TailLanes > 0) {
    if (lane < TailLanes) {
      const int64_t offset = 2 * pos + FullIters * 64 + lane;
      const B8 gate = input[offset];
      const B8 up = input[offset + Packs];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float val = eval_soft_swiglu_bf16(gate[j], up[j], limit, inv_limit);
        a[FullIters][j] = val;
        mx = fmaxf(mx, fabsf(val));
      }
    }
  }

  mx = wave_reduce_max(mx);
  mx = fmaxf(mx, 1.0e-10f);
  if (lane == 0) {
    scales[row] = mx / 127.0f;
  }
  const float inv = 127.0f / mx;

#pragma unroll
  for (int i = 0; i < FullIters; ++i) {
    Q8 q;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      q[j] = static_cast<int8_t>(
          __float2int_rn(fminf(127.0f, fmaxf(-127.0f, a[i][j] * inv))));
    }
    out[pos + i * 64 + lane] = q;
  }
  if constexpr (TailLanes > 0) {
    if (lane < TailLanes) {
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = static_cast<int8_t>(
            __float2int_rn(fminf(127.0f, fmaxf(-127.0f, a[FullIters][j] * inv))));
      }
      out[pos + FullIters * 64 + lane] = q;
    }
  }
}

// Multi-wave block kernel (1 row per block, Waves * 64 threads).
// Used for OutWidth > 4096 (5376..21504) to keep VGPR usage compact.
template <int OutWidth, int Waves>
__global__ __launch_bounds__(Waves * 64) void soft_clamp_swiglu_quant_block_kernel(
    const B8 *__restrict__ input,
    Q8 *__restrict__ out,
    float *__restrict__ scales,
    int rows,
    float limit,
    float inv_limit) {
  constexpr int Threads = Waves * 64;
  constexpr int Packs = OutWidth / 8;
  constexpr int FullIters = Packs / Threads;
  constexpr int TailThreads = Packs % Threads;
  constexpr int Items = FullIters + (TailThreads > 0 ? 1 : 0);

  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  __shared__ float wave_max[Waves];
  const int64_t pos = row * Packs;
  float a[Items][8];
  float mx = 0.0f;

#pragma unroll
  for (int i = 0; i < FullIters; ++i) {
    const int64_t offset = 2 * pos + i * Threads + tid;
    const B8 gate = input[offset];
    const B8 up = input[offset + Packs];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float val = eval_soft_swiglu_bf16(gate[j], up[j], limit, inv_limit);
      a[i][j] = val;
      mx = fmaxf(mx, fabsf(val));
    }
  }
  if constexpr (TailThreads > 0) {
    if (tid < TailThreads) {
      const int64_t offset = 2 * pos + FullIters * Threads + tid;
      const B8 gate = input[offset];
      const B8 up = input[offset + Packs];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float val = eval_soft_swiglu_bf16(gate[j], up[j], limit, inv_limit);
        a[FullIters][j] = val;
        mx = fmaxf(mx, fabsf(val));
      }
    }
  }

  mx = wave_reduce_max(mx);
  if (lane == 0) {
    wave_max[wave] = mx;
  }
  __syncthreads();

  float block_mx = 0.0f;
#pragma unroll
  for (int w = 0; w < Waves; ++w) {
    block_mx = fmaxf(block_mx, wave_max[w]);
  }
  block_mx = fmaxf(block_mx, 1.0e-10f);
  if (tid == 0) {
    scales[row] = block_mx / 127.0f;
  }
  const float inv = 127.0f / block_mx;

#pragma unroll
  for (int i = 0; i < FullIters; ++i) {
    Q8 q;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      q[j] = static_cast<int8_t>(
          __float2int_rn(fminf(127.0f, fmaxf(-127.0f, a[i][j] * inv))));
    }
    out[pos + i * Threads + tid] = q;
  }
  if constexpr (TailThreads > 0) {
    if (tid < TailThreads) {
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = static_cast<int8_t>(
            __float2int_rn(fminf(127.0f, fmaxf(-127.0f, a[FullIters][j] * inv))));
      }
      out[pos + FullIters * Threads + tid] = q;
    }
  }
}

}  // namespace

#define DISPATCH_WAVE4(W)                                                      \
  case W: {                                                                    \
    const int blocks = (rows + 3) / 4;                                         \
    soft_clamp_swiglu_quant_wave4_kernel<W><<<blocks, 256, 0, stream>>>(       \
        static_cast<const B8 *>(input),                                        \
        static_cast<Q8 *>(out),                                                \
        static_cast<float *>(scales),                                          \
        rows,                                                                  \
        limit,                                                                 \
        inv_limit);                                                            \
    break;                                                                     \
  }

#define DISPATCH_BLOCK(W, WAVES)                                               \
  case W: {                                                                    \
    soft_clamp_swiglu_quant_block_kernel<W, WAVES>                             \
        <<<rows, (WAVES) * 64, 0, stream>>>(                                   \
            static_cast<const B8 *>(input),                                    \
            static_cast<Q8 *>(out),                                            \
            static_cast<float *>(scales),                                      \
            rows,                                                              \
            limit,                                                             \
            inv_limit);                                                        \
    break;                                                                     \
  }

extern "C" int launch_soft_clamp_swiglu_quant_int8(
    const void *input,
    void *out,
    void *scales,
    int rows,
    int out_width,
    float limit,
    float inv_limit,
    hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  switch (out_width) {
    DISPATCH_WAVE4(384)
    DISPATCH_WAVE4(768)
    DISPATCH_WAVE4(1024)
    DISPATCH_WAVE4(1344)
    DISPATCH_WAVE4(1536)
    DISPATCH_WAVE4(2048)
    DISPATCH_WAVE4(2688)
    DISPATCH_WAVE4(3072)
    DISPATCH_WAVE4(4096)
    DISPATCH_BLOCK(5376, 4)
    DISPATCH_BLOCK(6144, 4)
    DISPATCH_BLOCK(8192, 4)
    DISPATCH_BLOCK(10752, 4)
    DISPATCH_BLOCK(14336, 4)
    DISPATCH_BLOCK(16384, 4)
    DISPATCH_BLOCK(21504, 8)
    default:
      return -1;
  }
  return static_cast<int>(hipGetLastError());
}

#undef DISPATCH_WAVE4
#undef DISPATCH_BLOCK
