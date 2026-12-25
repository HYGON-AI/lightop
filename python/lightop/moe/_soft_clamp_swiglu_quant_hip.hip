// SPDX-License-Identifier: Apache-2.0
// Vectorized gfx938 wave64/block bit-exact BF16 LUT soft-clamp SwiGLU
// (limit * tanh(x / limit)) + BF16 rounding + per-token symmetric INT8 quant.
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float round_bf16(float x) {
  const uint32_t u = __float_as_uint(x);
  return ((u & 0x7fffffffu) > 0x7f800000u)
             ? x
             : __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

__device__ __forceinline__ float sigmoid_triton(float x) {
  // Exact AMDGCN lowering of Triton tl.sigmoid: exp2f(-log2e * x) + 1-step NR rcpf.
  const float d = 1.0f + __builtin_amdgcn_exp2f(-0x1.715476p+0f * x);
  const float r = __builtin_amdgcn_rcpf(d);
  return r == 0.0f ? 0.0f : fmaf(r, fmaf(-d, r, 1.0f), r);
}

__device__ __forceinline__ float eval_w4a8_triton_pair(
    uint16_t gb,
    uint16_t ub,
    float lim,
    float inv_lim) {
  const float gf = __uint_as_float(static_cast<uint32_t>(gb) << 16);
  const float uf = __uint_as_float(static_cast<uint32_t>(ub) << 16);
  const float g = lim * (2.0f * sigmoid_triton(2.0f * gf * inv_lim) - 1.0f);
  const float u = lim * (2.0f * sigmoid_triton(2.0f * uf * inv_lim) - 1.0f);
  return round_bf16((g * sigmoid_triton(g)) * u);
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

template <bool RoundAway>
__device__ __forceinline__ int8_t quant_elem_int8(float v, float inv) {
  const float scaled = v * inv;
  if (isnan(v) || isnan(scaled)) {
    return static_cast<int8_t>(0);
  }
  if constexpr (RoundAway) {
    // Ties away from zero matching Triton tl.where(x>=0, floor(x+0.5), ceil(x-0.5)).
    const float biased = scaled + copysignf(0.5f, scaled);
    return static_cast<int8_t>(
        fminf(127.0f, fmaxf(-127.0f, biased)));
  } else {
    return static_cast<int8_t>(
        __float2int_rn(fminf(127.0f, fmaxf(-127.0f, scaled))));
  }
}

// 1 wave64 per row, 4 rows per block (256 threads, zero LDS / __syncthreads).
// Used for OutWidth <= 4096 (Packs <= 512, at most 8 items/lane).
template <int OutWidth, bool RoundAway>
__global__ __launch_bounds__(256) void soft_clamp_swiglu_quant_wave4_kernel(
    const B8 *__restrict__ input,
    const float *__restrict__ gate_lut,
    const float *__restrict__ up_lut,
    Q8 *__restrict__ out,
    float *__restrict__ scales,
    int rows) {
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
      const float val = round_bf16(gate_lut[gate[j]] * up_lut[up[j]]);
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
        const float val = round_bf16(gate_lut[gate[j]] * up_lut[up[j]]);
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
      q[j] = quant_elem_int8<RoundAway>(a[i][j], inv);
    }
    out[pos + i * 64 + lane] = q;
  }
  if constexpr (TailLanes > 0) {
    if (lane < TailLanes) {
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = quant_elem_int8<RoundAway>(a[FullIters][j], inv);
      }
      out[pos + FullIters * 64 + lane] = q;
    }
  }
}

// Multi-wave block kernel (1 row per block, Waves * 64 threads).
// Used for OutWidth > 4096 (5376..21504) to keep VGPR usage compact.
template <int OutWidth, int Waves, bool RoundAway>
__global__ __launch_bounds__(Waves * 64) void soft_clamp_swiglu_quant_block_kernel(
    const B8 *__restrict__ input,
    const float *__restrict__ gate_lut,
    const float *__restrict__ up_lut,
    Q8 *__restrict__ out,
    float *__restrict__ scales,
    int rows) {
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
      const float val = round_bf16(gate_lut[gate[j]] * up_lut[up[j]]);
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
        const float val = round_bf16(gate_lut[gate[j]] * up_lut[up[j]]);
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
      q[j] = quant_elem_int8<RoundAway>(a[i][j], inv);
    }
    out[pos + i * Threads + tid] = q;
  }
  if constexpr (TailThreads > 0) {
    if (tid < TailThreads) {
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = quant_elem_int8<RoundAway>(a[FullIters][j], inv);
      }
      out[pos + FullIters * Threads + tid] = q;
    }
  }
}

// No-LUT pure-ALU W4A8 Triton-exact wave4 kernel (1 wave64/row, 4 rows/block, 0 LDS).
template <int OutWidth, bool RoundAway>
__global__ __launch_bounds__(256) void soft_clamp_swiglu_quant_w4a8_wave4_kernel(
    const B8 *__restrict__ input,
    Q8 *__restrict__ out,
    float *__restrict__ scales,
    float lim,
    float inv_lim,
    int rows) {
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
      const float val = eval_w4a8_triton_pair(gate[j], up[j], lim, inv_lim);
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
        const float val = eval_w4a8_triton_pair(gate[j], up[j], lim, inv_lim);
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
      q[j] = quant_elem_int8<RoundAway>(a[i][j], inv);
    }
    out[pos + i * 64 + lane] = q;
  }
  if constexpr (TailLanes > 0) {
    if (lane < TailLanes) {
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = quant_elem_int8<RoundAway>(a[FullIters][j], inv);
      }
      out[pos + FullIters * 64 + lane] = q;
    }
  }
}

// No-LUT pure-ALU W4A8 Triton-exact multi-wave block kernel (OutWidth > 4096).
template <int OutWidth, int Waves, bool RoundAway>
__global__ __launch_bounds__(Waves * 64) void soft_clamp_swiglu_quant_w4a8_block_kernel(
    const B8 *__restrict__ input,
    Q8 *__restrict__ out,
    float *__restrict__ scales,
    float lim,
    float inv_lim,
    int rows) {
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
      const float val = eval_w4a8_triton_pair(gate[j], up[j], lim, inv_lim);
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
        const float val = eval_w4a8_triton_pair(gate[j], up[j], lim, inv_lim);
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
      q[j] = quant_elem_int8<RoundAway>(a[i][j], inv);
    }
    out[pos + i * Threads + tid] = q;
  }
  if constexpr (TailThreads > 0) {
    if (tid < TailThreads) {
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = quant_elem_int8<RoundAway>(a[FullIters][j], inv);
      }
      out[pos + FullIters * Threads + tid] = q;
    }
  }
}

}  // namespace

#define DISPATCH_WAVE4(W)                                                      \
  case W: {                                                                    \
    const int blocks = (rows + 3) / 4;                                         \
    if (round_away) {                                                          \
      soft_clamp_swiglu_quant_wave4_kernel<W, true>                            \
          <<<blocks, 256, 0, stream>>>(                                        \
              static_cast<const B8 *>(input),                                  \
              static_cast<const float *>(gate_lut),                            \
              static_cast<const float *>(up_lut),                              \
              static_cast<Q8 *>(out),                                          \
              static_cast<float *>(scales),                                    \
              rows);                                                           \
    } else {                                                                   \
      soft_clamp_swiglu_quant_wave4_kernel<W, false>                           \
          <<<blocks, 256, 0, stream>>>(                                        \
              static_cast<const B8 *>(input),                                  \
              static_cast<const float *>(gate_lut),                            \
              static_cast<const float *>(up_lut),                              \
              static_cast<Q8 *>(out),                                          \
              static_cast<float *>(scales),                                    \
              rows);                                                           \
    }                                                                          \
    break;                                                                     \
  }

#define DISPATCH_BLOCK(W, WAVES)                                               \
  case W: {                                                                    \
    if (round_away) {                                                          \
      soft_clamp_swiglu_quant_block_kernel<W, WAVES, true>                     \
          <<<rows, (WAVES) * 64, 0, stream>>>(                                 \
              static_cast<const B8 *>(input),                                  \
              static_cast<const float *>(gate_lut),                            \
              static_cast<const float *>(up_lut),                              \
              static_cast<Q8 *>(out),                                          \
              static_cast<float *>(scales),                                    \
              rows);                                                           \
    } else {                                                                   \
      soft_clamp_swiglu_quant_block_kernel<W, WAVES, false>                    \
          <<<rows, (WAVES) * 64, 0, stream>>>(                                 \
              static_cast<const B8 *>(input),                                  \
              static_cast<const float *>(gate_lut),                            \
              static_cast<const float *>(up_lut),                              \
              static_cast<Q8 *>(out),                                          \
              static_cast<float *>(scales),                                    \
              rows);                                                           \
    }                                                                          \
    break;                                                                     \
  }

extern "C" int launch_soft_clamp_swiglu_quant_int8(
    const void *input,
    const void *gate_lut,
    const void *up_lut,
    void *out,
    void *scales,
    int rows,
    int out_width,
    int round_away,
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

#define DISPATCH_W4A8_WAVE4(W)                                                 \
  case W: {                                                                    \
    const int blocks = (rows + 3) / 4;                                         \
    if (round_away) {                                                          \
      soft_clamp_swiglu_quant_w4a8_wave4_kernel<W, true>                       \
          <<<blocks, 256, 0, stream>>>(                                        \
              static_cast<const B8 *>(input),                                  \
              static_cast<Q8 *>(out),                                          \
              static_cast<float *>(scales),                                    \
              lim,                                                             \
              inv_lim,                                                         \
              rows);                                                           \
    } else {                                                                   \
      soft_clamp_swiglu_quant_w4a8_wave4_kernel<W, false>                      \
          <<<blocks, 256, 0, stream>>>(                                        \
              static_cast<const B8 *>(input),                                  \
              static_cast<Q8 *>(out),                                          \
              static_cast<float *>(scales),                                    \
              lim,                                                             \
              inv_lim,                                                         \
              rows);                                                           \
    }                                                                          \
    break;                                                                     \
  }

#define DISPATCH_W4A8_BLOCK(W, WAVES)                                          \
  case W: {                                                                    \
    if (round_away) {                                                          \
      soft_clamp_swiglu_quant_w4a8_block_kernel<W, WAVES, true>                \
          <<<rows, (WAVES) * 64, 0, stream>>>(                                 \
              static_cast<const B8 *>(input),                                  \
              static_cast<Q8 *>(out),                                          \
              static_cast<float *>(scales),                                    \
              lim,                                                             \
              inv_lim,                                                         \
              rows);                                                           \
    } else {                                                                   \
      soft_clamp_swiglu_quant_w4a8_block_kernel<W, WAVES, false>               \
          <<<rows, (WAVES) * 64, 0, stream>>>(                                 \
              static_cast<const B8 *>(input),                                  \
              static_cast<Q8 *>(out),                                          \
              static_cast<float *>(scales),                                    \
              lim,                                                             \
              inv_lim,                                                         \
              rows);                                                           \
    }                                                                          \
    break;                                                                     \
  }

extern "C" int launch_soft_clamp_swiglu_quant_int8_w4a8(
    const void *input,
    void *out,
    void *scales,
    int rows,
    int out_width,
    float lim,
    float inv_lim,
    int round_away,
    hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  switch (out_width) {
    DISPATCH_W4A8_WAVE4(384)
    DISPATCH_W4A8_WAVE4(768)
    DISPATCH_W4A8_WAVE4(1024)
    DISPATCH_W4A8_WAVE4(1344)
    DISPATCH_W4A8_WAVE4(1536)
    DISPATCH_W4A8_WAVE4(2048)
    DISPATCH_W4A8_WAVE4(2688)
    DISPATCH_W4A8_WAVE4(3072)
    DISPATCH_W4A8_WAVE4(4096)
    DISPATCH_W4A8_BLOCK(5376, 4)
    DISPATCH_W4A8_BLOCK(6144, 4)
    DISPATCH_W4A8_BLOCK(8192, 4)
    DISPATCH_W4A8_BLOCK(10752, 4)
    DISPATCH_W4A8_BLOCK(14336, 4)
    DISPATCH_W4A8_BLOCK(16384, 4)
    DISPATCH_W4A8_BLOCK(21504, 8)
    default:
      return -1;
  }
  return static_cast<int>(hipGetLastError());
}

#undef DISPATCH_W4A8_WAVE4
#undef DISPATCH_W4A8_BLOCK
