// SPDX-License-Identifier: Apache-2.0
// Vectorized wide BF16 per-token INT8 quantization for gfx938 (wave64).
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ int wave64_max(int v) {
  v = max(v, __builtin_amdgcn_mov_dpp(v, 0x118, 0xf, 0xf, true));
  v = max(v, __builtin_amdgcn_mov_dpp(v, 0x114, 0xf, 0xf, true));
  v = max(v, __builtin_amdgcn_mov_dpp(v, 0x112, 0xf, 0xf, true));
  v = max(v, __builtin_amdgcn_mov_dpp(v, 0x111, 0xf, 0xf, true));
  v = max(v, __builtin_amdgcn_mov_dpp(v, 0x142, 0xa, 0xf, true));
  v = max(v, __builtin_amdgcn_mov_dpp(v, 0x143, 0xf, 0xf, true));
  return v;
}

template <int Width, int Threads>
__global__ __launch_bounds__(Threads) void per_token_quant_int8_bf16_wide(
    const B8 *__restrict__ input,
    Q8 *__restrict__ output,
    float *__restrict__ scales) {
  static_assert(Width % 8 == 0, "Width must be a multiple of 8");
  static_assert(Threads % 64 == 0, "Threads must be a multiple of 64");
  constexpr int VecCols = Width / 8;
  constexpr int Chunks = (VecCols + Threads - 1) / Threads;
  constexpr int Waves = Threads / 64;

  const int t = threadIdx.x;
  const int64_t row = blockIdx.x;
  const int64_t row_off = row * VecCols;

  B8 cached[Chunks];
  int peak = 0;

#pragma unroll
  for (int i = 0; i < Chunks; ++i) {
    const int c = i * Threads + t;
    if constexpr (VecCols % Threads == 0) {
      B8 v = input[row_off + c];
      cached[i] = v;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint16_t abs_bits = v[j] & 0x7fffu;
        if (abs_bits <= 0x7f80u) {
          peak = max(peak, static_cast<int>(abs_bits));
        }
      }
    } else if (c < VecCols) {
      B8 v = input[row_off + c];
      cached[i] = v;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint16_t abs_bits = v[j] & 0x7fffu;
        if (abs_bits <= 0x7f80u) {
          peak = max(peak, static_cast<int>(abs_bits));
        }
      }
    }
  }

  peak = wave64_max(peak);

  __shared__ int wave_max[Waves];
  if ((t & 63) == 63) {
    wave_max[t >> 6] = peak;
  }
  __syncthreads();

  peak = 0;
#pragma unroll
  for (int w = 0; w < Waves; ++w) {
    peak = max(peak, wave_max[w]);
  }

  const float absmax = fmaxf(bf16_to_f32(static_cast<uint16_t>(peak)), 1.0e-10f);
  const float inv = 127.0f / absmax;
  if (t == 0) {
    scales[row] = absmax / 127.0f;
  }

#pragma unroll
  for (int i = 0; i < Chunks; ++i) {
    const int c = i * Threads + t;
    if constexpr (VecCols % Threads == 0) {
      const B8 v = cached[i];
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = static_cast<int8_t>(nearbyintf(bf16_to_f32(v[j]) * inv));
      }
      output[row_off + c] = q;
    } else if (c < VecCols) {
      const B8 v = cached[i];
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = static_cast<int8_t>(nearbyintf(bf16_to_f32(v[j]) * inv));
      }
      output[row_off + c] = q;
    }
  }
}

}  // namespace

extern "C" int launch_per_token_quant_int8_bf16_wide(
    const void *input,
    void *output,
    void *scales,
    int rows,
    int width,
    hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  const auto *in = static_cast<const B8 *>(input);
  auto *out = static_cast<Q8 *>(output);
  auto *sc = static_cast<float *>(scales);
  switch (width) {
    case 1280: per_token_quant_int8_bf16_wide<1280, 192><<<rows, 192, 0, stream>>>(in, out, sc); break;
    case 1536: per_token_quant_int8_bf16_wide<1536, 192><<<rows, 192, 0, stream>>>(in, out, sc); break;
    case 1792: per_token_quant_int8_bf16_wide<1792, 256><<<rows, 256, 0, stream>>>(in, out, sc); break;
    case 2048: per_token_quant_int8_bf16_wide<2048, 256><<<rows, 256, 0, stream>>>(in, out, sc); break;
    case 2688: per_token_quant_int8_bf16_wide<2688, 192><<<rows, 192, 0, stream>>>(in, out, sc); break;
    case 3072: per_token_quant_int8_bf16_wide<3072, 192><<<rows, 192, 0, stream>>>(in, out, sc); break;
    case 4096: per_token_quant_int8_bf16_wide<4096, 256><<<rows, 256, 0, stream>>>(in, out, sc); break;
    case 4608: per_token_quant_int8_bf16_wide<4608, 320><<<rows, 320, 0, stream>>>(in, out, sc); break;
    case 5376: per_token_quant_int8_bf16_wide<5376, 384><<<rows, 384, 0, stream>>>(in, out, sc); break;
    case 6144: per_token_quant_int8_bf16_wide<6144, 384><<<rows, 384, 0, stream>>>(in, out, sc); break;
    case 7168: per_token_quant_int8_bf16_wide<7168, 448><<<rows, 448, 0, stream>>>(in, out, sc); break;
    case 12288: per_token_quant_int8_bf16_wide<12288, 512><<<rows, 512, 0, stream>>>(in, out, sc); break;
    case 14336: per_token_quant_int8_bf16_wide<14336, 512><<<rows, 512, 0, stream>>>(in, out, sc); break;
    case 16384: per_token_quant_int8_bf16_wide<16384, 512><<<rows, 512, 0, stream>>>(in, out, sc); break;
    default: return -1;
  }
  return static_cast<int>(hipGetLastError());
}
