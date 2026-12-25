// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Vectorized unweighted BF16 RMSNorm HIP kernel for small hidden dimensions
// (D in {128, 256, 512}) on gfx938.
//
// Matches lightop.op.rms_norm_opt (rms_kernel_small_hidden_multi_token with
// unit gamma) bit-for-bit by preserving the exact SubWarp __shfl_down reduction
// order and rsqrtf(sum / D + eps), while eliminating the gamma global read and
// using hardware v_cvt_pk_bf16_f32 conversion to saturate HBM bandwidth.

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ B2 pack_bf16(float a, float b) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
  return __builtin_bit_cast(B2, v);
}

template <int Width>
__device__ __forceinline__ float subwarp_sum_shfl_down(float val) {
#pragma unroll
  for (int offset = Width / 2; offset > 0; offset >>= 1) {
    val += __shfl_down(val, offset, Width);
  }
  return val;
}

template <int HiddenSize>
__device__ __forceinline__ B8 rms_norm_no_weight_compute(B8 v, float eps) {
  constexpr int kVec = 8;
  constexpr int kThreadsPerRow = HiddenSize / kVec;
  static_assert(HiddenSize == kThreadsPerRow * kVec);
  static_assert(kThreadsPerRow <= 64 && (64 % kThreadsPerRow) == 0);

  const int lane = threadIdx.x & (kThreadsPerRow - 1);
  float f[kVec];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    f[j] = bf16_to_f32(v[j]);
    sq += f[j] * f[j];
  }

  sq = subwarp_sum_shfl_down<kThreadsPerRow>(sq);
  float rstd = 0.0f;
  if (lane == 0) {
    rstd = rsqrtf(sq / static_cast<float>(HiddenSize) + eps);
  }
  rstd = __shfl(rstd, 0, kThreadsPerRow);

  B8 res;
#pragma unroll
  for (int j = 0; j < kVec; j += 2) {
    const B2 p = pack_bf16(f[j] * rstd, f[j + 1] * rstd);
    res[j] = p[0];
    res[j + 1] = p[1];
  }
  return res;
}

template <int HiddenSize>
__global__ __launch_bounds__(256) void rms_norm_no_weight_small_kernel(
    const B8 *__restrict__ x,
    B8 *__restrict__ out,
    int64_t rows,
    float eps) {
  constexpr int kThreadsPerRow = HiddenSize / 8;
  constexpr int kRowsPerBlock = 256 / kThreadsPerRow;
  const int lane = threadIdx.x & (kThreadsPerRow - 1);
  const int row_in_blk = threadIdx.x / kThreadsPerRow;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_blk;
  if (row >= rows) return;

  const int64_t idx = row * kThreadsPerRow + lane;
  out[idx] = rms_norm_no_weight_compute<HiddenSize>(x[idx], eps);
}

// Single-pointer specialization for exact in-place execution (out == x) so no
// __restrict__ aliasing assumption is ever violated.
template <int HiddenSize>
__global__ __launch_bounds__(256) void rms_norm_no_weight_small_inplace_kernel(
    B8 *__restrict__ inout,
    int64_t rows,
    float eps) {
  constexpr int kThreadsPerRow = HiddenSize / 8;
  constexpr int kRowsPerBlock = 256 / kThreadsPerRow;
  const int lane = threadIdx.x & (kThreadsPerRow - 1);
  const int row_in_blk = threadIdx.x / kThreadsPerRow;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_blk;
  if (row >= rows) return;

  const int64_t idx = row * kThreadsPerRow + lane;
  inout[idx] = rms_norm_no_weight_compute<HiddenSize>(inout[idx], eps);
}

template <int HiddenSize>
int dispatch_rms_norm_no_weight(const void *x, void *out, int64_t rows,
                                float eps, hipStream_t stream) {
  constexpr int kRowsPerBlock = 256 / (HiddenSize / 8);
  const int64_t blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
  if (blocks > 0x7fffffffLL) return static_cast<int>(hipErrorInvalidValue);
  const dim3 grid(static_cast<unsigned int>(blocks));
  const dim3 block(256);
  if (x == out) {
    rms_norm_no_weight_small_inplace_kernel<HiddenSize>
        <<<grid, block, 0, stream>>>(static_cast<B8 *>(out), rows, eps);
  } else {
    rms_norm_no_weight_small_kernel<HiddenSize><<<grid, block, 0, stream>>>(
        static_cast<const B8 *>(x), static_cast<B8 *>(out), rows, eps);
  }
  return static_cast<int>(hipGetLastError());
}

}  // namespace

extern "C" int launch_rms_norm_no_weight_small(
    const void *x,
    void *out,
    int64_t rows,
    int hidden_size,
    float eps,
    hipStream_t stream) {
  if (rows <= 0) return 0;
  if (hidden_size == 512) {
    return dispatch_rms_norm_no_weight<512>(x, out, rows, eps, stream);
  }
  if (hidden_size == 256) {
    return dispatch_rms_norm_no_weight<256>(x, out, rows, eps, stream);
  }
  if (hidden_size == 128) {
    return dispatch_rms_norm_no_weight<128>(x, out, rows, eps, stream);
  }
  return static_cast<int>(hipErrorInvalidValue);
}
