// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1 Flash, gfx938 target verification, 1..32 requests x 6 tokens.
// Keep both consumers of the mHC partials in one launch, with independent CTAs.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <string_view>

namespace at::native::rms_int8_sinkhorn {
constexpr int H = 5120, S = 80, N = 24, HC = 4, Iters = 20;
constexpr int VerifyWidth = 6, MaxRows = 32 * VerifyWidth;
using B8 = int __attribute__((ext_vector_type(4)));
using Q8 = signed char __attribute__((ext_vector_type(8)));
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));

struct Args {
  const B8 *x, *weight;
  const float *mix, *sq, *scale, *base;
  B8 *norm;
  Q8 *quant;
  float *dequant, *pre, *post, *comb;
  float eps, rms_eps, hc_eps;
};

#if defined(__gfx938__)
__device__ __forceinline__ float expand(int pair, bool high) {
  return high ? __builtin_hcu_cvt_f32_bf16(pair, false, 0, true)
              : __builtin_hcu_cvt_f32_bf16(pair, false, 0, false);
}
__device__ __forceinline__ int pack(float a, float b) {
  return __builtin_bit_cast(int, __builtin_hcu_cvt_pk_bf16_f32(0, a, 0, b, false));
}

// Use DPP for the repeated 4x4 reductions. A general ds_bpermute would
// serialize a local-memory wait at every half iteration.
__device__ __forceinline__ float exchange(float x, int d) {
  int b = __builtin_bit_cast(int, x);
  if (d == 1)
    b = __builtin_amdgcn_mov_dpp(b, 0xb1, 15, 15, false);
  else if (d == 2)
    b = __builtin_amdgcn_mov_dpp(b, 0x4e, 15, 15, false);
  else if (d == 4) {
    int t = __builtin_amdgcn_mov_dpp(b, 0x114, 15, 10, false);
    b = __builtin_amdgcn_update_dpp(t, b, 0x104, 15, 5, false);
  } else if (d == 8) {
    int t = __builtin_amdgcn_mov_dpp(b, 0x118, 15, 12, false);
    b = __builtin_amdgcn_update_dpp(t, b, 0x108, 15, 3, false);
  } else if (d == 16)
    return __hip_ds_swizzlef(x, 0x401f);
  else
    return __shfl_xor(x, 32, 64);
  return __builtin_bit_cast(float, b);
}

// Reproduce the Wave64 tree emitted for the 2048-element RMSNorm chunks
// and for the 128-padded square-sum reduction. Do not reassociate the adds.
__device__ __forceinline__ float sum64(float v) {
#pragma unroll
  for (int d = 8; d; d >>= 1)
    v += exchange(v, d);
  v += exchange(v, 16);
  return v + exchange(v, 32);
}

__device__ __forceinline__ void norm_row(Args p, int row) {
#pragma clang fp contract(off)
  const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
  const int base = row * (H / 8) + t;
  constexpr int Step = 2048 / 8;
  // Each lane owns eight values in each of three chunks. Keep input and
  // rounded output packed across the two reductions. No norm readback.
  B8 x[3] = {p.x[base], p.x[base + Step], {}};
  if (t < 128)
    x[2] = p.x[base + 2 * Step];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float a = expand(x[0][j / 2], j & 1);
    float b = expand(x[1][j / 2], j & 1);
    float c = expand(x[2][j / 2], j & 1);
    sum += __builtin_fmaf(c, c, __builtin_fmaf(a, a, b * b));
  }
  __shared__ float sums[4], maxima[4];
  sum = sum64(sum);
  if (!lane)
    sums[wave] = sum;
  __syncthreads();
  float total = (sums[0] + sums[2]) + (sums[1] + sums[3]);
  float rstd = 1.0f / __builtin_sqrtf(total / float(H) + p.eps);
  float peak = 0;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    if (c < 2 || t < 128) {
      // Re-expand after the reduction to shorten the FP32 live ranges.
      asm("" : "+v"(x[c]));
      const B8 w = p.weight[t + Step * c];
      B8 y;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float lo = expand(x[c][j], false) * rstd * expand(w[j], false);
        float hi = expand(x[c][j], true) * rstd * expand(w[j], true);
        int pair = pack(lo, hi);
        y[j] = pair;
        peak = __builtin_fmaxf(peak, __builtin_fabsf(expand(pair, false)));
        peak = __builtin_fmaxf(peak, __builtin_fabsf(expand(pair, true)));
      }
      p.norm[base + Step * c] = y;
      x[c] = y;
    }
  }
#pragma unroll
  for (int d = 32; d; d >>= 1)
    peak = __builtin_fmaxf(peak, exchange(peak, d));
  if (!lane)
    maxima[wave] = peak;
  __syncthreads();
  float amax = __builtin_fmaxf(1.0e-10f, __builtin_fmaxf(
      __builtin_fmaxf(maxima[0], maxima[1]), __builtin_fmaxf(maxima[2], maxima[3])));
  if (!t)
    p.dequant[row] = amax / 127.0f;
  const float inv = 127.0f / amax;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    if (c < 2 || t < 128) {
      // Force reuse of the packed BF16 value at the quantization boundary.
      asm("" : "+v"(x[c]));
      Q8 q;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float f = expand(x[c][j / 2], j & 1);
        q[j] = static_cast<signed char>(int(__builtin_nearbyintf(f * inv)));
      }
      p.quant[base + Step * c] = q;
    }
  }
  return;
}

// Match Triton's exp2 decomposition for small arguments. Keep the power of
// two separate through the first add, which contracts in the reference ISA.
__device__ __forceinline__ F2 exp_parts(float v) {
  constexpr float log2e = 0x1.715476p+0f;
  const bool tiny = v * log2e < -126.0f;
  float arg = __builtin_fmaf(v, log2e, tiny ? 64.0f : 0.0f);
  float e;
  asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(arg));
  return F2{e, tiny ? 0x1p-64f : 1.0f};
}

__device__ __forceinline__ float sum4(float v, int d) {
  v += exchange(v, 2 * d);
  return v + exchange(v, d);
}

__device__ __forceinline__ void coefficients_row(Args p, int row, int rows) {
#pragma clang fp contract(off)
  const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
  const int j = lane & 3, r = lane >> 2;
  const float *mix = p.mix + row * N;
  // Both partial tensors use the actual M, including a short final HC tile.
  const int Stride = rows * N;
  // Four adjacent lanes own 8 pre/post columns and 16 comb columns.
  // pre/post pair s with s+16. comb pairs s with s+64. Pad to 128.
  F2 ab = {};
  if (wave < 3)
    ab = *reinterpret_cast<const F2 *>(mix + (wave * 32 + r) * Stride + j * 2);
  if (wave < 2)
    ab += *reinterpret_cast<const F2 *>(mix + (wave * 32 + r + 16) * Stride + j * 2);
  F4 c = *reinterpret_cast<const F4 *>(mix + (wave * 16 + r) * Stride + 8 + 4 * j);
  if (wave == 0)
    c += *reinterpret_cast<const F4 *>(mix + (64 + r) * Stride + 8 + 4 * j);

  __shared__ float tile[4][N], squares[2];
  if (wave < 2) {
    float s = t < S ? p.sq[t * rows + row] : 0.0f;
    s = sum64(s);
    if (!lane)
      squares[wave] = s;
  }
  // Fold the 16 slices in each wave in order 8,4,2,1.
#pragma unroll
  for (int d = 32; d >= 4; d >>= 1) {
#pragma unroll
    for (int k = 0; k < 2; ++k)
      ab[k] += exchange(ab[k], d);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      c[k] += exchange(c[k], d);
  }
  if (r == 0) {
#pragma unroll
    for (int k = 0; k < 2; ++k)
      tile[wave][j * 2 + k] = ab[k];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      tile[wave][8 + j * 4 + k] = c[k];
  }
  __syncthreads();
  // The last two masks are 64,32 for pre/post and 32,16 for comb.
  // Wave 0 executes the long Sinkhorn chain while wave 1 writes pre/post.
  if (wave >= 2)
    return;
  int col = wave == 0 ? 8 + (lane & 15) : (lane & 7);
  float a = (tile[0][col] + tile[2][col]) + (tile[1][col] + tile[3][col]);
  float sq = squares[0] + squares[1];
  float root;
  float mean = __builtin_fmaf(sq, 1.0f / float(H * HC), p.rms_eps);
  asm("v_sqrt_f32 %0, %1" : "=v"(root) : "v"(mean));
  float z = __builtin_fmaf(a * (1.0f / root), p.scale[col < 8 ? col / 4 : 2], p.base[col]);
  if (wave == 1) {
    F2 e = exp_parts(-z);
    float u = 1.0f / __builtin_fmaf(e[0], e[1], 1.0f);
    if (lane < 4)
      p.pre[row * HC + lane] = u + p.hc_eps;
    else if (lane < 8)
      p.post[row * HC + lane - 4] = 2.0f * u;
    return;
  }
  float mx = __builtin_fmaxf(z, exchange(z, 2));
  mx = __builtin_fmaxf(mx, exchange(mx, 1));
  F2 e = exp_parts(z - mx);
  float v = e[0] * e[1];
  float first = __builtin_fmaf(e[0], e[1], exchange(v, 2));
  v = v / (first + exchange(first, 1)) + p.hc_eps;
  v = v / (sum4(v, 4) + p.hc_eps);
#pragma unroll
  for (int i = 1; i < Iters; ++i) {
    v = v / (sum4(v, 1) + p.hc_eps);
    v = v / (sum4(v, 4) + p.hc_eps);
  }
  if (lane < 16)
    p.comb[row * 16 + lane] = v;
  return;
}
#endif

// Preserve constant indexing for BS16. All other sizes share one code object.
template <int FixedRows>
__global__ __launch_bounds__(256) void rmsnorm_int8_sinkhorn_gfx938(Args p, int rows) {
#if defined(__gfx938__)
  const int M = FixedRows ? FixedRows : rows;
  if (blockIdx.x < M)
    norm_row(p, blockIdx.x);
  else
    coefficients_row(p, blockIdx.x - M, M);
#else
  __builtin_trap();
#endif
  return;
}

// Return false only before launch. Caller owns preallocated, disjoint outputs.
bool rmsnorm_int8_sinkhorn_out(
    const Tensor& x, const Tensor& weight, const Tensor& part_mix,
    const Tensor& part_sq, const Tensor& hc_scale, const Tensor& hc_base,
    const Tensor& out_norm, const Tensor& out_q, const Tensor& out_scale,
    const Tensor& pre, const Tensor& post, const Tensor& comb,
    double eps, double rms_eps, double hc_eps) {
  auto positive = [](double x) {
    return std::isfinite(static_cast<float>(x)) && static_cast<float>(x) > 0;
  };
  if (!x.is_cuda() || !positive(eps) || !positive(rms_eps) || !positive(hc_eps))
    return false;
  if (x.dim() != 2 || x.is_nested() || x.size(0) <= 0 || x.size(0) > MaxRows ||
      x.size(0) % VerifyWidth != 0)
    return false;
  const int M = static_cast<int>(x.size(0));
  auto valid = [&](const Tensor& v, ScalarType dtype, IntArrayRef shape) {
    return v.device() == x.device() && v.scalar_type() == dtype &&
           v.layout() == kStrided && !v.is_nested() && !v.is_neg() &&
           !v.is_conj() && v.sizes().equals(shape) && v.is_contiguous() &&
           reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0;
  };
  if (!valid(x, kBFloat16, {M, H}) || !valid(weight, kBFloat16, {H}) ||
      !valid(part_mix, kFloat, {S, M, N}) || !valid(part_sq, kFloat, {S, M}) ||
      !valid(hc_scale, kFloat, {3}) || !valid(hc_base, kFloat, {N}) ||
      !valid(out_norm, kBFloat16, {M, H}) || !valid(out_q, kChar, {M, H}) ||
      !valid(out_scale, kFloat, {M, 1}) || !valid(pre, kFloat, {M, HC}) ||
      !valid(post, kFloat, {M, HC}) || !valid(comb, kFloat, {M, HC, HC}))
    return false;
  const Tensor* all[] = {&out_norm, &out_q, &out_scale, &pre, &post, &comb,
                         &x, &weight, &part_mix, &part_sq, &hc_scale, &hc_base};
  for (int i = 0; i < 6; ++i)
    for (int j = i + 1; j < 12; ++j)
      if (all[i]->is_alias_of(*all[j]))
        return false;

  std::string_view arch(at::cuda::getDeviceProperties(x.get_device())->gcnArchName);
  if (arch.substr(0, arch.find(':')) != "gfx938")
    return false;
  const c10::cuda::CUDAGuard guard(x.device());
  Args args{static_cast<const B8*>(x.data_ptr()), static_cast<const B8*>(weight.data_ptr()),
            part_mix.data_ptr<float>(), part_sq.data_ptr<float>(), hc_scale.data_ptr<float>(),
            hc_base.data_ptr<float>(), static_cast<B8*>(out_norm.data_ptr()),
            static_cast<Q8*>(out_q.data_ptr()), out_scale.data_ptr<float>(),
            pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>(),
            float(eps), float(rms_eps), float(hc_eps)};
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (M == 96)
    rmsnorm_int8_sinkhorn_gfx938<96><<<2 * 96, 256, 0, stream>>>(args, 96);
  else
    rmsnorm_int8_sinkhorn_gfx938<0><<<2 * M, 256, 0, stream>>>(args, M);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}
}  // namespace at::native::rms_int8_sinkhorn
