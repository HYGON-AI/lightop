// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <climits>
#include <optional>
#include <string_view>

namespace at::native {
namespace hc_boundary_v3 {
constexpr int H = 5120, N = 24, K = 64, S = H / K;
constexpr int VerifyWidth = 6, MaxRows = 32 * VerifyWidth;
using B4 = int __attribute__((ext_vector_type(2))); // four BF16 values
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));

struct Args {
  const B4 *x, *res;
  const F4 *post, *comb, *pre, *w;
  B4 *out, *y;
  F4 *mix;
  float *sq;
  int x_stride, res_stride; // in B4s
};

#if defined(__gfx938__)
__device__ __forceinline__ F4 widen(B4 v) {
  return F4{__builtin_hcu_cvt_f32_bf16(v[0], false, 0, false),
            __builtin_hcu_cvt_f32_bf16(v[0], false, 0, true),
            __builtin_hcu_cvt_f32_bf16(v[1], false, 0, false),
            __builtin_hcu_cvt_f32_bf16(v[1], false, 0, true)};
}

__device__ __forceinline__ B4 narrow(F4 v) {
  auto lo = __builtin_hcu_cvt_pk_bf16_f32(0, v[0], 0, v[1], false);
  auto hi = __builtin_hcu_cvt_pk_bf16_f32(0, v[2], 0, v[3], false);
  return B4{__builtin_bit_cast(int, lo), __builtin_bit_cast(int, hi)};
}

__device__ __forceinline__ F4 madd(F4 a, float b, F4 c) {
  return __builtin_elementwise_fma(a, F4{b, b, b, b}, c);
}

__device__ __forceinline__ F4 project(F4 a, F4 b, F4 c) {
  // Match gfx938 Triton's kpack=2: low pair, then high pair. LIT gives
  // each lane four consecutive result columns, not columns spaced by four.
  c = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a.xy, b.xy, c, true, false);
  return __builtin_hcu_mmac_16x16x8_f32_lit_lts(a.zw, b.zw, c, true, false);
}

__device__ __forceinline__ int weight_index(int n, int k4) {
  return n * 16 + (k4 ^ (n & 15));
}

// Preserve both Triton reduction trees. With post, each thread there
// sums four pairs spaced by 16, then reduces eight lanes by XOR 4,2,1.
// Without post, each thread there sums eight consecutive elements.
template <bool Post>
__device__ __forceinline__ float sum_squares(const F4 (&a)[4]) {
#pragma clang fp contract(off)
  if constexpr (Post) {
    float l = 0, h = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      F4 q = a[t] * a[t];
      l = (l + q[0]) + q[1];
      h = (h + q[2]) + q[3];
    }
    l += __shfl_xor(l, 32, 64);
    h += __shfl_xor(h, 32, 64);
    l += __shfl_xor(l, 16, 64);
    h += __shfl_xor(h, 16, 64);
    return l + h;
  } else {
    float u[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      F4 q = a[t] * a[t];
      float first = ((q[0] + q[1]) + q[2]) + q[3];
      float prev = __shfl_xor(first, 16, 64);
      // Only odd lane groups consume this result.
      u[t] = (((prev + q[0]) + q[1]) + q[2]) + q[3];
    }
    float v = (u[0] + u[2]) + (u[1] + u[3]);
    return v + __shfl_xor(v, 32, 64);
  }
}
#endif

// A single 128-bit global transaction per lane covers eight BF16 elements.
using B8 = int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ B8 load8(const B4 *p) {
  return *reinterpret_cast<const B8 *>(p);
}
__device__ __forceinline__ void store8(B4 *p, B4 a, B4 b) {
  *reinterpret_cast<B8 *>(p) = B8{a[0], a[1], b[0], b[1]};
}

// One CTA produces 32 rows of a 64-channel slice. Eight adjacent lanes
// cover one row for global IO. The swizzled LDS tiles redistribute rows
// to a 2 x 2 array of waves, each accumulating one 16 x 16 projection.
template <bool Post, bool Combine, bool MaskRows>
__device__ __forceinline__ void boundary_tile(Args p, int rows) {
#if defined(__gfx938__)
#pragma clang fp contract(off)
  const int tid = threadIdx.x, wave = tid >> 6, r = tid & 15, g = (tid / 16) & 3;
  const int m0 = 32 * blockIdx.x, tr = tid >> 3, row = m0 + tr;
  const int am = 16 * (wave & 1) + r, bn = 16 * (wave >> 1) + r;
  // Global IO and projection outputs have different row mappings. No lane
  // may exit early: even an invalid IO row participates in weight loads and LDS.
  const bool io_valid = !MaskRows || row < rows;
  const bool output_valid = !MaskRows || m0 + am < rows;
  const bool active_wave = !MaskRows || m0 + 16 * (wave & 1) < rows;
  const int slice = blockIdx.y, k0 = slice * (K / 4), local_k = 2 * (tid & 7);
  const int k = k0 + local_k;
  F4 post = {}, comb[4] = {}, pre = {};
  F4 x[2] = {}, residual[4][2] = {}, y[2] = {};
  if (Post && io_valid) {
    const B8 vx = load8(p.x + row * p.x_stride + k);
    x[0] = widen(vx.xy);
    x[1] = widen(vx.zw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const B8 vr = load8(p.res + row * p.res_stride + i * (H / 4) + k);
      residual[i][0] = widen(vr.xy);
      residual[i][1] = widen(vr.zw);
    }
    post = p.post[row];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      comb[i] = p.comb[row * 4 + i];
  }
  if (Combine && io_valid)
    pre = p.pre[row];
  F4 mix = {};
  float sq = 0;
  __shared__ F4 weights[N * (K / 4)];
  __shared__ F4 act[32 * (K / 4)];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const F4 *w = p.w + j * (H / 4) + k0;
    const int n = tid / 16;
    F4 w0 = w[n * H + r], w1 = {};
    B4 z[2] = {};
    if (Post && io_valid) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        F4 v = madd(x[u], post[j], residual[0][u] * comb[0][j]);
#pragma unroll
        for (int i = 1; i < 4; ++i)
          v = madd(residual[i][u], comb[i][j], v);
        z[u] = narrow(v);
      }
      store8(p.out + row * H + j * (H / 4) + k, z[0], z[1]);
    } else if (!Post && io_valid) {
      const B8 vr = load8(p.res + row * p.res_stride + j * (H / 4) + k);
      z[0] = vr.xy;
      z[1] = vr.zw;
    }
    if (n < 8)
      w1 = w[(16 + n) * H + r];
    if (j != 0)
      __syncthreads();
    weights[weight_index(n, r)] = w0;
    if (n < 8)
      weights[weight_index(n + 16, r)] = w1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const F4 f = widen(z[u]);
      if constexpr (Combine)
        y[u] = madd(f, pre[j], y[u]);
      act[weight_index(tr, local_k + u)] = f;
    }
    __syncthreads();
    // An entirely empty 16-row half can skip MMAC and shuffles. This is
    // wave-uniform and all waves still join the next iteration's barrier.
    if (!active_wave)
      continue;
    F4 a[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k4 = 4 * t + g;
      a[t] = act[weight_index(am, k4)];
      // Outputs 24..31 are discarded. Reuse valid rows in LDS to avoid a masked read.
      F4 b = weights[weight_index(bn < N ? bn : bn - 8, k4)];
      mix = project(a[t], b, mix);
    }
    // Waves 0 and 1 fetch the remaining eight weight rows. Waves 2 and 3 reduce squares.
    if ((wave >> 1) == 1)
      sq += sum_squares<Post>(a);
  }
  if (Combine && io_valid)
    store8(p.y + row * (H / 4) + k, narrow(y[0]), narrow(y[1]));
  const int idx = slice * rows + m0 + am;
  const int col = 4 * (wave >> 1) + g;
  if (output_valid && col < N / 4)
    p.mix[idx * (N / 4) + col] = mix;
  if (output_valid && wave >= 2 && g == (Post ? 0 : 1))
    p.sq[idx] = sq;
  return;
#else
  __builtin_trap();
  return;
#endif
}

// Keep BS16 on the original constant-stride, unmasked specialization.
template <bool Post, bool Combine, int Waves>
__global__ __launch_bounds__(64 * Waves)
void hc_boundary_partial_gfx938(Args p) {
  static_assert(Waves == 4);
  boundary_tile<Post, Combine, false>(p, 96);
}

template <bool Post, bool Combine, int Waves>
__global__ __launch_bounds__(64 * Waves)
void hc_boundary_partial_gfx938(Args p, int rows) {
  static_assert(Waves == 4);
  boundary_tile<Post, Combine, true>(p, rows);
}

using Opt = std::optional<Tensor>;

template <bool Post, bool Combine>
void launch(Args p, int rows, hipStream_t stream) {
  if (rows == 96)
    hc_boundary_partial_gfx938<Post, Combine, 4>
        <<<dim3(3, S), 256, 0, stream>>>(p);
  else
    hc_boundary_partial_gfx938<Post, Combine, 4>
        <<<dim3((rows + 31) / 32, S), 256, 0, stream>>>(p, rows);
}

// Inference only. All fallback checks precede the first write. Propagate
// launch failures to the caller so a failed kernel is never retried.
bool hc_boundary_partial_wave4_out(
    const Opt &x, const Tensor &res, const Opt &post, const Opt &comb,
    const Opt &pre, const Tensor &w, const Opt &out, const Opt &y,
    const Tensor &mix, const Tensor &sq) {
  if (!res.is_cuda() || bool(x) != bool(post) || bool(x) != bool(comb) ||
      bool(x) != bool(out) || bool(pre) != bool(y))
    return false;
  if (res.is_nested() || res.dim() != 3 || res.size(0) <= 0 ||
      res.size(0) > MaxRows || res.size(0) % VerifyWidth != 0)
    return false;
  const int M = static_cast<int>(res.size(0));
  auto valid = [&](const Tensor &v, ScalarType ty, IntArrayRef shape,
                   bool padded_rows = false) {
    if (v.device() != res.device() || v.scalar_type() != ty ||
        v.layout() != kStrided || v.is_nested() || v.is_neg() || v.is_conj() ||
        !v.sizes().equals(shape))
      return false;
    // Triton specializes row strides in elements. A stride of 20488 BF16
    // elements is vector-aligned but changes the stats-only reduction tree.
    if (!v.is_contiguous()) {
      if (!padded_rows || v.stride(-1) != 1 ||
          (v.dim() == 3 && v.stride(1) != H) ||
          v.stride(0) < v.numel() / M || v.stride(0) > INT_MAX / M ||
          v.stride(0) % 16 != 0)
        return false;
    }
    unsigned alignment = ty == kBFloat16 ? alignof(B8) : alignof(F4);
    return reinterpret_cast<uintptr_t>(v.data_ptr()) % alignment == 0;
  };
  auto coefficient = [&](const Tensor &v) {
    return valid(v, kFloat, {M, 4}) || valid(v, kFloat, {M, 4, 1});
  };
  if (!valid(res, kBFloat16, {M, 4, H}, true) || !valid(w, kFloat, {N, 4 * H}) ||
      !valid(mix, kFloat, {S, M, N}) || !valid(sq, kFloat, {S, M}) ||
      (x && (!valid(*x, kBFloat16, {M, H}, true) || !coefficient(*post) ||
             !valid(*comb, kFloat, {M, 4, 4}) ||
             !valid(*out, kBFloat16, {M, 4, H}))) ||
      (pre && (!coefficient(*pre) || !valid(*y, kBFloat16, {M, H}))))
    return false;

  // SGLang allocates fresh outputs. Protect direct callers from aliasing.
  const Tensor *args[] = {&sq, &mix, out ? &*out : nullptr, y ? &*y : nullptr,
                          &res, &w, x ? &*x : nullptr, post ? &*post : nullptr,
                          comb ? &*comb : nullptr, pre ? &*pre : nullptr};
  for (int i = 0; i < 4; ++i)
    if (args[i])
      for (int j = i + 1; j < 10; ++j)
        if (args[j] && args[i]->is_alias_of(*args[j]))
          return false;

  std::string_view arch(at::cuda::getDeviceProperties(res.get_device())->gcnArchName);
  if (arch.substr(0, arch.find(':')) != "gfx938")
    return false;
  const c10::cuda::CUDAGuard guard(res.device());
  Args p{x ? static_cast<const B4 *>(x->data_ptr()) : nullptr,
         static_cast<const B4 *>(res.data_ptr()),
         post ? static_cast<const F4 *>(post->data_ptr()) : nullptr,
         comb ? static_cast<const F4 *>(comb->data_ptr()) : nullptr,
         pre ? static_cast<const F4 *>(pre->data_ptr()) : nullptr,
         static_cast<const F4 *>(w.data_ptr()),
         out ? static_cast<B4 *>(out->data_ptr()) : nullptr,
         y ? static_cast<B4 *>(y->data_ptr()) : nullptr,
         static_cast<F4 *>(mix.data_ptr()), sq.data_ptr<float>(),
         x ? int(x->stride(0) / 4) : 0, int(res.stride(0) / 4)};
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (x) {
    if (pre)
      launch<true, true>(p, M, stream);
    else
      launch<true, false>(p, M, stream);
  } else if (pre) {
    launch<false, true>(p, M, stream);
  } else {
    launch<false, false>(p, M, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}
} // namespace hc_boundary_v3
} // namespace at::native
