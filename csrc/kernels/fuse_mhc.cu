// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>
#include <map>
#include <memory>
#include <tuple>

#include "../include/fuse_mhc.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

namespace lightop::mhc {
namespace {

using B4 = uint16_t __attribute__((ext_vector_type(4)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));

struct LtProjection {
  hipblasLtHandle_t handle{};
  hipblasLtMatmulDesc_t desc{};
  hipblasLtMatrixLayout_t weights{}, hidden{}, logits{};
  hipblasLtMatmulAlgo_t algorithm{};
  size_t bytes = 0;
  bool supported = false;
  LtProjection(int rows, int k, int solution) {
    if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
            HIPBLAS_STATUS_SUCCESS)
      return;
    hipblasOperation_t tr = HIPBLAS_OP_T;
    if (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &tr,
                                        sizeof(tr)) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&weights, HIP_R_16BF, k, 48, k) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&hidden, HIP_R_16BF, k, rows, k) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&logits, HIP_R_32F, 48, rows, 48) !=
            HIPBLAS_STATUS_SUCCESS)
      return;
    std::vector<hipblasLtMatmulHeuristicResult_t> results;
    std::vector<int> ids{solution};
    if (hipblaslt_ext::getAlgosFromIndex(handle, ids, results) !=
            HIPBLAS_STATUS_SUCCESS ||
        results.empty())
      return;
    algorithm = results[0].algo;
    float alpha = 1, beta = 0;
    supported = hipblaslt_ext::matmulIsAlgoSupported(
                    handle, desc, &alpha, weights, hidden, &beta, logits,
                    logits, algorithm, bytes) == HIPBLAS_STATUS_SUCCESS;
  }
  ~LtProjection() {
    if (weights)
      hipblasLtMatrixLayoutDestroy(weights);
    if (hidden)
      hipblasLtMatrixLayoutDestroy(hidden);
    if (logits)
      hipblasLtMatrixLayoutDestroy(logits);
    if (desc)
      hipblasLtMatmulDescDestroy(desc);
    if (handle)
      hipblasLtDestroy(handle);
  }
};

// Plans contain only descriptors. The caller owns both outputs and workspace
// on its current stream. Bound per-thread cache size for ragged serving loads.
const LtProjection *projection_plan(int device, int rows, int k, int solution) {
  using Key = std::tuple<int, int, int, int>;
  static thread_local std::map<Key, std::unique_ptr<LtProjection>> plans;
  Key key{device, rows, k, solution};
  auto found = plans.find(key);
  if (found == plans.end()) {
    if (plans.size() >= 32)
      plans.erase(plans.begin());
    found =
        plans.emplace(key, std::make_unique<LtProjection>(rows, k, solution))
            .first;
  }
  return found->second->supported ? found->second.get() : nullptr;
}

struct Args {
  const uint16_t *x, *residual, *weight;
  const float *pre, *post, *comb, *scale, *bias;
  const void *fn;
  uint16_t *z, *y;
  float *pre_out, *post_out, *comb_out, *partial, *sq;
  int rows, hidden, splits, iters;
  bool vendor;
  float gate_eps, pre_eps, post_scale, sink_eps, norm_eps, norm_scale;
  int8_t *y_quant;
  float *y_scale;
};

__device__ inline float widen(uint16_t v) {
  return __uint_as_float(uint32_t(v) << 16);
}

__device__ inline uint16_t narrow(float x) {
  unsigned b = __float_as_uint(x);
  unsigned hi = b >> 16;
  unsigned finite = (b + 0x7fffu + (hi & 1u)) >> 16;
  unsigned nan = hi | unsigned((b & 0xffffu) != 0);
  return (b & 0x7fffffffu) > 0x7f800000u ? nan : finite;
}

__device__ inline uint16_t round_activation(float x) {
  // Round finite values to nearest-even. Canonicalizing NaNs costs less on
  // gfx936.
  unsigned bits = __float_as_uint(x);
  unsigned rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
  return __builtin_isnan(x) ? 0x7fc0u : rounded;
}

// DeepGEMM and the split Triton combine round the cross-route sum differently.
template <bool Contract>
__device__ inline float accumulate_pre(float pre, float z, float sum) {
#pragma clang fp contract(off)
  if constexpr (Contract)
    return fmaf(pre, z, sum);
  return pre * z + sum;
}

// Each CTA owns a complete row, even when the preceding residual mix was
// segmented. Quantize the exact BF16 output, not the FP32 intermediate.
template <int Threads>
__device__ __forceinline__ void store_norm_int8(Args p, int t, float inv,
                                                 B4 u0, B4 u1) {
#pragma clang fp contract(off)
  using I4 = int8_t __attribute__((ext_vector_type(4)));
  static_assert(Threads == 640 || Threads == 1024);
  constexpr int H = 5120;
  int row = t * H;
  B4 y[2] = {u0, u1};
  float peak = 1.e-10f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int h = 4 * (threadIdx.x + i * Threads);
    if (h < H) {
      B4 w = *reinterpret_cast<const B4 *>(p.weight + h);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        y[i][j] = round_activation((widen(y[i][j]) * inv) *
                                   (widen(w[j]) * p.norm_scale));
        peak = fmaxf(peak, fabsf(widen(y[i][j])));
      }
      *reinterpret_cast<B4 *>(p.y + row + h) = y[i];
    }
  }
  __shared__ float peaks[Threads / 64];
  int lane = threadIdx.x % 64;
#pragma unroll
  for (int d = 32; d; d >>= 1)
    peak = fmaxf(peak, __shfl_down(peak, d));
  if (!lane)
    peaks[threadIdx.x / 64] = peak;
  __syncthreads();
  peak = lane < Threads / 64 ? peaks[lane] : 0.f;
#pragma unroll
  for (int d = 8; d; d >>= 1)
    peak = fmaxf(peak, __shfl_down(peak, d));
  peak = __shfl(peak, 0);
  if (!threadIdx.x)
    p.y_scale[t] = peak / 127.f;
  float multiplier = 127.f / peak;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int h = 4 * (threadIdx.x + i * Threads);
    if (h < H) {
      I4 q;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        q[j] = static_cast<int8_t>(nearbyintf(widen(y[i][j]) * multiplier));
      *reinterpret_cast<I4 *>(p.y_quant + row + h) = q;
    }
  }
}

template <int Hidden, int Threads, int Unroll, bool Contract, bool Register = false,
          bool Xor = false, bool Quant = false>
__global__ __launch_bounds__(Threads, 1) void mhc_residual_mix_rmsnorm(Args p) {
#pragma clang fp contract(off)
  constexpr int steps = (Hidden + Threads * 4 - 1) / (Threads * 4);
  int t = blockIdx.x, lane = threadIdx.x % 64, wave = threadIdx.x / 64;
  int64_t token = int64_t(t) * Hidden;
  const uint16_t *__restrict__ x_in = p.x, *__restrict__ r_in = p.residual,
                               *__restrict__ w_in = p.weight;
  uint16_t *__restrict__ z_out = p.z, *__restrict__ y_out = p.y;
  F4 pre = *reinterpret_cast<const F4 *>(p.pre + int64_t(t) * 4);
  F4 post = *reinterpret_cast<const F4 *>(p.post + int64_t(t) * 4);
  F4 comb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    comb[i] = *reinterpret_cast<const F4 *>(p.comb + int64_t(t) * 16 + 4 * i);
  static_assert(!Register || steps == 1);
  B4 cached = {}, cached_weight = {};
  if constexpr (Register)
    cached_weight = *reinterpret_cast<const B4 *>(w_in + 4 * threadIdx.x);
  __shared__ B4 collapse[(Register || Quant) ? 1 : Hidden / 4];
  B4 quant_input[2];
  F4 square_z = {}, square_u = {};
#pragma unroll Unroll
  for (int step = 0; step < steps; ++step) {
    int h = 4 * (threadIdx.x + Threads * step);
    if constexpr (Hidden % (Threads * 4) != 0) {
      if (h >= Hidden)
        continue;
    }
    B4 rounded_u;
    B4 x = *reinterpret_cast<const B4 *>(x_in + token + h);
    F4 old[4], u = {};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      B4 data =
          *reinterpret_cast<const B4 *>(r_in + 4 * token + r * Hidden + h);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        old[r][e] = widen(data[e]);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      B4 z;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float v = fmaf(post[r], widen(x[e]), comb[0][r] * old[0][e]);
#pragma unroll
        for (int k = 1; k < 4; ++k)
          v = fmaf(comb[k][r], old[k][e], v);
        z[e] = round_activation(v);
        float f = widen(z[e]);
        u[e] = accumulate_pre<Contract>(pre[r], f, u[e]);
        square_z[e] = fmaf(f, f, square_z[e]);
      }
      *reinterpret_cast<B4 *>(z_out + 4 * token + r * Hidden + h) = z;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      rounded_u[e] = round_activation(u[e]);
      float f = widen(rounded_u[e]);
      square_u[e] = fmaf(f, f, square_u[e]);
    }
    if constexpr (Quant) quant_input[step] = rounded_u;
    else if constexpr (Register) cached = rounded_u;
    else collapse[h / 4] = rounded_u;
  }
  float sum_z = (square_z[0] + square_z[1]) + (square_z[2] + square_z[3]);
  float sum_u = (square_u[0] + square_u[1]) + (square_u[2] + square_u[3]);
#pragma unroll
  for (int m = 32; m > 0; m >>= 1) {
    sum_z += (Xor ? __shfl_xor(sum_z, m) : __shfl_down(sum_z, m));
    sum_u += (Xor ? __shfl_xor(sum_u, m) : __shfl_down(sum_u, m));
  }
  __shared__ float norms[2][Threads / 64];
  if (!lane) {
    norms[0][wave] = sum_z;
    norms[1][wave] = sum_u;
  }
  __syncthreads();
  float z_total = norms[0][0], u_total = norms[1][0];
#pragma unroll
  for (int w = 1; w < Threads / 64; ++w) {
    z_total += norms[0][w];
    u_total += norms[1][w];
  }
  if (!threadIdx.x)
    p.sq[t] = rsqrtf(z_total / (4 * Hidden) + p.gate_eps);
  float inv = rsqrtf(u_total / Hidden + p.norm_eps);
  if constexpr (Quant) {
    static_assert(Hidden == 5120 && Threads == 640 && steps == 2);
    store_norm_int8<Threads>(p, t, inv, quant_input[0], quant_input[1]);
    return;
  }
#pragma unroll
  for (int step = 0; step < steps; ++step) {
    int h = 4 * (threadIdx.x + Threads * step);
    if constexpr (Hidden % (Threads * 4) != 0) {
      if (h >= Hidden)
        continue;
    }
    B4 w = Register ? cached_weight : *reinterpret_cast<const B4 *>(w_in + h), y;
    B4 u = Register ? cached : collapse[h / 4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
      y[e] =
          round_activation((widen(u[e]) * inv) * (widen(w[e]) * p.norm_scale));
    *reinterpret_cast<B4 *>(y_out + token + h) = y;
  }
}

__device__ inline F4 mmac(B4 a, B4 b, F4 c) {
#if __has_builtin(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts)
  using I4 = short __attribute__((ext_vector_type(4)));
  I4 lhs = __builtin_bit_cast(I4, a), rhs = __builtin_bit_cast(I4, b);
  return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(lhs, rhs, c, false, false);
#elif __has_builtin(__builtin_hcu_mmac_f32_16x16x16_bf16)
  return __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
#elif __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16bf16)
  using I4 = short __attribute__((ext_vector_type(4)));
  return __builtin_amdgcn_mmac_f32_16x16x16bf16(
      __builtin_bit_cast(I4, a), __builtin_bit_cast(I4, b), c);
#else
  // Preserve the 16x16 fragment layout on wave64 targets without BF16 MMAC.
  // Lane 16*g+r owns row r and columns g, g+4, g+8 and g+12.
  const int lane = threadIdx.x % 64;
#pragma unroll 1
  for (int part = 0; part < 4; ++part) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float lhs = __shfl(widen(a[k]), 16 * part + lane % 16, 64);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float rhs = __shfl(widen(b[k]), 16 * part + 4 * j + lane / 16, 64);
        c[j] = fmaf(lhs, rhs, c[j]);
      }
    }
  }
  return c;
#endif
}

// Consecutive split owners within a workgroup may share adjacent K cache lines.
// All output layouts retain the same number of partials and MMAC chains.
__global__ __launch_bounds__(256) void mhc_project_tiles(Args p) {
  constexpr int Waves = 4, Span = 128, Chains = 2;
  constexpr int Splits = 16384 / Span;
  const int lane = threadIdx.x % 64, row = lane % 16, col = lane / 16;
  const int split = blockIdx.y * Waves + threadIdx.x / 64;
  const int tile = blockIdx.x;
  const int t = tile * 16 + row;
  const auto *b = static_cast<const B4 *>(p.fn) + split * (Span / 16 * 192) + lane;
  const auto *z = reinterpret_cast<const B4 *>(p.z);
  F4 acc[Chains][3] = {};
#pragma unroll
  for (int k = 0; k < Span / 16; ++k) {
    B4 a = {};
    if (t < p.rows)
      a = z[t * 4096 + split * (Span / 4) + 4 * k + col];
#pragma unroll
    for (int i = 0; i < 3; ++i)
      acc[k % Chains][i] = mmac(a, b[k * 192 + 64 * i], acc[k % Chains][i]);
  }
  if (t >= p.rows)
    return;
#pragma unroll
  for (int i = 0; i < 3; ++i)
    acc[0][i] += acc[1][i];
  F4 first = {};
  using F2 = float __attribute__((ext_vector_type(2)));
  F2 last = {};
#pragma unroll
  for (int e = 0; e < 4; ++e)
    first[e] = acc[0][0][e] + (e < 2 ? acc[0][1][e + 2] : acc[0][2][e - 2]);
#pragma unroll
  for (int e = 0; e < 2; ++e)
    last[e] = acc[0][1][e] + acc[0][2][e + 2];
  auto *dst = p.partial + (t * Splits + split) * 24;
  // Store each producing lane's four leading and two trailing columns
  // contiguously. The gate kernel restores the semantic column indices.
  *reinterpret_cast<F4 *>(dst + col * 4) = first;
  *reinterpret_cast<F2 *>(dst + 16 + col * 2) = last;
}

// One 16-row fragment per wave. Stage contiguous 16-byte vectors once in
// LDS, then read four BF16 values in the MMAC lane layout.
template <int Span, int Waves, int Pad>
__global__ __launch_bounds__(64 * Waves) void mhc_project_lds(Args p) {
  constexpr int Splits = 16384 / Span;
  constexpr int Vectors = Span / 8;
  __shared__ B8 tile[Waves][16][Vectors + Pad];
  const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  const int row = lane % 16, col = lane / 16;
  const int first = (blockIdx.x * Waves + wave) * 16;
  const int split = blockIdx.y;
  const auto *b = static_cast<const B4 *>(p.fn) + split * (Span / 16 * 192) + lane;
#pragma unroll
  for (int q = 0; q < Vectors / 4; ++q) {
    const int m = (q * 64 + lane) / Vectors, c = lane % Vectors;
    const int src = min(first + m, p.rows - 1) * 2048 + split * Vectors + c;
    tile[wave][m][c] = reinterpret_cast<const B8 *>(p.z)[src];
  }
  __builtin_amdgcn_wave_barrier();
  F4 acc[3] = {};
#pragma unroll
  for (int k = 0; k < Span / 16; ++k) {
    B4 a = reinterpret_cast<const B4 *>(&tile[wave][row][0])[k * 4 + col];
#pragma unroll
    for (int n = 0; n < 3; ++n)
      acc[n] = mmac(a, b[k * 192 + n * 64], acc[n]);
  }
  const int t = first + row;
  if (t >= p.rows)
    return;
  F4 first_four = {};
  using F2 = float __attribute__((ext_vector_type(2)));
  F2 last = {};
#pragma unroll
  for (int e = 0; e < 4; ++e)
    first_four[e] = acc[0][e] + (e < 2 ? acc[1][e + 2] : acc[2][e - 2]);
#pragma unroll
  for (int e = 0; e < 2; ++e)
    last[e] = acc[1][e] + acc[2][e + 2];
  auto *dst = p.partial + (t * Splits + split) * 24;
  *reinterpret_cast<F4 *>(dst + col * 4) = first_four;
  *reinterpret_cast<F2 *>(dst + 16 + col * 2) = last;
}

template <bool Packed>
__device__ inline B8 load_weight(const void *ptr, int offset) {
  if constexpr (Packed)
    return *reinterpret_cast<const B8 *>(static_cast<const uint16_t *>(ptr) +
                                         2 * offset);
  F4 w =
      *reinterpret_cast<const F4 *>(static_cast<const float *>(ptr) + offset);
  B8 pair;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    pair[e] = narrow(w[e]);
    pair[e + 4] = narrow(w[e] - widen(pair[e]));
  }
  return pair;
}

enum class WeightLayout { Raw, Interleaved, Tiled, RowPair };

template <WeightLayout Layout, int Groups, int TileK>
__global__ void mhc_linear(Args p) {
  constexpr int rows = Groups * 16;
  constexpr int threads = Groups * 64;
  constexpr int vcols = TileK / 8;
  __shared__ uint16_t a_tile[rows][TileK + 8];
  int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
  int row = lane % 16, col = lane / 16;
  int t0 = blockIdx.x * rows, k_dim = 4 * p.hidden;
  int width = k_dim / p.splits, k0 = blockIdx.y * width;
  F4 a0 = {}, a1 = {};
  for (int offset = 0; offset < width; offset += TileK) {
#pragma unroll
    for (int i = tid; i < rows * vcols; i += threads) {
      int m = i / vcols, k = (i % vcols) * 8;
      B8 a = *reinterpret_cast<const B8 *>(
          p.z + int64_t(min(t0 + m, p.rows - 1)) * k_dim + k0 + offset + k);
      *reinterpret_cast<B8 *>(&a_tile[m][k]) = a;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TileK; k += 16) {
      {
        B4 a = *reinterpret_cast<const B4 *>(
            &a_tile[wave * 16 + row][k + col * 4]);
        B8 b0, b1 = {};
        if constexpr (Layout == WeightLayout::Tiled) {
          const B8 *b = static_cast<const B8 *>(p.fn) +
                        (k0 + offset + k) / 16 * 128 + lane;
          b0 = b[0];
          b1 = b[64];
        } else if constexpr (Layout == WeightLayout::RowPair) {
          const uint16_t *ptr =
              static_cast<const uint16_t *>(p.fn) + k0 + offset + k + col * 4;
          b0.lo = *reinterpret_cast<const B4 *>(ptr + row * k_dim);
          b0.hi = *reinterpret_cast<const B4 *>(ptr + (24 + row) * k_dim);
          if (row < 8) {
            b1.lo = *reinterpret_cast<const B4 *>(ptr + (16 + row) * k_dim);
            b1.hi = *reinterpret_cast<const B4 *>(ptr + (40 + row) * k_dim);
          }
        } else {
          constexpr bool interleaved = Layout == WeightLayout::Interleaved;
          int offset_w = k0 + offset + k + col * 4;
          b0 = load_weight<interleaved>(p.fn, row * k_dim + offset_w);
          if (row < 8)
            b1 = load_weight<interleaved>(p.fn, (16 + row) * k_dim + offset_w);
        }
        a0 = mmac(a, b0.lo, a0);
        a0 = mmac(a, b0.hi, a0);
        a1 = mmac(a, b1.lo, a1);
        a1 = mmac(a, b1.hi, a1);
      }
    }
    __syncthreads();
  }
  int t = t0 + wave * 16 + row;
  if (t < p.rows) {
    float *out = p.partial + (int64_t(t) * p.splits + blockIdx.y) * 24;
#pragma unroll
    for (int e = 0; e < 4; ++e)
      out[e * 4 + col] = a0[e];
#pragma unroll
    for (int e = 0; e < 2; ++e)
      out[16 + e * 4 + col] = a1[e];
  }
}

// Split a row into independent 256-column waves, writing norm partials.
template <int H, bool Contract> __global__ void mhc_residual_mix_rms_partials(Args p) {
#pragma clang fp contract(off)
  int wave = blockIdx.x, lane = threadIdx.x % 64;
  constexpr int parts = H / 256;
  int t = wave / parts, h = (wave % parts) * 256 + lane * 4;
  if (t >= p.rows)
    return;
  int64_t row = int64_t(t) * H;
  F4 pre = *reinterpret_cast<const F4 *>(p.pre + int64_t(t) * 4);
  F4 post = *reinterpret_cast<const F4 *>(p.post + int64_t(t) * 4);
  F4 comb[4], u = {};
  B4 x = *reinterpret_cast<const B4 *>(p.x + row + h), old[4], y;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    comb[r] = *reinterpret_cast<const F4 *>(p.comb + int64_t(t) * 16 + r * 4);
    old[r] = *reinterpret_cast<const B4 *>(p.residual + row * 4 + r * H + h);
  }
  F4 squares_z = {}, squares_u = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    B4 z;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float v = fmaf(post[j], widen(x[e]), comb[0][j] * widen(old[0][e]));
#pragma unroll
      for (int r = 1; r < 4; ++r)
        v = fmaf(comb[r][j], widen(old[r][e]), v);
      z[e] = round_activation(v);
      float f = widen(z[e]);
      u[e] = accumulate_pre<Contract>(pre[j], f, u[e]);
      squares_z[e] = fmaf(f, f, squares_z[e]);
    }
    *reinterpret_cast<B4 *>(p.z + 4 * row + j * H + h) = z;
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    y[e] = round_activation(u[e]);
    float f = widen(y[e]);
    squares_u[e] = fmaf(f, f, squares_u[e]);
  }
  *reinterpret_cast<B4 *>(p.y + row + h) = y;
  float sz = (squares_z[0] + squares_z[1]) + (squares_z[2] + squares_z[3]);
  float sy = (squares_u[0] + squares_u[1]) + (squares_u[2] + squares_u[3]);
#pragma unroll
  for (int m = 32; m; m /= 2) {
    sz += __shfl_down(sz, m);
    sy += __shfl_down(sy, m);
  }
  if (!lane) {
    p.sq[2LL * wave] = sz;
    p.sq[2LL * wave + 1] = sy;
  }
}

// One wave owns one 16-token tile and one contiguous K slice.
template <int Chains> __global__ void mhc_linear(Args p) {
  int lane = threadIdx.x, row = lane % 16, col = lane / 16,
      t = blockIdx.x * 16 + row;
  int kdim = 4 * p.hidden, span = kdim / p.splits, k0 = blockIdx.y * span;
  F4 acc[Chains][3] = {};
  const B4 *b = static_cast<const B4 *>(p.fn) + (k0 / 16) * 192 + lane;
  for (int off = 0; off < span; off += 16 * Chains) {
#pragma unroll
    for (int j = 0; j < Chains; j++) {
      int k = off + j * 16;
      B4 a = {};
      if (t < p.rows)
        a = *reinterpret_cast<const B4 *>(p.z + int64_t(t) * kdim + k0 + k +
                                          col * 4);
#pragma unroll
      for (int n = 0; n < 3; n++)
        acc[j][n] = mmac(a, b[k / 16 * 192 + 64 * n], acc[j][n]);
    }
  }
  if (t >= p.rows)
    return;
#pragma unroll
  for (int j = 1; j < Chains; j++)
#pragma unroll
    for (int n = 0; n < 3; n++)
      acc[0][n] += acc[j][n];
  auto *out = p.partial + (int64_t(t) * p.splits + blockIdx.y) * 24 + col;
#pragma unroll
  for (int e = 0; e < 4; e++)
    out[4 * e] = acc[0][0][e] + (e < 2 ? acc[0][1][e + 2] : acc[0][2][e - 2]);
#pragma unroll
  for (int e = 0; e < 2; e++)
    out[16 + 4 * e] = acc[0][1][e] + acc[0][2][e + 2];
}
// Stage the next K tile while reusing each weight fragment across 32 tokens per
// wave.
template <int Width, int Waves, int Groups, bool Prefetch>
__global__ __launch_bounds__(Waves * 64) void mhc_linear(Args p) {
  constexpr int V = Width / 8, Q = 16 * V / 64;
  __shared__ B8 tile[Waves][Groups][16][V + 1];
  int lane = threadIdx.x % 64, wave = threadIdx.x / 64, row = lane % 16,
      col = lane / 16;
  int first = (blockIdx.x * Waves + wave) * 16 * Groups, kdim = 4 * p.hidden,
      span = kdim / p.splits;
  int split = blockIdx.y, k0 = split * span;
  F4 acc[Groups][3] = {};
  B8 next[Groups][Q];
  if constexpr (Prefetch) {
#pragma unroll
    for (int g = 0; g < Groups; g++)
#pragma unroll
      for (int q = 0; q < Q; q++) {
        int ix = lane + 64 * q;
        next[g][q] = *reinterpret_cast<const B8 *>(
            p.z + int64_t(min(first + 16 * g + ix / V, p.rows - 1)) * kdim +
            k0 + 8 * (ix % V));
      }
  }
  for (int offset = 0; offset < span; offset += Width) {
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        int ix = lane + q * 64, m = ix / V, c = ix % V;
        if constexpr (Prefetch)
          tile[wave][g][m][c] = next[g][q];
        else
          tile[wave][g][m][c] = *reinterpret_cast<const B8 *>(
              p.z + int64_t(min(first + g * 16 + m, p.rows - 1)) * kdim + k0 +
              offset + c * 8);
      }
    }
    __builtin_amdgcn_wave_barrier();
    if constexpr (Prefetch) {
      if (offset + Width < span) {
#pragma unroll
        for (int g = 0; g < Groups; ++g)
#pragma unroll
          for (int q = 0; q < Q; q++) {
            int ix = lane + q * 64;
            next[g][q] = *reinterpret_cast<const B8 *>(
                p.z + int64_t(min(first + g * 16 + ix / V, p.rows - 1)) * kdim +
                k0 + offset + Width + 8 * (ix % V));
          }
      }
    }
#pragma unroll
    for (int j = 0; j < Width / 16; ++j) {
      auto b = static_cast<const B4 *>(p.fn) +
               int64_t((k0 + offset) / 16 + j) * 192 + lane;
      B4 w[3] = {b[0], b[64], b[128]};
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
        B4 a =
            reinterpret_cast<const B4 *>(&tile[wave][g][row][0])[4 * j + col];
#pragma unroll
        for (int n = 0; n < 3; ++n)
          acc[g][n] = mmac(a, w[n], acc[g][n]);
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
#pragma unroll
  for (int g = 0; g < Groups; g++) {
    int t = first + g * 16 + row;
    if (t < p.rows) {
      float *out = p.partial + (int64_t(t) * p.splits + split) * 24 + col;
#pragma unroll
      for (int e = 0; e < 4; ++e)
        out[4 * e] =
            acc[g][0][e] + (e < 2 ? acc[g][1][e + 2] : acc[g][2][e - 2]);
#pragma unroll
      for (int e = 0; e < 2; ++e)
        out[16 + 4 * e] = acc[g][1][e] + acc[g][2][e + 2];
    }
  }
}
template <int Control> __device__ inline float move_lane(float x) {
  return __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(x), Control, 0xf, 0xf, false));
}
template <bool Row> __device__ inline float sum4(float v) {
  if constexpr (Row) {
    v += move_lane<0xb1>(v);
    return v + move_lane<0x4e>(v);
  } else {
    v += move_lane<0x124>(v);
    return v + move_lane<0x128>(v);
  }
}
__device__ inline float divide(float x, float denom) {
  return x * __builtin_amdgcn_rcpf(denom);
}

__device__ inline float projection(Args p, int t, int n) {
  if (p.vendor)
    return p.partial[int64_t(t) * 48 + n] + p.partial[int64_t(t) * 48 + n + 24];
  float sum = 0;
  for (int s = 0; s < p.splits; ++s)
    sum += p.partial[(int64_t(t) * p.splits + s) * 24 + n];
  return sum;
}

// A packed projection stores columns 0..15 as four values per producing
// lane group and columns 16..23 as two. Restore logical lane order before
// applying the bias, gate and Sinkhorn updates shared by both layouts.
template <bool ParallelSplits, bool Packed>
__device__ __forceinline__ void write_mhc_gates(Args p, int t, int lane, float inv,
                                                const float *reduced) {
  const int gate_index = Packed ? (lane < 8 ? (lane % 4) * 4 + lane / 4 : 0) : lane;
  const int comb_index = Packed ? (lane < 8 ? (lane % 4) * 4 + lane / 4 + 2
                                            : 16 + (lane % 4) * 2 + (lane - 8) / 4)
                                 : 8 + lane;
  if (lane < 8) {
    float val = ParallelSplits ? reduced[gate_index] : projection(p, t, lane);
    float logit = fmaf(val * inv, p.scale[lane >= 4], p.bias[lane]);
    float sig = 1.f / (1.f + expf(-logit));
    if (lane < 4)
      p.pre_out[int64_t(t) * 4 + lane] = sig + p.pre_eps;
    else
      p.post_out[int64_t(t) * 4 + lane - 4] = sig * p.post_scale;
  }
  float gv = ParallelSplits ? reduced[comb_index] : projection(p, t, 8 + lane);
  float g = fmaf(gv * inv, p.scale[2], p.bias[8 + lane]);
  float mx = fmaxf(g, move_lane<0xb1>(g));
  mx = fmaxf(mx, move_lane<0x4e>(mx));
  float v = expf(g - mx);
  v = divide(v, sum4<true>(v)) + p.sink_eps;
  v = divide(v, sum4<false>(v) + p.sink_eps);
  for (int i = 1; i < p.iters; ++i) {
    v = divide(v, sum4<true>(v) + p.sink_eps);
    v = divide(v, sum4<false>(v) + p.sink_eps);
  }
  p.comb_out[int64_t(t) * 16 + lane] = v;
}

template <int Threads, bool ParallelSplits = false, bool Segmented = false,
          bool Quant = false>
__global__ __launch_bounds__(Threads) void mhc_gate_reduce_sinkhorn(Args p) {
  __shared__ float z_scale;
  if constexpr (Segmented) {
    int parts = p.hidden / 256;
    if (blockIdx.x >= p.rows) {
      int blocks = Quant ? 1 : (p.hidden + Threads * 4 - 1) / (Threads * 4);
      int task = blockIdx.x - p.rows, t = task / blocks,
          h = (task % blocks * Threads + threadIdx.x) * 4;
      float sy = 0;
      int lane = threadIdx.x % 64;
      if (lane < parts)
        sy = p.sq[2LL * (t * parts + lane) + 1];
#pragma unroll
      for (int d = 16; d; d >>= 1)
        sy += __shfl_down(sy, d);
      float norm = rsqrtf(__shfl(sy, 0) / p.hidden + p.norm_eps);
      if constexpr (Quant) {
        // Keep the original 1024-thread gate reduction order. The first
        // 256 lanes also handle the remaining 1024 elements of this row.
        static_assert(Threads == 1024);
        const auto *u = reinterpret_cast<const B4 *>(p.y + t * 5120 + h);
        B4 tail = {};
        if (threadIdx.x < 256)
          tail = u[Threads];
        store_norm_int8<Threads>(p, t, norm, *u, tail);
        return;
      }
      if (h < p.hidden) {
        B4 *dst = reinterpret_cast<B4 *>(p.y + int64_t(t) * p.hidden + h);
        B4 u = *dst, w = *reinterpret_cast<const B4 *>(p.weight + h), o;
#pragma unroll
        for (int e = 0; e < 4; e++)
          o[e] = round_activation((widen(u[e]) * norm) *
                                  (widen(w[e]) * p.norm_scale));
        *dst = o;
      }
      return;
    }
    if (threadIdx.x < 64) {
      float sz = threadIdx.x < parts
                     ? p.sq[2LL * (blockIdx.x * parts + threadIdx.x)]
                     : 0;
#pragma unroll
      for (int d = 16; d; d >>= 1)
        sz += __shfl_down(sz, d);
      if (!threadIdx.x)
        z_scale = rsqrtf(sz / (4 * p.hidden) + p.gate_eps);
    }
  }
  int t = ParallelSplits ? blockIdx.x
                         : blockIdx.x * (Threads / 16) + threadIdx.x / 16;
  int lane = threadIdx.x % 16;
  if (t >= p.rows)
    return;
  __shared__ float reduced[ParallelSplits ? Threads : 1];
  if constexpr (ParallelSplits) {
    int part = threadIdx.x / 32, n = threadIdx.x % 32;
    float sum = 0;
    if (n < 24)
      for (int i = part; i < p.splits; i += Threads / 32)
        sum += p.partial[(int64_t(t) * p.splits + i) * 24 + n];
    reduced[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x < 24) {
      sum = reduced[n];
#pragma unroll
      for (int i = 1; i < Threads / 32; ++i)
        sum += reduced[i * 32 + n];
      reduced[n] = sum;
    }
    __syncthreads();
    if (threadIdx.x >= 16)
      return;
  }
  write_mhc_gates<ParallelSplits, false>(p, t, lane, Segmented ? z_scale : p.sq[t],
                                         reduced);
}

// Pack 24 live columns per split group instead of reserving 32 threads
// per group. Preserve both levels of the original ordered reductions.
__global__ __launch_bounds__(512) void mhc_gate_packed(Args p) {
  constexpr int Parts = 16;
  constexpr int Splits = 128;
  __shared__ float reduced[Parts * 24];
  const int t = blockIdx.x;
  const int part = threadIdx.x / 24, col = threadIdx.x % 24;
  float sum = 0;
  if (part < Parts) {
#pragma unroll
    for (int i = 0; i < Splits / Parts; ++i)
      sum += p.partial[(int64_t(t) * Splits + part + i * Parts) * 24 + col];
    reduced[threadIdx.x] = sum;
  }
  __syncthreads();
  if (threadIdx.x >= 64)
    return;
  if (threadIdx.x < 24) {
    sum = reduced[threadIdx.x];
#pragma unroll
    for (int r = 1; r < Parts; ++r)
      sum += reduced[r * 24 + threadIdx.x];
    reduced[threadIdx.x] = sum;
  }
  // All consumers of the final 24 values belong to the first wave.
  __builtin_amdgcn_wave_barrier();
  if (threadIdx.x >= 16)
    return;
  write_mhc_gates<true, true>(p, t, threadIdx.x, p.sq[t], reduced);
}

// The original small-M block sums two disjoint partials per lane and
// then combines all 32 partial sums in order. Read these pairs in 16-byte
// vectors and reuse the block for independent normalization tiles.
__global__ __launch_bounds__(1024) void mhc_gate_rms_tiles(Args p) {
  const int t = blockIdx.x, lane = threadIdx.x % 64;
  if (t >= p.rows) {
    int task = t - p.rows;
    int off = task * 1024 + threadIdx.x;
    auto *dst = reinterpret_cast<B4 *>(p.y) + off;
    const B4 u = *dst;
    const B4 w = reinterpret_cast<const B4 *>(p.weight)[off % 1024];
    float sy = lane < 16 ? p.sq[task * 32 + 2 * lane + 1] : 0.f;
#pragma unroll
    for (int d = 16; d; d >>= 1)
      sy += __shfl_xor(sy, d);
    const float norm = rsqrtf(__shfl(sy, 0) * (1.f / 4096) + p.norm_eps);
    B4 y;
#pragma unroll
    for (int e = 0; e < 4; ++e)
      y[e] = round_activation((widen(u[e]) * norm) * (widen(w[e]) * p.norm_scale));
    *dst = y;
    return;
  }
  __shared__ float z_scale;
  __shared__ F4 pairs[32 * 6];
  const int i = threadIdx.x;
  const F4 *src = reinterpret_cast<const F4 *>(p.partial) + t * 384;
  if (i < 192) {
    F4 sum = {};
    sum += src[i];
    sum += src[i + 192];
    pairs[i] = sum;
  }
  if (i < 64) {
    float sz = lane < 16 ? p.sq[t * 32 + 2 * lane] : 0.f;
#pragma unroll
    for (int d = 16; d; d >>= 1)
      sz += __shfl_xor(sz, d);
    if (!i)
      z_scale = rsqrtf(sz * (1.f / 16384) + p.gate_eps);
  }
  __syncthreads();
  if (i >= 64)
    return;
  float *reduced = reinterpret_cast<float *>(pairs);
  if (i < 24) {
    float v = reduced[i];
#pragma unroll
    for (int r = 1; r < 32; ++r)
      v += reduced[r * 24 + i];
    reduced[i] = v;
  }
  __builtin_amdgcn_wave_barrier();
  if (i >= 16)
    return;
  write_mhc_gates<true, true>(p, t, lane, z_scale, reduced);
}

template <WeightLayout Layout>
void launch_projection(Args p, hipStream_t stream) {
  // Each split owns a whole number of K64 tiles at both supported widths.
  if (p.rows < 2048) {
    mhc_linear<Layout, 2, 64>
        <<<dim3((p.rows + 31) / 32, p.splits), 128, 0, stream>>>(p);
  } else {
    mhc_linear<Layout, 4, 64>
        <<<dim3((p.rows + 63) / 64, p.splits), 256, 0, stream>>>(p);
  }
}
template <bool Contract>
void launch_mix(Args p, bool segmented, hipStream_t stream) {
  int h = p.hidden, t = p.rows;
  if (segmented && h == 4096) {
    mhc_residual_mix_rms_partials<4096, Contract><<<t * 16, 64, 0, stream>>>(p);
  } else if (segmented) {
    mhc_residual_mix_rms_partials<5120, Contract><<<t * 20, 64, 0, stream>>>(p);
  } else if (h == 4096) {
    mhc_residual_mix_rmsnorm<4096, 1024, 1, Contract><<<t, 1024, 0, stream>>>(p);
  } else if (p.y_quant) {
    mhc_residual_mix_rmsnorm<5120, 640, 2, Contract, false, false, true>
        <<<t, 640, 0, stream>>>(p);
  } else if (t <= 128) {
    mhc_residual_mix_rmsnorm<5120, 640, 1, Contract><<<t, 640, 0, stream>>>(p);
  } else if (t >= 2048) {
    mhc_residual_mix_rmsnorm<5120, 768, 1, Contract><<<t, 768, 0, stream>>>(p);
  } else {
    mhc_residual_mix_rmsnorm<5120, 320, 2, Contract><<<t, 320, 0, stream>>>(p);
  }
}
} // namespace

std::vector<at::Tensor>
fuse_mhc(const at::Tensor &x, const at::Tensor &residual, const at::Tensor &pre,
         const at::Tensor &post, const at::Tensor &comb, const at::Tensor &fn,
         const at::Tensor &scales, const at::Tensor &bases,
         const at::Tensor &weight, int64_t iters, double gate_eps,
         double pre_eps, double post_scale, double sink_eps, double norm_eps,
         double norm_scale, int64_t solution, bool combine_fma, bool return_int8) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2,
              "fuse_mhc requires a HIP tensor x[T,H]");
  c10::cuda::CUDAGuard guard(x.device());
  int64_t t = x.size(0), h = x.size(1);
  TORCH_CHECK(h == 4096 || h == 5120, "fuse_mhc supports H=4096 or 5120");
  TORCH_CHECK(!return_int8 || (h == 5120 && t <= 128),
              "fuse_mhc INT8 output requires H=5120 and T<=128");
  TORCH_CHECK(t <= INT_MAX - 127 && iters >= 1 && iters <= INT_MAX,
              "invalid token count or num_sinkhorn_iters");
  auto check = [&](const at::Tensor &a, at::ScalarType dtype,
                   at::IntArrayRef dims, int alignment = 16) {
    TORCH_CHECK(a.device() == x.device() && a.scalar_type() == dtype &&
                    a.is_contiguous() && a.sizes() == dims,
                "invalid fuse_mhc tensor: expected ", dims, ", ", dtype,
                ", contiguous on ", x.device());
    TORCH_CHECK(a.numel() == 0 ||
                    reinterpret_cast<uintptr_t>(a.data_ptr()) % alignment == 0,
                "fuse_mhc requires ", alignment,
                "-byte aligned tensor storage");
  };
  check(x, at::kBFloat16, {t, h});
  check(residual, at::kBFloat16, {t, 4, h});
  for (const auto *a : {&pre, &post}) {
    if (a->dim() == 3)
      check(*a, at::kFloat, {t, 4, 1});
    else
      check(*a, at::kFloat, {t, 4});
  }
  check(comb, at::kFloat, {t, 4, 4});
  check(scales, at::kFloat, {3}, 4);
  check(bases, at::kFloat, {24}, 4);
  check(weight, at::kBFloat16, {h});
  const bool compact =
      fn.scalar_type() == at::kBFloat16 && fn.dim() == 2 && fn.size(0) == 96;
  const bool combined =
      fn.scalar_type() == at::kBFloat16 && fn.dim() == 2 && fn.size(0) == 112;
  bool packed = fn.scalar_type() == at::kBFloat16;
  bool tiled = packed && fn.dim() == 4;
  bool row_pair = packed && fn.dim() == 2 && !combined && !compact;
  if (compact)
    check(fn, at::kBFloat16, {96, 4 * h});
  else if (combined)
    check(fn, at::kBFloat16, {112, 4 * h});
  else if (row_pair)
    check(fn, at::kBFloat16, {48, 4 * h});
  else if (tiled)
    check(fn, at::kBFloat16, {h / 4, 2, 64, 8});
  else if (packed)
    check(fn, at::kBFloat16, {2 * 24 * 4 * h});
  else
    check(fn, at::kFloat, {24, 4 * h});
  const auto *props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->warpSize == 64,
              "fuse_mhc requires wave64 for projection and gate reductions");
  auto z = at::empty_like(residual), y = at::empty_like(x);
  auto po = at::empty_like(pre), qo = at::empty_like(post),
       co = at::empty_like(comb);
  std::vector<at::Tensor> outputs{z, y, po, qo, co};
  if (return_int8) {
    outputs.emplace_back(at::empty({t, h}, x.options().dtype(at::kChar)));
    outputs.emplace_back(at::empty({t, 1}, scales.options()));
  }
  if (!t)
    return outputs;
  TORCH_CHECK(solution >= -1 && solution <= INT_MAX,
              "invalid hipBLASLt solution index");
  const LtProjection *plan = nullptr;
  // Explicit typed CSV entries select hipBLASLt. The default uses it for
  // medium 5120-wide rows and for legacy planar packs without wave tiles.
  const bool prefer_lt =
      !compact || solution >= 0 || (h == 5120 && t >= 2048 && t <= 4096);
  if (prefer_lt && (compact || combined || row_pair) && t >= 2048 &&
      props->multiProcessorCount == 80)
    plan = projection_plan(x.get_device(), t, 4 * h,
                           solution < 0 ? 9610 : int(solution));
  bool vendor = plan != nullptr;
  int s = t < 128 ? (h == 4096 ? 64 : 80) : t < 2048 ? 32 : 8;
  const bool segmented = compact && t <= 40;
  if (segmented)
    s = h / 64;  // One complete K=256 tile per projection split.
  else if (compact && !vendor)
    s = t <= 128 ? h / 32 : t <= 1024 ? 16 : 8;
  auto partial = at::empty({t, vendor ? 48 : s * 24}, scales.options());
  auto sq = at::empty({segmented ? t * 2 * (h / 256) : t}, scales.options());
  using U = uint16_t;
  Args p{(const U *)x.data_ptr(),
         (const U *)residual.data_ptr(),
         (const U *)weight.data_ptr(),
         pre.data_ptr<float>(),
         post.data_ptr<float>(),
         comb.data_ptr<float>(),
         scales.data_ptr<float>(),
         bases.data_ptr<float>(),
         fn.data_ptr(),
         (U *)z.data_ptr(),
         (U *)y.data_ptr(),
         po.data_ptr<float>(),
         qo.data_ptr<float>(),
         co.data_ptr<float>(),
         partial.data_ptr<float>(),
         sq.data_ptr<float>(),
         int(t),
         int(h),
         s,
         int(iters),
         vendor,
         float(gate_eps),
         float(pre_eps),
         float(post_scale),
         float(sink_eps),
         float(norm_eps),
         float(norm_scale),
         return_int8 ? outputs[5].data_ptr<int8_t>() : nullptr,
         return_int8 ? outputs[6].data_ptr<float>() : nullptr};
  auto stream = at::cuda::getCurrentCUDAStream();
  // Projection and reduction must use the same partial layout.
  const bool packed_projection = compact && !vendor && h == 4096 && p.iters == 20 &&
                                 t >= 30 && t <= 80 && t % 5 == 0 &&
                                 s == (segmented ? 64 : 128);
  if (packed_projection && t == 80) {
    if (combine_fma)
      mhc_residual_mix_rmsnorm<4096, 1024, 1, true, true, true>
          <<<t, 1024, 0, stream>>>(p);
    else
      mhc_residual_mix_rmsnorm<4096, 1024, 1, false, true, true>
          <<<t, 1024, 0, stream>>>(p);
  } else if (packed_projection && (t == 45 || t == 75)) {
    if (combine_fma)
      mhc_residual_mix_rmsnorm<4096, 1024, 1, true, true><<<t, 1024, 0, stream>>>(p);
    else
      mhc_residual_mix_rmsnorm<4096, 1024, 1, false, true><<<t, 1024, 0, stream>>>(p);
  } else if (combine_fma)
    launch_mix<true>(p, segmented, stream);
  else
    launch_mix<false>(p, segmented, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (packed_projection) {
    if (t <= 32)
      mhc_project_lds<256, 2, 1><<<dim3(1, s), 128, 0, stream>>>(p);
    else if (t <= 40)
      mhc_project_lds<256, 3, 1><<<dim3(1, s), 192, 0, stream>>>(p);
    else if (t <= 48)
      mhc_project_lds<128, 3, 1><<<dim3(1, s), 192, 0, stream>>>(p);
    else if (t <= 64)
      mhc_project_lds<128, 4, 2><<<dim3(1, s), 256, 0, stream>>>(p);
    else
      mhc_project_tiles<<<dim3(5, s / 4), 256, 0, stream>>>(p);
  } else if (vendor) {
    const auto *weights =
        static_cast<const uint16_t *>(fn.data_ptr()) + (compact    ? 48 * 4 * h
                                                        : combined ? 64 * 4 * h
                                                                   : 0);
    auto ws = at::empty({int64_t(plan->bytes)}, x.options().dtype(at::kByte));
    float alpha = 1, beta = 0;
    TORCH_CHECK(hipblasLtMatmul(plan->handle, plan->desc, &alpha, weights,
                                plan->weights, z.data_ptr(), plan->hidden,
                                &beta, partial.data_ptr(), plan->logits,
                                partial.data_ptr(), plan->logits,
                                &plan->algorithm, ws.data_ptr(), plan->bytes,
                                stream) == HIPBLAS_STATUS_SUCCESS,
                "mHC LT matmul failed");
  } else if (compact) {
    // Each wave projects 16 rows. Small VERIFY batches fit in a single
    // row tile per K split, with at most one partially occupied wave.
    if (t <= 16) {
      mhc_linear<256, 1, 1, false><<<dim3(1, s), 64, 0, stream>>>(p);
    } else if (t <= 32) {
      mhc_linear<256, 2, 1, false><<<dim3(1, s), 128, 0, stream>>>(p);
    } else if (t <= 40) {
      mhc_linear<256, 3, 1, false><<<dim3(1, s), 192, 0, stream>>>(p);
    } else if (t > 64 && t <= 128) {
      mhc_linear<2><<<dim3((t + 15) / 16, s), 64, 0, stream>>>(p);
    } else if (t <= 128) {
      mhc_linear<128, 4, 1, false>
          <<<dim3((t + 63) / 64, s), 256, 0, stream>>>(p);
    } else {
      mhc_linear<128, 4, 2, true>
          <<<dim3((t + 127) / 128, s), 256, 0, stream>>>(p);
    }
  } else if (row_pair)
    launch_projection<WeightLayout::RowPair>(p, stream);
  else if (tiled || combined)
    launch_projection<WeightLayout::Tiled>(p, stream);
  else if (packed)
    launch_projection<WeightLayout::Interleaved>(p, stream);
  else
    launch_projection<WeightLayout::Raw>(p, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (packed_projection && segmented) {
    mhc_gate_rms_tiles<<<t * 2, 1024, 0, stream>>>(p);
  } else if (packed_projection) {
    mhc_gate_packed<<<t, 512, 0, stream>>>(p);
  } else if (segmented && return_int8) {
    mhc_gate_reduce_sinkhorn<1024, true, true, true>
        <<<t * 2, 1024, 0, stream>>>(p);
  } else if (segmented) {
    // Normalization groups share this last dispatch with the gate groups.
    mhc_gate_reduce_sinkhorn<1024, true, true>
        <<<t * (1 + (h + 4095) / 4096), 1024, 0, stream>>>(p);
  } else if (!vendor && t <= 128) {
    mhc_gate_reduce_sinkhorn<512, true><<<t, 512, 0, stream>>>(p);
  } else if (!vendor && t <= 256) {
    mhc_gate_reduce_sinkhorn<256, true><<<t, 256, 0, stream>>>(p);
  } else {
    mhc_gate_reduce_sinkhorn<128><<<(t + 7) / 8, 128, 0, stream>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return outputs;
}

namespace {
__device__ __forceinline__ float combine_bf16_bits_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t combine_f32_to_bf16_bits(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

template <bool PreIsF32>
__global__ __launch_bounds__(256) void mhc_combine_rmsnorm_4x4096_kernel(
    const uint16_t *__restrict__ x_flat, const void *__restrict__ pre_ptr,
    const uint16_t *__restrict__ w, uint16_t *__restrict__ y_out,
    int64_t x_stride_m, int64_t pre_s0, int64_t pre_s1, float eps) {
  constexpr int H = 4096;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;

  float p0, p1, p2, p3;
  if constexpr (PreIsF32) {
    const auto *pf = static_cast<const float *>(pre_ptr) + row * pre_s0;
    p0 = pf[0 * pre_s1];
    p1 = pf[1 * pre_s1];
    p2 = pf[2 * pre_s1];
    p3 = pf[3 * pre_s1];
  } else {
    const auto *pb = static_cast<const uint16_t *>(pre_ptr) + row * pre_s0;
    p0 = combine_bf16_bits_to_f32(pb[0 * pre_s1]);
    p1 = combine_bf16_bits_to_f32(pb[1 * pre_s1]);
    p2 = combine_bf16_bits_to_f32(pb[2 * pre_s1]);
    p3 = combine_bf16_bits_to_f32(pb[3 * pre_s1]);
  }

  const uint16_t *xr = x_flat + row * x_stride_m;
  B8 cy[2];
  float sq = 0.0f;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int c = b * 2048 + tid * 8;
    const B8 v0 = *reinterpret_cast<const B8 *>(xr + 0 * H + c);
    const B8 v1 = *reinterpret_cast<const B8 *>(xr + 1 * H + c);
    const B8 v2 = *reinterpret_cast<const B8 *>(xr + 2 * H + c);
    const B8 v3 = *reinterpret_cast<const B8 *>(xr + 3 * H + c);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float acc = fmaf(p0, combine_bf16_bits_to_f32(v0[i]), 0.0f);
      acc = fmaf(p1, combine_bf16_bits_to_f32(v1[i]), acc);
      acc = fmaf(p2, combine_bf16_bits_to_f32(v2[i]), acc);
      acc = fmaf(p3, combine_bf16_bits_to_f32(v3[i]), acc);
      const uint16_t yb = combine_f32_to_bf16_bits(acc);
      cy[b][i] = yb;
      const float yf = combine_bf16_bits_to_f32(yb);
      sq = fmaf(yf, yf, sq);
    }
  }

#pragma unroll
  for (int d = 32; d > 0; d >>= 1) sq += __shfl_xor(sq, d, 64);
  __shared__ float smem_sq[4];
  if (lane == 0) smem_sq[wave] = sq;
  __syncthreads();
  const float total_sq = (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3]);
  const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps);

#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int c = b * 2048 + tid * 8;
    const B8 wv = *reinterpret_cast<const B8 *>(w + c);
    B8 out_v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float val = (combine_bf16_bits_to_f32(cy[b][i]) * inv_rms) *
                        combine_bf16_bits_to_f32(wv[i]);
      out_v[i] = combine_f32_to_bf16_bits(val);
    }
    *reinterpret_cast<B8 *>(y_out + row * H + c) = out_v;
  }
}
} // namespace

at::Tensor mhc_combine_rmsnorm(const at::Tensor &x_flat, const at::Tensor &pre,
                               const at::Tensor &weight, double rmsnorm_eps) {
  TORCH_CHECK(x_flat.is_cuda() && x_flat.dim() == 2 &&
                  x_flat.scalar_type() == at::kBFloat16 && x_flat.size(1) == 16384,
              "mhc_combine_rmsnorm expects 2D BF16 CUDA/HIP x_flat [rows, 16384]");
  TORCH_CHECK(x_flat.stride(1) == 1 && x_flat.stride(0) >= 16384 &&
                  (x_flat.stride(0) & 7) == 0,
              "x_flat must have unit inner stride and 8-element aligned non-overlapping rows");
  const int64_t rows = x_flat.size(0);
  TORCH_CHECK(rows >= 0 && rows <= INT32_MAX, "rows out of supported range");
  TORCH_CHECK(pre.device() == x_flat.device() &&
                  (pre.scalar_type() == at::kFloat ||
                   pre.scalar_type() == at::kBFloat16) &&
                  ((pre.dim() == 2 && pre.size(0) == rows && pre.size(1) == 4) ||
                   (pre.dim() == 3 && pre.size(0) == rows && pre.size(1) == 4 &&
                    pre.size(2) == 1)),
              "pre must be FP32 or BF16 [rows, 4] or [rows, 4, 1] on x_flat device");
  TORCH_CHECK(weight.device() == x_flat.device() && weight.dim() == 1 &&
                  weight.size(0) == 4096 && weight.scalar_type() == at::kBFloat16 &&
                  weight.is_contiguous(),
              "weight must be contiguous BF16 [4096] on x_flat device");
  const float eps = static_cast<float>(rmsnorm_eps);
  TORCH_CHECK(std::isfinite(rmsnorm_eps) && std::isfinite(eps) && eps > 0.0f,
              "rmsnorm_eps must be finite and positive in float32");
  const c10::cuda::CUDAGuard guard(x_flat.device());
  TORCH_CHECK(at::cuda::getDeviceProperties(x_flat.get_device())->warpSize == 64,
              "mhc_combine_rmsnorm requires a wave64 HCU/HIP device");
  auto y = at::empty({rows, 4096}, x_flat.options());
  if (rows == 0) return y;
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x_flat.data_ptr()) & 15U) == 0 &&
                  (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15U) == 0,
              "x_flat and weight must be 16-byte aligned");
  auto stream = at::cuda::getCurrentCUDAStream(x_flat.get_device()).stream();
  const auto *x_ptr = reinterpret_cast<const uint16_t *>(x_flat.data_ptr());
  const auto *w_ptr = reinterpret_cast<const uint16_t *>(weight.data_ptr());
  auto *y_ptr = reinterpret_cast<uint16_t *>(y.data_ptr());
  if (pre.scalar_type() == at::kFloat) {
    mhc_combine_rmsnorm_4x4096_kernel<true>
        <<<dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream>>>(
            x_ptr, pre.data_ptr(), w_ptr, y_ptr, x_flat.stride(0), pre.stride(0),
            pre.stride(1), eps);
  } else {
    mhc_combine_rmsnorm_4x4096_kernel<false>
        <<<dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream>>>(
            x_ptr, pre.data_ptr(), w_ptr, y_ptr, x_flat.stride(0), pre.stride(0),
            pre.stride(1), eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
} // namespace lightop::mhc
