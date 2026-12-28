// SPDX-License-Identifier: Apache-2.0
#include "kernels/packed_attention.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstring>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
#pragma clang fp contract(off)

namespace lightop::attention {
namespace {
using u8 = unsigned char;
using ID = unsigned long long;
using B4 = short __attribute__((ext_vector_type(4)));
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using Vec4 = unsigned __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));

constexpr int kHeads = 16;
constexpr int kHeadDim = 192;
constexpr int kWaveSize = 64;
constexpr int kRegionTokens = 8;
constexpr int kRegionBytes = kRegionTokens * kHeadDim;  // FP8, per K or V
constexpr int kPageBytes = 4 * kRegionBytes;

__device__ __forceinline__ short bf(float a) {
  auto x = hip_bfloat16(a);
  return __builtin_bit_cast(short, x);
}

__device__ __forceinline__ F4 mma(B4 a, B4 b, F4 c) {
#if defined(__gfx938__)
  return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, true, false);
#else
  return c;
#endif
}

__device__ __forceinline__ unsigned perm(unsigned lo, unsigned hi,
                                         unsigned mask) {
  return __builtin_amdgcn_perm(hi, lo, mask);
}

__device__ __forceinline__ unsigned bf2(float a, float b) {
  return __builtin_bit_cast(unsigned,
                            __builtin_hcu_cvt_pk_bf16_f32(0, a, 0, b, false));
}

__device__ __forceinline__ B4 cvt4(unsigned word) {
  // All finite FP8 values are representable in BF16.
  F2 a = __builtin_hcu_cvt_pk_f32_fp8(word, 0, 0, 0);
  F2 b = __builtin_hcu_cvt_pk_f32_fp8(word >> 16, 0, 0, 0);
  return __builtin_bit_cast(B4, (U2{bf2(a[0], a[1]), bf2(b[0], b[1])}));
}

// Each ID packs a physical region index (high 32 bits) and a logical
// token offset (low 32 bits). An all-ones ID masks out the region.
// All MMAC inner-K indices stay in natural order. V is already transposed.
// Runtime guards cover differing slot lists and partial tails.
template <int G>
__device__ __forceinline__ void
masked_regions(const short* __restrict__ q, const u8* __restrict__ k,
               const u8* __restrict__ v, const ID* __restrict__ ids,
               const int* __restrict__ counts, const int* __restrict__ lens,
               float* __restrict__ out, float* __restrict__ lse, int slots,
               float scale, int r, int rows, int start, int end, int part) {
  int i = threadIdx.x % kWaveSize, h = i % 16, g = i / 16;
  int count = min(end, counts[r]), l = lens[r];
  B4 Q[G][12];
  float m[G], sum[G];
  F4 acc[G][12] = {};
#pragma unroll
  for (int t = 0; t < G; t++) {
#pragma unroll
    for (int j = 0; j < 12; j++) {
      int col = 32 * (j / 2) + g * 8 + 4 * (j % 2);
      Q[t][j] = *reinterpret_cast<const B4*>(q + ((r + t) * kHeads + h) * kHeadDim + col);
    }
    m[t] = -INFINITY;
    sum[t] = 0;
  }
  struct Tile {
    Vec4 key[3], value[3];
    int first, second;
  };
  auto fetch = [&](int a) __attribute__((always_inline)) {
    Tile z;
    ID p = ids[r * slots + a],
       b = a + 1 < count ? ids[r * slots + a + 1] : ~0ull;
    ID ki = (h % 4) < 2 ? p : b;
    z.first = p == ~0ull ? -1 : int(p);
    z.second = b == ~0ull ? -1 : int(b);
    int kp = ki == ~0ull ? 0 : int(ki >> 32),
        vp = p == ~0ull ? 0 : int(p >> 32), wp = b == ~0ull ? 0 : int(b >> 32);
    int key_row = h / 4 * 2 + h % 2;
    const unsigned* K =
        reinterpret_cast<const unsigned*>(k + long(kp / 2) * kPageBytes + (kp % 2) * kRegionBytes) +
        (key_row * 4 + g) * 4;
    const Vec4* VA = reinterpret_cast<const Vec4*>(v + long(vp / 2) * kPageBytes) + g * 48 + h;
    const Vec4* VB = reinterpret_cast<const Vec4*>(v + long(wp / 2) * kPageBytes) + g * 48 + h;
#pragma unroll
    for (int j = 0; j < 3; j++)
      z.key[j] = *reinterpret_cast<const Vec4*>(K + j * 128);
    bool paired = !(vp & 1) && wp == vp + 1;
    if (paired) {
#pragma unroll
      for (int j = 0; j < 3; j++)
        z.value[j] = VA[j * 16];
    } else {
      unsigned select =
          (vp & 1 ? 0x0302u : 0x0100u) | (wp & 1 ? 0x07060000u : 0x05040000u);
#pragma unroll
      for (int j = 0; j < 3; j++) {
        Vec4 x = VA[j * 16], y = VB[j * 16];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          z.value[j][u] = perm(x[u], y[u], select);
        }
      }
    }
    return z;
  };
  Tile cur;
  if (start < count)
    cur = fetch(start);
#pragma unroll 1
  for (int a = start; a < count; a += 2) {
    auto& rawK = cur.key;
    auto& rawV = cur.value;
    int next = a + 2;
    Tile future{};
    F4 dot[G] = {};
#pragma unroll
    for (int j = 0; j < 3; j++) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        B4 key = cvt4(rawK[j][u]);
#pragma unroll
        for (int t = 0; t < G; t++)
          dot[t] = mma(Q[t][j * 4 + u], key, dot[t]);
      }
    }
    B4 prob[G];
    future = fetch(min(next, count - 1));
    int l0 = cur.first < 0 ? 0 : l - cur.first - g;
    int l1 = cur.second < 0 ? 0 : l - cur.second - g;
    unsigned mask = (l0 > 0 ? 0xffu : 0u) | (l0 > 4 ? 0xff00u : 0u) |
                    (l1 > 0 ? 0xff0000u : 0u) | (l1 > 4 ? 0xff000000u : 0u);
#pragma unroll
    for (int t = 0; t < G; t++) {
      float mx = m[t];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float s = ((mask >> (j * 8)) & 255u) ? dot[t][j] * scale : -INFINITY;
        dot[t][j] = s;
        mx = fmaxf(mx, s);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 32));
      mx = fmaxf(mx, __shfl_xor(mx, 16));
      float safe = mx == -INFINITY ? 0 : mx,
            alpha = __builtin_amdgcn_exp2f(m[t] - safe);
      m[t] = mx;
      F4 ps;
#pragma unroll
      for (int j = 0; j < 4; j++)
        ps[j] = __builtin_amdgcn_exp2f(dot[t][j] - safe);
      float tot = ((ps[0] + ps[1]) + ps[3]) + ps[2];
      tot += __shfl_xor(tot, 16);
      float peer = __shfl_xor(tot, 32);
      sum[t] = fmaf(sum[t], alpha, peer) + tot;
      prob[t] =
          __builtin_bit_cast(B4, (U2{bf2(ps[0], ps[1]), bf2(ps[2], ps[3])}));
#pragma unroll
      for (int j = 0; j < 12; j++)
        acc[t][j] *= alpha;
    }
#pragma unroll
    for (int j = 0; j < 3; j++) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        B4 val = cvt4(rawV[j][u] & mask);
#pragma unroll
        for (int t = 0; t < G; t++)
          acc[t][4 * j + u] = mma(prob[t], val, acc[t][4 * j + u]);
      }
    }
    cur = future;
  }
#pragma unroll
  for (int t = 0; t < G; t++) {
    int row = (part * rows + r + t) * kHeads + h;
    if (g == 0)
      lse[row] = sum[t] > 0 ? m[t] + __builtin_amdgcn_logf(sum[t]) : -INFINITY;
    float inv = sum[t] > 0 ? __builtin_amdgcn_rcpf(sum[t]) : 0.f;
#pragma unroll
    for (int j = 0; j < 12; j++) {
      int tile = (j / 3) * 12 + g * 3 + j % 3;
      reinterpret_cast<F4*>(out)[row * 48 + tile] = acc[t][j] * inv;
    }
  }
}

// Full regions use one address for each adjacent pair when possible.
template <int G, bool Paired>
__device__ __forceinline__ void
full_regions(const short* __restrict__ q, const u8* __restrict__ k,
             const u8* __restrict__ v, const ID* __restrict__ ids,
             const int* __restrict__ counts, const int* __restrict__ lens,
             float* __restrict__ out, float* __restrict__ lse, int slots,
             float scale, int r, int rows, int start, int end, int part) {
  int i = threadIdx.x % kWaveSize, h = i % 16, g = i / 16;
  int count = start + kWaveSize;
  B4 Q[G][12];
  float m[G], sum[G];
  F4 acc[G][12] = {};
#pragma unroll
  for (int t = 0; t < G; t++) {
#pragma unroll
    for (int j = 0; j < 12; j++) {
      int col = 32 * (j / 2) + g * 8 + 4 * (j % 2);
      Q[t][j] = *reinterpret_cast<const B4*>(q + ((r + t) * kHeads + h) * kHeadDim + col);
    }
    m[t] = -INFINITY;
    sum[t] = 0;
  }
  struct Tile {
    Vec4 key[3], value[3];
  };
  auto fetch = [&](int a) __attribute__((always_inline)) {
    Tile z;
    if constexpr (Paired) {
      const int pg = int(ids[r * slots + a] >> 33);
      const Vec4* ka = reinterpret_cast<const Vec4*>(k + long(pg) * kPageBytes) +
                       ((h & 2) ? 96 : 0) + ((h / 4) * 2 + h % 2) * 4 + g;
      const Vec4* va = reinterpret_cast<const Vec4*>(v + long(pg) * kPageBytes) + g * 48 + h;
#pragma unroll
      for (int j = 0; j < 3; j++)
        z.key[j] = ka[j * 32];
#pragma unroll
      for (int j = 0; j < 3; j++)
        z.value[j] = va[j * 16];
    } else {
      const int m = (a - start) & (kWaveSize - 2);
      const int left = int(ids[r * slots + start + m] >> 32);
      const int right = int(ids[r * slots + start + m + 1] >> 32);
      int kp = (h & 2) ? right : left;
      const Vec4* ka = reinterpret_cast<const Vec4*>(k + long(kp / 2) * kPageBytes) +
                       (kp % 2) * 96 + ((h / 4) * 2 + h % 2) * 4 + g;
      const Vec4* va = reinterpret_cast<const Vec4*>(v + long(left / 2) * kPageBytes) + g * 48 + h;
      const Vec4* vb = reinterpret_cast<const Vec4*>(v + long(right / 2) * kPageBytes) + g * 48 + h;
      unsigned sel = (left & 1 ? 0x0302u : 0x0100u) |
                     (right & 1 ? 0x07060000u : 0x05040000u);
#pragma unroll
      for (int j = 0; j < 3; j++)
        z.key[j] = ka[j * 32];
#pragma unroll
      for (int j = 0; j < 3; j++) {
        Vec4 x = va[j * 16], y = vb[j * 16];
#pragma unroll
        for (int f = 0; f < 4; f++)
          z.value[j][f] = perm(x[f], y[f], sel);
      }
    }
    return z;
  };
  Tile cur;
  if (start < count)
    cur = fetch(start);
#pragma unroll 1
  for (int a = start; a < count; a += 2) {
    auto& rawK = cur.key;
    auto& rawV = cur.value;
    int next = a + 2;
    Tile future{};
    F4 dot[G] = {};
#pragma unroll
    for (int j = 0; j < 3; j++) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        B4 key = cvt4(rawK[j][u]);
#pragma unroll
        for (int t = 0; t < G; t++)
          dot[t] = mma(Q[t][j * 4 + u], key, dot[t]);
      }
    }
    B4 prob[G];
    future = fetch(min(next, count - 1));
    constexpr unsigned mask = ~0u;
#pragma unroll
    for (int t = 0; t < G; t++) {
      float mx = m[t];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float s = ((mask >> (j * 8)) & 255u) ? dot[t][j] * scale : -INFINITY;
        dot[t][j] = s;
        mx = fmaxf(mx, s);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 32));
      mx = fmaxf(mx, __shfl_xor(mx, 16));
      float safe = mx == -INFINITY ? 0 : mx,
            alpha = __builtin_amdgcn_exp2f(m[t] - safe);
      m[t] = mx;
      F4 ps;
#pragma unroll
      for (int j = 0; j < 4; j++)
        ps[j] = __builtin_amdgcn_exp2f(dot[t][j] - safe);
      float tot = ((ps[0] + ps[1]) + ps[3]) + ps[2];
      tot += __shfl_xor(tot, 16);
      float peer = __shfl_xor(tot, 32);
      sum[t] = fmaf(sum[t], alpha, peer) + tot;
      prob[t] =
          __builtin_bit_cast(B4, (U2{bf2(ps[0], ps[1]), bf2(ps[2], ps[3])}));
#pragma unroll
      for (int j = 0; j < 12; j++)
        acc[t][j] *= alpha;
    }
#pragma unroll
    for (int j = 0; j < 3; j++) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        B4 val = cvt4(rawV[j][u] & mask);
#pragma unroll
        for (int t = 0; t < G; t++)
          acc[t][4 * j + u] = mma(prob[t], val, acc[t][4 * j + u]);
      }
    }
    cur = future;
  }
  if (count < min(end, counts[r])) {
    ID last = ids[r * slots + count];
    int pg = last == ~0ull ? 0 : int(last >> 32);
    int n = last == ~0ull ? 0 : lens[r] - int(last) - g;
    unsigned mask = (n > 0 ? 0xffu : 0u) | (n > 4 ? 0xff00u : 0u);
    const Vec4* ka = reinterpret_cast<const Vec4*>(k + long(pg / 2) * kPageBytes) +
                     (pg % 2) * 96 + ((h / 4) * 2 + h % 2) * 4 + g;
    const Vec4* va = reinterpret_cast<const Vec4*>(v + long(pg / 2) * kPageBytes) + g * 48 + h;
    Vec4 rawK[3], rawV[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      rawK[j] = ka[j * 32];
      Vec4 x = va[j * 16];
#pragma unroll
      for (int f = 0; f < 4; f++)
        rawV[j][f] = x[f] >> ((pg & 1) * 16);
    }
    F4 dot[G] = {};
#pragma unroll
    for (int j = 0; j < 3; j++) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        B4 key = cvt4(rawK[j][u]);
#pragma unroll
        for (int t = 0; t < G; t++)
          dot[t] = mma(Q[t][j * 4 + u], key, dot[t]);
      }
    }
    B4 prob[G];
#pragma unroll
    for (int t = 0; t < G; t++) {
      float mx = m[t];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float s = ((mask >> (j * 8)) & 255u) ? dot[t][j] * scale : -INFINITY;
        dot[t][j] = s;
        mx = fmaxf(mx, s);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 32));
      mx = fmaxf(mx, __shfl_xor(mx, 16));
      float safe = mx == -INFINITY ? 0 : mx,
            alpha = __builtin_amdgcn_exp2f(m[t] - safe);
      m[t] = mx;
      F4 ps;
#pragma unroll
      for (int j = 0; j < 4; j++)
        ps[j] = __builtin_amdgcn_exp2f(dot[t][j] - safe);
      float tot = ((ps[0] + ps[1]) + ps[3]) + ps[2];
      tot += __shfl_xor(tot, 16);
      float peer = __shfl_xor(tot, 32);
      sum[t] = fmaf(sum[t], alpha, peer) + tot;
      prob[t] =
          __builtin_bit_cast(B4, (U2{bf2(ps[0], ps[1]), bf2(ps[2], ps[3])}));
#pragma unroll
      for (int j = 0; j < 12; j++)
        acc[t][j] *= alpha;
    }
#pragma unroll
    for (int j = 0; j < 3; j++) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        B4 val = cvt4(rawV[j][u] & mask);
#pragma unroll
        for (int t = 0; t < G; t++)
          acc[t][4 * j + u] = mma(prob[t], val, acc[t][4 * j + u]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < G; t++) {
    int row = (part * rows + r + t) * kHeads + h;
    if (g == 0)
      lse[row] = sum[t] > 0 ? m[t] + __builtin_amdgcn_logf(sum[t]) : -INFINITY;
    float inv = sum[t] > 0 ? __builtin_amdgcn_rcpf(sum[t]) : 0.f;
#pragma unroll
    for (int j = 0; j < 12; j++) {
      int tile = (j / 3) * 12 + g * 3 + j % 3;
      reinterpret_cast<F4*>(out)[row * 48 + tile] = acc[t][j] * inv;
    }
  }
}

// A block processes W query rows of one split. Bounding the block to the
// actual wave count avoids spills under the default 1024-thread limit.
template <int W>
__global__ __launch_bounds__(W * kWaveSize) void dsa_sparse_attention_split_kernel(
    const short* __restrict__ q, const u8* __restrict__ k, const u8* __restrict__ v,
    const ID* __restrict__ ids, const int* __restrict__ counts, const int* __restrict__ lens,
    float* __restrict__ out, float* __restrict__ lse, int slots, float scale) {
  int rows = gridDim.x * W, splits = gridDim.y;
  int wave = threadIdx.x / kWaveSize, index = blockIdx.x * W + wave;
  int request = index / 4, slot = index % 4;
  int r = index, part = blockIdx.y;
  if constexpr (W == 4)
    r = slot * (rows / 4) + request;
  // Permute power-of-two splits without changing the partition boundaries.
  part = (part * 5 + 7) & (splits - 1);
  int tiles = (counts[r] + 1) / 2;
  int start = 2 * (tiles * part / gridDim.y),
      end = min(slots, 2 * (tiles * (part + 1) / gridDim.y));
  int span = min(counts[r], end) - start;
  // Check one region per lane. A final unpaired region is masked separately.
  if (span == kWaveSize || span == kWaveSize + 1) {
    int t = threadIdx.x % kWaveSize;
    ID entry = ids[r * slots + start + t];
    int seq = lens[r];
    int p = int(entry >> 32);
    bool full = entry != ~0ull && seq >= kRegionTokens &&
                unsigned(entry) <= unsigned(max(seq - kRegionTokens, 0));
    int peer = __shfl_xor(p, 1);
    if (__all(full)) {
      bool paired = __all((p & 1) == (t & 1) && (p ^ 1) == peer);
      if (paired)
        full_regions<1, true>(q, k, v, ids, counts, lens, out, lse, slots,
                              scale, r, rows, start, end, part);
      else
        full_regions<1, false>(q, k, v, ids, counts, lens, out, lse, slots,
                               scale, r, rows, start, end, part);
      return;
    }
  }
  masked_regions<1>(q, k, v, ids, counts, lens, out, lse, slots, scale, r, rows,
                    start, end, part);
}

template <int V, int T, int S>
__global__ void dsa_sparse_attention_merge_kernel(
    const float* __restrict__ data, const float* __restrict__ scores,
    short* __restrict__ result, float* __restrict__ lse, int n) {
  // Each thread merges V contiguous channels across S splits.
  using X = float __attribute__((ext_vector_type(V)));
  using Y = short __attribute__((ext_vector_type(V)));
  int v = blockIdx.x * T + threadIdx.x, row = v / (kHeadDim / V);
  if (row >= n)
    return;
  float s[S];
  X x[S];
  float peak = -INFINITY;
#pragma unroll
  for (int i = 0; i < S; i++)
    s[i] = scores[i * n + row];
#pragma unroll
  for (int i = 0; i < S; i++)
    x[i] = reinterpret_cast<const X*>(data)[i * n * (kHeadDim / V) + v];
#pragma unroll
  for (int i = 0; i < S; i++)
    peak = fmaxf(peak, s[i]);
  X val = {};
  float den = 0;
#pragma unroll
  for (int i = 0; i < S; i++) {
    float f = peak == -INFINITY ? 0 : __builtin_amdgcn_exp2f(s[i] - peak);
    den += f;
#pragma unroll
    for (int j = 0; j < V; j++)
      val[j] = fmaf(f, x[i][j], val[j]);
  }
  float r = den > 0 ? __builtin_amdgcn_rcpf(den) : 0;
  Y out;
#pragma unroll
  for (int j = 0; j < V; j++)
    out[j] = bf(val[j] * r);
  reinterpret_cast<Y*>(result)[v] = out;
  if (v % (kHeadDim / V) == 0)
    lse[row] = den > 0
                   ? (__builtin_amdgcn_logf(den) + peak) * 0.6931471805599453f
                   : -INFINITY;
}

template <int S, int V>
__global__ void dsa_sparse_attention_merge_small_kernel(
    int n, const float* __restrict__ data, const float* __restrict__ scores,
    short* __restrict__ result, float* __restrict__ lse) {
  using X = float __attribute__((ext_vector_type(V)));
  using Y = short __attribute__((ext_vector_type(V)));
  int v = blockIdx.x * blockDim.x + threadIdx.x, row = v / (kHeadDim / V);
  if (row >= n)
    return;
  float peak = -INFINITY;
#pragma unroll 8
  for (int i = 0; i < S; i++)
    peak = fmaxf(peak, scores[i * n + row]);
  X val[4] = {};
  float den[4] = {};
#pragma unroll 4
  for (int i = 0; i < S; i++) {
    // Preserve the reference reduction order for small row counts.
    int idx = (S == 64 && n >= 16 * 16 && i < 8) ? i ^ 4 : i;
    float delta = scores[idx * n + row] - peak;
    float f = __builtin_amdgcn_exp2f(delta);
    if (peak == -INFINITY)
      f = 0;
    den[i % 4] += f;
    X x = reinterpret_cast<const X*>(data)[idx * n * (kHeadDim / V) + v];
#pragma unroll
    for (int j = 0; j < V; j++) {
      val[i % 4][j] = fmaf(f, x[j], val[i % 4][j]);
    }
  }
  float sum = (den[0] + den[1]) + (den[2] + den[3]);
  X total = (val[0] + val[1]) + (val[2] + val[3]);
  float inv = sum > 0 ? __builtin_amdgcn_rcpf(sum) : 0;
  Y out;
#pragma unroll
  for (int j = 0; j < V; j++)
    out[j] = __builtin_bit_cast(short, hip_bfloat16(total[j] * inv));
  reinterpret_cast<Y*>(result)[v] = out;
  if (v % (kHeadDim / V) == 0)
    lse[row] = sum > 0
                   ? (__builtin_amdgcn_logf(sum) + peak) * 0.6931471805599453f
                   : -INFINITY;
}

template <int Splits>
void launch_merge(int n, const float* partials, const float* scores, short* output,
                 float* lse, hipStream_t stream) {
  constexpr int kVectorSize = 4;
  constexpr int kThreads = Splits >= 32 ? 128 : 256;
  const int vectors = n * (kHeadDim / kVectorSize);
  const int blocks = (vectors + kThreads - 1) / kThreads;
  if constexpr (Splits >= 32) {
    dsa_sparse_attention_merge_small_kernel<Splits, kVectorSize>
        <<<blocks, kThreads, 0, stream>>>(n, partials, scores, output, lse);
  } else {
    dsa_sparse_attention_merge_kernel<kVectorSize, kThreads, Splits>
        <<<blocks, kThreads, 0, stream>>>(partials, scores, output, lse, n);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

void dsa_sparse_attention(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& ids,
    const at::Tensor& counts, const at::Tensor& lens, const at::Tensor& parts,
    const at::Tensor& scores, const at::Tensor& out, const at::Tensor& lse, float scale) {
  const auto rows = q.size(0);
  const auto splits = parts.size(0);
  TORCH_CHECK(rows >= 8 && rows < 1024 && q.sizes() == at::IntArrayRef({rows, kHeads, kHeadDim}) &&
                  q.scalar_type() == at::kBFloat16,
              "Expected BF16 q [M, 16, 192] with 8 <= M < 1024");
  TORCH_CHECK(ids.sizes() == at::IntArrayRef({rows, 513}) && ids.scalar_type() == at::kLong &&
                  counts.numel() == rows && counts.scalar_type() == at::kInt &&
                  lens.numel() == rows && lens.scalar_type() == at::kInt,
              "Expected INT64 region IDs [M, 513] and M INT32 counts and lengths");
  TORCH_CHECK(k.sizes() == v.sizes() && k.dim() == 2 && k.size(0) > 0 &&
                  k.size(1) == 2 * kRegionBytes && k.strides() == at::IntArrayRef({kPageBytes, 1}) &&
                  v.strides() == k.strides() && k.scalar_type() == at::kFloat8_e4m3fn &&
                  v.scalar_type() == k.scalar_type() && k.device() == q.device() && v.device() == q.device(),
              "Expected interleaved FP8 KV regions on the query device");
  TORCH_CHECK(splits == 2 || splits == 4 || splits == 8 || splits == 32 ||
                  splits == 64 || splits == 128, "Unsupported sparse attention split count");
  const int heads = rows * kHeads;
  TORCH_CHECK(parts.scalar_type() == at::kFloat && parts.numel() >= splits * heads * kHeadDim &&
                  scores.scalar_type() == at::kFloat && scores.numel() >= splits * heads &&
                  out.scalar_type() == at::kBFloat16 && out.numel() >= heads * kHeadDim &&
                  lse.scalar_type() == at::kFloat && lse.numel() >= heads,
              "Invalid sparse attention output or workspace");
  TORCH_CHECK(q.is_cuda() && q.get_device() == c10::cuda::current_device(),
              "Expected q on the current HIP device");
  for (const auto* tensor : {&q, &ids, &counts, &lens, &parts, &scores, &out, &lse}) {
    TORCH_CHECK(tensor->device() == q.device() && tensor->is_contiguous(),
                "Expected contiguous tensors on the query device");
  }
  TORCH_CHECK(std::strncmp(at::cuda::getCurrentDeviceProperties()->gcnArchName, "gfx938", 6) == 0,
              "dsa_sparse_attention requires gfx938");

  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* query = static_cast<const short*>(q.data_ptr());
  const auto* keys = static_cast<const u8*>(k.data_ptr());
  const auto* values = static_cast<const u8*>(v.data_ptr());
  const auto* regions = static_cast<const ID*>(ids.data_ptr());
  auto* partials = parts.data_ptr<float>();
  auto* logits = scores.data_ptr<float>();
  const float log2_scale = scale * 1.4426950408889634f;
  if (rows % 4 == 0) {
    dsa_sparse_attention_split_kernel<4><<<dim3(rows / 4, splits), 4 * kWaveSize, 0, stream>>>(
        query, keys, values, regions, counts.data_ptr<int>(), lens.data_ptr<int>(),
        partials, logits, ids.size(1), log2_scale);
  } else {
    dsa_sparse_attention_split_kernel<1><<<dim3(rows, splits), kWaveSize, 0, stream>>>(
        query, keys, values, regions, counts.data_ptr<int>(), lens.data_ptr<int>(),
        partials, logits, ids.size(1), log2_scale);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  auto* output = static_cast<short*>(out.data_ptr());
  auto* logsumexp = lse.data_ptr<float>();
  switch (splits) {
    case 32:
      return launch_merge<32>(heads, partials, logits, output, logsumexp, stream);
    case 64:
      return launch_merge<64>(heads, partials, logits, output, logsumexp, stream);
    case 128:
      return launch_merge<128>(heads, partials, logits, output, logsumexp, stream);
    case 2:
      return launch_merge<2>(heads, partials, logits, output, logsumexp, stream);
    case 4:
      return launch_merge<4>(heads, partials, logits, output, logsumexp, stream);
    case 8:
      return launch_merge<8>(heads, partials, logits, output, logsumexp, stream);
  }
}

}  // namespace lightop::attention
#endif
