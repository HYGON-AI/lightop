// SPDX-License-Identifier: Apache-2.0
#pragma clang fp contract(off)
#include "kernels/step5.h"
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
// One wave per split, with direct addressing by local query row. No change to
// the logical 64-key chunk or the two 32-key online softmax reductions.
using B4 = short __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using u8 = unsigned char;
__device__ __forceinline__ short bf(float a) {
  auto x = hip_bfloat16(a);
  return __builtin_bit_cast(short, x);
}
using F2 = float __attribute__((ext_vector_type(2)));
__device__ __forceinline__ F4 mma(B4 a, B4 b, F4 c) {
#if defined(__gfx938__)
  return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, true, false);
#else
  return c;
#endif
}
using Vec4 = unsigned __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));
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
__device__ inline float asfloat(short s) {
  return __uint_as_float(unsigned((unsigned short)s) << 16);
}
struct alignas(16) WindowRange {
  int first, second, last, valid;
};
__global__ void step5_swa_window_ranges_kernel(int rows, int n, const int *cu,
                                 const int *lens, const int *table, int sb,
                                 WindowRange *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int t = i / 9, s = i % 9;
  if (t >= rows)
    return;
  int r = min(t / 4, n - 1);
  if (cu[r] > t || cu[r + 1] <= t) {
    int lo = 0, hi = n;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (cu[mid + 1] <= t)
        lo = mid + 1;
      else
        hi = mid;
    }
    r = lo;
  }
  if (r == n) {
    out[i] = {-1, -1, -1, -10000};
    return;
  }
  int l = lens[r], base = l - cu[r + 1] + cu[r];
  int left = max(0, base - 511) / 32 * 32 + s * 64;
  int pos = base + t - cu[r];
  const int *bt = table + r * sb;
  int first = left < l ? bt[left / 64] * 4 + (left / 32) % 2 : 0;
  int second =
      left + 32 < l ? bt[(left + 32) / 64] * 4 + ((left + 32) / 32) % 2 : 0;
  out[i] = {first, second, pos - left, l - left};
}
extern "C" int step5_swa_window_ranges(int rows, int n, const int *cu, const int *l,
                                  const int *table, int sb, WindowRange *dst,
                                  hipStream_t stream) {
  step5_swa_window_ranges_kernel<<<(rows * 9 + 127) / 128, 128, 0, stream>>>(rows, n, cu, l,
                                                               table, sb, dst);
  return int(hipGetLastError());
}
template <int SW> __device__ __forceinline__ float exchange_lanes(float x) {
  return __int_as_float(
      __builtin_amdgcn_ds_swizzle(__float_as_int(x), 31 | (SW << 10)));
}
template <int MASK> __device__ __forceinline__ float dpp_move(float x) {
  return __int_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_int(x), MASK, 15, 15, false));
}
__device__ __forceinline__ float group_peak(float v) {
  return fmaxf(
      fmaxf(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0)),
            __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16))),
      fmaxf(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32)),
            __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48))));
}
// Reduce within each 16-lane group before reading its first lane.
__device__ __forceinline__ float wave_peak(float x) {
  x = fmaxf(x, dpp_move<0xb1>(x));
  x = fmaxf(x, dpp_move<0x4e>(x));
  x = fmaxf(x, dpp_move<0x141>(x)); // row_half_mirror
  x = fmaxf(x, dpp_move<0x140>(x)); // row_mirror
  return group_peak(x);
}
// One 576-thread block owns a query. Nine waves each consume at most 64
// keys, preserving the two 32-key softmax steps and the BF16 rounding point.
__global__ void __launch_bounds__(576)
    step5_swa_attention_gate_quant_kernel(const u8 *__restrict__ q, const u8 *__restrict__ k,
                    const u8 *__restrict__ v, const int *__restrict__ cu,
                    const int *__restrict__ lens, const int *__restrict__ table,
                    const short *__restrict__ gate,
                    signed char *__restrict__ xq, float *__restrict__ xs,
                    int nrq, float scale, int stride_q, int stride_bt, int gs,
                    const WindowRange *__restrict__ ranges) {
  constexpr int Elements = 12;
  __shared__ F2 stats[9][16];
  __shared__ __align__(16) B4 parts[9][12][64];
  __shared__ float peaks[4];
  int t = blockIdx.x, i = threadIdx.x, h = i & 15, g = (i >> 4) & 3, s = i / 64;
  float early = asfloat(gate[t * gs + h]);
  const u8 *qi = q + t * stride_q + h * 192;
  WindowRange range = ranges[t * 9 + s];
  if (range.valid == -10000) {
    for (int j = i; j < 3072; j += 576)
      xq[3072 * t + j] = 0;
    if (!i)
      xs[t] = 1;
    return;
  }
  constexpr int left = 0;
  int pos = range.last, l = range.valid;
  Vec4 kbuf[2][2][3], vbuf[2][2][3];
  B4 VB[2][3][4];
  auto expand = [&](int iter, int j) __attribute__((always_inline)) {
#pragma unroll
    for (int p = 0; p < 2; p++) {
      int n = l - iter * 32 - p * 16 - g * 4;
      unsigned mask = n <= 0 ? 0u : (0xffffffffu >> (8 * (4 - min(4, n))));
      Vec4 raw = vbuf[iter][p][j];
      raw = raw & Vec4{mask, mask, mask, mask};
#pragma unroll
      for (int u = 0; u < 4; u++)
        VB[p][j][u] = cvt4(raw[u]);
    }
  };
  long offsets[2] = {long(range.first) * 6144, long(range.second) * 6144};
  auto read = [&](int it, bool keys, bool vals) __attribute__((always_inline)) {
    const Vec4 *K = (const Vec4 *)(k + offsets[it]);
    const Vec4 *V = (const Vec4 *)(v + offsets[it]);
#pragma unroll
    for (int p = 0; p < 2; p++) {
#pragma unroll
      for (int j = 0; j < 3; j++) {
        if (keys)
          kbuf[it][p][j] = K[p * 192 + j * 64 + i % 64];
        if (vals)
          vbuf[it][p][j] = V[p * 192 + g * 48 + j * 16 + h];
      }
    }
  };

  read(0, true, true);
  read(1, true, false);
  B4 Q[12];
#pragma unroll
  for (int j = 0; j < 3; j++) {
    Vec4 w = *(const Vec4 *)(qi + j * 64 + g * 16);
#pragma unroll
    for (int u = 0; u < 4; u++) {
      F2 a = __builtin_hcu_cvt_pk_f32_fp8(w[u], 0, 0, 0) * scale;
      F2 b = __builtin_hcu_cvt_pk_f32_fp8(w[u] >> 16, 0, 0, 0) * scale;
      Q[4 * j + u] =
          __builtin_bit_cast(B4, (U2{bf2(a[0], a[1]), bf2(b[0], b[1])}));
    }
  }
  float m = -INFINITY, sum = 0;
  F4 acc[12] = {};

  F4 qk[2][2] = {};
  // Each dimension is traversed in original instruction order.
  auto dot = [&](int it, int p, int j) __attribute__((always_inline)) {
    Vec4 keys = kbuf[it][p][j];
#pragma unroll
    for (int u = 0; u < 4; u++)
      qk[it][p] = mma(Q[j * 4 + u], cvt4(keys[u]), qk[it][p]);
  };
#pragma unroll
  for (int j = 0; j < 3; j++) {
#pragma unroll
    for (int p = 0; p < 2; p++)
      dot(0, p, j);
  }
#pragma unroll
  for (int iter = 0; iter < 2; iter++) {
    int b = left + iter * 32;
    if (b >= l)
      break;
#pragma unroll
    for (int j = 0; j < 3; j++)
      expand(iter, j);

    F4 *scores = qk[iter];
    float mx = m;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int index = left + iter * 32 + (j / 4) * 16 + g * 4 + j % 4;
      if (unsigned(pos - index) >= 512)
        scores[j / 4][j % 4] = -INFINITY;
      mx = fmaxf(mx, scores[j / 4][j % 4]);
    }
    mx = fmaxf(mx, __shfl_xor(mx, 32));
    mx = fmaxf(mx, exchange_lanes<16>(mx));
    float safe = mx == -INFINITY ? 0 : mx;
    float scale0 = __builtin_amdgcn_exp2f(m - safe);
    m = mx;

    // Start the second QK computation during the first softmax.
    if (!iter) {
#pragma unroll
      for (int j = 0; j < 3; j++) {
#pragma unroll
        for (int p = 0; p < 2; p++)
          dot(1, p, j);
      }
    }
    B4 pbf[2];
    F4 prob[2];
    if (!iter)
      read(1, false, true);
    float total = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float p = __builtin_amdgcn_exp2f(scores[j / 4][j % 4] - safe);
      total += p;
      prob[j / 4][j % 4] = p;
    }
    {
#pragma unroll
      for (int j = 0; j < 2; j++) {
        auto u = prob[j];
        pbf[j] = __builtin_bit_cast(B4, (U2{bf2(u[0], u[1]), bf2(u[2], u[3])}));
      }
    }
    total += __shfl_xor(total, 32);
    total += exchange_lanes<16>(total);
    sum = fmaf(sum, scale0, total);
    {
#pragma unroll
      for (int j = 0; j < 3; j++) {
#pragma unroll
        for (int u = 0; u < 4; u++)
          acc[j * 4 + u] *= scale0;
#pragma unroll
        for (int p = 0; p < 2; p++) {
#pragma unroll
          for (int u = 0; u < 4; u++) {
            B4 value = VB[p][j][u];
            acc[j * 4 + u] = mma(pbf[p], value, acc[j * 4 + u]);
          }
        }
      }
    }
  }
  if (!g)
    stats[s][h] = F2{m, sum};
  float inv = sum > 0 ? 1.f / sum : 0.f;
#pragma unroll
  for (int j = 0; j < 12; j++) {
    F4 z = acc[j] * inv;
    parts[s][j][g * 16 + h] =
        __builtin_bit_cast(B4, (U2{bf2(z[0], z[1]), bf2(z[2], z[3])}));
  }
  __syncthreads();
  constexpr int panels = Elements / 4, cells = 3072 / Elements,
                waves = cells / 64;
  // Address is in groups of four INT8 channels. Keep the MMAC layout at the
  // producer.
  int head = h, base = (s * 4 + g) * panels;
  F4 val[panels] = {};
  float mx = 1e-10f;
  if (i < cells) {
    float top = -INFINITY, den = 0.f;
    B4 values[9][panels];
    float mm[9], ll[9];
#pragma unroll
    for (int j = 0; j < 9; j++) {
      F2 state = stats[j][head];
      mm[j] = state[0];
      ll[j] = state[1];

#pragma unroll
      for (int x = 0; x < panels; x++) {
        int col = base + x;
        int item = (col % 4) * 16 + head;
        values[j][x] = parts[j][col / 4][item];
      }
    }
    float z =
        1.f / (1.f + __builtin_amdgcn_exp2f(-early * 1.4426950408889634f));
#pragma unroll
    for (int j = 0; j < 9; j++) {
      {
        if (j == 0) {
          top = mm[0];
          den = ll[0];
#pragma unroll
          for (int x = 0; x < panels; x++) {
#pragma unroll
            for (int c = 0; c < 4; c++)
              val[x][c] = den * asfloat(values[0][x][c]);
          }
          continue;
        }
      }
      float n = fmaxf(mm[j], top), a, w;
      float e = __builtin_amdgcn_exp2f(-fabsf(mm[j] - top));
      a = top == -INFINITY ? 0 : (mm[j] > top ? e : 1.f);
      w = ll[j] * (mm[j] < top ? e : 1.f);
#pragma unroll
      for (int x = 0; x < panels; x++) {
        B4 raw = values[j][x];
        {
#pragma unroll
          for (int c = 0; c < 4; c += 2) {
            F2 u = F2{val[x][c], val[x][c + 1]},
               v = F2{asfloat(raw[c]), asfloat(raw[c + 1])};
            F2 left = u * a, right = v * w;
            F2 result = left + right;
            val[x][c] = result[0];
            val[x][c + 1] = result[1];
          }
        }
      }
      top = n;
      den = a * den + w;
    }
    float divisor = den > 0 ? den : 1.f;
// Round before and after the sigmoid gate, before choosing the INT8 row scale.
#pragma unroll
    for (int x = 0; x < panels; x++) {
#pragma unroll
      for (int c = 0; c < 4; c += 2) {
        float a = val[x][c] / divisor, b = val[x][c + 1] / divisor;

        F2 r;
        F2 m = F2{asfloat(bf(a)), asfloat(bf(b))};
        r = F2{asfloat(bf(m[0] * z)), asfloat(bf(m[1] * z))};
        val[x][c] = r[0];
        val[x][c + 1] = r[1];
        mx = fmaxf(mx, fmaxf(fabsf(r[0]), fabsf(r[1])));
      }
    }
  }
  if (i < cells) {
    mx = wave_peak(mx);
    if (i % 64 == 0)
      peaks[s] = mx;
  }
  __syncthreads();
  if (i >= cells)
    return;

  mx = peaks[0];
#pragma unroll
  for (int j = 1; j < waves; j++)
    mx = fmaxf(mx, peaks[j]);
  if (!i)
    xs[t] = mx / 127.f;
  using I4 = signed char __attribute__((ext_vector_type(4)));
#pragma unroll
  for (int x = 0; x < panels; x++) {
    I4 v;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      v[j] = (signed char)nearbyintf(val[x][j] * (127.f / mx));
    }
    ((I4 *)xq)[t * 768 + head * 48 + base + x] = v;
  }
}
extern "C" int step5_swa_attention_gate_quant(int rows, int n, const u8 *q, const u8 *kcache,
                                 const u8 *vcache, const int *cu, const int *l,
                                 const int *table, const short *gate,
                                 signed char *xq, float *xs, float scale,
                                 int sq, int sb, int gs, hipStream_t stream,
                                 const WindowRange *plan) {
  step5_swa_attention_gate_quant_kernel<<<rows, 576, 0, stream>>>(q, kcache, vcache, cu, l, table,
                                            gate, xq, xs, n, scale, sq, sb, gs,
                                            plan);
  return int(hipGetLastError());
}

namespace swa_io {
using u8 = unsigned char;
using B2 = short __attribute__((ext_vector_type(2)));
using B8 = short __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float cv(short x) {
  return __uint_as_float(((unsigned)(unsigned short)x) << 16);
}
__device__ __forceinline__ float rb(float x) { return float(hip_bfloat16(x)); }
__device__ __forceinline__ float clip(float x) {
  return fminf(448.f, fmaxf(-448.f, x));
}
__device__ __forceinline__ unsigned pack(float a, float b) {
  return __builtin_hcu_cvt_pk_fp8_f32(clip(a), clip(b), 0, false);
}
template <int D> __device__ __forceinline__ float add(float s) {
  return s + __shfl_xor(s, D);
}
template <int D> __device__ __forceinline__ float reduce(float s) {
  if constexpr (D == 2)
    s = add<8>(s);
  s = add<4>(s);
  s = add<2>(s);
  s = add<1>(s);
  if constexpr (D == 2) {
    s = add<16>(s);
    s = add<32>(s);
  }
  return s;
}
template <int D>
__device__ __forceinline__ void
handle(int t, int h, int d, int lane, const short *src, const short *cs,
       const float *w, float eps, u8 *q, u8 *k, u8 *v, int off) {
  float a[D], b[D], s[D], c[D], wa[D], wb[D], a2 = 0, b2 = 0;
  if (d < 96) {
#pragma unroll
    for (int i = 0; i < D; i++) {
      a[i] = cv(src[d + i]);
      b[i] = cv(src[96 + d + i]);
      s[i] = cv(cs[96 + d + i]);
      c[i] = cv(cs[d + i]);
      wa[i] = 1.f + w[d + i];
      wb[i] = 1.f + w[d + 96 + i];
      a2 += a[i] * a[i];
      b2 += b[i] * b[i];
    }
  }
  a2 = reduce<D>(a2);
  b2 = reduce<D>(b2);
  if (d >= 96)
    return;
  float r = __builtin_amdgcn_rsqf((a2 + b2) / 192.f + eps);
  float x[D], y[D];
#pragma unroll
  for (int i = 0; i < D; i++) {
    float p = a[i] * r * wa[i], z = b[i] * r * wb[i];
    // Q and K preserve the two different RoPE contraction orders of the
    // original writer.
    x[i] = fmaf(p, c[i], -z * s[i]);
    if constexpr (D == 16)
      y[i] = fmaf(p, s[i], z * c[i]);
    else
      y[i] = fmaf(z, c[i], p * s[i]);
  }
  if constexpr (D == 16) {
#pragma unroll
    for (int side = 0; side < 2; side++) {
      float *a = side ? y : x;
      int col = side * 96 + d;
      u8 *dst = q + t * 3072 + h * 192;
      U4 z;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int base = 4 * i;
        unsigned u = pack(a[base], a[base + 1]);
        u = __builtin_hcu_cvt_pk_fp8_f32(clip(a[base + 2]), clip(a[base + 3]),
                                         u, true);
        z[i] = u;
      }
      {
#pragma unroll
        for (int i = 0; i < 4; i++)
          *(unsigned *)(dst + col / 64 * 64 + col / 16 % 4 * 4 + i * 16) = z[i];
      }
    }
  } else {
#pragma unroll
    for (int side = 0; side < 2; side++) {
      int col = side * 96 + d;
      float *a = side ? y : x;
      int dk = off / 16 * 3072 + col / 64 * 1024 + off % 16 * 16 +
               col / 4 % 4 * 256 + col / 16 % 4 * 4 + col % 4;
      int dv = off / 16 * 3072 + off % 16 / 4 * 768 + col / 64 * 256 +
               col % 16 * 16 + col / 16 % 4 * 4 + off % 4;
      *(unsigned short *)(k + dk) = pack(rb(a[0]), rb(a[1]));
      unsigned u = pack(cv(src[192 + col]), cv(src[192 + col + 1]));
      v[dv] = u;
      v[dv + 16] = u >> 8;
    }
  }
}
__global__ void step5_swa_qk_norm_rope_cache_kernel(
    int tokens, int ns, int stride, const short *__restrict__ qkv,
    const long *__restrict__ pos, const float *__restrict__ qw,
    const float *__restrict__ kw, const short *__restrict__ cs, float eps,
    const long *__restrict__ slots, u8 *q, u8 *k, u8 *v) {
  int i = threadIdx.x;
  int t = blockIdx.x / 3, g = (blockIdx.x % 3 + 2) % 3;
  const short *src = qkv + t * stride;
  cs += pos[t] * 192;
  if (g < 2) {
    int h = g * 8 + i / 8;
    handle<16>(t, h, i % 8 * 16, i, src + h * 192, cs, qw, eps, q, k, v, 0);
  } else if (t < ns) {
    long slot = slots[t];
    if (slot < 0)
      return;
    long bias = slot / 64 * 24576;
    handle<2>(t, 0, i * 2, i, src + 3072, cs, kw, eps, q, k + bias, v + bias,
              slot % 64);
  }
}
extern "C" int step5_swa_qk_norm_rope_cache(int tokens, int ns, int stride, const short *qkv,
                               const long *pos, const float *qw,
                               const float *kw, const short *cs, float eps,
                               const long *slots, u8 *q, u8 *k, u8 *v,
                               hipStream_t stream) {
  step5_swa_qk_norm_rope_cache_kernel<<<tokens * 3, 64, 0, stream>>>(
      tokens, ns, stride, qkv, pos, qw, kw, cs, eps, slots, q, k, v);
  return int(hipGetLastError());
}
} // namespace swa_io
#endif
