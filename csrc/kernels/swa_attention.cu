// SPDX-License-Identifier: Apache-2.0
#pragma clang fp contract(off)
#include "kernels/packed_attention.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstring>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)

namespace lightop::attention {
namespace {
// Two 32-key offsets into the packed cache, followed by the causal position
// and number of valid keys relative to the start of the split.
struct alignas(16) WindowRange {
  int first, second, last, valid;
};

using u8 = unsigned char;
using B4 = short __attribute__((ext_vector_type(4)));
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using Vec4 = unsigned __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));

constexpr int kHeads = 16;
constexpr int kHeadDim = 192;
constexpr int kRowSize = kHeads * kHeadDim;
constexpr int kWindowSize = 512;
constexpr int kWaveSize = 64;
constexpr int kKeysPerSplit = 64;
constexpr int kTileBytes = 32 * kHeadDim;  // 32 FP8 keys or values
constexpr int kPageBytes = 4 * kTileBytes;
constexpr int kInvalidRange = -10000;

// A window may start in the middle of a tile, requiring one extra split.
constexpr int kSplits = kWindowSize / kKeysPerSplit + 1;
constexpr int kBlockSize = kSplits * kWaveSize;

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
  return __uint_as_float(static_cast<unsigned>(static_cast<unsigned short>(s)) << 16);
}

__global__ void swa_window_ranges_kernel(int rows, int n, const int* cu, const int* lens,
                                         const int* table, int sb, WindowRange* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int t = i / kSplits, s = i % kSplits;
  if (t >= rows)
    return;
  // Try four queries per request first, then search variable-length batches.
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
    out[i] = {-1, -1, -1, kInvalidRange};
    return;
  }
  int l = lens[r], base = l - cu[r + 1] + cu[r];
  int left = max(0, base - (kWindowSize - 1)) / 32 * 32 + s * kKeysPerSplit;
  int pos = base + t - cu[r];
  const int* bt = table + r * sb;
  int first = left < l ? bt[left / 64] * 4 + (left / 32) % 2 : 0;
  int second =
      left + 32 < l ? bt[(left + 32) / 64] * 4 + ((left + 32) / 32) % 2 : 0;
  out[i] = {first, second, pos - left, l - left};
}

template <int SW>
__device__ __forceinline__ float exchange_lanes(float x) {
  return __int_as_float(
      __builtin_amdgcn_ds_swizzle(__float_as_int(x), 31 | (SW << 10)));
}

template <int MASK>
__device__ __forceinline__ float dpp_move(float x) {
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
  x = fmaxf(x, dpp_move<0x141>(x));  // row_half_mirror
  x = fmaxf(x, dpp_move<0x140>(x));  // row_mirror
  return group_peak(x);
}

// One wave per split, two 32-key softmax steps per wave. The merge reads
// BF16 partials from shared memory before applying the gate and INT8 scale.
__global__ __launch_bounds__(kBlockSize) void swa_attention_gate_quant_kernel(
    const u8* __restrict__ q, const u8* __restrict__ k, const u8* __restrict__ v,
    const int* __restrict__ cu, const int* __restrict__ lens, const int* __restrict__ table,
    const short* __restrict__ gate, signed char* __restrict__ xq, float* __restrict__ xs,
    int nrq, float scale, int stride_q, int stride_bt, int gs,
    const WindowRange* __restrict__ ranges) {
  constexpr int kElementsPerThread = 12;
  constexpr int kPanels = kElementsPerThread / 4;
  constexpr int kMergeThreads = kRowSize / kElementsPerThread;
  constexpr int kMergeWaves = kMergeThreads / kWaveSize;

  __shared__ F2 stats[kSplits][kHeads];
  __shared__ __align__(16) B4 parts[kSplits][kHeadDim / 16][kWaveSize];
  __shared__ float peaks[kMergeWaves];

  int t = blockIdx.x, i = threadIdx.x, h = i & 15, g = (i >> 4) & 3, s = i / kWaveSize;
  float early = asfloat(gate[t * gs + h]);
  const u8* qi = q + t * stride_q + h * kHeadDim;
  WindowRange range = ranges[t * kSplits + s];
  if (range.valid == kInvalidRange) {
    for (int j = i; j < kRowSize; j += kBlockSize)
      xq[kRowSize * t + j] = 0;
    if (!i)
      xs[t] = 1;
    return;
  }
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
  long offsets[2] = {long(range.first) * kTileBytes, long(range.second) * kTileBytes};
  auto read = [&](int it, bool keys, bool vals) __attribute__((always_inline)) {
    const Vec4* K = reinterpret_cast<const Vec4*>(k + offsets[it]);
    const Vec4* V = reinterpret_cast<const Vec4*>(v + offsets[it]);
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
    Vec4 w = *reinterpret_cast<const Vec4*>(qi + j * 64 + g * 16);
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
    int b = iter * 32;
    if (b >= l)
      break;
#pragma unroll
    for (int j = 0; j < 3; j++)
      expand(iter, j);

    F4* scores = qk[iter];
    float mx = m;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int index = iter * 32 + (j / 4) * 16 + g * 4 + j % 4;
      if (unsigned(pos - index) >= kWindowSize)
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
#pragma unroll
    for (int j = 0; j < 2; j++) {
      auto u = prob[j];
      pbf[j] = __builtin_bit_cast(B4, (U2{bf2(u[0], u[1]), bf2(u[2], u[3])}));
    }
    total += __shfl_xor(total, 32);
    total += exchange_lanes<16>(total);
    sum = fmaf(sum, scale0, total);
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

  // Four waves merge 12 channels per lane. Each panel holds four INT8 values.
  int head = h, base = (s * 4 + g) * kPanels;
  F4 val[kPanels] = {};
  float mx = 1e-10f;
  if (i < kMergeThreads) {
    float top = -INFINITY, den = 0.f;
    B4 values[kSplits][kPanels];
    float mm[kSplits], ll[kSplits];
#pragma unroll
    for (int j = 0; j < kSplits; j++) {
      F2 state = stats[j][head];
      mm[j] = state[0];
      ll[j] = state[1];

#pragma unroll
      for (int x = 0; x < kPanels; x++) {
        int col = base + x;
        int item = (col % 4) * 16 + head;
        values[j][x] = parts[j][col / 4][item];
      }
    }
    const float sigmoid =
        1.f / (1.f + __builtin_amdgcn_exp2f(-early * 1.4426950408889634f));
#pragma unroll
    for (int j = 0; j < kSplits; j++) {
      if (j == 0) {
        top = mm[0];
        den = ll[0];
#pragma unroll
        for (int x = 0; x < kPanels; x++) {
#pragma unroll
          for (int c = 0; c < 4; c++)
            val[x][c] = den * asfloat(values[0][x][c]);
        }
        continue;
      }
      float n = fmaxf(mm[j], top);
      float e = __builtin_amdgcn_exp2f(-fabsf(mm[j] - top));
      float a = top == -INFINITY ? 0 : (mm[j] > top ? e : 1.f);
      float w = ll[j] * (mm[j] < top ? e : 1.f);
#pragma unroll
      for (int x = 0; x < kPanels; x++) {
        B4 raw = values[j][x];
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
      top = n;
      den = a * den + w;
    }
    float divisor = den > 0 ? den : 1.f;
    // Keep both BF16 rounding points around the sigmoid gate.
#pragma unroll
    for (int x = 0; x < kPanels; x++) {
#pragma unroll
      for (int c = 0; c < 4; c += 2) {
        float a = val[x][c] / divisor, b = val[x][c + 1] / divisor;

        F2 m = F2{asfloat(bf(a)), asfloat(bf(b))};
        F2 r = F2{asfloat(bf(m[0] * sigmoid)), asfloat(bf(m[1] * sigmoid))};
        val[x][c] = r[0];
        val[x][c + 1] = r[1];
        mx = fmaxf(mx, fmaxf(fabsf(r[0]), fabsf(r[1])));
      }
    }
  }
  if (i < kMergeThreads) {
    mx = wave_peak(mx);
    if (i % kWaveSize == 0)
      peaks[s] = mx;
  }
  __syncthreads();
  if (i >= kMergeThreads)
    return;

  mx = peaks[0];
#pragma unroll
  for (int j = 1; j < kMergeWaves; j++)
    mx = fmaxf(mx, peaks[j]);
  if (!i)
    xs[t] = mx / 127.f;
  using I4 = signed char __attribute__((ext_vector_type(4)));
#pragma unroll
  for (int x = 0; x < kPanels; x++) {
    I4 v;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      v[j] = static_cast<signed char>(nearbyintf(val[x][j] * (127.f / mx)));
    }
    reinterpret_cast<I4*>(xq)[t * (kRowSize / 4) + head * (kHeadDim / 4) + base + x] = v;
  }
}

// Each token uses two waves for 16 query heads and one wave for the K/V pair.
constexpr int kBlocksPerToken = 3;
using U4 = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float rb(float x) { return float(hip_bfloat16(x)); }

__device__ __forceinline__ float clip(float x) {
  return fminf(448.f, fmaxf(-448.f, x));
}

__device__ __forceinline__ unsigned pack(float a, float b) {
  return __builtin_hcu_cvt_pk_fp8_f32(clip(a), clip(b), 0, false);
}

template <int D>
__device__ __forceinline__ float add(float s) {
  return s + __shfl_xor(s, D);
}

template <int D>
__device__ __forceinline__ float reduce(float s) {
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
norm_rope_store(int t, int h, int d, const short* src, const short* cs,
                const float* w, float eps, u8* q, u8* k, u8* v, int off) {
  float a[D], b[D], s[D], c[D], wa[D], wb[D], a2 = 0, b2 = 0;
  if (d < kHeadDim / 2) {
#pragma unroll
    for (int i = 0; i < D; i++) {
      a[i] = asfloat(src[d + i]);
      b[i] = asfloat(src[kHeadDim / 2 + d + i]);
      s[i] = asfloat(cs[kHeadDim / 2 + d + i]);
      c[i] = asfloat(cs[d + i]);
      wa[i] = 1.f + w[d + i];
      wb[i] = 1.f + w[d + kHeadDim / 2 + i];
      a2 += a[i] * a[i];
      b2 += b[i] * b[i];
    }
  }
  a2 = reduce<D>(a2);
  b2 = reduce<D>(b2);
  if (d >= kHeadDim / 2)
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
      float* a = side ? y : x;
      int col = side * (kHeadDim / 2) + d;
      u8* dst = q + t * kRowSize + h * kHeadDim;
      U4 z;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int base = 4 * i;
        unsigned u = pack(a[base], a[base + 1]);
        u = __builtin_hcu_cvt_pk_fp8_f32(clip(a[base + 2]), clip(a[base + 3]),
                                         u, true);
        z[i] = u;
      }
#pragma unroll
      for (int i = 0; i < 4; i++)
        *reinterpret_cast<unsigned*>(dst + col / 64 * 64 + col / 16 % 4 * 4 + i * 16) = z[i];
    }
  } else {
#pragma unroll
    for (int side = 0; side < 2; side++) {
      int col = side * (kHeadDim / 2) + d;
      float* a = side ? y : x;
      // K and V use different lane permutations within a 16-token tile.
      int dk = off / 16 * 3072 + col / 64 * 1024 + off % 16 * 16 +
               col / 4 % 4 * 256 + col / 16 % 4 * 4 + col % 4;
      int dv = off / 16 * 3072 + off % 16 / 4 * 768 + col / 64 * 256 +
               col % 16 * 16 + col / 16 % 4 * 4 + off % 4;
      *reinterpret_cast<unsigned short*>(k + dk) = pack(rb(a[0]), rb(a[1]));
      unsigned u = pack(asfloat(src[kHeadDim + col]), asfloat(src[kHeadDim + col + 1]));
      v[dv] = u;
      v[dv + 16] = u >> 8;
    }
  }
}

__global__ void swa_qk_norm_rope_cache_kernel(
    int tokens, int ns, int stride, const short* __restrict__ qkv,
    const long* __restrict__ pos, const float* __restrict__ qw,
    const float* __restrict__ kw, const short* __restrict__ cs, float eps,
    const long* __restrict__ slots, u8* q, u8* k, u8* v) {
  int i = threadIdx.x;
  const int t = blockIdx.x / kBlocksPerToken;
  // Block order per token is K/V, Q heads 0..7, Q heads 8..15.
  const int g = (blockIdx.x % kBlocksPerToken + 2) % kBlocksPerToken;
  const short* src = qkv + t * stride;
  cs += pos[t] * kHeadDim;
  if (g < 2) {
    int h = g * 8 + i / 8;
    norm_rope_store<16>(t, h, i % 8 * 16, src + h * kHeadDim, cs, qw, eps, q, k, v, 0);
  } else if (t < ns) {
    long slot = slots[t];
    if (slot < 0)
      return;
    const long bias = slot / 64 * kPageBytes;
    norm_rope_store<2>(t, 0, i * 2, src + kRowSize, cs, kw, eps, q, k + bias, v + bias,
                       slot % 64);
  }
}

void check_device(const at::Tensor& ref, std::initializer_list<const at::Tensor*> tensors) {
  TORCH_CHECK(ref.is_cuda() && ref.get_device() == c10::cuda::current_device(),
              "Expected tensors on the current HIP device");
  for (const auto* tensor : tensors) {
    TORCH_CHECK(tensor->device() == ref.device() && tensor->numel() > 0,
                "Expected nonempty tensors on the same device");
  }
  TORCH_CHECK(std::strncmp(at::cuda::getCurrentDeviceProperties()->gcnArchName, "gfx938", 6) == 0,
              "Sliding-window attention requires gfx938");
}

void check_plan(int64_t rows, const at::Tensor& cu, const at::Tensor& lens,
                const at::Tensor& table, const at::Tensor& plan) {
  const auto n = cu.numel() - 1;
  TORCH_CHECK(rows > 0 && rows <= INT_MAX / kRowSize && n > 0 && n <= INT_MAX &&
                  cu.dim() == 1 && cu.is_contiguous() && cu.scalar_type() == at::kInt &&
                  lens.dim() == 1 && lens.numel() >= n && lens.is_contiguous() &&
                  lens.scalar_type() == at::kInt && table.dim() == 2 && table.size(0) >= n &&
                  table.size(1) > 0 && table.stride(1) == 1 && table.scalar_type() == at::kInt &&
                  table.stride(0) <= INT_MAX / n,
              "Expected INT32 query offsets, lengths and page table");
  TORCH_CHECK(plan.sizes() == at::IntArrayRef({rows, kSplits, 4}) &&
                  plan.scalar_type() == at::kInt && plan.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(plan.data_ptr()) % alignof(WindowRange) == 0,
              "Expected a contiguous, 16-byte aligned INT32 plan [M, 9, 4]");
}

void check_pages(const at::Tensor& k, const at::Tensor& v) {
  TORCH_CHECK(k.sizes() == v.sizes(), "Mismatched KV page shapes");
  for (const auto* page : {&k, &v}) {
    TORCH_CHECK(page->scalar_type() == at::kFloat8_e4m3fn && page->dim() == 4 &&
                    page->size(1) == 64 && page->size(2) == 1 && page->size(3) == kHeadDim &&
                    page->stride(0) == kPageBytes && page->stride(1) == kHeadDim &&
                    page->stride(3) == 1,
                "Expected interleaved FP8 KV pages [pages, 64, 1, 192]");
  }
}
}  // namespace

void swa_window_ranges(const at::Tensor& cu, const at::Tensor& lens,
                       const at::Tensor& table, const at::Tensor& plan) {
  const auto rows = plan.size(0);
  check_plan(rows, cu, lens, table, plan);
  check_device(cu, {&lens, &table, &plan});
  constexpr int kThreads = 128;
  const int blocks = (rows * kSplits + kThreads - 1) / kThreads;
  swa_window_ranges_kernel<<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      rows, cu.numel() - 1, cu.data_ptr<int>(), lens.data_ptr<int>(), table.data_ptr<int>(),
      table.stride(0), static_cast<WindowRange*>(plan.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_attention_gate_quant(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& cu,
    const at::Tensor& lens, const at::Tensor& table, const at::Tensor& gate,
    const at::Tensor& out, const at::Tensor& scales, const at::Tensor& plan, double scale) {
  const auto rows = q.size(0);
  check_plan(rows, cu, lens, table, plan);
  check_pages(k, v);
  TORCH_CHECK(q.sizes() == at::IntArrayRef({rows, kHeads, kHeadDim}) &&
                  q.is_contiguous() && q.scalar_type() == at::kFloat8_e4m3fn &&
                  gate.dim() == 2 && gate.size(0) >= rows && gate.size(1) == kHeads &&
                  gate.scalar_type() == at::kBFloat16 && gate.stride(1) == 1 &&
                  gate.stride(0) <= INT_MAX / rows,
              "Expected FP8 q [M, 16, 192] and BF16 gate [M, 16]");
  TORCH_CHECK(out.scalar_type() == at::kChar && out.is_contiguous() && out.numel() >= rows * kRowSize &&
                  scales.scalar_type() == at::kFloat && scales.is_contiguous() && scales.numel() >= rows,
              "Expected INT8 output and one FP32 scale per row");
  check_device(q, {&k, &v, &cu, &lens, &table, &gate, &out, &scales, &plan});
  const float log2_scale = static_cast<float>(scale * 1.4426950408889634);
  swa_attention_gate_quant_kernel<<<rows, kBlockSize, 0, at::cuda::getCurrentCUDAStream()>>>(
      static_cast<const u8*>(q.data_ptr()), static_cast<const u8*>(k.data_ptr()),
      static_cast<const u8*>(v.data_ptr()), cu.data_ptr<int>(), lens.data_ptr<int>(),
      table.data_ptr<int>(), static_cast<const short*>(gate.data_ptr()), out.data_ptr<int8_t>(),
      scales.data_ptr<float>(), cu.numel() - 1, log2_scale, q.stride(0), table.stride(0),
      gate.stride(0), static_cast<const WindowRange*>(plan.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_qk_norm_rope_cache(
    const at::Tensor& qkv, const at::Tensor& pos, const at::Tensor& qw, const at::Tensor& kw,
    const at::Tensor& cos_sin, float eps, const at::Tensor& slots,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v) {
  const auto rows = qkv.size(0);
  check_pages(k, v);
  TORCH_CHECK(rows > 0 && rows < 1024 && qkv.dim() == 2 && qkv.size(1) >= kRowSize + 2 * kHeadDim &&
                  qkv.scalar_type() == at::kBFloat16 && qkv.stride(1) == 1 &&
                  qkv.stride(0) <= INT_MAX / rows,
              "Expected BF16 qkv [M, N] with 0 < M < 1024 and N >= 3456");
  TORCH_CHECK(pos.scalar_type() == at::kLong && pos.numel() >= rows &&
                  slots.scalar_type() == at::kLong && slots.dim() == 1 && slots.numel() <= INT_MAX &&
                  cos_sin.scalar_type() == at::kBFloat16 && cos_sin.dim() == 2 &&
                  cos_sin.size(1) == kHeadDim,
              "Expected INT64 positions and slots and BF16 rotary cache [positions, 192]");
  TORCH_CHECK(qw.scalar_type() == at::kFloat && kw.scalar_type() == at::kFloat &&
                  qw.numel() == kHeadDim && kw.numel() == kHeadDim && eps == 1e-5f &&
                  q.scalar_type() == at::kFloat8_e4m3fn && q.numel() == rows * kRowSize,
              "Invalid QK normalization weights, epsilon or FP8 output");
  for (const auto* tensor : {&pos, &qw, &kw, &cos_sin, &slots, &q}) {
    TORCH_CHECK(tensor->is_contiguous(), "Expected contiguous rotary cache inputs and query output");
  }
  check_device(qkv, {&pos, &qw, &kw, &cos_sin, &slots, &q, &k, &v});
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  swa_qk_norm_rope_cache_kernel<<<rows * kBlocksPerToken, kWaveSize, 0, stream>>>(
      rows, slots.numel(), qkv.stride(0), static_cast<const short*>(qkv.data_ptr()),
      pos.data_ptr<long>(), qw.data_ptr<float>(), kw.data_ptr<float>(),
      static_cast<const short*>(cos_sin.data_ptr()), eps, slots.data_ptr<long>(),
      static_cast<u8*>(q.data_ptr()), static_cast<u8*>(k.data_ptr()), static_cast<u8*>(v.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace lightop::attention
#endif
