// SPDX-License-Identifier: Apache-2.0
// Bit-exact FP32 sigmoid + bias + stable TopK (K=8, E=576) + optional renormalize for gfx938.
#include <cmath>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr int E = 576;
constexpr int K = 8;
constexpr int ItemsPerLane = E / 64;  // 9
constexpr int RowsPerBlock = 4;

__device__ __forceinline__ float exact_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float load_as_f32(const void *ptr, int64_t idx, int dtype_code) {
  if (dtype_code == 0) {
    const uint16_t v = static_cast<const uint16_t *>(ptr)[idx];
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
  }
  if (dtype_code == 1) {
    return __half2float(static_cast<const __half *>(ptr)[idx]);
  }
  return static_cast<const float *>(ptr)[idx];
}

__device__ __forceinline__ uint64_t encode_topk_key(float c, int col) {
  uint32_t ordered;
  if (isnan(c)) {
    ordered = 0xFFFFFFFFu;
  } else {
    const float norm = (c == 0.0f) ? 0.0f : c;
    const uint32_t bits = __float_as_uint(norm);
    ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  }
  return (static_cast<uint64_t>(ordered) << 32) |
         static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(col));
}

__device__ __forceinline__ uint64_t wave64_max_u64(uint64_t v) {
#pragma unroll
  for (int step = 32; step >= 1; step >>= 1) {
    const uint32_t hi = static_cast<uint32_t>(v >> 32);
    const uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFu);
    const uint32_t ohi = __shfl_xor(hi, step, 64);
    const uint32_t olo = __shfl_xor(lo, step, 64);
    const uint64_t other = (static_cast<uint64_t>(ohi) << 32) | olo;
    if (other > v) {
      v = other;
    }
  }
  return v;
}

template <int DtypeCode, bool Renormalize>
__global__ __launch_bounds__(RowsPerBlock * 64) void stable_sigmoid_topk_576_8_kernel(
    const void *__restrict__ logits,
    const float *__restrict__ bias,
    float *__restrict__ out_weights,
    int32_t *__restrict__ out_ids,
    int rows) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * RowsPerBlock + wave;
  if (row >= rows) {
    return;
  }

  float scores[ItemsPerLane];
  uint64_t keys[ItemsPerLane];
  const int64_t base = row * E;

#pragma unroll
  for (int i = 0; i < ItemsPerLane; ++i) {
    const int col = lane + i * 64;
    const float v = load_as_f32(logits, base + col, DtypeCode);
    const float s = exact_sigmoid(v);
    const float c = s + bias[col];
    scores[i] = s;
    keys[i] = encode_topk_key(c, col);
  }

  float sel_w[K];
  int32_t sel_ids[K];

#pragma unroll
  for (int sel = 0; sel < K; ++sel) {
    uint64_t best_k = keys[0];
#pragma unroll
    for (int i = 1; i < ItemsPerLane; ++i) {
      if (keys[i] > best_k) {
        best_k = keys[i];
      }
    }
    const uint64_t win_k = wave64_max_u64(best_k);
    const int win_col =
        static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(win_k & 0xFFFFFFFFu));
    const int win_lane = win_col & 63;
    const int win_i = win_col >> 6;

    float my_s = 0.0f;
    if (lane == win_lane) {
      my_s = scores[win_i];
      keys[win_i] = 0ULL;
    }
    const float win_s = __shfl(my_s, win_lane, 64);
    if (lane == 0) {
      sel_ids[sel] = win_col;
      sel_w[sel] = win_s;
    }
  }

  if (lane == 0) {
    if constexpr (Renormalize) {
      float sum = 0.0f;
#pragma unroll
      for (int sel = 0; sel < K; ++sel) {
        sum += sel_w[sel];
      }
      const float denom = sum + 1.0e-20f;
#pragma unroll
      for (int sel = 0; sel < K; ++sel) {
        sel_w[sel] = sel_w[sel] / denom;
      }
    }
    const int64_t out_base = row * K;
#pragma unroll
    for (int sel = 0; sel < K; ++sel) {
      out_ids[out_base + sel] = sel_ids[sel];
      out_weights[out_base + sel] = sel_w[sel];
    }
  }
}

}  // namespace

extern "C" int launch_stable_sigmoid_topk(
    const void *logits,
    const float *bias,
    float *out_weights,
    int32_t *out_ids,
    int rows,
    int dtype_code,
    int renormalize,
    hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  const int blocks = (rows + RowsPerBlock - 1) / RowsPerBlock;
  const int threads = RowsPerBlock * 64;
  if (dtype_code == 0) {
    if (renormalize) {
      stable_sigmoid_topk_576_8_kernel<0, true><<<blocks, threads, 0, stream>>>(
          logits, bias, out_weights, out_ids, rows);
    } else {
      stable_sigmoid_topk_576_8_kernel<0, false><<<blocks, threads, 0, stream>>>(
          logits, bias, out_weights, out_ids, rows);
    }
  } else if (dtype_code == 1) {
    if (renormalize) {
      stable_sigmoid_topk_576_8_kernel<1, true><<<blocks, threads, 0, stream>>>(
          logits, bias, out_weights, out_ids, rows);
    } else {
      stable_sigmoid_topk_576_8_kernel<1, false><<<blocks, threads, 0, stream>>>(
          logits, bias, out_weights, out_ids, rows);
    }
  } else if (dtype_code == 2) {
    if (renormalize) {
      stable_sigmoid_topk_576_8_kernel<2, true><<<blocks, threads, 0, stream>>>(
          logits, bias, out_weights, out_ids, rows);
    } else {
      stable_sigmoid_topk_576_8_kernel<2, false><<<blocks, threads, 0, stream>>>(
          logits, bias, out_weights, out_ids, rows);
    }
  } else {
    return -1;
  }
  return static_cast<int>(hipGetLastError());
}
