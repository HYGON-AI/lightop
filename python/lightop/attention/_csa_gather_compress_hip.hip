// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Fused 4-token gather + softmax pooling + RMSNorm + direct FP8 E4M3FN store
// HIP kernels for gfx938 (compress_ratio = 2, D in {128, 512}).
//
// Eliminates the intermediate [num_blocks * 4, 4 * D] gather tensor and reads
// only the active half (2 * D) of each token (half = 0 for tokens 0..1,
// half = D for tokens 2..3), cutting HBM traffic by 5x.
//   - D = 512: writes flat FP8 E4M3FN rows [cache_rows, 512]
//   - D = 128: applies orthonormal D=128 Walsh-Hadamard transform and writes
//     paged FP8 E4M3FN keys + FP32 row scales [num_pages, page_size * 132]

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using U8_8 = uint8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float a) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(a));
  return static_cast<uint16_t>(v & 0xffffu);
}

__device__ __forceinline__ B2 pack_bf16(float a, float b) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
  return __builtin_bit_cast(B2, v);
}

template <int Op>
__device__ __forceinline__ float dpp_b32(float v) {
  return __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(v), Op, 15, 15, true));
}

__device__ __forceinline__ float swizzle_xor4(float v) {
  return __uint_as_float(
      __builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x101f));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn_sat(float x) {
  const uint32_t u = __float_as_uint(x);
  const uint32_t sign = (u >> 24) & 0x80u;
  const uint32_t mag = u & 0x7fffffffu;
  const uint32_t lsb_norm = (mag >> 20) & 1u;
  const uint32_t norm_code =
      ((mag - 0x3c000000u) + 0x7ffffu + lsb_norm) >> 20;
  const float sub_rounded = __uint_as_float(mag) + 16384.0f;
  const uint32_t sub_code = __float_as_uint(sub_rounded) - 0x46800000u;
  uint32_t code = (mag < 0x3c800000u) ? sub_code : norm_code;
  code = (code > 0x7eu) ? 0x7eu : code;
  code = (mag > 0x7f800000u) ? 0x7fu : code;
  return static_cast<uint8_t>(sign | code);
}

__device__ __forceinline__ int64_t read_idx(const void *ptr, int is_i64,
                                            int64_t i) {
  return is_i64 ? static_cast<const int64_t *>(ptr)[i]
                : static_cast<int64_t>(static_cast<const int32_t *>(ptr)[i]);
}

// =========================================================================
// D = 512: 1 wave64 per block, 4 blocks per 256-thread workgroup
// =========================================================================
template <bool WeightBF16>
__global__ __launch_bounds__(256) void csa_gather_compress_d512_fp8_kernel(
    const void *__restrict__ block_last_pos,
    const void *__restrict__ block_batch_rows,
    const void *__restrict__ pos_starts,
    const void *__restrict__ input_starts,
    const void *__restrict__ req_slots,
    const uint16_t *__restrict__ inputs,
    const uint16_t *__restrict__ ring,
    const float *__restrict__ ape,
    const void *__restrict__ weight,
    uint8_t *__restrict__ out_fp8,
    const void *__restrict__ dest_rows,
    int num_blocks,
    int nseq,
    int ninput,
    int nslot,
    int64_t cache_rows,
    int64_t r0,
    int64_t r1,
    float eps,
    int i64_mask) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + wave;
  if (blk >= num_blocks) return;

  const int64_t dest = read_idx(dest_rows, (i64_mask >> 5) & 1, blk);
  if (dest < 0 || dest >= cache_rows) return;
  int64_t batch = read_idx(block_batch_rows, (i64_mask >> 1) & 1, blk);
  if (batch < 0) batch += nseq;
  if (batch < 0 || batch >= nseq) return;
  const int64_t blast = read_idx(block_last_pos, (i64_mask >> 0) & 1, blk);
  const int64_t start = read_idx(pos_starts, (i64_mask >> 2) & 1, batch);
  const int64_t istart = read_idx(input_starts, (i64_mask >> 3) & 1, batch);
  int64_t slot = read_idx(req_slots, (i64_mask >> 4) & 1, batch);
  if (slot < 0) slot = 0;
  if (slot > nslot) slot = nslot;

  B8 rv[4], rs[4];
  bool vld[4];
  const int col0 = lane * 8;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int64_t pos = blast - (3 - t);
    vld[t] = (pos >= 0);
    const int64_t safe = pos < 0 ? 0 : pos;
    const bool use_in = (safe >= start);
    const int half = (t < 2) ? 0 : 512;
    const uint16_t *base_ptr;
    if (use_in) {
      int64_t irow = istart + safe - start;
      if (irow < 0) irow = 0;
      if (irow >= ninput) irow = ninput - 1;
      base_ptr = inputs + irow * 2048 + half + col0;
    } else {
      int64_t rrow = slot * 3 + (safe % 3);
      const int64_t max_rrow = static_cast<int64_t>(nslot) * 3 - 1;
      if (rrow > max_rrow) rrow = max_rrow;
      base_ptr = ring + (rrow / 3) * r0 + (rrow % 3) * r1 + half + col0;
    }
    rv[t] = *reinterpret_cast<const B8 *>(base_ptr);
    rs[t] = *reinterpret_cast<const B8 *>(base_ptr + 1024);
  }

  float pooled[8];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c = col0 + j;
    const float s0 =
        vld[0] ? (bf16_to_f32(rs[0][j]) + ape[0 * 512 + c]) : -INFINITY;
    const float s1 =
        vld[1] ? (bf16_to_f32(rs[1][j]) + ape[1 * 512 + c]) : -INFINITY;
    const float s2 =
        vld[2] ? (bf16_to_f32(rs[2][j]) + ape[2 * 512 + c]) : -INFINITY;
    const float s3 =
        vld[3] ? (bf16_to_f32(rs[3][j]) + ape[3 * 512 + c]) : -INFINITY;
    const float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float e2 = expf(s2 - mx);
    const float e3 = expf(s3 - mx);
    const float sum_e = e0 + e1 + e2 + e3;
    // Multiply by 0.0f when invalid to preserve NaN/Inf and -0.0 semantics.
    const float v0 = bf16_to_f32(rv[0][j]) * (vld[0] ? 1.0f : 0.0f);
    const float v1 = bf16_to_f32(rv[1][j]) * (vld[1] ? 1.0f : 0.0f);
    const float v2 = bf16_to_f32(rv[2][j]) * (vld[2] ? 1.0f : 0.0f);
    const float v3 = bf16_to_f32(rv[3][j]) * (vld[3] ? 1.0f : 0.0f);
    float p = v0 * (e0 / sum_e) + v1 * (e1 / sum_e) + v2 * (e2 / sum_e) +
              v3 * (e3 / sum_e);
    p = bf16_to_f32(f32_to_bf16_bits(p));
    pooled[j] = p;
    sq += p * p;
  }

  sq += dpp_b32<0xb1>(sq);
  sq += dpp_b32<0x4e>(sq);
  sq += dpp_b32<0x124>(sq);
  sq += dpp_b32<0x128>(sq);
  sq += __shfl_xor(sq, 16, 64);
  sq += __shfl_xor(sq, 32, 64);
  const float rstd = rsqrtf(sq * (1.0f / 512.0f) + eps);

  U8_8 q;
  if constexpr (WeightBF16) {
    const B8 wb = reinterpret_cast<const B8 *>(weight)[lane];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float n = pooled[j] * rstd * bf16_to_f32(wb[j]);
      q[j] = f32_to_fp8_e4m3fn_sat(bf16_to_f32(f32_to_bf16_bits(n)));
    }
  } else {
    const float *wf = static_cast<const float *>(weight) + col0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float n = pooled[j] * rstd * wf[j];
      q[j] = f32_to_fp8_e4m3fn_sat(bf16_to_f32(f32_to_bf16_bits(n)));
    }
  }
  reinterpret_cast<U8_8 *>(out_fp8 + dest * 512)[lane] = q;
}

// =========================================================================
// D = 128: 16 lanes per block, 16 blocks per 256-thread workgroup
// =========================================================================
template <bool WeightBF16>
__global__ __launch_bounds__(256) void csa_gather_compress_d128_fp8_kernel(
    const void *__restrict__ block_last_pos,
    const void *__restrict__ block_batch_rows,
    const void *__restrict__ pos_starts,
    const void *__restrict__ input_starts,
    const void *__restrict__ req_slots,
    const uint16_t *__restrict__ inputs,
    const uint16_t *__restrict__ ring,
    const float *__restrict__ ape,
    const void *__restrict__ weight,
    uint8_t *__restrict__ out_pages_u8,
    const void *__restrict__ dest_rows,
    int num_blocks,
    int nseq,
    int ninput,
    int nslot,
    int64_t cache_rows,
    int64_t r0,
    int64_t r1,
    int page_size,
    float eps,
    int i64_mask) {
  const int lane16 = threadIdx.x & 15;
  const int blk_in_wg = threadIdx.x >> 4;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 16 + blk_in_wg;
  if (blk >= num_blocks) return;

  const int64_t dest = read_idx(dest_rows, (i64_mask >> 5) & 1, blk);
  if (dest < 0 || dest >= cache_rows) return;
  int64_t batch = read_idx(block_batch_rows, (i64_mask >> 1) & 1, blk);
  if (batch < 0) batch += nseq;
  if (batch < 0 || batch >= nseq) return;
  const int64_t blast = read_idx(block_last_pos, (i64_mask >> 0) & 1, blk);
  const int64_t start = read_idx(pos_starts, (i64_mask >> 2) & 1, batch);
  const int64_t istart = read_idx(input_starts, (i64_mask >> 3) & 1, batch);
  int64_t slot = read_idx(req_slots, (i64_mask >> 4) & 1, batch);
  if (slot < 0) slot = 0;
  if (slot > nslot) slot = nslot;

  B8 rv[4], rs[4];
  bool vld[4];
  const int col0 = lane16 * 8;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int64_t pos = blast - (3 - t);
    vld[t] = (pos >= 0);
    const int64_t safe = pos < 0 ? 0 : pos;
    const bool use_in = (safe >= start);
    const int half = (t < 2) ? 0 : 128;
    const uint16_t *base_ptr;
    if (use_in) {
      int64_t irow = istart + safe - start;
      if (irow < 0) irow = 0;
      if (irow >= ninput) irow = ninput - 1;
      base_ptr = inputs + irow * 512 + half + col0;
    } else {
      int64_t rrow = slot * 3 + (safe % 3);
      const int64_t max_rrow = static_cast<int64_t>(nslot) * 3 - 1;
      if (rrow > max_rrow) rrow = max_rrow;
      base_ptr = ring + (rrow / 3) * r0 + (rrow % 3) * r1 + half + col0;
    }
    rv[t] = *reinterpret_cast<const B8 *>(base_ptr);
    rs[t] = *reinterpret_cast<const B8 *>(base_ptr + 256);
  }

  float v[8];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c = col0 + j;
    const float s0 =
        vld[0] ? (bf16_to_f32(rs[0][j]) + ape[0 * 128 + c]) : -INFINITY;
    const float s1 =
        vld[1] ? (bf16_to_f32(rs[1][j]) + ape[1 * 128 + c]) : -INFINITY;
    const float s2 =
        vld[2] ? (bf16_to_f32(rs[2][j]) + ape[2 * 128 + c]) : -INFINITY;
    const float s3 =
        vld[3] ? (bf16_to_f32(rs[3][j]) + ape[3 * 128 + c]) : -INFINITY;
    const float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float e2 = expf(s2 - mx);
    const float e3 = expf(s3 - mx);
    const float sum_e = e0 + e1 + e2 + e3;
    const float v0 = bf16_to_f32(rv[0][j]) * (vld[0] ? 1.0f : 0.0f);
    const float v1 = bf16_to_f32(rv[1][j]) * (vld[1] ? 1.0f : 0.0f);
    const float v2 = bf16_to_f32(rv[2][j]) * (vld[2] ? 1.0f : 0.0f);
    const float v3 = bf16_to_f32(rv[3][j]) * (vld[3] ? 1.0f : 0.0f);
    float p = v0 * (e0 / sum_e) + v1 * (e1 / sum_e) + v2 * (e2 / sum_e) +
              v3 * (e3 / sum_e);
    p = bf16_to_f32(f32_to_bf16_bits(p));
    v[j] = p;
    sq += p * p;
  }

  sq += dpp_b32<0xb1>(sq);
  sq += dpp_b32<0x4e>(sq);
  sq += dpp_b32<0x124>(sq);
  sq += dpp_b32<0x128>(sq);
  const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

  if constexpr (WeightBF16) {
    const B8 wb = reinterpret_cast<const B8 *>(weight)[lane16];
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 p = pack_bf16(v[j] * rstd * bf16_to_f32(wb[j]),
                             v[j + 1] * rstd * bf16_to_f32(wb[j + 1]));
      v[j] = bf16_to_f32(p[0]);
      v[j + 1] = bf16_to_f32(p[1]);
    }
  } else {
    const float *wf = static_cast<const float *>(weight) + col0;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 p = pack_bf16(v[j] * rstd * wf[j], v[j + 1] * rstd * wf[j + 1]);
      v[j] = bf16_to_f32(p[0]);
      v[j + 1] = bf16_to_f32(p[1]);
    }
  }

  // 7-stage D=128 Walsh-Hadamard across 16 lanes (8 elems/lane)
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const float a = v[i] + v[i + 1];
    const float b = v[i] - v[i + 1];
    v[i] = a;
    v[i + 1] = b;
  }
#pragma unroll
  for (int i = 0; i < 8; i += 4) {
    const float a0 = v[i] + v[i + 2], b0 = v[i] - v[i + 2];
    const float a1 = v[i + 1] + v[i + 3], b1 = v[i + 1] - v[i + 3];
    v[i] = a0;
    v[i + 2] = b0;
    v[i + 1] = a1;
    v[i + 3] = b1;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = v[i] + v[i + 4];
    const float b = v[i] - v[i + 4];
    v[i] = a;
    v[i + 4] = b;
  }
  {
    const bool lo = (lane16 & 1) == 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = dpp_b32<0xb1>(v[i]);
      v[i] = lo ? (v[i] + o) : (o - v[i]);
    }
  }
  {
    const bool lo = (lane16 & 2) == 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = dpp_b32<0x4e>(v[i]);
      v[i] = lo ? (v[i] + o) : (o - v[i]);
    }
  }
  {
    const bool lo = (lane16 & 4) == 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = swizzle_xor4(v[i]);
      v[i] = lo ? (v[i] + o) : (o - v[i]);
    }
  }
  {
    const bool lo = (lane16 & 8) == 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = dpp_b32<0x128>(v[i]);
      v[i] = lo ? (v[i] + o) : (o - v[i]);
    }
  }

  constexpr float kInvSqrt128 = 0.08838834764831845f;
  float mx = 0.0f;
  int local_nan = 0;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const B2 p = pack_bf16(v[i] * kInvSqrt128, v[i + 1] * kInvSqrt128);
    v[i] = bf16_to_f32(p[0]);
    v[i + 1] = bf16_to_f32(p[1]);
    local_nan |=
        ((p[0] & 0x7fffu) > 0x7f80u || (p[1] & 0x7fffu) > 0x7f80u) ? 1 : 0;
    mx = fmaxf(mx, fmaxf(fabsf(v[i]), fabsf(v[i + 1])));
  }
  mx = fmaxf(mx, dpp_b32<0xb1>(mx));
  mx = fmaxf(mx, dpp_b32<0x4e>(mx));
  mx = fmaxf(mx, dpp_b32<0x124>(mx));
  mx = fmaxf(mx, dpp_b32<0x128>(mx));
  int has_nan = local_nan;
  has_nan |= __builtin_amdgcn_mov_dpp(has_nan, 0xb1, 15, 15, true);
  has_nan |= __builtin_amdgcn_mov_dpp(has_nan, 0x4e, 15, 15, true);
  has_nan |= __builtin_amdgcn_mov_dpp(has_nan, 0x124, 15, 15, true);
  has_nan |= __builtin_amdgcn_mov_dpp(has_nan, 0x128, 15, 15, true);
  mx = fmaxf(mx, 1.0e-4f);
  if (has_nan) mx = __uint_as_float(0x7fc00000u);

  const float scale = mx / 448.0f;
  const float inv_s = 1.0f / scale;
  U8_8 q;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q[i] = f32_to_fp8_e4m3fn_sat(v[i] * inv_s);
  }

  const int64_t page = dest / page_size;
  const int64_t pslot = dest % page_size;
  uint8_t *key_dst =
      out_pages_u8 + page * (static_cast<int64_t>(132) * page_size) +
      pslot * 128;
  reinterpret_cast<U8_8 *>(key_dst)[lane16] = q;
  if (lane16 == 0) {
    float *sc_dst = reinterpret_cast<float *>(out_pages_u8) +
                    page * (static_cast<int64_t>(33) * page_size) +
                    static_cast<int64_t>(page_size) * 32 + pslot;
    *sc_dst = scale;
  }
}

}  // namespace

extern "C" int launch_csa_gather_compress_fp8(
    const void *block_last_pos,
    const void *block_batch_rows,
    const void *pos_starts,
    const void *input_starts,
    const void *req_slots,
    const void *inputs,
    const void *ring,
    const void *ape,
    const void *weight,
    void *cache,
    const void *dest_rows,
    int num_blocks,
    int head_dim,
    int nseq,
    int ninput,
    int nslot,
    int64_t cache_rows,
    int64_t r0,
    int64_t r1,
    int page_size,
    float eps,
    int weight_is_bf16,
    int i64_mask,
    hipStream_t stream) {
  if (num_blocks <= 0) return 0;
  if (cache_rows <= 0 || nseq <= 0 || ninput <= 0 || nslot <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (head_dim == 512) {
    const unsigned blocks =
        static_cast<unsigned>((static_cast<int64_t>(num_blocks) + 3) / 4);
    if (weight_is_bf16) {
      csa_gather_compress_d512_fp8_kernel<true><<<blocks, 256, 0, stream>>>(
          block_last_pos, block_batch_rows, pos_starts, input_starts, req_slots,
          static_cast<const uint16_t *>(inputs),
          static_cast<const uint16_t *>(ring), static_cast<const float *>(ape),
          weight, static_cast<uint8_t *>(cache), dest_rows, num_blocks, nseq,
          ninput, nslot, cache_rows, r0, r1, eps, i64_mask);
    } else {
      csa_gather_compress_d512_fp8_kernel<false><<<blocks, 256, 0, stream>>>(
          block_last_pos, block_batch_rows, pos_starts, input_starts, req_slots,
          static_cast<const uint16_t *>(inputs),
          static_cast<const uint16_t *>(ring), static_cast<const float *>(ape),
          weight, static_cast<uint8_t *>(cache), dest_rows, num_blocks, nseq,
          ninput, nslot, cache_rows, r0, r1, eps, i64_mask);
    }
    return static_cast<int>(hipGetLastError());
  }
  if (head_dim == 128) {
    if (page_size != 32 && page_size != 64) {
      return static_cast<int>(hipErrorInvalidValue);
    }
    const unsigned blocks =
        static_cast<unsigned>((static_cast<int64_t>(num_blocks) + 15) / 16);
    if (weight_is_bf16) {
      csa_gather_compress_d128_fp8_kernel<true><<<blocks, 256, 0, stream>>>(
          block_last_pos, block_batch_rows, pos_starts, input_starts, req_slots,
          static_cast<const uint16_t *>(inputs),
          static_cast<const uint16_t *>(ring), static_cast<const float *>(ape),
          weight, static_cast<uint8_t *>(cache), dest_rows, num_blocks, nseq,
          ninput, nslot, cache_rows, r0, r1, page_size, eps, i64_mask);
    } else {
      csa_gather_compress_d128_fp8_kernel<false><<<blocks, 256, 0, stream>>>(
          block_last_pos, block_batch_rows, pos_starts, input_starts, req_slots,
          static_cast<const uint16_t *>(inputs),
          static_cast<const uint16_t *>(ring), static_cast<const float *>(ape),
          weight, static_cast<uint8_t *>(cache), dest_rows, num_blocks, nseq,
          ninput, nslot, cache_rows, r0, r1, page_size, eps, i64_mask);
    }
    return static_cast<int>(hipGetLastError());
  }
  return static_cast<int>(hipErrorInvalidValue);
}
