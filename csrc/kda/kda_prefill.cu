// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// High-Performance 2-Stage KDA Chunked Prefill for Hygon gfx938 (64-CU & 72-CU) / gfx946:
//
// Stage 1 (K1 — 256-Thread / 4-Wave Zero-Spill Multi-CTA Engine, 14.08 KB LDS, 0 Spill):
//   - F1 (!has_conv) & F2 (has_conv) share one unified 256t / 14.08 KB LDS engine:
//     * 4 rows x 2 cols/thread: in-register 4-row scan (only 6 ds_bpermute/kb), single Q/K read,
//       0-LDS / 0-barrier sliding-window 4-tap Conv1D for F2 (Q, K, V).
//     * Fused tau + facd single-barrier Phase A (8 barriers total, -4 vs v6) + anti-LICM zero-spill fencing.
//     * Hierarchical FP32 4x4 block inverse + block MMAC forward substitution -> 64x64 M_mat.
//     * L2-hot Kbt_T -> W_perm + wave-private 0-barrier U_0 -> unified 71,168 B lane-prepacked A1 workspace.
//
// Stage 2 (K2 Direct & Unified Row-Split Fused K2-CP — Zero-Spill Anti-LICM Software-Pipelined):
//   - Direct recurrence (BV in {64, 128}, Occ=2, 0 spill) with register-prefetched LDS staging.
//   - Unified Row-Split Fused kda_cp_hr_reduce_kernel (half=0/1 L2 sharing, waves 0..3 H, waves 4..7 packed BF16 R).
//   - Zero-LDS / Zero-Barrier 1-Wave kda_cp_seg_scan_kernel (64t, BV=16, pre-packed 32 KB BF16 seg_R, Occ=3).
//   - 256-thread Parallel Zero-Sync GPU Planner (63-way parallel CP candidate evaluation, CUDA-Graph safe).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "kda_kernels.h"

namespace lightop {
namespace kda {

struct KdaChunkTask {
  int seq_id;
  int slot;
  int64_t seq_bos;
  int64_t chunk_t0;
  int chunk_len;
  int chunk_idx_in_seq;
};

struct KdaSegmentDesc {
  int seq_id;
  int slot;
  int64_t seq_bos;
  int64_t seg_bos;
  int chunk_base;
  int seg_chunks;
  int last_chunk_len;
  int seg_idx_in_seq;
  int num_segs_in_seq;
  int global_seg_base;
};

struct alignas(64) KdaDevicePlan {
  int total_chunks;
  int use_cp;
  int bv;
  int num_segs;
  int num_fsegs;
  int num_rsegs;
  int num_mseqs;
  int max_chunks_seq;
  int chosen_seg_c;
  int use_fused;
  int effective_cus;
};

// Unified lane-prepacked A1 chunk workspace per (global_chunk, head): 71,168 B (69.5 KB)
struct KdaChunkWs {
  static constexpr size_t kOffW          = 0;      // [4_I][8_kt][64_lane] B4s = 16,384 B
  static constexpr size_t kOffQ          = 16384;  // [4_I][8_kt][64_lane] B4s = 16,384 B
  static constexpr size_t kOffKtail      = 32768;  // [8_kt][4_J][64_lane] B4s = 16,384 B
  static constexpr size_t kOffAqk        = 49152;  // [10_blk][64_lane]    B4s =  5,120 B
  static constexpr size_t kOffDlast      = 54272;  // [128] float              =    512 B
  static constexpr size_t kOffU0         = 54784;  // [8_vt][4_I][64_lane] B4s = 16,384 B
  static constexpr size_t kBytesPerChunk = 71168;

  __device__ __forceinline__ static B4s* w_ptr(uint8_t* base) { return reinterpret_cast<B4s*>(base + kOffW); }
  __device__ __forceinline__ static B4s* q_ptr(uint8_t* base) { return reinterpret_cast<B4s*>(base + kOffQ); }
  __device__ __forceinline__ static B4s* ktail_ptr(uint8_t* base) { return reinterpret_cast<B4s*>(base + kOffKtail); }
  __device__ __forceinline__ static B4s* aqk_ptr(uint8_t* base) { return reinterpret_cast<B4s*>(base + kOffAqk); }
  __device__ __forceinline__ static float* dlast_ptr(uint8_t* base) { return reinterpret_cast<float*>(base + kOffDlast); }
  __device__ __forceinline__ static B4s* u0_ptr(uint8_t* base) { return reinterpret_cast<B4s*>(base + kOffU0); }

  __device__ __forceinline__ static const B4s* w_cptr(const uint8_t* base) { return reinterpret_cast<const B4s*>(base + kOffW); }
  __device__ __forceinline__ static const B4s* q_cptr(const uint8_t* base) { return reinterpret_cast<const B4s*>(base + kOffQ); }
  __device__ __forceinline__ static const B4s* ktail_cptr(const uint8_t* base) { return reinterpret_cast<const B4s*>(base + kOffKtail); }
  __device__ __forceinline__ static const B4s* aqk_cptr(const uint8_t* base) { return reinterpret_cast<const B4s*>(base + kOffAqk); }
  __device__ __forceinline__ static const float* dlast_cptr(const uint8_t* base) { return reinterpret_cast<const float*>(base + kOffDlast); }
  __device__ __forceinline__ static const B4s* u0_cptr(const uint8_t* base) { return reinterpret_cast<const B4s*>(base + kOffU0); }
};

namespace {

// Zero-instruction VGPR-only anti-LICM barrier (touches 0 SGPRs, 0 VCC, 0 EXEC; safe on DTK 26.04)
__device__ __forceinline__ int hide_licm(int x) {
  asm("" : "+v"(x));
  return x;
}

__device__ __forceinline__ void pin_f4(F4& v) {
  float x = v[0];
  asm volatile("" : "+v"(x));
  v[0] = x;
  return;
}

__device__ __forceinline__ void pin_b8(B8& v) {
  uint32_t x = static_cast<uint32_t>(v[0]) | (static_cast<uint32_t>(v[1]) << 16);
  asm volatile("" : "+v"(x));
  v[0] = static_cast<BF>(x & 0xffffu);
  v[1] = static_cast<BF>(x >> 16);
  return;
}

__device__ __forceinline__ int swz32_tile(int r, int kt2) {
  return (kt2 ^ ((r >> 1) & 1)) * 16;
}

__device__ __forceinline__ int swz64_tile(int r, int J) {
  return (J ^ (r & 3)) * 16;
}

__device__ __forceinline__ int tri_blk_id(int I, int J) {
  return (I * (I + 1)) / 2 + J;
}

__device__ __forceinline__ uint32_t lane_shfl_u32(uint32_t x, int src_lane) {
  return static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(src_lane << 2, static_cast<int>(x)));
}

// Branch-free, EXEC-mask-safe in-wave 4x4 BF16 transpose across lg=0..3 (same lr)
__device__ __forceinline__ B4s transpose_4x4_lg_b4s(B4s in_b4, int lr, int lg) {
#if defined(__gfx946__)
  (void)lr;
  (void)lg;
  const U2 u = __builtin_bit_cast(U2, in_b4);
  const uint32_t lo_pair = __builtin_amdgcn_perm(u[1], u[0], 0x05040100u);
  const uint32_t hi_pair = __builtin_amdgcn_perm(u[1], u[0], 0x07060302u);
  const U2 r16 = __builtin_hcu_permlane16_swap_b32(lo_pair, hi_pair, false, false);
  const uint32_t p0 = __builtin_amdgcn_perm(r16[1], r16[0], 0x05040100u);
  const uint32_t p1 = __builtin_amdgcn_perm(r16[1], r16[0], 0x07060302u);
  const U2 r32 = __builtin_hcu_permlane32_swap_b32(p0, p1, false, false);
  return __builtin_bit_cast(B4s, r32);
#else
  const U2 u = __builtin_bit_cast(U2, in_b4);
  const uint32_t a0 = lane_shfl_u32(u[0], lr + 0),  b0 = lane_shfl_u32(u[1], lr + 0);
  const uint32_t a1 = lane_shfl_u32(u[0], lr + 16), b1 = lane_shfl_u32(u[1], lr + 16);
  const uint32_t a2 = lane_shfl_u32(u[0], lr + 32), b2 = lane_shfl_u32(u[1], lr + 32);
  const uint32_t a3 = lane_shfl_u32(u[0], lr + 48), b3 = lane_shfl_u32(u[1], lr + 48);
  const uint32_t w0 = (lg < 2) ? a0 : b0;
  const uint32_t w1 = (lg < 2) ? a1 : b1;
  const uint32_t w2 = (lg < 2) ? a2 : b2;
  const uint32_t w3 = (lg < 2) ? a3 : b3;
  const int shift = (lg & 1) * 16;
  U2 out_u;
  out_u[0] = ((w0 >> shift) & 0xffffu) | (((w1 >> shift) & 0xffffu) << 16);
  out_u[1] = ((w2 >> shift) & 0xffffu) | (((w3 >> shift) & 0xffffu) << 16);
  return __builtin_bit_cast(B4s, out_u);
#endif
}

#if defined(__gfx946__)
__device__ __forceinline__ void scan4_quarters_f32(
    float tot, int lr, int lg, float& excl, float& inc, float& tw) {
  (void)lr;
  const uint32_t ut = __float_as_uint(tot);
  const U2 r16 = __builtin_hcu_permlane16_swap_b32(ut, ut, false, false);
  const float pair_sum = __uint_as_float(r16[0]) + __uint_as_float(r16[1]);
  const uint32_t up = __float_as_uint(pair_sum);
  const U2 r32 = __builtin_hcu_permlane32_swap_b32(up, up, false, false);
  tw = __uint_as_float(r32[0]) + __uint_as_float(r32[1]);
  excl = ((lg & 1) ? __uint_as_float(r16[0]) : 0.f) +
         ((lg >= 2) ? __uint_as_float(r32[0]) : 0.f);
  inc = excl + tot;
  return;
}

__device__ __forceinline__ F4 mmac_16x16x16_nn(
    const BF* __restrict__ A_blk, const BF* __restrict__ B_blk, int r, int g) {
  const B4s av = *reinterpret_cast<const B4s*>(A_blk + r * 16 + g * 4);
  B4 b_raw;
#pragma unroll
  for (int i = 0; i < 4; ++i) b_raw[i] = B_blk[(g * 4 + i) * 16 + r];
  F4 zero = {0.f, 0.f, 0.f, 0.f};
  return mmac_bf16_16x16x16(av, __builtin_bit_cast(B4s, b_raw), zero);
}
#else
__device__ __forceinline__ F4 mmac_16x16x16_nt(
    const BF* __restrict__ A_blk, const BF* __restrict__ B_T_blk, int r, int g,
    F4 acc = {0.f, 0.f, 0.f, 0.f}) {
  const B4s av = *reinterpret_cast<const B4s*>(A_blk + r * 16 + g * 4);
  const B4s bv = *reinterpret_cast<const B4s*>(B_T_blk + r * 16 + g * 4);
  return mmac_bf16_16x16x16(av, bv, acc);
}
#endif

#if defined(__gfx946__)
// Exact FP32 Hierarchical 4x4 Block Inverse (100% FP32 exact, 0 scratch)
__device__ __forceinline__ void invert_16x16_unit_lower_hier_f32(
    const float* __restrict__ L, float* __restrict__ M, BF* __restrict__ M_bf16,
    int lane) {
#pragma unroll
  for (int k = 0; k < 4; ++k) M[k * 64 + lane] = 0.f;
  __builtin_amdgcn_wave_barrier();

  if (lane < 4) {
    const int o = lane * 4;
    const float l10 = L[(o + 1) * 16 + (o + 0)];
    const float l20 = L[(o + 2) * 16 + (o + 0)];
    const float l21 = L[(o + 2) * 16 + (o + 1)];
    const float l30 = L[(o + 3) * 16 + (o + 0)];
    const float l31 = L[(o + 3) * 16 + (o + 1)];
    const float l32 = L[(o + 3) * 16 + (o + 2)];
    const float m10 = -l10;
    const float m21 = -l21;
    const float m32 = -l32;
    const float m20 = -l20 - l21 * m10;
    const float m31 = -l31 - l32 * m21;
    const float m30 = -l30 - l31 * m10 - l32 * m20;
    M[(o + 0) * 16 + (o + 0)] = 1.f;
    M[(o + 1) * 16 + (o + 0)] = m10; M[(o + 1) * 16 + (o + 1)] = 1.f;
    M[(o + 2) * 16 + (o + 0)] = m20; M[(o + 2) * 16 + (o + 1)] = m21; M[(o + 2) * 16 + (o + 2)] = 1.f;
    M[(o + 3) * 16 + (o + 0)] = m30; M[(o + 3) * 16 + (o + 1)] = m31; M[(o + 3) * 16 + (o + 2)] = m32; M[(o + 3) * 16 + (o + 3)] = 1.f;
  }
  __builtin_amdgcn_wave_barrier();

  const int blk = lane >> 4, ii = (lane >> 2) & 3, jj = lane & 3;
  if (blk < 3) {
    const int ra = (blk + 1) * 4, cb = blk * 4;
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float ma = M[(ra + ii) * 16 + (ra + p)];
      t0 = fmaf(ma, L[(ra + p) * 16 + (cb + 0)], t0);
      t1 = fmaf(ma, L[(ra + p) * 16 + (cb + 1)], t1);
      t2 = fmaf(ma, L[(ra + p) * 16 + (cb + 2)], t2);
      t3 = fmaf(ma, L[(ra + p) * 16 + (cb + 3)], t3);
    }
    M[(ra + ii) * 16 + (cb + jj)] = -(
        t0 * M[(cb + 0) * 16 + (cb + jj)] + t1 * M[(cb + 1) * 16 + (cb + jj)] +
        t2 * M[(cb + 2) * 16 + (cb + jj)] + t3 * M[(cb + 3) * 16 + (cb + jj)]);
  }
  __builtin_amdgcn_wave_barrier();

  if (blk < 2) {
    const int ra = (blk + 2) * 4, cb = blk * 4, cm = (blk + 1) * 4;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float ma = M[(ra + ii) * 16 + (ra + p)];
      s0 = fmaf(ma, L[(ra + p) * 16 + (cb + 0)], s0);
      s1 = fmaf(ma, L[(ra + p) * 16 + (cb + 1)], s1);
      s2 = fmaf(ma, L[(ra + p) * 16 + (cb + 2)], s2);
      s3 = fmaf(ma, L[(ra + p) * 16 + (cb + 3)], s3);
      u0 = fmaf(ma, L[(ra + p) * 16 + (cm + 0)], u0);
      u1 = fmaf(ma, L[(ra + p) * 16 + (cm + 1)], u1);
      u2 = fmaf(ma, L[(ra + p) * 16 + (cm + 2)], u2);
      u3 = fmaf(ma, L[(ra + p) * 16 + (cm + 3)], u3);
    }
    M[(ra + ii) * 16 + (cb + jj)] = -(
        s0 * M[(cb + 0) * 16 + (cb + jj)] + s1 * M[(cb + 1) * 16 + (cb + jj)] +
        s2 * M[(cb + 2) * 16 + (cb + jj)] + s3 * M[(cb + 3) * 16 + (cb + jj)] +
        u0 * M[(cm + 0) * 16 + (cb + jj)] + u1 * M[(cm + 1) * 16 + (cb + jj)] +
        u2 * M[(cm + 2) * 16 + (cb + jj)] + u3 * M[(cm + 3) * 16 + (cb + jj)]);
  }
  __builtin_amdgcn_wave_barrier();

  if (blk == 0) {
    const int ra = 12;
    float acc = 0.f;
#pragma unroll
    for (int mid = 0; mid < 3; ++mid) {
      const int cm = mid * 4;
      float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float ma = M[(ra + ii) * 16 + (ra + p)];
        t0 = fmaf(ma, L[(ra + p) * 16 + (cm + 0)], t0);
        t1 = fmaf(ma, L[(ra + p) * 16 + (cm + 1)], t1);
        t2 = fmaf(ma, L[(ra + p) * 16 + (cm + 2)], t2);
        t3 = fmaf(ma, L[(ra + p) * 16 + (cm + 3)], t3);
      }
      acc += t0 * M[(cm + 0) * 16 + jj] + t1 * M[(cm + 1) * 16 + jj] +
             t2 * M[(cm + 2) * 16 + jj] + t3 * M[(cm + 3) * 16 + jj];
    }
    M[(ra + ii) * 16 + jj] = -acc;
  }
  __builtin_amdgcn_wave_barrier();

#pragma unroll
  for (int k = 0; k < 4; ++k) M_bf16[k * 64 + lane] = f32_to_bf_rne(M[k * 64 + lane]);
  return;
}
#else
// Exact 4x4 FP32 diagonal block inverse + Nilpotent TF32-MMAC 16x16 inverse (0 extra LDS, 0 scratch):
//   A = D + L_off, N = D^{-1} L_off (strictly 4x4 block-lower => N^4 === 0),
//   N^2 = N[:,4:12] @ N[4:12,:] (1 TF32 MMAC), N^3 = N^2[:,4:12] @ N[4:12,:] (1 TF32 MMAC),
//   M = (I - N + N^2 - N^3) @ D^{-1} (2 TF32 MMACs).
// Writes row-major M_bf16[row*16+col] and optional col-major M_T_bf16[col*16+row].
__device__ __forceinline__ void invert_16x16_unit_lower_hier_f32(
    float* __restrict__ L, float* __restrict__ M_T, BF* __restrict__ M_bf16,
    BF* __restrict__ M_T_bf16, int lane) {
  const int lg = lane >> 4;
  const int lr = lane & 15;
  const int br = lr >> 2;

#pragma unroll
  for (int k = 0; k < 4; ++k) M_T[k * 64 + lane] = 0.f;
  __builtin_amdgcn_wave_barrier();

  // Step 1: Exact FP32 4x4 diagonal block inverse -> stored transposed M_T[col*16 + row]
  if (lane < 4) {
    const int o = lane * 4;
    const float l10 = L[(o + 1) * 16 + (o + 0)];
    const float l20 = L[(o + 2) * 16 + (o + 0)];
    const float l21 = L[(o + 2) * 16 + (o + 1)];
    const float l30 = L[(o + 3) * 16 + (o + 0)];
    const float l31 = L[(o + 3) * 16 + (o + 1)];
    const float l32 = L[(o + 3) * 16 + (o + 2)];
    const float m10 = -l10;
    const float m21 = -l21;
    const float m32 = -l32;
    const float m20 = -l20 - l21 * m10;
    const float m31 = -l31 - l32 * m21;
    const float m30 = -l30 - l31 * m10 - l32 * m20;
    M_T[(o + 0) * 16 + (o + 0)] = 1.f;
    M_T[(o + 0) * 16 + (o + 1)] = m10; M_T[(o + 1) * 16 + (o + 1)] = 1.f;
    M_T[(o + 0) * 16 + (o + 2)] = m20; M_T[(o + 1) * 16 + (o + 2)] = m21; M_T[(o + 2) * 16 + (o + 2)] = 1.f;
    M_T[(o + 0) * 16 + (o + 3)] = m30; M_T[(o + 1) * 16 + (o + 3)] = m31; M_T[(o + 2) * 16 + (o + 3)] = m32; M_T[(o + 3) * 16 + (o + 3)] = 1.f;
  }
  __builtin_amdgcn_wave_barrier();

  // Step 2: N = D^{-1} @ L_off in registers (n_val[i] = N[lr, i*4+lg], n_val[3] === 0)
  const float d0 = M_T[(br * 4 + 0) * 16 + lr];
  const float d1 = M_T[(br * 4 + 1) * 16 + lr];
  const float d2 = M_T[(br * 4 + 2) * 16 + lr];
  const float d3 = M_T[(br * 4 + 3) * 16 + lr];
  F4 n_val = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (i < br) {
      const int c = i * 4 + lg;
      n_val[i] = fmaf(d3, L[(br * 4 + 3) * 16 + c],
                 fmaf(d2, L[(br * 4 + 2) * 16 + c],
                 fmaf(d1, L[(br * 4 + 1) * 16 + c],
                      d0 * L[(br * 4 + 0) * 16 + c])));
    }
  }
  __builtin_amdgcn_wave_barrier();

  // Step 3: Stage N[:, 4:12] (L[0..127]) and N[4:12, :]^T (L[128..255]) -> N^2 & N^3 in 2 TF32 MMACs!
  L[lr * 8 + lg] = n_val[1];
  L[lr * 8 + 4 + lg] = n_val[2];
  if (lr >= 4 && lr < 12) {
    const int r_off = lr - 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      L[128 + (i * 4 + lg) * 8 + r_off] = n_val[i];
    }
  }
  __builtin_amdgcn_wave_barrier();

  const F2 na = *reinterpret_cast<const F2*>(L + lr * 8 + lg * 2);
  const F2 nb = *reinterpret_cast<const F2*>(L + 128 + lr * 8 + lg * 2);
  const F4 fzero = {0.f, 0.f, 0.f, 0.f};
  const F4 n2 = mmac_tf32_16x16x8(na, nb, fzero);

  __builtin_amdgcn_wave_barrier();
  L[lr * 8 + lg] = n2[1];
  L[lr * 8 + 4 + lg] = n2[2];
  __builtin_amdgcn_wave_barrier();

  const F2 n2a = *reinterpret_cast<const F2*>(L + lr * 8 + lg * 2);
  const F4 n3 = mmac_tf32_16x16x8(n2a, nb, fzero);

  // Step 4: P = I - N + N^2 - N^3 -> stage in L[256] -> M = P @ D^{-1} in 2 TF32 MMACs!
  __builtin_amdgcn_wave_barrier();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = i * 4 + lg;
    const float id = (lr == c) ? 1.f : 0.f;
    L[lr * 16 + c] = (id - n_val[i]) + (n2[i] - n3[i]);
  }
  __builtin_amdgcn_wave_barrier();

  const F2 pa0 = *reinterpret_cast<const F2*>(L + lr * 16 + lg * 2);
  const F2 pa1 = *reinterpret_cast<const F2*>(L + lr * 16 + 8 + lg * 2);
  const F2 db0 = *reinterpret_cast<const F2*>(M_T + lr * 16 + lg * 2);
  const F2 db1 = *reinterpret_cast<const F2*>(M_T + lr * 16 + 8 + lg * 2);
  F4 m_out = mmac_tf32_16x16x8(pa0, db0, fzero);
  m_out = mmac_tf32_16x16x8(pa1, db1, m_out);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = i * 4 + lg;
    const BF v = f32_to_bf_rne(m_out[i]);
    M_bf16[lr * 16 + c] = v;
    if (M_T_bf16 != nullptr) {
      M_T_bf16[c * 16 + lr] = v;
    }
  }
  return;
}
#endif

#if defined(__gfx946__)
// Zero-extra-LDS In-Place Exact FP32 Hierarchical 4x4 Block Inverse (for 64 KB Fused K1+K2!):
// Stores strictly-lower L in D[r*16 + c] (r > c) and strictly-lower M transposed in the
// completely unused upper triangle D[c*16 + r] (c < r), saving 4 KB LDS with 0 extra VGPRs!
__device__ __forceinline__ void invert_16x16_unit_lower_inplace_f32(
    float* __restrict__ D, BF* __restrict__ M_bf16, int lane) {
  auto rdL = [&](int r, int c) -> float { return D[r * 16 + c]; };
  auto rdM = [&](int r, int c) -> float { return (r == c) ? 1.f : ((r > c) ? D[c * 16 + r] : 0.f); };
  auto wrM = [&](int r, int c, float val) { D[c * 16 + r] = val; };

  if (lane < 4) {
    const int o = lane * 4;
    const float l10 = rdL(o + 1, o + 0);
    const float l20 = rdL(o + 2, o + 0);
    const float l21 = rdL(o + 2, o + 1);
    const float l30 = rdL(o + 3, o + 0);
    const float l31 = rdL(o + 3, o + 1);
    const float l32 = rdL(o + 3, o + 2);
    const float m10 = -l10;
    const float m21 = -l21;
    const float m32 = -l32;
    const float m20 = -l20 - l21 * m10;
    const float m31 = -l31 - l32 * m21;
    const float m30 = -l30 - l31 * m10 - l32 * m20;
    wrM(o + 1, o + 0, m10);
    wrM(o + 2, o + 0, m20); wrM(o + 2, o + 1, m21);
    wrM(o + 3, o + 0, m30); wrM(o + 3, o + 1, m31); wrM(o + 3, o + 2, m32);
  }
  __builtin_amdgcn_wave_barrier();

  const int blk = lane >> 4, ii = (lane >> 2) & 3, jj = lane & 3;
  if (blk < 3) {
    const int ra = (blk + 1) * 4, cb = blk * 4;
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float ma = rdM(ra + ii, ra + p);
      t0 = fmaf(ma, rdL(ra + p, cb + 0), t0);
      t1 = fmaf(ma, rdL(ra + p, cb + 1), t1);
      t2 = fmaf(ma, rdL(ra + p, cb + 2), t2);
      t3 = fmaf(ma, rdL(ra + p, cb + 3), t3);
    }
    wrM(ra + ii, cb + jj, -(
        t0 * rdM(cb + 0, cb + jj) + t1 * rdM(cb + 1, cb + jj) +
        t2 * rdM(cb + 2, cb + jj) + t3 * rdM(cb + 3, cb + jj)));
  }
  __builtin_amdgcn_wave_barrier();

  if (blk < 2) {
    const int ra = (blk + 2) * 4, cb = blk * 4, cm = (blk + 1) * 4;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float ma = rdM(ra + ii, ra + p);
      s0 = fmaf(ma, rdL(ra + p, cb + 0), s0);
      s1 = fmaf(ma, rdL(ra + p, cb + 1), s1);
      s2 = fmaf(ma, rdL(ra + p, cb + 2), s2);
      s3 = fmaf(ma, rdL(ra + p, cb + 3), s3);
      u0 = fmaf(ma, rdL(ra + p, cm + 0), u0);
      u1 = fmaf(ma, rdL(ra + p, cm + 1), u1);
      u2 = fmaf(ma, rdL(ra + p, cm + 2), u2);
      u3 = fmaf(ma, rdL(ra + p, cm + 3), u3);
    }
    wrM(ra + ii, cb + jj, -(
        s0 * rdM(cb + 0, cb + jj) + s1 * rdM(cb + 1, cb + jj) +
        s2 * rdM(cb + 2, cb + jj) + s3 * rdM(cb + 3, cb + jj) +
        u0 * rdM(cm + 0, cb + jj) + u1 * rdM(cm + 1, cb + jj) +
        u2 * rdM(cm + 2, cb + jj) + u3 * rdM(cm + 3, cb + jj)));
  }
  __builtin_amdgcn_wave_barrier();

  if (blk == 0) {
    const int ra = 12;
    float acc = 0.f;
#pragma unroll
    for (int mid = 0; mid < 3; ++mid) {
      const int cm = mid * 4;
      float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float ma = rdM(ra + ii, ra + p);
        t0 = fmaf(ma, rdL(ra + p, cm + 0), t0);
        t1 = fmaf(ma, rdL(ra + p, cm + 1), t1);
        t2 = fmaf(ma, rdL(ra + p, cm + 2), t2);
        t3 = fmaf(ma, rdL(ra + p, cm + 3), t3);
      }
      acc += t0 * rdM(cm + 0, jj) + t1 * rdM(cm + 1, jj) +
             t2 * rdM(cm + 2, jj) + t3 * rdM(cm + 3, jj);
    }
    wrM(ra + ii, jj, -acc);
  }
  __builtin_amdgcn_wave_barrier();

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = k * 64 + lane;
    const int r = idx >> 4, c = idx & 15;
    M_bf16[idx] = f32_to_bf_rne(rdM(r, c));
  }
  return;
}
#endif

__device__ __forceinline__ void decode_bid(int b_id, int& I, int& J) {
  if (b_id < 4) { I = b_id; J = b_id; }
  else if (b_id < 7) { I = b_id - 3; J = I - 1; }
  else if (b_id == 7) { I = 2; J = 0; }
  else if (b_id == 8) { I = 3; J = 1; }
  else { I = 3; J = 0; }
  return;
}

// =========================================================================
// STAGE 1 (K1 — 256-Thread / 4-Wave Zero-Spill 14.08 KB LDS Engine for F1 & F2)
//   - 4 rows x 2 cols/thread: in-register 4-row scan (only 6 ds_bpermute/kb vs 32),
//     single Q/K read, 0-LDS / 0-barrier sliding-window 4-tap Conv1D for F2!
//   - Anti-LICM scoped phases + delayed acc init -> 0 scratch spill (-302 MB HBM vs v6)!
//   - Fused tau+facd single-barrier Phase A -> 8 barriers total (-4 barriers vs v6)!
// =========================================================================
#if defined(__gfx946__)
struct K1Small256LDS {
  alignas(16) float beta[64];          //   256 B
  alignas(16) float tau[4 * 32];       //   512 B
  alignas(16) float etau[4 * 32];      //   512 B (precomputed exp2(tau) -> 0 post-barrier v_exp!)
  union {
    struct {
      alignas(16) BF slot_kr[64 * 32]; // 4,096 B (XOR-swizzled)
      alignas(16) BF slot_ke[64 * 32]; // 4,096 B (XOR-swizzled)
      alignas(16) BF slot_qr[64 * 32]; // 4,096 B (XOR-swizzled)
      alignas(16) float facd[4 * 32];  //   512 B
    } pa;                              // 12,800 B
    struct {
      alignas(16) BF mat_m[10 * 256];  // 5,120 B (persists through Phase B & C!)
      union {
        struct {
          alignas(16) float diag_f32[4 * 256]; // 4,096 B
          alignas(16) float inv_f32[4 * 256];  // 4,096 B
        } inv;
        alignas(16) BF tmp_blk[6 * 256];       // 3,072 B
        alignas(16) BF v_buf[4 * 1024];        // 8,192 B (wave-private 2KB/wave for Phase C2 U_0!)
      } sub;
    } pb;                              // 13,312 B
  };
};
static_assert(sizeof(K1Small256LDS) <= 16384, "K1Small256LDS must fit <= 16 KB for multi-CTA/CU!");
#else
struct K1Small256LDS {
  alignas(16) float beta[64];          //   256 B
  union {
    struct {
      alignas(16) BF slot_kr[64 * 32]; // 4,096 B (XOR-swizzled)
      alignas(16) BF slot_ke[64 * 32]; // 4,096 B (XOR-swizzled)
      alignas(16) BF slot_qr[64 * 32]; // 4,096 B (XOR-swizzled)
      alignas(16) float facd[4 * 32];  //   512 B (exp2(-tau[w]))
      alignas(16) float etau[4 * 32];  //   512 B (exp2(tau[w]) -> 0 v_exp after Barrier 1!)
    } pa;                              // 13,312 B
    struct {
      alignas(16) BF mat_m[10 * 256];  // 5,120 B (persists through Phase B & C!)
      alignas(16) BF diag_t[3 * 256];  // 1,536 B (transposed M_{0,0..2,2} for 1-load B4s MMAC!)
      union {
        struct {
          alignas(16) float diag_f32[4 * 256]; // 4,096 B
          alignas(16) float inv_f32[4 * 256];  // 4,096 B
        } inv;
        alignas(16) BF tmp_blk[6 * 256];       // 3,072 B (stored transposed!)
        alignas(16) BF v_buf[4 * 1024];        // 8,192 B (wave-private 2KB/wave for Phase C2 U_0!)
      } sub;
    } pb;                              // 14,848 B
  };
};
static_assert(sizeof(K1Small256LDS) <= 16384, "K1Small256LDS must fit <= 16 KB for 4 CTAs/CU!");
#endif

__device__ __forceinline__ B2 load_qkv_tap_b2(
    const KdaPrefillArgs& a, int64_t seq_bos, int64_t t_src, int64_t t_end,
    int slot, bool use_init_cs, int gc) {
  if (t_src >= seq_bos) {
    if (t_src < t_end) {
      return *reinterpret_cast<const B2*>(a.mixed_qkv + t_src * a.qkv_stride_t + gc);
    }
  } else if (use_init_cs) {
    const int cs_idx = static_cast<int>(3 + (t_src - seq_bos));
    if (cs_idx >= 0 && cs_idx < 3) {
      return *reinterpret_cast<const B2*>(
          a.conv_state + static_cast<int64_t>(slot) * a.cs_stride_slot +
          cs_idx * a.cs_stride_win + gc);
    }
  }
  return {0, 0};
}

template <int kScaleMode>
__device__ __forceinline__ void mmac_16x16_k32_dual_acc(
    const BF* __restrict__ KR_lds, const BF* __restrict__ QR_lds,
    const BF* __restrict__ KE_lds, const float* __restrict__ s1,
    const float* __restrict__ s2, int rowA, int rowB, int r, int g,
    bool zinit, F4& acc_kk, F4& acc_qk) {
  const int rA = rowA + r;
  const int rB = rowB + r;
  const BF* kr_row = KR_lds + rA * 32 + g * 4;
  const BF* qr_row = QR_lds + rA * 32 + g * 4;
  const BF* ke_row = KE_lds + rB * 32 + g * 4;
  const int swzA = (rA >> 1) & 1;
  const int swzB = (rB >> 1) & 1;
  const F4 fzero = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kt2 = 0; kt2 < 2; ++kt2) {
    const int offA = (kt2 ^ swzA) * 16;
    const int offB = (kt2 ^ swzB) * 16;
    const B4s av_k = *reinterpret_cast<const B4s*>(kr_row + offA);
    const B4s av_q = *reinterpret_cast<const B4s*>(qr_row + offA);
    B4s bv;
    if constexpr (kScaleMode == 0) {
      bv = *reinterpret_cast<const B4s*>(ke_row + offB);
    } else if constexpr (kScaleMode == 1) {
      const B4 raw = *reinterpret_cast<const B4*>(ke_row + offB);
      const F4 sc = *reinterpret_cast<const F4*>(s1 + kt2 * 16 + g * 4);
      F4 scaled = {bf_to_f32(raw[0]) * sc[0], bf_to_f32(raw[1]) * sc[1],
                   bf_to_f32(raw[2]) * sc[2], bf_to_f32(raw[3]) * sc[3]};
      bv = f4_to_b4s(scaled);
    } else if constexpr (kScaleMode == 5) {
      // Scale by precomputed product s1 * s2 (0 v_exp!)
      const B4 raw = *reinterpret_cast<const B4*>(ke_row + offB);
      const int k0 = kt2 * 16 + g * 4;
      const F4 e1 = *reinterpret_cast<const F4*>(s1 + k0);
      const F4 e2 = *reinterpret_cast<const F4*>(s2 + k0);
      F4 scaled = {bf_to_f32(raw[0]) * (e1[0] * e2[0]),
                   bf_to_f32(raw[1]) * (e1[1] * e2[1]),
                   bf_to_f32(raw[2]) * (e1[2] * e2[2]),
                   bf_to_f32(raw[3]) * (e1[3] * e2[3])};
      bv = f4_to_b4s(scaled);
    } else {
      const B4 raw = *reinterpret_cast<const B4*>(ke_row + offB);
      const int k0 = kt2 * 16 + g * 4;
      const F4 t1 = *reinterpret_cast<const F4*>(s1 + k0);
      F4 tsum = t1;
      if constexpr (kScaleMode == 3) {
        const F4 t2 = *reinterpret_cast<const F4*>(s2 + k0);
        tsum = {t1[0] + t2[0], t1[1] + t2[1], t1[2] + t2[2], t1[3] + t2[3]};
      } else if constexpr (kScaleMode == 4) {
        // 8-wave Fused K1+K2: b_id==9 sums tau[2]+tau[3]+tau[4]+tau[5] (s1=tau+2*32, s2=tau+4*32)
        const F4 t1b = *reinterpret_cast<const F4*>(s1 + 32 + k0);
        const F4 t2a = *reinterpret_cast<const F4*>(s2 + k0);
        const F4 t2b = *reinterpret_cast<const F4*>(s2 + 32 + k0);
        tsum = {(t1[0] + t1b[0]) + (t2a[0] + t2b[0]),
                (t1[1] + t1b[1]) + (t2a[1] + t2b[1]),
                (t1[2] + t1b[2]) + (t2a[2] + t2b[2]),
                (t1[3] + t1b[3]) + (t2a[3] + t2b[3])};
      }
      F4 scaled = {bf_to_f32(raw[0]) * fast_exp2f(tsum[0]),
                   bf_to_f32(raw[1]) * fast_exp2f(tsum[1]),
                   bf_to_f32(raw[2]) * fast_exp2f(tsum[2]),
                   bf_to_f32(raw[3]) * fast_exp2f(tsum[3])};
      bv = f4_to_b4s(scaled);
    }
    const bool z = zinit && (kt2 == 0);
    acc_kk = mmac_bf16_16x16x16(av_k, bv, z ? fzero : acc_kk);
    acc_qk = mmac_bf16_16x16x16(av_q, bv, z ? fzero : acc_qk);
  }
  return;
}

#if defined(__gfx946__)
template <bool kHasConv, bool kSafeGate>
__device__ __forceinline__ void kda_prefill_prepare_256t_body(
    const KdaPrefillArgs& a, const KdaDevicePlan* __restrict__ plan,
    const KdaChunkTask* __restrict__ tasks, uint8_t* __restrict__ ws_base) {
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int h = blockIdx.y;
  if (plan->use_fused || chunk_id >= plan->total_chunks || h >= a.heads) return;

  const KdaChunkTask tk = tasks[chunk_id];
  const int slot = tk.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);
  if (!valid_slot && a.state_ids != nullptr) return;

  const int64_t seq_bos = tk.seq_bos;
  const int64_t t0 = tk.chunk_t0;
  const int L = tk.chunk_len;
  const bool use_init_cs =
      kHasConv && (a.conv_state != nullptr) &&
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_conv_slots) &&
      (a.has_initial_conv_state == nullptr || a.has_initial_conv_state[tk.seq_id] != 0);
  const float a_exp = fast_expf_safe(a.A_log[h]);
  uint8_t* ws = ws_base +
                static_cast<size_t>(chunk_id * a.heads + h) * KdaChunkWs::kBytesPerChunk;

  __shared__ K1Small256LDS smem;

  // =====================================================================
  // Step 0: Load Q, K ONCE into registers [4 rows][4 k_blks] B2 (32 VGPRs)
  //         F2 uses 0-LDS / 0-barrier sliding 4-tap window (7 loads vs 16!).
  //         Exact 128-dim L2Norm via dpp_sum16 -> q_hat & k_hat in registers!
  // =====================================================================
  B2 q_hat[4][4], k_hat[4][4];
  {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;
    const int R0 = 16 * wave + 4 * lg;
    const int64_t t_end = t0 + L;
    float sq[4] = {0.f, 0.f, 0.f, 0.f};
    float sk[4] = {0.f, 0.f, 0.f, 0.f};

    if constexpr (kHasConv) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int gcq = (0 * a.heads + h) * kHeadDim + kb * 32 + lr * 2;
        const F4 cw0 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gcq) * 4);
        const F4 cw1 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gcq + 1) * 4);
        const float cb0 = a.conv_bias ? a.conv_bias[gcq] : 0.f;
        const float cb1 = a.conv_bias ? a.conv_bias[gcq + 1] : 0.f;
        float a0_0 = 0.f, a0_1 = 0.f, a1_0 = 0.f, a1_1 = 0.f, a2_0 = 0.f, a2_1 = 0.f;
        if (R0 < L) {
          const B2 w0 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 3, t_end, slot, use_init_cs, gcq);
          const B2 w1 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 2, t_end, slot, use_init_cs, gcq);
          const B2 w2 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 1, t_end, slot, use_init_cs, gcq);
          a0_0 = bf_to_f32(w0[0]); a0_1 = bf_to_f32(w0[1]);
          a1_0 = bf_to_f32(w1[0]); a1_1 = bf_to_f32(w1[1]);
          a2_0 = bf_to_f32(w2[0]); a2_1 = bf_to_f32(w2[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (R0 + i < L) {
            const B2 w3 = *reinterpret_cast<const B2*>(a.mixed_qkv + (t0 + R0 + i) * a.qkv_stride_t + gcq);
            const float a3_0 = bf_to_f32(w3[0]), a3_1 = bf_to_f32(w3[1]);
            float o0 = fmaf(a3_0, cw0[3], fmaf(a2_0, cw0[2], fmaf(a1_0, cw0[1], fmaf(a0_0, cw0[0], cb0))));
            float o1 = fmaf(a3_1, cw1[3], fmaf(a2_1, cw1[2], fmaf(a1_1, cw1[1], fmaf(a0_1, cw1[0], cb1))));
            if (a.silu_conv) { o0 = fast_silu(o0); o1 = fast_silu(o1); }
            a0_0 = a1_0; a0_1 = a1_1; a1_0 = a2_0; a1_1 = a2_1; a2_0 = a3_0; a2_1 = a3_1;
            const B2 qv = pk_bf16x2(o0, o1);
            q_hat[i][kb] = qv;
            const float q0 = bf_to_f32(qv[0]), q1 = bf_to_f32(qv[1]);
            sq[i] = fmaf(q0, q0, fmaf(q1, q1, sq[i]));
          } else {
            q_hat[i][kb] = {0, 0};
          }
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int gck = (1 * a.heads + h) * kHeadDim + kb * 32 + lr * 2;
        const F4 cw0 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gck) * 4);
        const F4 cw1 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gck + 1) * 4);
        const float cb0 = a.conv_bias ? a.conv_bias[gck] : 0.f;
        const float cb1 = a.conv_bias ? a.conv_bias[gck + 1] : 0.f;
        float a0_0 = 0.f, a0_1 = 0.f, a1_0 = 0.f, a1_1 = 0.f, a2_0 = 0.f, a2_1 = 0.f;
        if (R0 < L) {
          const B2 w0 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 3, t_end, slot, use_init_cs, gck);
          const B2 w1 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 2, t_end, slot, use_init_cs, gck);
          const B2 w2 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 1, t_end, slot, use_init_cs, gck);
          a0_0 = bf_to_f32(w0[0]); a0_1 = bf_to_f32(w0[1]);
          a1_0 = bf_to_f32(w1[0]); a1_1 = bf_to_f32(w1[1]);
          a2_0 = bf_to_f32(w2[0]); a2_1 = bf_to_f32(w2[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (R0 + i < L) {
            const B2 w3 = *reinterpret_cast<const B2*>(a.mixed_qkv + (t0 + R0 + i) * a.qkv_stride_t + gck);
            const float a3_0 = bf_to_f32(w3[0]), a3_1 = bf_to_f32(w3[1]);
            float o0 = fmaf(a3_0, cw0[3], fmaf(a2_0, cw0[2], fmaf(a1_0, cw0[1], fmaf(a0_0, cw0[0], cb0))));
            float o1 = fmaf(a3_1, cw1[3], fmaf(a2_1, cw1[2], fmaf(a1_1, cw1[1], fmaf(a0_1, cw1[0], cb1))));
            if (a.silu_conv) { o0 = fast_silu(o0); o1 = fast_silu(o1); }
            a0_0 = a1_0; a0_1 = a1_1; a1_0 = a2_0; a1_1 = a2_1; a2_0 = a3_0; a2_1 = a3_1;
            const B2 kv = pk_bf16x2(o0, o1);
            k_hat[i][kb] = kv;
            const float k0 = bf_to_f32(kv[0]), k1 = bf_to_f32(kv[1]);
            sk[i] = fmaf(k0, k0, fmaf(k1, k1, sk[i]));
          } else {
            k_hat[i][kb] = {0, 0};
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (R0 + i < L) {
          const int64_t gt = t0 + R0 + i;
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const int k2 = kb * 32 + lr * 2;
            const B2 qv = *reinterpret_cast<const B2*>(a.q + gt * a.q_stride_t + h * kHeadDim + k2);
            const B2 kv = *reinterpret_cast<const B2*>(a.k + gt * a.k_stride_t + h * kHeadDim + k2);
            q_hat[i][kb] = qv;
            k_hat[i][kb] = kv;
            const float q0 = bf_to_f32(qv[0]), q1 = bf_to_f32(qv[1]);
            const float k0 = bf_to_f32(kv[0]), k1 = bf_to_f32(kv[1]);
            sq[i] = fmaf(q0, q0, fmaf(q1, q1, sq[i]));
            sk[i] = fmaf(k0, k0, fmaf(k1, k1, sk[i]));
          }
        } else {
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) { q_hat[i][kb] = {0, 0}; k_hat[i][kb] = {0, 0}; }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (R0 + i < L) {
          const float rqn = __builtin_amdgcn_rsqf(dpp_sum16(sq[i]) + 1e-6f) * a.q_scale;
          const float rkn = __builtin_amdgcn_rsqf(dpp_sum16(sk[i]) + 1e-6f);
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            q_hat[i][kb] = pk_bf16x2(bf_to_f32(q_hat[i][kb][0]) * rqn, bf_to_f32(q_hat[i][kb][1]) * rqn);
            k_hat[i][kb] = pk_bf16x2(bf_to_f32(k_hat[i][kb][0]) * rkn, bf_to_f32(k_hat[i][kb][1]) * rkn);
          }
        }
      }
    }

    if constexpr (kHasConv) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (R0 + i < L) {
          const float rqn = __builtin_amdgcn_rsqf(dpp_sum16(sq[i]) + 1e-6f) * a.q_scale;
          const float rkn = __builtin_amdgcn_rsqf(dpp_sum16(sk[i]) + 1e-6f);
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            q_hat[i][kb] = pk_bf16x2(bf_to_f32(q_hat[i][kb][0]) * rqn, bf_to_f32(q_hat[i][kb][1]) * rqn);
            k_hat[i][kb] = pk_bf16x2(bf_to_f32(k_hat[i][kb][0]) * rkn, bf_to_f32(k_hat[i][kb][1]) * rkn);
          }
        }
      }
    }
    if (lr == 0) {
      F4 bvec = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (R0 + i < L) {
          const float b_raw = bf_to_f32(a.b[(t0 + R0 + i) * a.b_stride_t + h]);
          bvec[i] = (a.beta_sigmoid ? fast_sigmoid(b_raw) : b_raw) * a.beta_scale;
        }
      }
      *reinterpret_cast<F4*>(smem.beta + R0) = bvec;
    }
  }

  // =====================================================================
  // Phase A: 4 K-Blocks (kb = 0..3, 32 dims each, ONLY 2 barriers/kb!)
  //   - acc_kk/acc_qk delayed-initialized on kb==0 -> dead until q_hat/k_hat[0] die!
  //   - lg==3 writes BOTH tau and facd before Barrier 1 -> -4 barriers vs v6!
  // =====================================================================
  F4 acc_kk[3];
  F4 acc_qk[3];
  B4s* w_g    = KdaChunkWs::w_ptr(ws);
  B4s* q_g    = KdaChunkWs::q_ptr(ws);
  B4s* kt_g   = KdaChunkWs::ktail_ptr(ws);
  float* dl_g = KdaChunkWs::dlast_ptr(ws);

#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;
    const int k2_loc = lr * 2;
    const int k2_abs = kb * 32 + k2_loc;
    const int kt2_w = k2_loc >> 4;
    const int off2 = k2_loc & 15;

    const F2 dt = *reinterpret_cast<const F2*>(a.dt_bias + h * kHeadDim + k2_abs);
    float lam[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int R = 16 * wave + 4 * lg + i;
      if (R < L) {
        const B2 a_raw = *reinterpret_cast<const B2*>(
            a.a + (t0 + R) * a.a_stride_t + h * kHeadDim + k2_abs);
        lam[i][0] = compute_log_decay<kSafeGate>(bf_to_f32(a_raw[0]) + dt[0], a_exp, a.lower_bound) * kLog2E;
        lam[i][1] = compute_log_decay<kSafeGate>(bf_to_f32(a_raw[1]) + dt[1], a_exp, a.lower_bound) * kLog2E;
      } else {
        lam[i][0] = 0.f; lam[i][1] = 0.f;
      }
    }
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      lam[i][0] += lam[i - 1][0];
      lam[i][1] += lam[i - 1][1];
    }
    float tw[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float tot = lam[3][j];
      float excl, inc;
      scan4_quarters_f32(tot, lr, lg, excl, inc, tw[j]);
#pragma unroll
      for (int i = 0; i < 4; ++i) lam[i][j] += excl;
      if (lg == 3) {
        smem.tau[wave * 32 + k2_loc + j] = inc;
        smem.etau[wave * 32 + k2_loc + j] = fast_exp2f(inc);
        smem.pa.facd[wave * 32 + k2_loc + j] = fast_exp2f(fminf(-inc, 118.f));
      }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int R = 16 * wave + 4 * lg + i;
      const int lds_off = R * 32 + swz32_tile(R, kt2_w) + off2;
      const float e0 = fast_exp2f(lam[i][0]), e1 = fast_exp2f(lam[i][1]);
      const float g0 = fast_exp2f(tw[0] - lam[i][0]), g1 = fast_exp2f(tw[1] - lam[i][1]);
      const float q0 = bf_to_f32(q_hat[i][kb][0]), q1 = bf_to_f32(q_hat[i][kb][1]);
      const float k0 = bf_to_f32(k_hat[i][kb][0]), k1 = bf_to_f32(k_hat[i][kb][1]);
      *reinterpret_cast<B2*>(smem.pa.slot_qr + lds_off) = pk_bf16x2(q0 * e0, q1 * e1);
      *reinterpret_cast<B2*>(smem.pa.slot_kr + lds_off) = pk_bf16x2(k0 * e0, k1 * e1);
      *reinterpret_cast<B2*>(smem.pa.slot_ke + lds_off) = pk_bf16x2(k0 * g0, k1 * g1);
    }
    __syncthreads();  // Barrier 1 of kb: tau, etau, facd, slot_qr/kr/ke ALL published!

    if (wave == 0 && lane < 32) {
      dl_g[kb * 32 + lane] =
          (smem.etau[0 * 32 + lane] * smem.etau[1 * 32 + lane]) *
          (smem.etau[2 * 32 + lane] * smem.etau[3 * 32 + lane]);
    }

    const int wave_m = get_wave_id_uniform();
    const int lane_m = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg_m = lane_m >> 4;
    const int lr_m = lane_m & 15;
    const bool zinit = (kb == 0);

#pragma unroll
    for (int m = 0; m < 3; ++m) {
      const int b_id = wave_m + m * 4;
      if (b_id >= 10) break;
      if (b_id < 4) {
        const int I = b_id;
        mmac_16x16_k32_dual_acc<1>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                   smem.pa.facd + I * 32, nullptr, 16 * I, 16 * I, lr_m, lg_m,
                                   zinit, acc_kk[m], acc_qk[m]);
      } else if (b_id < 7) {
        const int I = b_id - 3, J = I - 1;
        mmac_16x16_k32_dual_acc<0>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                   nullptr, nullptr, 16 * I, 16 * J, lr_m, lg_m,
                                   zinit, acc_kk[m], acc_qk[m]);
      } else if (b_id == 7) {
        mmac_16x16_k32_dual_acc<1>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                   smem.etau + 1 * 32, nullptr, 32, 0, lr_m, lg_m,
                                   zinit, acc_kk[m], acc_qk[m]);
      } else if (b_id == 8) {
        mmac_16x16_k32_dual_acc<1>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                   smem.etau + 2 * 32, nullptr, 48, 16, lr_m, lg_m,
                                   zinit, acc_kk[m], acc_qk[m]);
      } else {
        mmac_16x16_k32_dual_acc<5>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                   smem.etau + 1 * 32, smem.etau + 2 * 32, 48, 0, lr_m, lg_m,
                                   zinit, acc_kk[m], acc_qk[m]);
      }
    }

    {
      const int J = wave_m;
#pragma unroll
      for (int kt2 = 0; kt2 < 2; ++kt2) {
        const int kt = kb * 2 + kt2;
        const int k4 = kt2 * 16 + lg_m * 4;
        float ec_g[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float c = 1.f;
          if (J > 0) c *= smem.etau[0 * 32 + k4 + j];
          if (J > 1) c *= smem.etau[1 * 32 + k4 + j];
          if (J > 2) c *= smem.etau[2 * 32 + k4 + j];
          ec_g[j] = c;
        }
        const int Rq = 16 * J + lr_m;
        const B4 qr = *reinterpret_cast<const B4*>(
            smem.pa.slot_qr + Rq * 32 + swz32_tile(Rq, kt2) + lg_m * 4);
        F4 qsc = {bf_to_f32(qr[0]) * ec_g[0], bf_to_f32(qr[1]) * ec_g[1],
                  bf_to_f32(qr[2]) * ec_g[2], bf_to_f32(qr[3]) * ec_g[3]};
        q_g[(J * 8 + kt) * 64 + lane_m] = transpose_4x4_lg_b4s(f4_to_b4s(qsc), lr_m, lg_m);

        const int kl = kt2 * 16 + lr_m;
        const float et0 = smem.etau[0 * 32 + kl], et1 = smem.etau[1 * 32 + kl];
        const float et2 = smem.etau[2 * 32 + kl], et3 = smem.etau[3 * 32 + kl];
        const float ec_lr = (J == 0) ? 1.f : ((J == 1) ? et0 : ((J == 2) ? (et0 * et1) : ((et0 * et1) * et2)));
        const float ek_lr = (J == 3) ? 1.f : ((J == 2) ? et3 : ((J == 1) ? (et2 * et3) : ((et1 * et2) * et3)));
        F4 kbf, ktf;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int Row = 16 * J + lg_m * 4 + i;
          const int off = Row * 32 + swz32_tile(Row, kt2) + lr_m;
          kbf[i] = bf_to_f32(smem.pa.slot_kr[off]) * ec_lr * smem.beta[Row];
          ktf[i] = bf_to_f32(smem.pa.slot_ke[off]) * ek_lr;
        }
        w_g[(kt * 4 + J) * 64 + lane_m] = f4_to_b4s(kbf);
        kt_g[(kt * 4 + J) * 64 + lane_m] = f4_to_b4s(ktf);
      }
    }
    __syncthreads();  // Barrier 2 of kb
  }

  // =====================================================================
  // Phase B: Finalize A_kk -> diag_f32/mat_m, stream A_qk -> global ws,
  //          4-wave exact FP32 hierarchical inverse + 4x4 block forward sub
  // =====================================================================
  {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;
    B4s* aqk_g = KdaChunkWs::aqk_ptr(ws);

#pragma unroll
    for (int m = 0; m < 3; ++m) {
      const int b_id = wave + m * 4;
      if (b_id >= 10) break;
      int I, J;
      decode_bid(b_id, I, J);
      const float br = smem.beta[16 * I + lr];
      if (I == J) {
        float* dst = smem.pb.sub.inv.diag_f32 + I * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int col_j = i * 4 + lg;
          dst[lr * 16 + col_j] = (lr > col_j) ? (acc_kk[m][i] * br) : 0.f;
        }
      } else {
        BF* dst = smem.pb.mat_m + tri_blk_id(I, J) * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int col_j = i * 4 + lg;
          dst[lr * 16 + col_j] = f32_to_bf_rne(acc_kk[m][i] * br);
        }
      }
      B4 aqk_m;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col_j = i * 4 + lg;
        const bool keep = (I > J) || (lr >= col_j);
        aqk_m[i] = keep ? f32_to_bf_rne(acc_qk[m][i]) : static_cast<BF>(0);
      }
      aqk_g[tri_blk_id(I, J) * 64 + lane] =
          transpose_4x4_lg_b4s(__builtin_bit_cast(B4s, aqk_m), lr, lg);
    }
    __syncthreads();

    invert_16x16_unit_lower_hier_f32(
        smem.pb.sub.inv.diag_f32 + wave * 256, smem.pb.sub.inv.inv_f32 + wave * 256,
        smem.pb.mat_m + tri_blk_id(wave, wave) * 256, lane);
    __syncthreads();

    BF* tmp_blk = smem.pb.sub.tmp_blk;
    if (wave < 3) {
      const int I = wave + 1, J = wave;
      F4 lm = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(I, J) * 256,
                               smem.pb.mat_m + tri_blk_id(J, J) * 256, lr, lg);
      BF* tb = tmp_blk + wave * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) tb[lr * 16 + i * 4 + lg] = f32_to_bf_rne(lm[i]);
    }
    __syncthreads();
    if (wave < 3) {
      const int I = wave + 1, J = wave;
      F4 mij = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(I, I) * 256,
                                tmp_blk + wave * 256, lr, lg);
      BF* dst = smem.pb.mat_m + tri_blk_id(I, J) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-mij[i]);
    }
    __syncthreads();
    if (wave < 3) {
      const int I = (wave == 0) ? 2 : 3;
      const int J = (wave == 1) ? 1 : 0;
      F4 lm = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(I, J) * 256,
                               smem.pb.mat_m + tri_blk_id(J, J) * 256, lr, lg);
      BF* tb = tmp_blk + (3 + wave) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) tb[lr * 16 + i * 4 + lg] = f32_to_bf_rne(lm[i]);
    }
    __syncthreads();
    if (wave == 0) {
      F4 p0 = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(2, 1) * 256, tmp_blk + 0 * 256, lr, lg);
      F4 p1 = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(2, 2) * 256, tmp_blk + 3 * 256, lr, lg);
      BF* dst = smem.pb.mat_m + tri_blk_id(2, 0) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-(p0[i] + p1[i]));
    } else if (wave == 1) {
      F4 p0 = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(3, 2) * 256, tmp_blk + 1 * 256, lr, lg);
      F4 p1 = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(3, 3) * 256, tmp_blk + 4 * 256, lr, lg);
      BF* dst = smem.pb.mat_m + tri_blk_id(3, 1) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-(p0[i] + p1[i]));
    }
    __syncthreads();
    if (wave == 0) {
      F4 p0 = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(3, 1) * 256, tmp_blk + 0 * 256, lr, lg);
      F4 p1 = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(3, 2) * 256, tmp_blk + 3 * 256, lr, lg);
      F4 p2 = mmac_16x16x16_nn(smem.pb.mat_m + tri_blk_id(3, 3) * 256, tmp_blk + 5 * 256, lr, lg);
      BF* dst = smem.pb.mat_m + tri_blk_id(3, 0) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-(p0[i] + p1[i] + p2[i]));
    }
    __syncthreads();
  }

  // =====================================================================
  // Phase C1: W_perm = M @ Kbt_T (L2-hot ws.W, 1 sync, 0 extra VGPRs -> 6 CTAs/CU!)
  // =====================================================================
  {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;

    B4s kbt_t[2][4];
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      const int kt = wave * 2 + ki;
#pragma unroll
      for (int J = 0; J < 4; ++J) {
        kbt_t[ki][J] = w_g[(kt * 4 + J) * 64 + lane];
      }
    }
    __syncthreads();
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      const int kt = wave * 2 + ki;
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        F4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int J = 0; J <= I; ++J) {
          const B4s m_a = *reinterpret_cast<const B4s*>(
              smem.pb.mat_m + tri_blk_id(I, J) * 256 + lr * 16 + lg * 4);
          acc = mmac_bf16_16x16x16(m_a, kbt_t[ki][J], acc);
        }
        w_g[(I * 8 + kt) * 64 + lane] = f4_to_b4s(acc);
      }
    }
  }

  // =====================================================================
  // Phase C2: U_0 = M @ V_beta (wave-private 2KB v_buf -> 0 cross-wave sync!)
  // =====================================================================
  {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;
    BF* v_buf = smem.pb.sub.v_buf + wave * 1024;
    B4s* u0_g = KdaChunkWs::u0_ptr(ws);
    const int half = lane & 1, r_half = lane >> 1;
    const int v_lane = lane & 7, r_grp = lane >> 3;
    const int64_t t_end = t0 + L;

#pragma unroll 1
    for (int vi = 0; vi < 2; ++vi) {
      const int vt = wave * 2 + vi;
      if constexpr (kHasConv) {
        const int vr0 = v_lane * 2;
        const int gcv = (2 * a.heads + h) * kHeadDim + vt * 16 + vr0;
        const F4 cw0 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gcv) * 4);
        const F4 cw1 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gcv + 1) * 4);
        const float cb0 = a.conv_bias ? a.conv_bias[gcv] : 0.f;
        const float cb1 = a.conv_bias ? a.conv_bias[gcv + 1] : 0.f;
        const int R0 = r_grp * 8;
        float a0_0 = 0.f, a0_1 = 0.f, a1_0 = 0.f, a1_1 = 0.f, a2_0 = 0.f, a2_1 = 0.f;
        if (R0 < L) {
          const B2 w0 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 3, t_end, slot, use_init_cs, gcv);
          const B2 w1 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 2, t_end, slot, use_init_cs, gcv);
          const B2 w2 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 1, t_end, slot, use_init_cs, gcv);
          a0_0 = bf_to_f32(w0[0]); a0_1 = bf_to_f32(w0[1]);
          a1_0 = bf_to_f32(w1[0]); a1_1 = bf_to_f32(w1[1]);
          a2_0 = bf_to_f32(w2[0]); a2_1 = bf_to_f32(w2[1]);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const int R = R0 + s;
          B2 vb = {0, 0};
          if (R < L) {
            const B2 w3 = *reinterpret_cast<const B2*>(a.mixed_qkv + (t0 + R) * a.qkv_stride_t + gcv);
            const float a3_0 = bf_to_f32(w3[0]), a3_1 = bf_to_f32(w3[1]);
            float o0 = fmaf(a3_0, cw0[3], fmaf(a2_0, cw0[2], fmaf(a1_0, cw0[1], fmaf(a0_0, cw0[0], cb0))));
            float o1 = fmaf(a3_1, cw1[3], fmaf(a2_1, cw1[2], fmaf(a1_1, cw1[1], fmaf(a0_1, cw1[0], cb1))));
            if (a.silu_conv) { o0 = fast_silu(o0); o1 = fast_silu(o1); }
            a0_0 = a1_0; a0_1 = a1_1; a1_0 = a2_0; a1_1 = a2_1; a2_0 = a3_0; a2_1 = a3_1;
            const float br = smem.beta[R];
            vb = pk_bf16x2(bf_to_f32(f32_to_bf_rne(o0)) * br, bf_to_f32(f32_to_bf_rne(o1)) * br);
          }
          const int J = R >> 4, r16 = R & 15;
          v_buf[vr0 * 64 + swz64_tile(vr0, J) + r16] = vb[0];
          v_buf[(vr0 + 1) * 64 + swz64_tile(vr0 + 1, J) + r16] = vb[1];
        }
      } else {
        const int k0_v = vt * 16 + half * 8;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int R = pass * 32 + r_half;
          B8 vb = {0, 0, 0, 0, 0, 0, 0, 0};
          if (R < L) {
            const B8 raw = *reinterpret_cast<const B8*>(a.v + (t0 + R) * a.v_stride_t + h * kHeadDim + k0_v);
            const float br = smem.beta[R];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const B2 p = pk_bf16x2(bf_to_f32(raw[2 * j]) * br, bf_to_f32(raw[2 * j + 1]) * br);
              vb[2 * j] = p[0]; vb[2 * j + 1] = p[1];
            }
          }
          const int J = R >> 4, r16 = R & 15;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int vr = half * 8 + j;
            v_buf[vr * 64 + swz64_tile(vr, J) + r16] = vb[j];
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
      B4s vb_t[4];
#pragma unroll
      for (int J = 0; J < 4; ++J) {
        vb_t[J] = *reinterpret_cast<const B4s*>(v_buf + lr * 64 + swz64_tile(lr, J) + lg * 4);
      }
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        F4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int J = 0; J <= I; ++J) {
          const B4s m_a = *reinterpret_cast<const B4s*>(
              smem.pb.mat_m + tri_blk_id(I, J) * 256 + lr * 16 + lg * 4);
          acc = mmac_bf16_16x16x16(m_a, vb_t[J], acc);
        }
        u0_g[(vt * 4 + I) * 64 + lane] = f4_to_b4s(acc);
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
  return;
}
#else
template <bool kHasConv, bool kSafeGate>
__device__ __forceinline__ void kda_prefill_prepare_256t_body(
    const KdaPrefillArgs& a, const KdaDevicePlan* __restrict__ plan,
    const KdaChunkTask* __restrict__ tasks, uint8_t* __restrict__ ws_base) {
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int h = blockIdx.y;
  if (plan->use_fused || chunk_id >= plan->total_chunks || h >= a.heads) return;

  const KdaChunkTask tk = tasks[chunk_id];
  const int slot = tk.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);
  if (!valid_slot && a.state_ids != nullptr) return;

  const int64_t seq_bos = tk.seq_bos;
  const int64_t t0 = tk.chunk_t0;
  const int L = tk.chunk_len;
  const bool use_init_cs =
      kHasConv && (a.conv_state != nullptr) &&
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_conv_slots) &&
      (a.has_initial_conv_state == nullptr || a.has_initial_conv_state[tk.seq_id] != 0);
  const float a_exp = fast_expf_safe(a.A_log[h]);
  uint8_t* ws = ws_base +
                static_cast<size_t>(chunk_id * a.heads + h) * KdaChunkWs::kBytesPerChunk;

  __shared__ K1Small256LDS smem;

  // =====================================================================
  // Step 0: Load Q, K ONCE into registers [4 rows][4 k_blks] B2 (32 VGPRs)
  //         F2 uses 0-LDS / 0-barrier sliding 4-tap window (7 loads vs 16!).
  //         Exact 128-dim L2Norm via dpp_sum16 -> q_hat & k_hat in registers!
  // =====================================================================
  B2 q_hat[4][4], k_hat[4][4];
  {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;
    const int R0 = 16 * wave + 4 * lg;
    const int64_t t_end = t0 + L;
    float sq[4] = {0.f, 0.f, 0.f, 0.f};
    float sk[4] = {0.f, 0.f, 0.f, 0.f};

    if constexpr (kHasConv) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int gcq = (0 * a.heads + h) * kHeadDim + kb * 32 + lr * 2;
        const F4 cw0 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gcq) * 4);
        const F4 cw1 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gcq + 1) * 4);
        const float cb0 = a.conv_bias ? a.conv_bias[gcq] : 0.f;
        const float cb1 = a.conv_bias ? a.conv_bias[gcq + 1] : 0.f;
        float a0_0 = 0.f, a0_1 = 0.f, a1_0 = 0.f, a1_1 = 0.f, a2_0 = 0.f, a2_1 = 0.f;
        if (R0 < L) {
          const B2 w0 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 3, t_end, slot, use_init_cs, gcq);
          const B2 w1 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 2, t_end, slot, use_init_cs, gcq);
          const B2 w2 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 1, t_end, slot, use_init_cs, gcq);
          a0_0 = bf_to_f32(w0[0]); a0_1 = bf_to_f32(w0[1]);
          a1_0 = bf_to_f32(w1[0]); a1_1 = bf_to_f32(w1[1]);
          a2_0 = bf_to_f32(w2[0]); a2_1 = bf_to_f32(w2[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (R0 + i < L) {
            const B2 w3 = *reinterpret_cast<const B2*>(a.mixed_qkv + (t0 + R0 + i) * a.qkv_stride_t + gcq);
            const float a3_0 = bf_to_f32(w3[0]), a3_1 = bf_to_f32(w3[1]);
            float o0 = fmaf(a3_0, cw0[3], fmaf(a2_0, cw0[2], fmaf(a1_0, cw0[1], fmaf(a0_0, cw0[0], cb0))));
            float o1 = fmaf(a3_1, cw1[3], fmaf(a2_1, cw1[2], fmaf(a1_1, cw1[1], fmaf(a0_1, cw1[0], cb1))));
            if (a.silu_conv) { o0 = fast_silu(o0); o1 = fast_silu(o1); }
            a0_0 = a1_0; a0_1 = a1_1; a1_0 = a2_0; a1_1 = a2_1; a2_0 = a3_0; a2_1 = a3_1;
            const B2 qv = pk_bf16x2(o0, o1);
            q_hat[i][kb] = qv;
            const float q0 = bf_to_f32(qv[0]), q1 = bf_to_f32(qv[1]);
            sq[i] = fmaf(q0, q0, fmaf(q1, q1, sq[i]));
          } else {
            q_hat[i][kb] = {0, 0};
          }
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int gck = (1 * a.heads + h) * kHeadDim + kb * 32 + lr * 2;
        const F4 cw0 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gck) * 4);
        const F4 cw1 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gck + 1) * 4);
        const float cb0 = a.conv_bias ? a.conv_bias[gck] : 0.f;
        const float cb1 = a.conv_bias ? a.conv_bias[gck + 1] : 0.f;
        float a0_0 = 0.f, a0_1 = 0.f, a1_0 = 0.f, a1_1 = 0.f, a2_0 = 0.f, a2_1 = 0.f;
        if (R0 < L) {
          const B2 w0 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 3, t_end, slot, use_init_cs, gck);
          const B2 w1 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 2, t_end, slot, use_init_cs, gck);
          const B2 w2 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 1, t_end, slot, use_init_cs, gck);
          a0_0 = bf_to_f32(w0[0]); a0_1 = bf_to_f32(w0[1]);
          a1_0 = bf_to_f32(w1[0]); a1_1 = bf_to_f32(w1[1]);
          a2_0 = bf_to_f32(w2[0]); a2_1 = bf_to_f32(w2[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (R0 + i < L) {
            const B2 w3 = *reinterpret_cast<const B2*>(a.mixed_qkv + (t0 + R0 + i) * a.qkv_stride_t + gck);
            const float a3_0 = bf_to_f32(w3[0]), a3_1 = bf_to_f32(w3[1]);
            float o0 = fmaf(a3_0, cw0[3], fmaf(a2_0, cw0[2], fmaf(a1_0, cw0[1], fmaf(a0_0, cw0[0], cb0))));
            float o1 = fmaf(a3_1, cw1[3], fmaf(a2_1, cw1[2], fmaf(a1_1, cw1[1], fmaf(a0_1, cw1[0], cb1))));
            if (a.silu_conv) { o0 = fast_silu(o0); o1 = fast_silu(o1); }
            a0_0 = a1_0; a0_1 = a1_1; a1_0 = a2_0; a1_1 = a2_1; a2_0 = a3_0; a2_1 = a3_1;
            const B2 kv = pk_bf16x2(o0, o1);
            k_hat[i][kb] = kv;
            const float k0 = bf_to_f32(kv[0]), k1 = bf_to_f32(kv[1]);
            sk[i] = fmaf(k0, k0, fmaf(k1, k1, sk[i]));
          } else {
            k_hat[i][kb] = {0, 0};
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (R0 + i < L) {
          const int64_t gt = t0 + R0 + i;
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const int k2 = kb * 32 + lr * 2;
            const B2 qv = *reinterpret_cast<const B2*>(a.q + gt * a.q_stride_t + h * kHeadDim + k2);
            const B2 kv = *reinterpret_cast<const B2*>(a.k + gt * a.k_stride_t + h * kHeadDim + k2);
            q_hat[i][kb] = qv;
            k_hat[i][kb] = kv;
            const float q0 = bf_to_f32(qv[0]), q1 = bf_to_f32(qv[1]);
            const float k0 = bf_to_f32(kv[0]), k1 = bf_to_f32(kv[1]);
            sq[i] = fmaf(q0, q0, fmaf(q1, q1, sq[i]));
            sk[i] = fmaf(k0, k0, fmaf(k1, k1, sk[i]));
          }
        } else {
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) { q_hat[i][kb] = {0, 0}; k_hat[i][kb] = {0, 0}; }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (R0 + i < L) {
        const float rqn = __builtin_amdgcn_rsqf(dpp_sum16(sq[i]) + 1e-6f) * a.q_scale;
        const float rkn = __builtin_amdgcn_rsqf(dpp_sum16(sk[i]) + 1e-6f);
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          q_hat[i][kb] = pk_bf16x2(bf_to_f32(q_hat[i][kb][0]) * rqn, bf_to_f32(q_hat[i][kb][1]) * rqn);
          k_hat[i][kb] = pk_bf16x2(bf_to_f32(k_hat[i][kb][0]) * rkn, bf_to_f32(k_hat[i][kb][1]) * rkn);
        }
      }
    }
    if (lr == 0) {
      F4 bvec = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (R0 + i < L) {
          const float b_raw = bf_to_f32(a.b[(t0 + R0 + i) * a.b_stride_t + h]);
          bvec[i] = (a.beta_sigmoid ? fast_sigmoid(b_raw) : b_raw) * a.beta_scale;
        }
      }
      *reinterpret_cast<F4*>(smem.beta + R0) = bvec;
    }
  }

  // =====================================================================
  // Phase A: 4 K-Blocks (kb = 0..3, 32 dims each, ONLY 2 barriers/kb!)
  //   - acc_kk/acc_qk delayed-initialized on kb==0 -> dead until q_hat/k_hat[0] die!
  //   - lg==3 writes BOTH tau and facd before Barrier 1 -> -4 barriers vs v6!
  // =====================================================================
  F4 acc_kk[3];
  F4 acc_qk[3];
  B4s* w_g    = KdaChunkWs::w_ptr(ws);
  B4s* q_g    = KdaChunkWs::q_ptr(ws);
  B4s* kt_g   = KdaChunkWs::ktail_ptr(ws);
  float* dl_g = KdaChunkWs::dlast_ptr(ws);

#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;
    const int k2_loc = lr * 2;
    const int k2_abs = kb * 32 + k2_loc;
    const int kt2_w = k2_loc >> 4;
    const int off2 = k2_loc & 15;

    const F2 dt = *reinterpret_cast<const F2*>(a.dt_bias + h * kHeadDim + k2_abs);
    float lam[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int R = 16 * wave + 4 * lg + i;
      if (R < L) {
        const B2 a_raw = *reinterpret_cast<const B2*>(
            a.a + (t0 + R) * a.a_stride_t + h * kHeadDim + k2_abs);
        lam[i][0] = compute_log_decay<kSafeGate>(bf_to_f32(a_raw[0]) + dt[0], a_exp, a.lower_bound) * kLog2E;
        lam[i][1] = compute_log_decay<kSafeGate>(bf_to_f32(a_raw[1]) + dt[1], a_exp, a.lower_bound) * kLog2E;
      } else {
        lam[i][0] = 0.f; lam[i][1] = 0.f;
      }
    }
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      lam[i][0] += lam[i - 1][0];
      lam[i][1] += lam[i - 1][1];
    }
    const float m1 = (lg >= 1) ? 1.f : 0.f;
    const float m2 = (lg >= 2) ? 1.f : 0.f;
    float tw[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float tot = lam[3][j];
      float inc = shfl_up64_f32(tot, 16) * m1 + tot;
      inc = shfl_up64_f32(inc, 32) * m2 + inc;
      const float excl = inc - tot;
#pragma unroll
      for (int i = 0; i < 4; ++i) lam[i][j] += excl;
      if (lg == 3) {
        smem.pa.etau[wave * 32 + k2_loc + j] = fast_exp2f(inc);
        smem.pa.facd[wave * 32 + k2_loc + j] = fast_exp2f(fminf(-inc, 118.f));
      }
      tw[j] = lane_shfl_f32(inc, 48 + lr);
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int R = 16 * wave + 4 * lg + i;
      const int lds_off = R * 32 + swz32_tile(R, kt2_w) + off2;
      const float e0 = fast_exp2f(lam[i][0]), e1 = fast_exp2f(lam[i][1]);
      const float g0 = fast_exp2f(tw[0] - lam[i][0]), g1 = fast_exp2f(tw[1] - lam[i][1]);
      const float q0 = bf_to_f32(q_hat[i][kb][0]), q1 = bf_to_f32(q_hat[i][kb][1]);
      const float k0 = bf_to_f32(k_hat[i][kb][0]), k1 = bf_to_f32(k_hat[i][kb][1]);
      *reinterpret_cast<B2*>(smem.pa.slot_qr + lds_off) = pk_bf16x2(q0 * e0, q1 * e1);
      *reinterpret_cast<B2*>(smem.pa.slot_kr + lds_off) = pk_bf16x2(k0 * e0, k1 * e1);
      *reinterpret_cast<B2*>(smem.pa.slot_ke + lds_off) = pk_bf16x2(k0 * g0, k1 * g1);
    }
    __syncthreads();  // Barrier 1 of kb: etau, facd, slot_qr/kr/ke ALL published!

    if (wave == 0 && lane < 32) {
      dl_g[kb * 32 + lane] =
          (smem.pa.etau[0 * 32 + lane] * smem.pa.etau[1 * 32 + lane]) *
          (smem.pa.etau[2 * 32 + lane] * smem.pa.etau[3 * 32 + lane]);
    }

    const int wave_m = get_wave_id_uniform();
    const int lane_m = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg_m = lane_m >> 4;
    const int lr_m = lane_m & 15;
    const bool zinit = (kb == 0);

    // Exact wave-specialized m=0,1,2 dispatch: 0 dead branches & 0 v_exp!
    // m = 0: b_id = wave_m (0..3 -> diagonal blocks I == J == wave_m)
    mmac_16x16_k32_dual_acc<1>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                               smem.pa.facd + wave_m * 32, nullptr,
                               16 * wave_m, 16 * wave_m, lr_m, lg_m,
                               zinit, acc_kk[0], acc_qk[0]);
    // m = 1: b_id = wave_m + 4 (4,5,6 -> subdiag (I,I-1); 7 -> (2,0) scaled by etau[1])
    if (wave_m < 3) {
      const int I = wave_m + 1, J = wave_m;
      mmac_16x16_k32_dual_acc<0>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                 nullptr, nullptr, 16 * I, 16 * J, lr_m, lg_m,
                                 zinit, acc_kk[1], acc_qk[1]);
    } else {
      mmac_16x16_k32_dual_acc<1>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                 smem.pa.etau + 1 * 32, nullptr, 32, 0, lr_m, lg_m,
                                 zinit, acc_kk[1], acc_qk[1]);
    }
    // m = 2: b_id = 8 (wave_m==0 -> (3,1) scaled by etau[2]) & b_id = 9 (wave_m==1 -> (3,0) scaled by etau[1]*etau[2])
    if (wave_m == 0) {
      mmac_16x16_k32_dual_acc<1>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                 smem.pa.etau + 2 * 32, nullptr, 48, 16, lr_m, lg_m,
                                 zinit, acc_kk[2], acc_qk[2]);
    } else if (wave_m == 1) {
      mmac_16x16_k32_dual_acc<5>(smem.pa.slot_kr, smem.pa.slot_qr, smem.pa.slot_ke,
                                 smem.pa.etau + 1 * 32, smem.pa.etau + 2 * 32, 48, 0, lr_m, lg_m,
                                 zinit, acc_kk[2], acc_qk[2]);
    }

    {
      const int J = wave_m;
      const F4 beta_j = *reinterpret_cast<const F4*>(smem.beta + 16 * J + lg_m * 4);
#pragma unroll
      for (int kt2 = 0; kt2 < 2; ++kt2) {
        const int kt = kb * 2 + kt2;
        const int k4 = kt2 * 16 + lg_m * 4;
        F4 ec_g = {1.f, 1.f, 1.f, 1.f};
        if (J > 0) {
          const F4 e0 = *reinterpret_cast<const F4*>(smem.pa.etau + 0 * 32 + k4);
          ec_g = e0;
          if (J > 1) {
            const F4 e1 = *reinterpret_cast<const F4*>(smem.pa.etau + 1 * 32 + k4);
            ec_g = {ec_g[0] * e1[0], ec_g[1] * e1[1], ec_g[2] * e1[2], ec_g[3] * e1[3]};
            if (J > 2) {
              const F4 e2 = *reinterpret_cast<const F4*>(smem.pa.etau + 2 * 32 + k4);
              ec_g = {ec_g[0] * e2[0], ec_g[1] * e2[1], ec_g[2] * e2[2], ec_g[3] * e2[3]};
            }
          }
        }
        const int Rq = 16 * J + lr_m;
        const B4 qr = *reinterpret_cast<const B4*>(
            smem.pa.slot_qr + Rq * 32 + swz32_tile(Rq, kt2) + lg_m * 4);
        F4 qsc = {bf_to_f32(qr[0]) * ec_g[0], bf_to_f32(qr[1]) * ec_g[1],
                  bf_to_f32(qr[2]) * ec_g[2], bf_to_f32(qr[3]) * ec_g[3]};
        q_g[(J * 8 + kt) * 64 + lane_m] = transpose_4x4_lg_b4s(f4_to_b4s(qsc), lr_m, lg_m);

        const int kl = kt2 * 16 + lr_m;
        const float e0v = smem.pa.etau[0 * 32 + kl], e1v = smem.pa.etau[1 * 32 + kl];
        const float e2v = smem.pa.etau[2 * 32 + kl], e3v = smem.pa.etau[3 * 32 + kl];
        const float ec_lr = (J == 0) ? 1.f : ((J == 1) ? e0v : ((J == 2) ? (e0v * e1v) : ((e0v * e1v) * e2v)));
        const float ek_lr = (J == 3) ? 1.f : ((J == 2) ? e3v : ((J == 1) ? (e2v * e3v) : ((e1v * e2v) * e3v)));
        F4 kbf, ktf;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int Row = 16 * J + lg_m * 4 + i;
          const int off = Row * 32 + swz32_tile(Row, kt2) + lr_m;
          kbf[i] = bf_to_f32(smem.pa.slot_kr[off]) * (ec_lr * beta_j[i]);
          ktf[i] = bf_to_f32(smem.pa.slot_ke[off]) * ek_lr;
        }
        w_g[(kt * 4 + J) * 64 + lane_m] = f4_to_b4s(kbf);
        kt_g[(kt * 4 + J) * 64 + lane_m] = f4_to_b4s(ktf);
      }
    }
    __syncthreads();  // Barrier 2 of kb
  }

  // =====================================================================
  // Phase B: Finalize A_kk -> diag_f32/mat_m, stream A_qk -> global ws,
  //          4-wave exact FP32 hierarchical inverse + 4-wave parallel block forward sub
  //          (ONLY 4 CTA barriers vs 7, 1-load B4s transposed MMAC!)
  // =====================================================================
  {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;
    B4s* aqk_g = KdaChunkWs::aqk_ptr(ws);

#pragma unroll
    for (int m = 0; m < 3; ++m) {
      const int b_id = wave + m * 4;
      if (b_id >= 10) break;
      int I, J;
      decode_bid(b_id, I, J);
      const float br = smem.beta[16 * I + lr];
      if (m == 0) {
        float* dst = smem.pb.sub.inv.diag_f32 + I * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int col_j = i * 4 + lg;
          dst[lr * 16 + col_j] = (lr > col_j) ? (acc_kk[m][i] * br) : 0.f;
        }
      } else {
        BF* dst = smem.pb.mat_m + tri_blk_id(I, J) * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int col_j = i * 4 + lg;
          dst[lr * 16 + col_j] = f32_to_bf_rne(acc_kk[m][i] * br);
        }
      }
      B4 aqk_m;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col_j = i * 4 + lg;
        const bool keep = (m != 0) || (lr >= col_j);
        aqk_m[i] = keep ? f32_to_bf_rne(acc_qk[m][i]) : static_cast<BF>(0);
      }
      aqk_g[tri_blk_id(I, J) * 64 + lane] =
          transpose_4x4_lg_b4s(__builtin_bit_cast(B4s, aqk_m), lr, lg);
    }
    __syncthreads();  // Phase B Barrier 1

    invert_16x16_unit_lower_hier_f32(
        smem.pb.sub.inv.diag_f32 + wave * 256, smem.pb.sub.inv.inv_f32 + wave * 256,
        smem.pb.mat_m + tri_blk_id(wave, wave) * 256,
        (wave < 3) ? (smem.pb.diag_t + wave * 256) : nullptr, lane);
    __syncthreads();  // Phase B Barrier 2

    // Stage B1: ALL 4 waves active in parallel!
    //   Waves 0..2: T_w = L_{w+1,w} @ M_{w,w} (stored transposed in tmp_blk[w]),
    //               then M_{w+1,w} = -M_{w+1,w+1} @ T_w (wave-local, 0 CTA sync!).
    //   Wave 3:     T3 = L_{2,0} @ M_{0,0}, T4 = L_{3,1} @ M_{1,1}, T5 = L_{3,0} @ M_{0,0} (stored transposed!).
    BF* tmp_blk = smem.pb.sub.tmp_blk;
    if (wave < 3) {
      const int I = wave + 1, J = wave;
      F4 lm = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(I, J) * 256,
                               smem.pb.diag_t + J * 256, lr, lg);
      BF* tb = tmp_blk + wave * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) tb[(i * 4 + lg) * 16 + lr] = f32_to_bf_rne(lm[i]);
      __builtin_amdgcn_wave_barrier();
      F4 mij = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(I, I) * 256,
                                tb, lr, lg);
      BF* dst = smem.pb.mat_m + tri_blk_id(I, J) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-mij[i]);
    } else {
      F4 t3 = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(2, 0) * 256, smem.pb.diag_t + 0 * 256, lr, lg);
      F4 t4 = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(3, 1) * 256, smem.pb.diag_t + 1 * 256, lr, lg);
      F4 t5 = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(3, 0) * 256, smem.pb.diag_t + 0 * 256, lr, lg);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int off_t = (i * 4 + lg) * 16 + lr;
        tmp_blk[3 * 256 + off_t] = f32_to_bf_rne(t3[i]);
        tmp_blk[4 * 256 + off_t] = f32_to_bf_rne(t4[i]);
        tmp_blk[5 * 256 + off_t] = f32_to_bf_rne(t5[i]);
      }
    }
    __syncthreads();  // Phase B Barrier 3

    // Stage B2: Wave 0 computes M_{2,0}; Wave 1 computes M_{3,1} then immediately M_{3,0} (0 extra CTA sync!)
    if (wave == 0) {
      F4 acc = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(2, 1) * 256, tmp_blk + 0 * 256, lr, lg);
      acc    = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(2, 2) * 256, tmp_blk + 3 * 256, lr, lg, acc);
      BF* dst = smem.pb.mat_m + tri_blk_id(2, 0) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-acc[i]);
    } else if (wave == 1) {
      F4 acc1 = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(3, 2) * 256, tmp_blk + 1 * 256, lr, lg);
      acc1    = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(3, 3) * 256, tmp_blk + 4 * 256, lr, lg, acc1);
      BF* dst1 = smem.pb.mat_m + tri_blk_id(3, 1) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst1[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-acc1[i]);
      __builtin_amdgcn_wave_barrier();
      F4 acc0 = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(3, 1) * 256, tmp_blk + 0 * 256, lr, lg);
      acc0    = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(3, 2) * 256, tmp_blk + 3 * 256, lr, lg, acc0);
      acc0    = mmac_16x16x16_nt(smem.pb.mat_m + tri_blk_id(3, 3) * 256, tmp_blk + 5 * 256, lr, lg, acc0);
      BF* dst0 = smem.pb.mat_m + tri_blk_id(3, 0) * 256;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst0[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-acc0[i]);
    }
    __syncthreads();  // Phase B Barrier 4
  }

  // =====================================================================
  // Phase C1: W_perm = M @ Kbt_T (reads L2-hot ws.W, syncs, overwrites ws.W)
  // =====================================================================
  {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;

    B4s kbt_t[2][4];
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      const int kt = wave * 2 + ki;
#pragma unroll
      for (int J = 0; J < 4; ++J) {
        kbt_t[ki][J] = w_g[(kt * 4 + J) * 64 + lane];
      }
    }
    __syncthreads();
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      const int kt = wave * 2 + ki;
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        F4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int J = 0; J <= I; ++J) {
          const B4s m_a = *reinterpret_cast<const B4s*>(
              smem.pb.mat_m + tri_blk_id(I, J) * 256 + lr * 16 + lg * 4);
          acc = mmac_bf16_16x16x16(m_a, kbt_t[ki][J], acc);
        }
        w_g[(I * 8 + kt) * 64 + lane] = f4_to_b4s(acc);
      }
    }
  }

  // =====================================================================
  // Phase C2: U_0 = M @ V_beta (wave-private 2KB v_buf -> 0 cross-wave sync!)
  // =====================================================================
  {
    const int wave = get_wave_id_uniform();
    const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg = lane >> 4;
    const int lr = lane & 15;
    BF* v_buf = smem.pb.sub.v_buf + wave * 1024;
    B4s* u0_g = KdaChunkWs::u0_ptr(ws);
    const int half = lane & 1, r_half = lane >> 1;
    const int v_lane = lane & 7, r_grp = lane >> 3;
    const int64_t t_end = t0 + L;

#pragma unroll 1
    for (int vi = 0; vi < 2; ++vi) {
      const int vt = wave * 2 + vi;
      if constexpr (kHasConv) {
        const int vr0 = v_lane * 2;
        const int gcv = (2 * a.heads + h) * kHeadDim + vt * 16 + vr0;
        const F4 cw0 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gcv) * 4);
        const F4 cw1 = *reinterpret_cast<const F4*>(a.conv_weights + static_cast<int64_t>(gcv + 1) * 4);
        const float cb0 = a.conv_bias ? a.conv_bias[gcv] : 0.f;
        const float cb1 = a.conv_bias ? a.conv_bias[gcv + 1] : 0.f;
        const int R0 = r_grp * 8;
        float a0_0 = 0.f, a0_1 = 0.f, a1_0 = 0.f, a1_1 = 0.f, a2_0 = 0.f, a2_1 = 0.f;
        if (R0 < L) {
          const B2 w0 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 3, t_end, slot, use_init_cs, gcv);
          const B2 w1 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 2, t_end, slot, use_init_cs, gcv);
          const B2 w2 = load_qkv_tap_b2(a, seq_bos, t0 + R0 - 1, t_end, slot, use_init_cs, gcv);
          a0_0 = bf_to_f32(w0[0]); a0_1 = bf_to_f32(w0[1]);
          a1_0 = bf_to_f32(w1[0]); a1_1 = bf_to_f32(w1[1]);
          a2_0 = bf_to_f32(w2[0]); a2_1 = bf_to_f32(w2[1]);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const int R = R0 + s;
          B2 vb = {0, 0};
          if (R < L) {
            const B2 w3 = *reinterpret_cast<const B2*>(a.mixed_qkv + (t0 + R) * a.qkv_stride_t + gcv);
            const float a3_0 = bf_to_f32(w3[0]), a3_1 = bf_to_f32(w3[1]);
            float o0 = fmaf(a3_0, cw0[3], fmaf(a2_0, cw0[2], fmaf(a1_0, cw0[1], fmaf(a0_0, cw0[0], cb0))));
            float o1 = fmaf(a3_1, cw1[3], fmaf(a2_1, cw1[2], fmaf(a1_1, cw1[1], fmaf(a0_1, cw1[0], cb1))));
            if (a.silu_conv) { o0 = fast_silu(o0); o1 = fast_silu(o1); }
            a0_0 = a1_0; a0_1 = a1_1; a1_0 = a2_0; a1_1 = a2_1; a2_0 = a3_0; a2_1 = a3_1;
            const float br = smem.beta[R];
            vb = pk_bf16x2(bf_to_f32(f32_to_bf_rne(o0)) * br, bf_to_f32(f32_to_bf_rne(o1)) * br);
          }
          const int J = R >> 4, r16 = R & 15;
          v_buf[vr0 * 64 + swz64_tile(vr0, J) + r16] = vb[0];
          v_buf[(vr0 + 1) * 64 + swz64_tile(vr0 + 1, J) + r16] = vb[1];
        }
      } else {
        const int k0_v = vt * 16 + half * 8;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int R = pass * 32 + r_half;
          B8 vb = {0, 0, 0, 0, 0, 0, 0, 0};
          if (R < L) {
            const B8 raw = *reinterpret_cast<const B8*>(a.v + (t0 + R) * a.v_stride_t + h * kHeadDim + k0_v);
            const float br = smem.beta[R];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const B2 p = pk_bf16x2(bf_to_f32(raw[2 * j]) * br, bf_to_f32(raw[2 * j + 1]) * br);
              vb[2 * j] = p[0]; vb[2 * j + 1] = p[1];
            }
          }
          const int J = R >> 4, r16 = R & 15;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int vr = half * 8 + j;
            v_buf[vr * 64 + swz64_tile(vr, J) + r16] = vb[j];
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
      B4s vb_t[4];
#pragma unroll
      for (int J = 0; J < 4; ++J) {
        vb_t[J] = *reinterpret_cast<const B4s*>(v_buf + lr * 64 + swz64_tile(lr, J) + lg * 4);
      }
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        F4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int J = 0; J <= I; ++J) {
          const B4s m_a = *reinterpret_cast<const B4s*>(
              smem.pb.mat_m + tri_blk_id(I, J) * 256 + lr * 16 + lg * 4);
          acc = mmac_bf16_16x16x16(m_a, vb_t[J], acc);
        }
        u0_g[(vt * 4 + I) * 64 + lane] = f4_to_b4s(acc);
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
  return;
}
#endif

#if defined(__gfx946__)
constexpr int kK1MinBlocks = 4;
#else
constexpr int kK1MinBlocks = 2;
#endif

template <bool kSafeGate>
__global__ __launch_bounds__(256, kK1MinBlocks) void kda_prefill_prepare_f1_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaChunkTask* __restrict__ tasks, uint8_t* __restrict__ ws_base) {
  kda_prefill_prepare_256t_body<false, kSafeGate>(a, plan, tasks, ws_base);
  return;
}

template <bool kSafeGate>
__global__ __launch_bounds__(256, kK1MinBlocks) void kda_prefill_prepare_conv_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaChunkTask* __restrict__ tasks, uint8_t* __restrict__ ws_base) {
  kda_prefill_prepare_256t_body<true, kSafeGate>(a, plan, tasks, ws_base);
  return;
}

// =========================================================================
// STAGE 2 Helpers (Zero-Spill Anti-LICM Software-Pipelined A1 Recurrence)
// =========================================================================
__device__ __forceinline__ void load_state_wave(
    F4 (&S_w)[8], const float* __restrict__ state_h, int v_base, int lr, int lg) {
  if (state_h == nullptr) {
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) S_w[kt] = {0.f, 0.f, 0.f, 0.f};
    return;
  }
  const float* row_p = state_h + (v_base + lr) * 128;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt)
#pragma unroll
    for (int i = 0; i < 4; ++i) S_w[kt][i] = row_p[kt * 16 + i * 4 + lg];
  return;
}

__device__ __forceinline__ void store_state_wave(
    const F4 (&S_w)[8], float* __restrict__ state_h, int v_base, int lr, int lg) {
  if (state_h == nullptr) return;
  float* row_p = state_h + (v_base + lr) * 128;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt)
#pragma unroll
    for (int i = 0; i < 4; ++i) row_p[kt * 16 + i * 4 + lg] = S_w[kt][i];
  return;
}

// Wave-local 0-extra-bank-conflict transpose + f32_to_bf_rne packing of R[16_Kin, 128_Kout]
// into seg_scan MMAC right-operand layout [8_pt][8_ok][64_lane] B4s (32 KB/seg-head, 100% bit-exact!).
// Source R_w[ok][i] on lane = lg*16 + lr holds R[Kin = pt*16 + lr, Kout = ok*16 + i*4 + lg].
// Target rb[j] on lane = lg*16 + lr holds R[Kin = pt*16 + j*4 + lg, Kout = ok*16 + lr].
__device__ __forceinline__ void store_packed_seg_r_wave(
    BF* __restrict__ my_lds, const F4 (&R_w)[8], B4s* __restrict__ seg_R_head,
    int pt, int lane, int lr, int lg) {
  const int kin_perm = ((lr & 3) << 2) | (lr >> 2);
#pragma unroll
  for (int ok_base = 0; ok_base < 8; ok_base += 4) {
#pragma unroll
    for (int ok_loc = 0; ok_loc < 4; ++ok_loc) {
      const int ok = ok_base + ok_loc;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int kout_loc = i * 4 + lg;
        const int col_swz = kin_perm ^ (((kout_loc >> 2) & 3) << 2);
        my_lds[ok_loc * 256 + kout_loc * 16 + col_swz] = f32_to_bf_rne(R_w[ok][i]);
      }
    }
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int ok_loc = 0; ok_loc < 4; ++ok_loc) {
      const int ok = ok_base + ok_loc;
      const int r_col = (lg ^ ((lr >> 2) & 3)) << 2;
      const B4s rb = *reinterpret_cast<const B4s*>(my_lds + ok_loc * 256 + lr * 16 + r_col);
      seg_R_head[(pt * 8 + ok) * 64 + lane] = rb;
    }
    __builtin_amdgcn_wave_barrier();
  }
  return;
}

__device__ __forceinline__ void transpose_u_wave_local(
    BF* __restrict__ wave_lds, const F4 (&U_w)[4], int L, B4s (&ut)[4], int lr, int lg) {
#pragma unroll
  for (int I = 0; I < 4; ++I) {
    const int R = 16 * I + lr;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int vr = i * 4 + lg;
      wave_lds[vr * 64 + swz64_tile(vr, I) + lr] =
          (R < L) ? f32_to_bf_rne(U_w[I][i]) : static_cast<BF>(0);
    }
  }
  __builtin_amdgcn_wave_barrier();
#pragma unroll
  for (int J = 0; J < 4; ++J) {
    ut[J] = *reinterpret_cast<const B4s*>(wave_lds + lr * 64 + swz64_tile(lr, J) + lg * 4);
  }
  return;
}

template <int kThreads>
__device__ __forceinline__ void coop_load_16kb(B4s* __restrict__ dst, const B4s* __restrict__ src, int tid) {
  const B8* s8 = reinterpret_cast<const B8*>(src);
  B8* d8 = reinterpret_cast<B8*>(dst);
#pragma unroll 2
  for (int idx = tid; idx < 1024; idx += kThreads) d8[idx] = s8[idx];
  return;
}

template <int kThreads>
__device__ __forceinline__ void coop_load_5kb(B4s* __restrict__ dst, const B4s* __restrict__ src, int tid) {
  const B8* s8 = reinterpret_cast<const B8*>(src);
  B8* d8 = reinterpret_cast<B8*>(dst);
  for (int idx = tid; idx < 320; idx += kThreads) d8[idx] = s8[idx];
  return;
}

template <int kThreads>
__device__ __forceinline__ void prefetch_16kb_to_reg(
    B8 (&pf)[1024 / kThreads], const B4s* __restrict__ src, int tid) {
  const B8* s8 = reinterpret_cast<const B8*>(src);
#pragma unroll
  for (int i = 0; i < 1024 / kThreads; ++i) pf[i] = s8[tid + i * kThreads];
  return;
}

template <int kThreads>
__device__ __forceinline__ void commit_16kb_to_lds(
    B4s* __restrict__ dst, const B8 (&pf)[1024 / kThreads], int tid) {
  B8* d8 = reinterpret_cast<B8*>(dst);
#pragma unroll
  for (int i = 0; i < 1024 / kThreads; ++i) d8[tid + i * kThreads] = pf[i];
  return;
}

#if defined(__gfx946__)
using lds_s16_ptr = short __attribute__((address_space(3)))*;

__device__ __forceinline__ int mls_swz_b4s(int lin_idx) {
  return lin_idx ^ (((lin_idx >> 5) & 0xF) << 1);
}

// Verified gfx946 hardware MLS_32x32_b16 (bps=true, L1-bypass) 16 KB async HBM->LDS loader.
// Requires lds_dst to be 4096-byte aligned in LDS (alignas(4096)) so physical Addr[11:8] matches mls_swz_b4s!
template <int kWaves>
__device__ __forceinline__ void mls_load_16kb_946(
    B4s* __restrict__ lds_dst, const B4s* __restrict__ g_src, int wave_id) {
  if constexpr (kWaves == 8) {
    const uint64_t a = reinterpret_cast<uint64_t>(g_src + wave_id * 256);
    const I32x4 rsrc = {static_cast<int>(a & 0xFFFFFFFFu), static_cast<int>(a >> 32), 32, 0};
    __builtin_hcu_matrix_load_32x32_b16(
        rsrc, (lds_s16_ptr)&lds_dst[wave_id * 256], 0, true, false, false, false, true);
  } else if constexpr (kWaves == 4) {
    const uint64_t a0 = reinterpret_cast<uint64_t>(g_src + wave_id * 256);
    const uint64_t a1 = reinterpret_cast<uint64_t>(g_src + (wave_id + 4) * 256);
    const I32x4 r0 = {static_cast<int>(a0 & 0xFFFFFFFFu), static_cast<int>(a0 >> 32), 32, 0};
    const I32x4 r1 = {static_cast<int>(a1 & 0xFFFFFFFFu), static_cast<int>(a1 >> 32), 32, 0};
    __builtin_hcu_matrix_load_32x32_b16(
        r0, (lds_s16_ptr)&lds_dst[wave_id * 256], 0, true, false, false, false, true);
    __builtin_hcu_matrix_load_32x32_b16(
        r1, (lds_s16_ptr)&lds_dst[(wave_id + 4) * 256], 0, true, false, false, false, true);
  } else if constexpr (kWaves == 16) {
    if (wave_id < 8) {
      const uint64_t a = reinterpret_cast<uint64_t>(g_src + wave_id * 256);
      const I32x4 rsrc = {static_cast<int>(a & 0xFFFFFFFFu), static_cast<int>(a >> 32), 32, 0};
      __builtin_hcu_matrix_load_32x32_b16(
          rsrc, (lds_s16_ptr)&lds_dst[wave_id * 256], 0, true, false, false, false, true);
    }
  }
  return;
}

// Zero-LDS direct matrix_store_32x16_b16 (t=true, m_pad=16) for aligned output,
// with automatic lts=true -> my_lds fallback for odd unaligned out_stride_t.
__device__ __forceinline__ void store_out_64x16_wave_946(
    const F4 (&acc)[4], BF* __restrict__ my_lds, BF* __restrict__ out_base,
    int64_t out_stride_t, int L, int lane, int lr, int lg) {
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(out_base) & 15u) == 0u) && ((out_stride_t & 7) == 0);
  if (aligned) {
#pragma unroll
    for (int I = 0; I < 4; ++I) {
      const int row0 = I * 16;
      if (row0 < L) {
        const int valid_r = (L - row0 < 16) ? (L - row0) : 16;
        store_16x16_lts1_direct_946(acc[I], out_base + static_cast<int64_t>(row0) * out_stride_t,
                                    out_stride_t, valid_r, lane);
      }
    }
  } else {
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int I = 0; I < 4; ++I) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int R = 16 * I + lg + i * 4;
        my_lds[R * 16 + lr] = f32_to_bf_rne(acc[I][i]);
      }
    }
    __builtin_amdgcn_wave_barrier();
    const int half_l = lane & 1, r_half = lane >> 1;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int R = pass * 32 + r_half;
      if (R < L) {
        *reinterpret_cast<B8*>(out_base + static_cast<int64_t>(R) * out_stride_t + half_l * 8) =
            *reinterpret_cast<const B8*>(my_lds + R * 16 + half_l * 8);
      }
    }
  }
}
#endif

// =========================================================================
// STAGE 2 (K2 Direct): Zero-Spill Anti-LICM Software-Pipelined Recurrence
//   - gfx938: BV=64 30 KB LDS (2 CTAs/CU), BV=128 38.4 KB LDS (1 CTA/CU), 6 barriers/chunk
//   - gfx946: Ping-Pong buf_x[2] (55 KB BV128 / 47 KB BV64 -> 2 CTAs/CU = 16W/CU!),
//             3 barriers/chunk + zero-LDS matrix_store_32x16_b16!
// =========================================================================
#if defined(__gfx946__)
template <int kBV>
__global__ __launch_bounds__(kBV * 4, 2) void kda_prefill_recurrence_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const int* __restrict__ seq_chunk_bases,
    const int* __restrict__ direct_seq_order,
    const uint8_t* __restrict__ ws_base) {
  if (plan->total_chunks <= 0 || plan->use_cp || plan->use_fused || plan->bv != kBV) return;
  constexpr int kNumVTiles = kHeadDim / kBV;
  constexpr int kWaves = kBV / 16;
  constexpr int kThreads = kBV * 4;

  const int bid = blockIdx.x;
  const int v_tile = (kNumVTiles == 1) ? 0 : (bid % kNumVTiles);
  const int sh = (kNumVTiles == 1) ? bid : (bid / kNumVTiles);
  const int seq_rank = sh / a.heads;
  const int h = sh % a.heads;
  if (seq_rank >= a.num_seqs) return;
  const int seq_id = direct_seq_order ? direct_seq_order[seq_rank] : seq_rank;
  if (seq_id >= a.num_seqs) return;

  const int64_t bos = a.cu_seqlens ? a.cu_seqlens[seq_id] : 0;
  const int64_t eos = a.cu_seqlens ? a.cu_seqlens[seq_id + 1] : a.total_tokens;
  const int64_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int slot = a.state_ids ? a.state_ids[seq_id] : seq_id;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);

  const int v_tile_base = v_tile * kBV;
  if (!valid_slot && a.state_ids != nullptr) {
    const int wave0 = get_wave_id_uniform();
    const int lane0 = static_cast<int>(threadIdx.x) & 63;
    for (int64_t t = bos + wave0; t < eos; t += kWaves) {
      for (int d = lane0; d < kBV; d += 64) {
        a.out[t * a.out_stride_t + h * kHeadDim + v_tile_base + d] = static_cast<BF>(0);
      }
    }
    return;
  }

  alignas(4096) __shared__ B4s buf_x[2][32 * 64];    // 32,768 B (4KB-aligned MLS Ping-Pong W/Q/K_tail)
  alignas(16) __shared__ BF wave_buf[kWaves * 1024]; // 16,384 B (BV128) / 8,192 B (BV64)
  alignas(16) __shared__ B4s tri_lds[10 * 64];       //  5,120 B (A_qk, overwritten safely in Phase 3)
  alignas(16) __shared__ float d_lds[2][128];        //  1,024 B (total BV128: 55,296 B <= 64 KB -> 2 CTAs/CU!)

  F4 S_w[8];
  {
    const int wave0 = get_wave_id_uniform();
    const int lane0 = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    const float* init_h =
        (a.initial_state != nullptr && valid_slot)
            ? (a.initial_state + static_cast<int64_t>(slot) * a.init_state_slot_stride +
               static_cast<int64_t>(h) * kHeadDim * kHeadDim)
            : nullptr;
    load_state_wave(S_w, init_h, v_tile_base + wave0 * 16, lr0, lg0);
  }

  const int chunk_base = seq_chunk_bases[seq_id];
  const int num_chunks = static_cast<int>((seq_len + kChunkSize - 1) / kChunkSize);

  if (num_chunks > 0) {
    const int wave0 = get_wave_id_uniform();
    const int tid0 = hide_licm(static_cast<int>(threadIdx.x));
    const uint8_t* ws0 = ws_base + static_cast<size_t>(chunk_base * a.heads + h) * KdaChunkWs::kBytesPerChunk;
    mls_load_16kb_946<kWaves>(buf_x[0], KdaChunkWs::w_cptr(ws0), wave0);
    coop_load_5kb<kThreads>(tri_lds, KdaChunkWs::aqk_cptr(ws0), tid0);
    if (tid0 < 128) d_lds[0][tid0] = KdaChunkWs::dlast_cptr(ws0)[tid0];
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
  }

  for (int c = 0; c < num_chunks; ++c) {
    const int s0 = c & 1;
    const int s1 = s0 ^ 1;
    const int64_t t0 = bos + static_cast<int64_t>(c) * kChunkSize;
    const int L = static_cast<int>((eos - t0 < kChunkSize) ? (eos - t0) : kChunkSize);
    const uint8_t* ws = ws_base + static_cast<size_t>((chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;

    B4s ut[4];
    {
      const int wave_s = get_wave_id_uniform();
      const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int vt_idx = (v_tile_base + wave_s * 16) >> 4;
      BF* my_lds = wave_buf + wave_s * 1024;

      // Async MLS_32x32_b16(bps=true) prefetch of Q into buf_x[s1] (0 prefetch VGPRs, 0 L1 pollution!)
      mls_load_16kb_946<kWaves>(buf_x[s1], KdaChunkWs::q_cptr(ws), wave_s);

      // Exact zero-ALU constant-offset swizzle: mls_swz_b4s((I*8+kt)*64 + lane_s) == (I*8+kt)*64 + (lane_base ^ (kt<<2))!
      const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
        const int lswz_kt = lane_base ^ (kt << 2);
#pragma unroll
        for (int I = 0; I < 4; ++I)
          acc[I] = mmac_bf16_16x16x16(buf_x[s0][(I * 8 + kt) * 64 + lswz_kt], sb, acc[I]);
      }

      const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        const B4 u0_b = __builtin_bit_cast(B4, u0_g[(vt_idx * 4 + I) * 64 + lane_s]);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[I][i] = bf_to_f32(u0_b[i]) - acc[I][i];
      }
      transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
      asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
      __syncthreads();  // Barrier 1/3: buf_x[s1]=Q ready, buf_x[s0] free!
    }

    {
      const int wave_s = get_wave_id_uniform();
      const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int v_global = v_tile_base + wave_s * 16;
      BF* my_lds = wave_buf + wave_s * 1024;

      mls_load_16kb_946<kWaves>(buf_x[s0], KdaChunkWs::ktail_cptr(ws), wave_s);

      const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
        const int lswz_kt = lane_base ^ (kt << 2);
#pragma unroll
        for (int I = 0; I < 4; ++I)
          acc[I] = mmac_bf16_16x16x16_lts1(buf_x[s1][(I * 8 + kt) * 64 + lswz_kt], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int J = 0; J <= I; ++J)
          acc[I] = mmac_bf16_16x16x16_lts1(tri_lds[tri_blk_id(I, J) * 64 + lane_s], ut[J], acc[I]);

      // Wait for buf_x[s0]=Ktail MLS BEFORE store_out so output matrix_store streams asynchronously in Stage 3!
      asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
      store_out_64x16_wave_946(
          acc, my_lds, a.out + t0 * a.out_stride_t + h * kHeadDim + v_global,
          a.out_stride_t, L, lane_s, lr_s, lg_s);
      __syncthreads();  // Barrier 2/3: buf_x[s0]=Ktail ready, buf_x[s1] & tri_lds free!
    }

    {
      const int wave_s = get_wave_id_uniform();
      const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int tid_s = wave_s * 64 + lane_s;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const bool has_next = (c + 1 < num_chunks);
      const uint8_t* ws_next = has_next
          ? (ws_base + static_cast<size_t>((chunk_base + c + 1) * a.heads + h) * KdaChunkWs::kBytesPerChunk)
          : nullptr;

      if (has_next) {
        mls_load_16kb_946<kWaves>(buf_x[s1], KdaChunkWs::w_cptr(ws_next), wave_s);
      }
      const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
      int lswz_j[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) lswz_j[m] = lane_base ^ (m << 2);
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) S_w[kt][i] *= d_lds[s0][kt * 16 + i * 4 + lg_s];
        const int j_base = (kt & 1) << 2;
#pragma unroll
        for (int J = 0; J < 4; ++J)
          S_w[kt] = mmac_bf16_16x16x16(ut[J], buf_x[s0][(kt * 4 + J) * 64 + lswz_j[j_base + J]], S_w[kt]);
      }
      if (c == 0 && a.track_state != nullptr) {
        float* tr_h = a.track_state +
                      (static_cast<int64_t>(seq_id) * a.heads + h) * kHeadDim * kHeadDim;
        store_state_wave(S_w, tr_h, v_tile_base + wave_s * 16, lr_s, lg_s);
      }
      if (a.track_chunk_to_slot != nullptr && a.final_state != nullptr) {
        const int tslot = a.track_chunk_to_slot[chunk_base + c];
        const bool tvalid =
            (a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots);
        if (tvalid) {
          float* tr_h = a.final_state +
                        static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                        static_cast<int64_t>(h) * kHeadDim * kHeadDim;
          store_state_wave(S_w, tr_h, v_tile_base + wave_s * 16, lr_s, lg_s);
        }
      }
      if (has_next) {
        coop_load_5kb<kThreads>(tri_lds, KdaChunkWs::aqk_cptr(ws_next), tid_s);
        if (tid_s < 128) d_lds[s1][tid_s] = KdaChunkWs::dlast_cptr(ws_next)[tid_s];
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __syncthreads();  // Barrier 3/3: buf_x[s1]=W_next, tri_lds, d_lds[s1] ready!
      }
    }
  }

  if (a.final_state != nullptr && valid_slot) {
    const int wave_e = get_wave_id_uniform();
    const int lane_e = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
    float* fin_h = a.final_state +
                   static_cast<int64_t>(slot) * a.final_state_slot_stride +
                   static_cast<int64_t>(h) * kHeadDim * kHeadDim;
    store_state_wave(S_w, fin_h, v_tile_base + wave_e * 16, lr_e, lg_e);
  }
}
#else
template <int kBV>
__global__ __launch_bounds__(kBV * 4, (kBV == 64) ? 2 : 1) void kda_prefill_recurrence_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const int* __restrict__ seq_chunk_bases,
    const int* __restrict__ direct_seq_order,
    const uint8_t* __restrict__ ws_base) {
  if (plan->total_chunks <= 0 || plan->use_cp || plan->use_fused || plan->bv != kBV) return;
  constexpr int kNumVTiles = kHeadDim / kBV;
  constexpr int kWaves = kBV / 16;
  constexpr int kThreads = kBV * 4;
  constexpr int kPfVecs = 1024 / kThreads;

  int task_id = blockIdx.x;
  if constexpr (kBV == 64) {
    const int grid_total = a.num_seqs * a.heads * kNumVTiles;
    const int ecus = plan->effective_cus;
    if (a.num_seqs > 1 && ecus > 0 && grid_total > ecus && grid_total <= 2 * ecus) {
      const int over = grid_total - ecus;
      if (task_id < over) {
        task_id = (grid_total - 2 * over) + task_id;
      } else if (task_id < ecus) {
        task_id = task_id - over;
      } else {
        task_id = (grid_total - 1) - (task_id - ecus);
      }
    }
  }
  const int v_tile = (kNumVTiles == 1) ? 0 : (task_id % kNumVTiles);
  const int sh = (kNumVTiles == 1) ? task_id : (task_id / kNumVTiles);
  const int seq_rank = sh / a.heads;
  const int h = sh % a.heads;
  if (seq_rank >= a.num_seqs) return;
  const int seq_id = direct_seq_order ? direct_seq_order[seq_rank] : seq_rank;
  if (seq_id >= a.num_seqs) return;

  const int64_t bos = a.cu_seqlens ? a.cu_seqlens[seq_id] : 0;
  const int64_t eos = a.cu_seqlens ? a.cu_seqlens[seq_id + 1] : a.total_tokens;
  const int64_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int slot = a.state_ids ? a.state_ids[seq_id] : seq_id;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);

  const int v_tile_base = v_tile * kBV;
  if (!valid_slot && a.state_ids != nullptr) {
    const int tid0 = threadIdx.x;
    const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
    for (int64_t t = bos + wave0; t < eos; t += kWaves) {
      for (int d = lane0; d < kBV; d += 64) {
        a.out[t * a.out_stride_t + h * kHeadDim + v_tile_base + d] = static_cast<BF>(0);
      }
    }
    return;
  }

  alignas(16) __shared__ B4s buf_x[32 * 64];         // 16,384 B (W -> Q -> K_tail)
  alignas(16) __shared__ BF wave_buf[kWaves * 1024]; //  8,192 B (BV=64) / 16,384 B (BV=128)
  alignas(16) __shared__ B4s tri_lds[10 * 64];       //  5,120 B (A_qk)
  alignas(16) __shared__ float d_lds[128];           //    512 B (30,208 B / 38,400 B total!)

  F4 S_w[8];
  {
    const int tid0 = hide_licm(static_cast<int>(threadIdx.x));
    const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    const float* init_h =
        (a.initial_state != nullptr && valid_slot)
            ? (a.initial_state + static_cast<int64_t>(slot) * a.init_state_slot_stride +
               static_cast<int64_t>(h) * kHeadDim * kHeadDim)
            : nullptr;
    load_state_wave(S_w, init_h, v_tile_base + wave0 * 16, lr0, lg0);
  }

  const int chunk_base = seq_chunk_bases[seq_id];
  const int num_chunks = static_cast<int>((seq_len + kChunkSize - 1) / kChunkSize);

  if (num_chunks > 0) {
    const int tid0 = hide_licm(static_cast<int>(threadIdx.x));
    const uint8_t* ws0 = ws_base + static_cast<size_t>(chunk_base * a.heads + h) * KdaChunkWs::kBytesPerChunk;
    coop_load_16kb<kThreads>(buf_x, KdaChunkWs::w_cptr(ws0), tid0);
    coop_load_5kb<kThreads>(tri_lds, KdaChunkWs::aqk_cptr(ws0), tid0);
    if (tid0 < 128) d_lds[tid0] = KdaChunkWs::dlast_cptr(ws0)[tid0];
    __syncthreads();
  }

  for (int c = 0; c < num_chunks; ++c) {
    const int64_t t0 = bos + static_cast<int64_t>(c) * kChunkSize;
    const int L = static_cast<int>((eos - t0 < kChunkSize) ? (eos - t0) : kChunkSize);
    const uint8_t* ws = ws_base + static_cast<size_t>((chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;

    B4s ut[4];
    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int vt_idx = (v_tile_base + wave_s * 16) >> 4;
      BF* my_lds = wave_buf + wave_s * 1024;

      B8 pf[kPfVecs];
      prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::q_cptr(ws), tid_s);
      pin_b8(pf[0]);

      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }

      const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        const B4 u0_b = __builtin_bit_cast(B4, u0_g[(vt_idx * 4 + I) * 64 + lane_s]);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[I][i] = bf_to_f32(u0_b[i]) - acc[I][i];
      }
      transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
      __syncthreads();
      commit_16kb_to_lds<kThreads>(buf_x, pf, tid_s);
      __syncthreads();
    }

    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int v_global = v_tile_base + wave_s * 16;
      BF* my_lds = wave_buf + wave_s * 1024;

      B8 pf[kPfVecs];
      prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::ktail_cptr(ws), tid_s);
      pin_b8(pf[0]);

      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int J = 0; J <= I; ++J)
          acc[I] = mmac_bf16_16x16x16(tri_lds[tri_blk_id(I, J) * 64 + lane_s], ut[J], acc[I]);
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        const int R = 16 * I + lr_s;
#pragma unroll
        for (int i = 0; i < 4; ++i) my_lds[R * 16 + i * 4 + lg_s] = f32_to_bf_rne(acc[I][i]);
      }
      __builtin_amdgcn_wave_barrier();
      const int half_l = lane_s & 1, r_half = lane_s >> 1, k0_v = v_global + half_l * 8;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int R = pass * 32 + r_half;
        if (R < L) {
          *reinterpret_cast<B8*>(a.out + (t0 + R) * a.out_stride_t + h * kHeadDim + k0_v) =
              *reinterpret_cast<const B8*>(my_lds + R * 16 + half_l * 8);
        }
      }
      __syncthreads();
      commit_16kb_to_lds<kThreads>(buf_x, pf, tid_s);
      __syncthreads();
    }

    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const bool has_next = (c + 1 < num_chunks);
      const uint8_t* ws_next = has_next
          ? (ws_base + static_cast<size_t>((chunk_base + c + 1) * a.heads + h) * KdaChunkWs::kBytesPerChunk)
          : nullptr;

      B8 pf[kPfVecs];
      if (has_next) {
        prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::w_cptr(ws_next), tid_s);
        pin_b8(pf[0]);
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) S_w[kt][i] *= d_lds[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) S_w[kt] = mmac_bf16_16x16x16(ut[J], buf_x[(kt * 4 + J) * 64 + lane_s], S_w[kt]);
      }
      pin_f4(S_w[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) S_w[kt][i] *= d_lds[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) S_w[kt] = mmac_bf16_16x16x16(ut[J], buf_x[(kt * 4 + J) * 64 + lane_s], S_w[kt]);
      }
      if (c == 0 && a.track_state != nullptr) {
        float* tr_h = a.track_state +
                      (static_cast<int64_t>(seq_id) * a.heads + h) * kHeadDim * kHeadDim;
        store_state_wave(S_w, tr_h, v_tile_base + wave_s * 16, lr_s, lg_s);
      }
      if (a.track_chunk_to_slot != nullptr && a.final_state != nullptr) {
        const int tslot = a.track_chunk_to_slot[chunk_base + c];
        const bool tvalid =
            (a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots);
        if (tvalid) {
          float* tr_h = a.final_state +
                        static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                        static_cast<int64_t>(h) * kHeadDim * kHeadDim;
          store_state_wave(S_w, tr_h, v_tile_base + wave_s * 16, lr_s, lg_s);
        }
      }
      if (has_next) {
        __syncthreads();
        commit_16kb_to_lds<kThreads>(buf_x, pf, tid_s);
        coop_load_5kb<kThreads>(tri_lds, KdaChunkWs::aqk_cptr(ws_next), tid_s);
        if (tid_s < 128) d_lds[tid_s] = KdaChunkWs::dlast_cptr(ws_next)[tid_s];
        __syncthreads();
      }
    }
  }

  if (a.final_state != nullptr && valid_slot) {
    const int tid_e = hide_licm(static_cast<int>(threadIdx.x));
    const int wave_e = tid_e >> 6, lane_e = tid_e & 63;
    const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
    float* fin_h = a.final_state +
                   static_cast<int64_t>(slot) * a.final_state_slot_stride +
                   static_cast<int64_t>(h) * kHeadDim * kHeadDim;
    store_state_wave(S_w, fin_h, v_tile_base + wave_e * 16, lr_e, lg_e);
  }
}
#endif

// =========================================================================
// gfx946 ZERO-WORKSPACE SINGLE-KERNEL FUSED PREFILL (512t = 8 Waves, BV=128):
//   - Eliminates 100% of K1 <-> K2 HBM Workspace traffic (-874 MB @ 32K H12 = -63% HBM!)
//   - Exact <= 64 KB LDS (65,280 B) -> 2 CTAs/CU = 16 Waves/CU = 128 VGPR/wave, 0 Spill!
//   - Full 256B/row coalesced B8 loads for Q, K, A, V + zero-LDS matrix_store_32x16_b16 Out!
//   - Persistent S_w[8] (32 VGPR/wave) + in-place upper-tri FP32 16x16 block inverse!
// =========================================================================
struct Fused946LDS {
  alignas(16) B4s w_lds[32 * 64];     // 16,384 B (Step0 raw_buf -> Kbt_T -> W -> V_swz -> wave_buf!)
  alignas(16) B4s q_lds[32 * 64];     // 16,384 B (Q_perm)
  alignas(16) B4s kt_lds[32 * 64];    // 16,384 B (K_tail)
  alignas(16) float beta[64];         //    256 B
  alignas(16) float d_lds[128];       //    512 B
  alignas(16) float tau[8 * 32];      //  1,024 B (8 waves x 32 dims per kb)
  union {
    struct {
      alignas(16) BF slot_qr[64 * 32]; // 4,096 B
      alignas(16) BF slot_kr[64 * 32]; // 4,096 B
      alignas(16) BF slot_ke[64 * 32]; // 4,096 B
      alignas(16) float facd[4 * 32];  //   512 B
    } pa;                              // 12,800 B
    struct {
      alignas(16) B4s aqk_lds[10 * 64]; // 5,120 B
      alignas(16) BF mat_m[10 * 256];   // 5,120 B
      union {
        alignas(16) float diag_inv[4 * 256]; // 4,096 B (in-place lower L + upper M^T!)
        alignas(16) BF tmp_blk[6 * 256];     // 3,072 B
      } sub;
    } pb;                              // 14,336 B
  } u;
};
static_assert(sizeof(Fused946LDS) <= 65536, "Fused946LDS must fit <= 64 KB for 2 CTAs/CU on gfx946!");

template <bool kSafeGate>
__global__ __launch_bounds__(512, 2) void kda_prefill_fused_946_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan) {
#if defined(__gfx946__)
  if (plan->total_chunks <= 0 || !plan->use_fused) return;
  const int sh = static_cast<int>(blockIdx.x);
  const int seq_id = sh / a.heads;
  const int h = sh % a.heads;
  if (seq_id >= a.num_seqs) return;

  const int64_t bos = a.cu_seqlens ? a.cu_seqlens[seq_id] : 0;
  const int64_t eos = a.cu_seqlens ? a.cu_seqlens[seq_id + 1] : a.total_tokens;
  const int64_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int slot = a.state_ids ? a.state_ids[seq_id] : seq_id;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);

  if (!valid_slot && a.state_ids != nullptr) {
    const int w0 = get_wave_id_uniform();
    const int lane0 = static_cast<int>(threadIdx.x) & 63;
    for (int64_t t = bos + w0; t < eos; t += 8) {
      for (int d = lane0; d < 128; d += 64) {
        a.out[t * a.out_stride_t + h * kHeadDim + d] = static_cast<BF>(0);
      }
    }
    return;
  }

  __shared__ Fused946LDS smem;
  const float a_exp = fast_expf_safe(a.A_log[h]);

  F4 S_w[8];
  {
    const int w0 = get_wave_id_uniform();
    const int lane0 = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    const float* init_h =
        (a.initial_state != nullptr && valid_slot)
            ? (a.initial_state + static_cast<int64_t>(slot) * a.init_state_slot_stride +
               static_cast<int64_t>(h) * kHeadDim * kHeadDim)
            : nullptr;
    load_state_wave(S_w, init_h, w0 * 16, lr0, lg0);
  }

  const int num_chunks = static_cast<int>((seq_len + kChunkSize - 1) / kChunkSize);
  for (int c = 0; c < num_chunks; ++c) {
    const int64_t t0 = bos + static_cast<int64_t>(c) * kChunkSize;
    const int L = static_cast<int>((eos - t0 < kChunkSize) ? (eos - t0) : kChunkSize);

    // -----------------------------------------------------------------
    // Step 0: Full 256B/row Coalesced Load Q, K, A + L2Norm (24 VGPRs!)
    // -----------------------------------------------------------------
    B2 q_hat[2][4], k_hat[2][4], a_hat[2][4];
    {
      const int w = get_wave_id_uniform();
      const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg = lane >> 4, lr = lane & 15;
      BF* raw_w = reinterpret_cast<BF*>(smem.w_lds) + w * 1024;  // 8 rows x 128 BF16 (2 KB wave-private)

      auto load_256b_to_hat = [&](const BF* src, int64_t stride, bool do_norm,
                                  float scale_mul, B2 (&dst_hat)[2][4]) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r_loc = p * 4 + lg;
          const int R = w * 8 + r_loc;
          B8 vec = {0, 0, 0, 0, 0, 0, 0, 0};
          if (R < L) {
            vec = *reinterpret_cast<const B8*>(src + (t0 + R) * stride + h * kHeadDim + lr * 8);
            if (do_norm) {
              float s_sq = 0.f;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const float vf = bf_to_f32(vec[j]);
                s_sq = fmaf(vf, vf, s_sq);
              }
              const float rn = __builtin_amdgcn_rsqf(dpp_sum16(s_sq) + 1e-6f) * scale_mul;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const B2 pr = pk_bf16x2(bf_to_f32(vec[2 * j]) * rn, bf_to_f32(vec[2 * j + 1]) * rn);
                vec[2 * j] = pr[0]; vec[2 * j + 1] = pr[1];
              }
            }
          }
          *reinterpret_cast<B8*>(raw_w + r_loc * 128 + ((lr ^ r_loc) * 8)) = vec;
        }
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r_loc = lg * 2 + i;
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const int col = kb * 32 + lr * 2;
            const int blk8 = col >> 3, off8 = col & 7;
            dst_hat[i][kb] = *reinterpret_cast<const B2*>(
                raw_w + r_loc * 128 + ((blk8 ^ r_loc) * 8) + off8);
          }
        }
        __builtin_amdgcn_wave_barrier();
      };

      load_256b_to_hat(a.q, a.q_stride_t, true, a.q_scale, q_hat);
      load_256b_to_hat(a.k, a.k_stride_t, true, 1.0f, k_hat);
      load_256b_to_hat(a.a, a.a_stride_t, false, 1.0f, a_hat);

      if (lr == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int R = w * 8 + lg * 2 + i;
          float bv = 0.f;
          if (R < L) {
            const float b_raw = bf_to_f32(a.b[(t0 + R) * a.b_stride_t + h]);
            bv = (a.beta_sigmoid ? fast_sigmoid(b_raw) : b_raw) * a.beta_scale;
          }
          smem.beta[R] = bv;
        }
      }
      __syncthreads();  // beta ready, w_lds free for Phase A Kbt_T!
    }

    // -----------------------------------------------------------------
    // Phase A: 4 K-Blocks (8 Waves, 2 rows/lane -> A_kk, A_qk, q_lds, w_lds, kt_lds)
    // -----------------------------------------------------------------
    F4 acc_kk[2];
    F4 acc_qk[2];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int w = get_wave_id_uniform();
      const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg = lane >> 4, lr = lane & 15;
      const int k2_loc = lr * 2;
      const int k2_abs = kb * 32 + k2_loc;
      const int kt2_w = k2_loc >> 4;
      const int off2 = k2_loc & 15;

      const F2 dt = *reinterpret_cast<const F2*>(a.dt_bias + h * kHeadDim + k2_abs);
      float lam[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int R = w * 8 + lg * 2 + i;
        if (R < L) {
          lam[i][0] = compute_log_decay<kSafeGate>(bf_to_f32(a_hat[i][kb][0]) + dt[0], a_exp, a.lower_bound) * kLog2E;
          lam[i][1] = compute_log_decay<kSafeGate>(bf_to_f32(a_hat[i][kb][1]) + dt[1], a_exp, a.lower_bound) * kLog2E;
        } else {
          lam[i][0] = 0.f; lam[i][1] = 0.f;
        }
      }
      lam[1][0] += lam[0][0];
      lam[1][1] += lam[0][1];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float excl, inc, tw_unused;
        scan4_quarters_f32(lam[1][j], lr, lg, excl, inc, tw_unused);
        lam[0][j] += excl;
        lam[1][j] += excl;
        if (lg == 3) smem.tau[w * 32 + k2_loc + j] = inc;
      }
      __syncthreads();  // Barrier A1: tau[0..7] ready!

      const int I_blk = w >> 1;
      const int sub8 = w & 1;
      float prev8[2], tot16[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float t_lo = smem.tau[(2 * I_blk) * 32 + k2_loc + j];
        tot16[j] = t_lo + smem.tau[(2 * I_blk + 1) * 32 + k2_loc + j];
        prev8[j] = sub8 ? t_lo : 0.f;
        if (sub8 == 0 && lg == 3) {
          smem.u.pa.facd[I_blk * 32 + k2_loc + j] = fast_exp2f(fminf(-tot16[j], 118.f));
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int R = w * 8 + lg * 2 + i;
        const int lds_off = R * 32 + swz32_tile(R, kt2_w) + off2;
        const float l0 = prev8[0] + lam[i][0], l1 = prev8[1] + lam[i][1];
        const float e0 = fast_exp2f(l0), e1 = fast_exp2f(l1);
        const float g0 = fast_exp2f(tot16[0] - l0), g1 = fast_exp2f(tot16[1] - l1);
        const float q0 = bf_to_f32(q_hat[i][kb][0]), q1 = bf_to_f32(q_hat[i][kb][1]);
        const float k0 = bf_to_f32(k_hat[i][kb][0]), k1 = bf_to_f32(k_hat[i][kb][1]);
        *reinterpret_cast<B2*>(smem.u.pa.slot_qr + lds_off) = pk_bf16x2(q0 * e0, q1 * e1);
        *reinterpret_cast<B2*>(smem.u.pa.slot_kr + lds_off) = pk_bf16x2(k0 * e0, k1 * e1);
        *reinterpret_cast<B2*>(smem.u.pa.slot_ke + lds_off) = pk_bf16x2(k0 * g0, k1 * g1);
      }
      if (w == 0 && lane < 32) {
        float tot_d = 0.f;
#pragma unroll
        for (int t_w = 0; t_w < 8; ++t_w) tot_d += smem.tau[t_w * 32 + lane];
        smem.d_lds[kb * 32 + lane] = fast_exp2f(tot_d);
      }
      __syncthreads();  // Barrier A2: slot_qr/kr/ke + facd ready!

      const bool zinit = (kb == 0);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int b_id = w + m * 8;
        if (b_id >= 10) break;
        if (b_id < 4) {
          const int I = b_id;
          mmac_16x16_k32_dual_acc<1>(smem.u.pa.slot_kr, smem.u.pa.slot_qr, smem.u.pa.slot_ke,
                                     smem.u.pa.facd + I * 32, nullptr, 16 * I, 16 * I, lr, lg,
                                     zinit, acc_kk[m], acc_qk[m]);
        } else if (b_id < 7) {
          const int I = b_id - 3, J = I - 1;
          mmac_16x16_k32_dual_acc<0>(smem.u.pa.slot_kr, smem.u.pa.slot_qr, smem.u.pa.slot_ke,
                                     nullptr, nullptr, 16 * I, 16 * J, lr, lg,
                                     zinit, acc_kk[m], acc_qk[m]);
        } else if (b_id == 7) {
          mmac_16x16_k32_dual_acc<3>(smem.u.pa.slot_kr, smem.u.pa.slot_qr, smem.u.pa.slot_ke,
                                     smem.tau + 2 * 32, smem.tau + 3 * 32, 32, 0, lr, lg,
                                     zinit, acc_kk[m], acc_qk[m]);
        } else if (b_id == 8) {
          mmac_16x16_k32_dual_acc<3>(smem.u.pa.slot_kr, smem.u.pa.slot_qr, smem.u.pa.slot_ke,
                                     smem.tau + 4 * 32, smem.tau + 5 * 32, 48, 16, lr, lg,
                                     zinit, acc_kk[m], acc_qk[m]);
        } else {
          mmac_16x16_k32_dual_acc<4>(smem.u.pa.slot_kr, smem.u.pa.slot_qr, smem.u.pa.slot_ke,
                                     smem.tau + 2 * 32, smem.tau + 4 * 32, 48, 0, lr, lg,
                                     zinit, acc_kk[m], acc_qk[m]);
        }
      }
      __builtin_hcu_sched_barrier(0);

      // 8-wave 100%-balanced write to on-chip q_lds, w_lds (Kbt_T), kt_lds (K_tail)
      {
        const int J = w >> 1;
        const int kt2 = w & 1;
        const int kt = kb * 2 + kt2;
        const int k4 = kt2 * 16 + lg * 4;
        float ec_g[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float carry = 0.f;
          if (J > 0) carry += smem.tau[0 * 32 + k4 + j] + smem.tau[1 * 32 + k4 + j];
          if (J > 1) carry += smem.tau[2 * 32 + k4 + j] + smem.tau[3 * 32 + k4 + j];
          if (J > 2) carry += smem.tau[4 * 32 + k4 + j] + smem.tau[5 * 32 + k4 + j];
          ec_g[j] = fast_exp2f(carry);
        }
        const int Rq = 16 * J + lr;
        const B4 qr = *reinterpret_cast<const B4*>(
            smem.u.pa.slot_qr + Rq * 32 + swz32_tile(Rq, kt2) + lg * 4);
        F4 qsc = {bf_to_f32(qr[0]) * ec_g[0], bf_to_f32(qr[1]) * ec_g[1],
                  bf_to_f32(qr[2]) * ec_g[2], bf_to_f32(qr[3]) * ec_g[3]};
        smem.q_lds[(J * 8 + kt) * 64 + lane] = transpose_4x4_lg_b4s(f4_to_b4s(qsc), lr, lg);

        const int kl = kt2 * 16 + lr;
        const float t01 = smem.tau[0 * 32 + kl] + smem.tau[1 * 32 + kl];
        const float t23 = smem.tau[2 * 32 + kl] + smem.tau[3 * 32 + kl];
        const float t45 = smem.tau[4 * 32 + kl] + smem.tau[5 * 32 + kl];
        const float t67 = smem.tau[6 * 32 + kl] + smem.tau[7 * 32 + kl];
        const float carry_lr = (J == 0) ? 0.f : ((J == 1) ? t01 : ((J == 2) ? (t01 + t23) : (t01 + t23 + t45)));
        const float tail_lr  = (J < 3 ? t67 : 0.f) + (J < 2 ? t45 : 0.f) + (J < 1 ? t23 : 0.f);
        const float ec_lr = fast_exp2f(carry_lr);
        F4 kbf;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int Row = 16 * J + lg * 4 + i;
          const int off = Row * 32 + swz32_tile(Row, kt2) + lr;
          kbf[i] = bf_to_f32(smem.u.pa.slot_kr[off]) * ec_lr * smem.beta[Row];
        }
        smem.w_lds[(kt * 4 + J) * 64 + lane] = f4_to_b4s(kbf);
        const float ek_lr = fast_exp2f(tail_lr);
        F4 ktf;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int Row = 16 * J + lg * 4 + i;
          const int off = Row * 32 + swz32_tile(Row, kt2) + lr;
          ktf[i] = bf_to_f32(smem.u.pa.slot_ke[off]) * ek_lr;
        }
        smem.kt_lds[(kt * 4 + J) * 64 + lane] = f4_to_b4s(ktf);
      }
      __syncthreads();  // Barrier A3
    }

    // -----------------------------------------------------------------
    // Phase B: Finalize A_kk/A_qk + In-Place FP32 Inverse + Block Forward Sub
    // -----------------------------------------------------------------
    {
      const int w = get_wave_id_uniform();
      const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg = lane >> 4, lr = lane & 15;

#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int b_id = w + m * 8;
        if (b_id >= 10) break;
        int I, J;
        decode_bid(b_id, I, J);
        const float br = smem.beta[16 * I + lr];
        if (I == J) {
          float* dst = smem.u.pb.sub.diag_inv + I * 256;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int col_j = i * 4 + lg;
            dst[lr * 16 + col_j] = (lr > col_j) ? (acc_kk[m][i] * br) : 0.f;
          }
        } else {
          BF* dst = smem.u.pb.mat_m + tri_blk_id(I, J) * 256;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int col_j = i * 4 + lg;
            dst[lr * 16 + col_j] = f32_to_bf_rne(acc_kk[m][i] * br);
          }
        }
        B4 aqk_m;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int col_j = i * 4 + lg;
          const bool keep = (I > J) || (lr >= col_j);
          aqk_m[i] = keep ? f32_to_bf_rne(acc_qk[m][i]) : static_cast<BF>(0);
        }
        smem.u.pb.aqk_lds[tri_blk_id(I, J) * 64 + lane] =
            transpose_4x4_lg_b4s(__builtin_bit_cast(B4s, aqk_m), lr, lg);
      }
      __syncthreads();

      if (w < 4) {
        invert_16x16_unit_lower_inplace_f32(
            smem.u.pb.sub.diag_inv + w * 256,
            smem.u.pb.mat_m + tri_blk_id(w, w) * 256, lane);
      }
      __syncthreads();

      BF* tmp_blk = smem.u.pb.sub.tmp_blk;
      if (w < 3) {
        const int I = w + 1, J = w;
        F4 lm = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(I, J) * 256,
                                 smem.u.pb.mat_m + tri_blk_id(J, J) * 256, lr, lg);
        BF* tb = tmp_blk + w * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) tb[lr * 16 + i * 4 + lg] = f32_to_bf_rne(lm[i]);
      }
      __syncthreads();
      if (w < 3) {
        const int I = w + 1, J = w;
        F4 mij = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(I, I) * 256,
                                  tmp_blk + w * 256, lr, lg);
        BF* dst = smem.u.pb.mat_m + tri_blk_id(I, J) * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-mij[i]);
      }
      __syncthreads();
      if (w < 3) {
        const int I = (w == 0) ? 2 : 3;
        const int J = (w == 1) ? 1 : 0;
        F4 lm = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(I, J) * 256,
                                 smem.u.pb.mat_m + tri_blk_id(J, J) * 256, lr, lg);
        BF* tb = tmp_blk + (3 + w) * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) tb[lr * 16 + i * 4 + lg] = f32_to_bf_rne(lm[i]);
      }
      __syncthreads();
      if (w == 0) {
        F4 p0 = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(2, 1) * 256, tmp_blk + 0 * 256, lr, lg);
        F4 p1 = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(2, 2) * 256, tmp_blk + 3 * 256, lr, lg);
        BF* dst = smem.u.pb.mat_m + tri_blk_id(2, 0) * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-(p0[i] + p1[i]));
      } else if (w == 1) {
        F4 p0 = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(3, 2) * 256, tmp_blk + 1 * 256, lr, lg);
        F4 p1 = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(3, 3) * 256, tmp_blk + 4 * 256, lr, lg);
        BF* dst = smem.u.pb.mat_m + tri_blk_id(3, 1) * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-(p0[i] + p1[i]));
      }
      __syncthreads();
      if (w == 0) {
        F4 p0 = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(3, 1) * 256, tmp_blk + 0 * 256, lr, lg);
        F4 p1 = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(3, 2) * 256, tmp_blk + 3 * 256, lr, lg);
        F4 p2 = mmac_16x16x16_nn(smem.u.pb.mat_m + tri_blk_id(3, 3) * 256, tmp_blk + 5 * 256, lr, lg);
        BF* dst = smem.u.pb.mat_m + tri_blk_id(3, 0) * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lr * 16 + i * 4 + lg] = f32_to_bf_rne(-(p0[i] + p1[i] + p2[i]));
      }
      __syncthreads();
    }

    // -----------------------------------------------------------------
    // Phase C1: W = M @ Kbt_T (8-wave balanced, kt = w -> smem.w_lds)
    // -----------------------------------------------------------------
    {
      const int w = get_wave_id_uniform();
      const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg = lane >> 4, lr = lane & 15;
      B4s kbt_t[4];
#pragma unroll
      for (int J = 0; J < 4; ++J) kbt_t[J] = smem.w_lds[(w * 4 + J) * 64 + lane];
      __syncthreads();
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        F4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int J = 0; J <= I; ++J) {
          const B4s m_a = *reinterpret_cast<const B4s*>(
              smem.u.pb.mat_m + tri_blk_id(I, J) * 256 + lr * 16 + lg * 4);
          acc = mmac_bf16_16x16x16(m_a, kbt_t[J], acc);
        }
        smem.w_lds[(I * 8 + w) * 64 + lane] = f4_to_b4s(acc);
      }
      __syncthreads();
    }

    // -----------------------------------------------------------------
    // Phase K2-1 + C2: ws_acc = W @ S_w (frees w_lds!), 256B/row Load V -> U_w = M@V_beta - ws_acc -> ut[4]
    // -----------------------------------------------------------------
    B4s ut[4];
    {
      const int w = get_wave_id_uniform();
      const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg = lane >> 4, lr = lane & 15;

      F4 ws_acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) ws_acc[I] = mmac_bf16_16x16x16(smem.w_lds[(I * 8 + kt) * 64 + lane], sb, ws_acc[I]);
      }
      pin_f4(ws_acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) ws_acc[I] = mmac_bf16_16x16x16(smem.w_lds[(I * 8 + kt) * 64 + lane], sb, ws_acc[I]);
      }
      __syncthreads();  // smem.w_lds (16 KB) is now 100% free -> reuse for V_beta!

      BF* v_lds = reinterpret_cast<BF*>(smem.w_lds);
      const int vt_wr = lr >> 1;          // 0..7
      const int vr_base = (lr & 1) * 8;   // 0 or 8
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int R = w * 8 + p * 4 + lg;
        B8 vb = {0, 0, 0, 0, 0, 0, 0, 0};
        if (R < L) {
          const B8 raw = *reinterpret_cast<const B8*>(a.v + (t0 + R) * a.v_stride_t + h * kHeadDim + lr * 8);
          const float br = smem.beta[R];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const B2 pr = pk_bf16x2(bf_to_f32(raw[2 * j]) * br, bf_to_f32(raw[2 * j + 1]) * br);
            vb[2 * j] = pr[0]; vb[2 * j + 1] = pr[1];
          }
        }
        const int J = R >> 4, r16 = R & 15;
        BF* dst_v = v_lds + vt_wr * 1024;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int vr = vr_base + j;
          dst_v[vr * 64 + swz64_tile(vr, J) + r16] = vb[j];
        }
      }
      __syncthreads();

      BF* my_lds = v_lds + w * 1024;
      B4s vb_t[4];
#pragma unroll
      for (int J = 0; J < 4; ++J) {
        vb_t[J] = *reinterpret_cast<const B4s*>(my_lds + lr * 64 + swz64_tile(lr, J) + lg * 4);
      }
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        F4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int J = 0; J <= I; ++J) {
          const B4s m_a = *reinterpret_cast<const B4s*>(
              smem.u.pb.mat_m + tri_blk_id(I, J) * 256 + lr * 16 + lg * 4);
          acc = mmac_bf16_16x16x16(m_a, vb_t[J], acc);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) ws_acc[I][i] = acc[i] - ws_acc[I][i];
      }
      __builtin_amdgcn_wave_barrier();
      transpose_u_wave_local(my_lds, ws_acc, L, ut, lr, lg);
    }

    // -----------------------------------------------------------------
    // Phase K2-2 & K2-3: O = Q@S_w + A_qk@ut (direct matrix_store) + S_w update!
    // -----------------------------------------------------------------
    {
      const int w = get_wave_id_uniform();
      const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg = lane >> 4, lr = lane & 15;
      BF* my_lds = reinterpret_cast<BF*>(smem.w_lds) + w * 1024;

      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16_lts1(smem.q_lds[(I * 8 + kt) * 64 + lane], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16_lts1(smem.q_lds[(I * 8 + kt) * 64 + lane], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int J = 0; J <= I; ++J)
          acc[I] = mmac_bf16_16x16x16_lts1(smem.u.pb.aqk_lds[tri_blk_id(I, J) * 64 + lane], ut[J], acc[I]);

      store_out_64x16_wave_946(
          acc, my_lds, a.out + t0 * a.out_stride_t + h * kHeadDim + w * 16,
          a.out_stride_t, L, lane, lr, lg);

#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) S_w[kt][i] *= smem.d_lds[kt * 16 + i * 4 + lg];
#pragma unroll
        for (int J = 0; J < 4; ++J) S_w[kt] = mmac_bf16_16x16x16(ut[J], smem.kt_lds[(kt * 4 + J) * 64 + lane], S_w[kt]);
      }
      pin_f4(S_w[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) S_w[kt][i] *= smem.d_lds[kt * 16 + i * 4 + lg];
#pragma unroll
        for (int J = 0; J < 4; ++J) S_w[kt] = mmac_bf16_16x16x16(ut[J], smem.kt_lds[(kt * 4 + J) * 64 + lane], S_w[kt]);
      }
      if (c == 0 && a.track_state != nullptr) {
        float* tr_h = a.track_state +
                      (static_cast<int64_t>(seq_id) * a.heads + h) * kHeadDim * kHeadDim;
        store_state_wave(S_w, tr_h, w * 16, lr, lg);
      }
      if (c + 1 < num_chunks) __syncthreads();
    }
  }

  if (a.final_state != nullptr && valid_slot) {
    const int w_e = get_wave_id_uniform();
    const int lane_e = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
    float* fin_h = a.final_state +
                   static_cast<int64_t>(slot) * a.final_state_slot_stride +
                   static_cast<int64_t>(h) * kHeadDim * kHeadDim;
    store_state_wave(S_w, fin_h, w_e * 16, lr_e, lg_e);
  }
#else
  (void)a; (void)plan;
#endif
  return;
}

// =========================================================================
// STAGE 2 (K2-CP, gfx946): Unified 1024t (16W/CU) Full-Head HR-Reduce!
//   - f_segs (g==0): pairs 2 heads of the SAME f_seg in 1 CTA (guaranteed identical seg_chunks,
//     110.6 KB <= 128 KB LDS, Ping-Pong 3 barriers/chunk, zero-LDS matrix_store_32x16_b16!)
//   - r_segs (g>0): ALL 16 waves on 1 (r_seg, head) -> waves 0..7 H, waves 8..15 R,
//     shared Ping-Pong buf_x[2] (1 B8/thread, 2 barriers/chunk), ZERO cross-Die L2 misses & -50% W/Kt reads!
// =========================================================================
__global__ __launch_bounds__(1024, 1) void kda_cp_hr_reduce_946_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaSegmentDesc* __restrict__ f_segs, const int* __restrict__ f_gids,
    const KdaSegmentDesc* __restrict__ r_segs, const int* __restrict__ r_gids,
    const uint8_t* __restrict__ ws_base,
    float* __restrict__ seg_H, B4s* __restrict__ seg_R_packed) {
#if defined(__gfx946__)
  if (plan->total_chunks <= 0 || !plan->use_cp || plan->bv != 128) return;

  union alignas(4096) Hr946Smem {
    struct {
      alignas(4096) B4s buf_x[2][2][32 * 64]; // 65,536 B (ALL 4 buffers strictly 4096B-aligned for MLS!)
      alignas(16) BF wave_buf[2][8 * 1024];   // 32,768 B
      alignas(16) B4s tri_lds[2][10 * 64];    // 10,240 B
      alignas(16) float d_lds[2][2][128];     //  2,048 B (total 110,592 B <= 128 KB!)
    } f;
    struct {
      alignas(4096) B4s buf_x[2][32 * 64];    // 32,768 B (strictly 4096B-aligned for MLS!)
      alignas(16) BF wave_buf[16 * 1024];     // 32,768 B
      alignas(16) float d_lds[2][128];        //  1,024 B (66,560 B <= 128 KB!)
    } r;
  };
  static_assert(sizeof(Hr946Smem) <= 131072, "Hr946Smem must fit <= 128 KB LDS on gfx946!");
  __shared__ Hr946Smem smem;

  const int bid = blockIdx.x;
  const int f_pairs = (a.heads + 1) >> 1;
  const int f_ctas = plan->num_fsegs * f_pairs;

  if (bid < f_ctas) {
    const int f_idx = bid / f_pairs;
    const int hp = bid % f_pairs;
    const KdaSegmentDesc sd = f_segs[f_idx];
    const int seg_global = f_gids[f_idx];
    const int slot = sd.slot;
    const bool valid_slot =
        (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);

    const int wid0 = get_wave_id_uniform();
    const int half = wid0 >> 3;
    const int w8_0 = wid0 & 7;
    const int h = hp * 2 + half;
    const bool active_h = (h < a.heads);

    if (!valid_slot && a.state_ids != nullptr) {
      if (active_h) {
        const int lane0 = static_cast<int>(threadIdx.x) & 63;
        const int64_t seg_tokens =
            static_cast<int64_t>(sd.seg_chunks - 1) * kChunkSize + sd.last_chunk_len;
        for (int64_t dt = w8_0; dt < seg_tokens; dt += 8) {
          for (int d = lane0; d < 128; d += 64) {
            a.out[(sd.seg_bos + dt) * a.out_stride_t + h * kHeadDim + d] = static_cast<BF>(0);
          }
        }
      }
      return;
    }

    auto& h_buf = smem.f.buf_x[half];
    auto& h_wb  = smem.f.wave_buf[half];
    auto& h_tri = smem.f.tri_lds[half];
    auto& h_dl  = smem.f.d_lds[half];
    F4 H_w[8];
    {
      const int lane0 = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int tid8 = w8_0 * 64 + lane0;
      const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
      if (active_h) {
        const float* init_h =
            (a.initial_state != nullptr && valid_slot)
                ? (a.initial_state + static_cast<int64_t>(slot) * a.init_state_slot_stride +
                   static_cast<int64_t>(h) * kHeadDim * kHeadDim)
                : nullptr;
        load_state_wave(H_w, init_h, w8_0 * 16, lr0, lg0);
        const uint8_t* ws0 = ws_base + static_cast<size_t>(sd.chunk_base * a.heads + h) * KdaChunkWs::kBytesPerChunk;
        mls_load_16kb_946<8>(h_buf[0], KdaChunkWs::w_cptr(ws0), w8_0);
        coop_load_5kb<512>(h_tri, KdaChunkWs::aqk_cptr(ws0), tid8);
        if (tid8 < 128) h_dl[0][tid8] = KdaChunkWs::dlast_cptr(ws0)[tid8];
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      }
      __syncthreads();
    }

    for (int c = 0; c < sd.seg_chunks; ++c) {
      const int s0 = c & 1;
      const int s1 = s0 ^ 1;
      const int64_t t0 = sd.seg_bos + static_cast<int64_t>(c) * kChunkSize;
      const int L = (c + 1 == sd.seg_chunks) ? sd.last_chunk_len : kChunkSize;
      const uint8_t* ws = active_h
          ? (ws_base + static_cast<size_t>((sd.chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk)
          : nullptr;

      B4s ut[4];
      {
        const int wid = get_wave_id_uniform();
        const int w8 = wid & 7;
        const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
        const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
        BF* my_lds = h_wb + w8 * 1024;

        if (active_h) {
          mls_load_16kb_946<8>(h_buf[s1], KdaChunkWs::q_cptr(ws), w8);
          const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
          F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
            const B4s sb = f4_to_b4s(H_w[kt]);
            const int lswz_kt = lane_base ^ (kt << 2);
#pragma unroll
            for (int I = 0; I < 4; ++I)
              acc[I] = mmac_bf16_16x16x16(h_buf[s0][(I * 8 + kt) * 64 + lswz_kt], sb, acc[I]);
          }
          const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
          for (int I = 0; I < 4; ++I) {
            const B4 u0_b = __builtin_bit_cast(B4, u0_g[(w8 * 4 + I) * 64 + lane_s]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[I][i] = bf_to_f32(u0_b[i]) - acc[I][i];
          }
          transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
          asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        }
        __syncthreads();
      }

      {
        const int wid = get_wave_id_uniform();
        const int w8 = wid & 7;
        const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
        const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
        BF* my_lds = h_wb + w8 * 1024;

        if (active_h) {
          mls_load_16kb_946<8>(h_buf[s0], KdaChunkWs::ktail_cptr(ws), w8);
          const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
          F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
            const B4s sb = f4_to_b4s(H_w[kt]);
            const int lswz_kt = lane_base ^ (kt << 2);
#pragma unroll
            for (int I = 0; I < 4; ++I)
              acc[I] = mmac_bf16_16x16x16_lts1(h_buf[s1][(I * 8 + kt) * 64 + lswz_kt], sb, acc[I]);
          }
          pin_f4(acc[0]);
#pragma unroll
          for (int I = 0; I < 4; ++I)
#pragma unroll
            for (int J = 0; J <= I; ++J)
              acc[I] = mmac_bf16_16x16x16_lts1(h_tri[tri_blk_id(I, J) * 64 + lane_s], ut[J], acc[I]);
          asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
          store_out_64x16_wave_946(
              acc, my_lds, a.out + t0 * a.out_stride_t + h * kHeadDim + w8 * 16,
              a.out_stride_t, L, lane_s, lr_s, lg_s);
        }
        __syncthreads();
      }

      {
        const int wid = get_wave_id_uniform();
        const int w8 = wid & 7;
        const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
        const int tid8 = w8 * 64 + lane_s;
        const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
        const bool has_next = (c + 1 < sd.seg_chunks);
        const uint8_t* ws_next = (has_next && active_h)
            ? (ws_base + static_cast<size_t>((sd.chunk_base + c + 1) * a.heads + h) * KdaChunkWs::kBytesPerChunk)
            : nullptr;

        if (active_h) {
          if (has_next) {
            mls_load_16kb_946<8>(h_buf[s1], KdaChunkWs::w_cptr(ws_next), w8);
          }
          const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
          int lswz_j[8];
#pragma unroll
          for (int m = 0; m < 8; ++m) lswz_j[m] = lane_base ^ (m << 2);
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) H_w[kt][i] *= h_dl[s0][kt * 16 + i * 4 + lg_s];
            const int j_base = (kt & 1) << 2;
#pragma unroll
            for (int J = 0; J < 4; ++J)
              H_w[kt] = mmac_bf16_16x16x16(ut[J], h_buf[s0][(kt * 4 + J) * 64 + lswz_j[j_base + J]], H_w[kt]);
          }
          if (c == 0 && a.track_state != nullptr) {
            float* tr_h = a.track_state +
                          (static_cast<int64_t>(sd.seq_id) * a.heads + h) * kHeadDim * kHeadDim;
            store_state_wave(H_w, tr_h, w8 * 16, lr_s, lg_s);
          }
          if (a.track_chunk_to_slot != nullptr && a.final_state != nullptr) {
            const int tslot = a.track_chunk_to_slot[sd.chunk_base + c];
            const bool tvalid =
                (a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots);
            if (tvalid) {
              float* tr_h = a.final_state +
                            static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                            static_cast<int64_t>(h) * kHeadDim * kHeadDim;
              store_state_wave(H_w, tr_h, w8 * 16, lr_s, lg_s);
            }
          }
          if (has_next) {
            coop_load_5kb<512>(h_tri, KdaChunkWs::aqk_cptr(ws_next), tid8);
            if (tid8 < 128) h_dl[s1][tid8] = KdaChunkWs::dlast_cptr(ws_next)[tid8];
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
          }
        }
        if (has_next) __syncthreads();
      }
    }

    if (active_h) {
      const int wid_e = get_wave_id_uniform();
      const int w8_e = wid_e & 7;
      const int lane_e = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
      if (sd.num_segs_in_seq == 1) {
        if (a.final_state != nullptr && valid_slot) {
          float* fin_h = a.final_state +
                         static_cast<int64_t>(slot) * a.final_state_slot_stride +
                         static_cast<int64_t>(h) * kHeadDim * kHeadDim;
          store_state_wave(H_w, fin_h, w8_e * 16, lr_e, lg_e);
        }
      } else {
        const int64_t seg_off =
            (static_cast<int64_t>(seg_global) * a.heads + h) * kHeadDim * kHeadDim;
        store_state_wave(H_w, seg_H + seg_off, w8_e * 16, lr_e, lg_e);
      }
    }
    return;
  }

  // Branch 2: Non-first segments (g > 0) — ALL 16 waves (1024t) compute full 128-row H (waves 0..7) + R (waves 8..15)!
  const int rem = bid - f_ctas;
  const int r_idx = rem / a.heads;
  const int h = rem % a.heads;
  if (r_idx >= plan->num_rsegs) return;

  const KdaSegmentDesc sd = r_segs[r_idx];
  const int seg_global = r_gids[r_idx];
  const int slot = sd.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);

  if (!valid_slot && a.state_ids != nullptr) {
    const int wid0 = get_wave_id_uniform();
    const int lane0 = static_cast<int>(threadIdx.x) & 63;
    if (wid0 < 8) {
      const int64_t seg_tokens =
          static_cast<int64_t>(sd.seg_chunks - 1) * kChunkSize + sd.last_chunk_len;
      for (int64_t dt = wid0; dt < seg_tokens; dt += 8) {
        for (int d = lane0; d < 128; d += 64) {
          a.out[(sd.seg_bos + dt) * a.out_stride_t + h * kHeadDim + d] = static_cast<BF>(0);
        }
      }
    }
    return;
  }

  F4 State_w[8];
  {
    const int wid0 = get_wave_id_uniform();
    const int lane0 = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int tid0 = wid0 * 64 + lane0;
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    const bool is_r = (wid0 >= 8);
    const int row_blk = wid0 & 7;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      State_w[kt] = {0.f, 0.f, 0.f, 0.f};
      if (is_r && kt == row_blk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i * 4 + lg0 == lr0) State_w[kt][i] = 1.f;
        }
      }
    }
    const uint8_t* ws0 = ws_base + static_cast<size_t>(sd.chunk_base * a.heads + h) * KdaChunkWs::kBytesPerChunk;
    mls_load_16kb_946<16>(smem.r.buf_x[0], KdaChunkWs::w_cptr(ws0), wid0);
    if (tid0 < 128) smem.r.d_lds[0][tid0] = KdaChunkWs::dlast_cptr(ws0)[tid0];
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
  }

  for (int c = 0; c < sd.seg_chunks; ++c) {
    const int ds0 = c & 1;
    const int ds1 = ds0 ^ 1;
    const int L = (c + 1 == sd.seg_chunks) ? sd.last_chunk_len : kChunkSize;
    const uint8_t* ws = ws_base + static_cast<size_t>((sd.chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;

    B4s ut[4];
    {
      const int wid_s = get_wave_id_uniform();
      const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const bool is_r = (wid_s >= 8);
      const int vt_idx = wid_s & 7;
      BF* my_lds = smem.r.wave_buf + wid_s * 1024;

      mls_load_16kb_946<16>(smem.r.buf_x[1], KdaChunkWs::ktail_cptr(ws), wid_s);

      const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(State_w[kt]);
        const int lswz_kt = lane_base ^ (kt << 2);
#pragma unroll
        for (int I = 0; I < 4; ++I)
          acc[I] = mmac_bf16_16x16x16(smem.r.buf_x[0][(I * 8 + kt) * 64 + lswz_kt], sb, acc[I]);
      }
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[I][i] = -acc[I][i];

      if (!is_r) {
        const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
        for (int I = 0; I < 4; ++I) {
          const B4 u0_b = __builtin_bit_cast(B4, u0_g[(vt_idx * 4 + I) * 64 + lane_s]);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[I][i] += bf_to_f32(u0_b[i]);
        }
      }
      transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
      asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
      __syncthreads();  // Barrier 1/2: buf_x[1]=Ktail ready, buf_x[0] free!
    }

    {
      const int wid_s = get_wave_id_uniform();
      const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int tid_s = wid_s * 64 + lane_s;
      const int lg_s = lane_s >> 4;
      const bool has_next = (c + 1 < sd.seg_chunks);
      const uint8_t* ws_next = has_next
          ? (ws_base + static_cast<size_t>((sd.chunk_base + c + 1) * a.heads + h) * KdaChunkWs::kBytesPerChunk)
          : nullptr;

      if (has_next) {
        mls_load_16kb_946<16>(smem.r.buf_x[0], KdaChunkWs::w_cptr(ws_next), wid_s);
      }
      const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
      int lswz_j[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) lswz_j[m] = lane_base ^ (m << 2);
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) State_w[kt][i] *= smem.r.d_lds[ds0][kt * 16 + i * 4 + lg_s];
        const int j_base = (kt & 1) << 2;
#pragma unroll
        for (int J = 0; J < 4; ++J)
          State_w[kt] = mmac_bf16_16x16x16(ut[J], smem.r.buf_x[1][(kt * 4 + J) * 64 + lswz_j[j_base + J]], State_w[kt]);
      }
      if (has_next) {
        if (tid_s < 128) smem.r.d_lds[ds1][tid_s] = KdaChunkWs::dlast_cptr(ws_next)[tid_s];
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __syncthreads();  // Barrier 2/2: buf_x[0]=W_next & d_lds[ds1] ready!
      }
    }
  }

  const int wid_e = get_wave_id_uniform();
  const int lane_e = hide_licm(static_cast<int>(threadIdx.x) & 63);
  const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
  const int row_blk_e = wid_e & 7;
  const int64_t seg_off =
      (static_cast<int64_t>(seg_global) * a.heads + h) * kHeadDim * kHeadDim;
  if (wid_e < 8) {
    store_state_wave(State_w, seg_H + seg_off, row_blk_e * 16, lr_e, lg_e);
  } else {
    B4s* seg_R_head = seg_R_packed +
                      (static_cast<int64_t>(seg_global) * a.heads + h) * 64 * 64;
    store_packed_seg_r_wave(smem.r.wave_buf + wid_e * 1024, State_w, seg_R_head,
                            row_blk_e, lane_e, lr_e, lg_e);
  }
#else
  (void)a; (void)plan; (void)f_segs; (void)f_gids; (void)r_segs; (void)r_gids;
  (void)ws_base; (void)seg_H; (void)seg_R_packed;
#endif
  return;
}

// =========================================================================
// STAGE 2 (K2-CP): Unified Row-Split Fused HR-Reduce (BV=128, 0 Spill, L2-Shared Half Pairs!)
// =========================================================================
__global__ __launch_bounds__(512, 1) void kda_cp_hr_reduce_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaSegmentDesc* __restrict__ f_segs, const int* __restrict__ f_gids,
    const KdaSegmentDesc* __restrict__ r_segs, const int* __restrict__ r_gids,
    const uint8_t* __restrict__ ws_base,
    float* __restrict__ seg_H, B4s* __restrict__ seg_R_packed) {
  if (plan->total_chunks <= 0 || !plan->use_cp || plan->use_fused || plan->bv != 128) return;
  constexpr int kThreads = 512;
  constexpr int kPfVecs = 2;

  const int bid = blockIdx.x;
  const int f_ctas = plan->num_fsegs * a.heads;

  alignas(16) __shared__ B4s buf_x[2][32 * 64];     // 32,768 B
  alignas(16) __shared__ BF wave_buf[8 * 1024];     // 16,384 B
  alignas(16) __shared__ B4s tri_lds[2][10 * 64];   // 10,240 B
  alignas(16) __shared__ float d_lds[2][128];       //  1,024 B (total: 60,416 B <= 64 KB)

  if (bid < f_ctas) {
    const int f_idx = bid / a.heads;
    const int h = bid % a.heads;
    const KdaSegmentDesc sd = f_segs[f_idx];
    const int seg_global = f_gids[f_idx];
    const int slot = sd.slot;
    const bool valid_slot =
        (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);

    if (!valid_slot && a.state_ids != nullptr) {
      const int tid0 = threadIdx.x;
      const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
      const int64_t seg_tokens =
          static_cast<int64_t>(sd.seg_chunks - 1) * kChunkSize + sd.last_chunk_len;
      for (int64_t dt = wave0; dt < seg_tokens; dt += 8) {
        for (int d = lane0; d < 128; d += 64) {
          a.out[(sd.seg_bos + dt) * a.out_stride_t + h * kHeadDim + d] = static_cast<BF>(0);
        }
      }
      return;
    }

    F4 H_w[8];
    {
      const int tid0 = hide_licm(static_cast<int>(threadIdx.x));
      const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
      const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
      const float* init_h =
          (a.initial_state != nullptr && valid_slot)
              ? (a.initial_state + static_cast<int64_t>(slot) * a.init_state_slot_stride +
                 static_cast<int64_t>(h) * kHeadDim * kHeadDim)
              : nullptr;
      load_state_wave(H_w, init_h, wave0 * 16, lr0, lg0);

      const uint8_t* ws0 = ws_base + static_cast<size_t>(sd.chunk_base * a.heads + h) * KdaChunkWs::kBytesPerChunk;
      coop_load_16kb<kThreads>(buf_x[0], KdaChunkWs::w_cptr(ws0), tid0);
      coop_load_5kb<kThreads>(tri_lds[0], KdaChunkWs::aqk_cptr(ws0), tid0);
      if (tid0 < 128) d_lds[0][tid0] = KdaChunkWs::dlast_cptr(ws0)[tid0];
      __syncthreads();
    }

    int cur_b = 0;
    for (int c = 0; c < sd.seg_chunks; ++c) {
      const int64_t t0 = sd.seg_bos + static_cast<int64_t>(c) * kChunkSize;
      const int L = (c + 1 == sd.seg_chunks) ? sd.last_chunk_len : kChunkSize;
      const uint8_t* ws = ws_base + static_cast<size_t>((sd.chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;
      const int cur_t = c & 1;
      const int nxt_t = cur_t ^ 1;
      const int nxt_b = cur_b ^ 1;

      B4s ut[4];
      {
        const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
        const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
        const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
        BF* my_lds = wave_buf + wave_s * 1024;
        const B4s* bx_r = buf_x[cur_b];

        B8 pf[kPfVecs];
        prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::q_cptr(ws), tid_s);
        pin_b8(pf[0]);

        F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const B4s sb = f4_to_b4s(H_w[kt]);
#pragma unroll
          for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(bx_r[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
        }
        pin_f4(acc[0]);
#pragma unroll
        for (int kt = 4; kt < 8; ++kt) {
          const B4s sb = f4_to_b4s(H_w[kt]);
#pragma unroll
          for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(bx_r[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
        }
        const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
        for (int I = 0; I < 4; ++I) {
          const B4 u0_b = __builtin_bit_cast(B4, u0_g[(wave_s * 4 + I) * 64 + lane_s]);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[I][i] = bf_to_f32(u0_b[i]) - acc[I][i];
        }
        transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
        commit_16kb_to_lds<kThreads>(buf_x[nxt_b], pf, tid_s);
        __syncthreads();
      }

      {
        const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
        const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
        const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
        const int v_global = wave_s * 16;
        BF* my_lds = wave_buf + wave_s * 1024;
        const B4s* bx_r = buf_x[nxt_b];
        const B4s* tr_r = tri_lds[cur_t];

        B8 pf[kPfVecs];
        prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::ktail_cptr(ws), tid_s);
        pin_b8(pf[0]);

        F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const B4s sb = f4_to_b4s(H_w[kt]);
#pragma unroll
          for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(bx_r[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
        }
        pin_f4(acc[0]);
#pragma unroll
        for (int kt = 4; kt < 8; ++kt) {
          const B4s sb = f4_to_b4s(H_w[kt]);
#pragma unroll
          for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(bx_r[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
        }
        pin_f4(acc[0]);
#pragma unroll
        for (int I = 0; I < 4; ++I)
#pragma unroll
          for (int J = 0; J <= I; ++J)
            acc[I] = mmac_bf16_16x16x16(tr_r[tri_blk_id(I, J) * 64 + lane_s], ut[J], acc[I]);
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (int I = 0; I < 4; ++I) {
          const int R = 16 * I + lr_s;
#pragma unroll
          for (int i = 0; i < 4; ++i) my_lds[R * 16 + i * 4 + lg_s] = f32_to_bf_rne(acc[I][i]);
        }
        __builtin_amdgcn_wave_barrier();
        const int half_l = lane_s & 1, r_half = lane_s >> 1, k0_v = v_global + half_l * 8;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int R = pass * 32 + r_half;
          if (R < L) {
            *reinterpret_cast<B8*>(a.out + (t0 + R) * a.out_stride_t + h * kHeadDim + k0_v) =
                *reinterpret_cast<const B8*>(my_lds + R * 16 + half_l * 8);
          }
        }
        commit_16kb_to_lds<kThreads>(buf_x[cur_b], pf, tid_s);
        __syncthreads();
      }

      {
        const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
        const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
        const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
        const bool has_next = (c + 1 < sd.seg_chunks);
        const uint8_t* ws_next = has_next
            ? (ws_base + static_cast<size_t>((sd.chunk_base + c + 1) * a.heads + h) * KdaChunkWs::kBytesPerChunk)
            : nullptr;
        const B4s* bx_r = buf_x[cur_b];
        const float* dl_r = d_lds[cur_t];

        B8 pf[kPfVecs];
        B8 pf_aqk{};
        float pf_dl = 0.f;
        if (has_next) {
          prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::w_cptr(ws_next), tid_s);
          pin_b8(pf[0]);
          if (tid_s < 320) {
            pf_aqk = reinterpret_cast<const B8*>(KdaChunkWs::aqk_cptr(ws_next))[tid_s];
            pin_b8(pf_aqk);
          }
          if (tid_s < 128) {
            pf_dl = KdaChunkWs::dlast_cptr(ws_next)[tid_s];
            asm volatile("" : "+v"(pf_dl));
          }
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
          for (int i = 0; i < 4; ++i) H_w[kt][i] *= dl_r[kt * 16 + i * 4 + lg_s];
#pragma unroll
          for (int J = 0; J < 4; ++J) H_w[kt] = mmac_bf16_16x16x16(ut[J], bx_r[(kt * 4 + J) * 64 + lane_s], H_w[kt]);
        }
        pin_f4(H_w[0]);
#pragma unroll
        for (int kt = 4; kt < 8; ++kt) {
#pragma unroll
          for (int i = 0; i < 4; ++i) H_w[kt][i] *= dl_r[kt * 16 + i * 4 + lg_s];
#pragma unroll
          for (int J = 0; J < 4; ++J) H_w[kt] = mmac_bf16_16x16x16(ut[J], bx_r[(kt * 4 + J) * 64 + lane_s], H_w[kt]);
        }
        if (c == 0 && a.track_state != nullptr) {
          float* tr_h = a.track_state +
                        (static_cast<int64_t>(sd.seq_id) * a.heads + h) * kHeadDim * kHeadDim;
          store_state_wave(H_w, tr_h, wave_s * 16, lr_s, lg_s);
        }
        if (a.track_chunk_to_slot != nullptr && a.final_state != nullptr) {
          const int tslot = a.track_chunk_to_slot[sd.chunk_base + c];
          const bool tvalid =
              (a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots);
          if (tvalid) {
            float* tr_h = a.final_state +
                          static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                          static_cast<int64_t>(h) * kHeadDim * kHeadDim;
            store_state_wave(H_w, tr_h, wave_s * 16, lr_s, lg_s);
          }
        }
        if (has_next) {
          commit_16kb_to_lds<kThreads>(buf_x[nxt_b], pf, tid_s);
          if (tid_s < 320) reinterpret_cast<B8*>(tri_lds[nxt_t])[tid_s] = pf_aqk;
          if (tid_s < 128) d_lds[nxt_t][tid_s] = pf_dl;
          __syncthreads();
        }
      }
      cur_b = nxt_b;
    }

    const int tid_e = hide_licm(static_cast<int>(threadIdx.x));
    const int wave_e = tid_e >> 6, lane_e = tid_e & 63;
    const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
    if (sd.num_segs_in_seq == 1) {
      if (a.final_state != nullptr && valid_slot) {
        float* fin_h = a.final_state +
                       static_cast<int64_t>(slot) * a.final_state_slot_stride +
                       static_cast<int64_t>(h) * kHeadDim * kHeadDim;
        store_state_wave(H_w, fin_h, wave_e * 16, lr_e, lg_e);
      }
    } else {
      const int64_t seg_off =
          (static_cast<int64_t>(seg_global) * a.heads + h) * kHeadDim * kHeadDim;
      store_state_wave(H_w, seg_H + seg_off, wave_e * 16, lr_e, lg_e);
    }
    return;
  }

  // Branch 2: Non-first segments (g > 0) — Row-Split Fused H (waves 0..3) + R (waves 4..7)!
  //   Double-buffered buf_x[0]=W, buf_x[1]=Ktail + d_lds[2] => ONLY 2 barriers/chunk!
  const int rem = bid - f_ctas;
  const int half = rem & 1;
  const int rh = rem >> 1;
  const int r_idx = rh / a.heads;
  const int h = rh % a.heads;
  if (r_idx >= plan->num_rsegs) return;

  const KdaSegmentDesc sd = r_segs[r_idx];
  const int seg_global = r_gids[r_idx];
  const int slot = sd.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);

  if (!valid_slot && a.state_ids != nullptr) {
    const int tid0 = threadIdx.x;
    const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
    if (wave0 < 4) {
      const int64_t seg_tokens =
          static_cast<int64_t>(sd.seg_chunks - 1) * kChunkSize + sd.last_chunk_len;
      for (int64_t dt = wave0; dt < seg_tokens; dt += 4) {
        a.out[(sd.seg_bos + dt) * a.out_stride_t + h * kHeadDim + half * 64 + lane0] =
            static_cast<BF>(0);
      }
    }
    return;
  }

  F4 State_w[8];
  {
    const int tid0 = hide_licm(static_cast<int>(threadIdx.x));
    const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    const bool is_r = (wave0 >= 4);
    const int row_blk = (half * 64 + (wave0 & 3) * 16) >> 4;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      State_w[kt] = {0.f, 0.f, 0.f, 0.f};
      if (is_r && kt == row_blk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i * 4 + lg0 == lr0) State_w[kt][i] = 1.f;
        }
      }
    }
    const uint8_t* ws0 = ws_base + static_cast<size_t>(sd.chunk_base * a.heads + h) * KdaChunkWs::kBytesPerChunk;
    coop_load_16kb<kThreads>(buf_x[0], KdaChunkWs::w_cptr(ws0), tid0);
    if (tid0 < 128) d_lds[0][tid0] = KdaChunkWs::dlast_cptr(ws0)[tid0];
    __syncthreads();
  }

  for (int c = 0; c < sd.seg_chunks; ++c) {
    const int L = (c + 1 == sd.seg_chunks) ? sd.last_chunk_len : kChunkSize;
    const uint8_t* ws = ws_base + static_cast<size_t>((sd.chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;
    const int cur_d = c & 1;
    const int nxt_d = cur_d ^ 1;

    B4s ut[4];
    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const bool is_r = (wave_s >= 4);
      const int row_global = half * 64 + (wave_s & 3) * 16;
      BF* my_lds = wave_buf + wave_s * 1024;

      B8 pf[kPfVecs];
      prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::ktail_cptr(ws), tid_s);
      pin_b8(pf[0]);

      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(State_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[0][(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(State_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[0][(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[I][i] = -acc[I][i];

      if (!is_r) {
        const int vt_idx = row_global >> 4;
        const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
        for (int I = 0; I < 4; ++I) {
          const B4 u0_b = __builtin_bit_cast(B4, u0_g[(vt_idx * 4 + I) * 64 + lane_s]);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[I][i] += bf_to_f32(u0_b[i]);
        }
      }
      transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
      commit_16kb_to_lds<kThreads>(buf_x[1], pf, tid_s);
      __syncthreads();
    }

    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int lane_s = tid_s & 63, lg_s = lane_s >> 4;
      const bool has_next = (c + 1 < sd.seg_chunks);
      const uint8_t* ws_next = has_next
          ? (ws_base + static_cast<size_t>((sd.chunk_base + c + 1) * a.heads + h) * KdaChunkWs::kBytesPerChunk)
          : nullptr;
      const float* dl_r = d_lds[cur_d];

      B8 pf[kPfVecs];
      float pf_dl = 0.f;
      if (has_next) {
        prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::w_cptr(ws_next), tid_s);
        pin_b8(pf[0]);
        if (tid_s < 128) {
          pf_dl = KdaChunkWs::dlast_cptr(ws_next)[tid_s];
          asm volatile("" : "+v"(pf_dl));
        }
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) State_w[kt][i] *= dl_r[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) State_w[kt] = mmac_bf16_16x16x16(ut[J], buf_x[1][(kt * 4 + J) * 64 + lane_s], State_w[kt]);
      }
      pin_f4(State_w[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) State_w[kt][i] *= dl_r[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) State_w[kt] = mmac_bf16_16x16x16(ut[J], buf_x[1][(kt * 4 + J) * 64 + lane_s], State_w[kt]);
      }
      if (has_next) {
        commit_16kb_to_lds<kThreads>(buf_x[0], pf, tid_s);
        if (tid_s < 128) d_lds[nxt_d][tid_s] = pf_dl;
        __syncthreads();
      }
    }
  }

  const int tid_e = hide_licm(static_cast<int>(threadIdx.x));
  const int wave_e = tid_e >> 6, lane_e = tid_e & 63;
  const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
  const int row_global = half * 64 + (wave_e & 3) * 16;
  const int64_t seg_off =
      (static_cast<int64_t>(seg_global) * a.heads + h) * kHeadDim * kHeadDim;
  if (wave_e < 4) {
    store_state_wave(State_w, seg_H + seg_off, row_global, lr_e, lg_e);
  } else {
    const int pt = row_global >> 4;
    B4s* seg_R_head = seg_R_packed +
                      (static_cast<int64_t>(seg_global) * a.heads + h) * 64 * 64;
    store_packed_seg_r_wave(wave_buf + wave_e * 1024, State_w, seg_R_head,
                            pt, lane_e, lr_e, lg_e);
  }
}

// Explicit mode=4 (BV=64 CP) separate H/R reduce kernels (0 spill)
__global__ __launch_bounds__(256, 2) void kda_cp_h_reduce_bv64_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaSegmentDesc* __restrict__ segs,
    const uint8_t* __restrict__ ws_base, float* __restrict__ seg_H) {
  if (plan->total_chunks <= 0 || !plan->use_cp || plan->bv != 64) return;
  constexpr int kThreads = 256;

  const int bid = blockIdx.x;
  const int v_tile = bid & 1;
  const int sh = bid >> 1;
  const int seg_global = sh / a.heads;
  const int h = sh % a.heads;
  if (seg_global >= plan->num_segs) return;

  const KdaSegmentDesc sd = segs[seg_global];
  const int slot = sd.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);
  const int v_tile_base = v_tile * 64;
  if (!valid_slot && a.state_ids != nullptr) {
    const int tid0 = threadIdx.x;
    const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
    const int64_t seg_tokens =
        static_cast<int64_t>(sd.seg_chunks - 1) * kChunkSize + sd.last_chunk_len;
    for (int64_t dt = wave0; dt < seg_tokens; dt += 4) {
      a.out[(sd.seg_bos + dt) * a.out_stride_t + h * kHeadDim + v_tile_base + lane0] =
          static_cast<BF>(0);
    }
    return;
  }

  alignas(16) __shared__ B4s buf_x[32 * 64];
  alignas(16) __shared__ BF wave_buf[4 * 1024];
  alignas(16) __shared__ B4s tri_lds[10 * 64];
  alignas(16) __shared__ float d_lds[128];
  const bool is_first_seg = (sd.seg_idx_in_seq == 0);

  F4 H_w[8];
  {
    const int tid0 = hide_licm(static_cast<int>(threadIdx.x));
    const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    if (is_first_seg) {
      const float* init_h =
          (a.initial_state != nullptr && valid_slot)
              ? (a.initial_state + static_cast<int64_t>(slot) * a.init_state_slot_stride +
                 static_cast<int64_t>(h) * kHeadDim * kHeadDim)
              : nullptr;
      load_state_wave(H_w, init_h, v_tile_base + wave0 * 16, lr0, lg0);
    } else {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) H_w[kt] = {0.f, 0.f, 0.f, 0.f};
    }
  }

  for (int c = 0; c < sd.seg_chunks; ++c) {
    const int64_t t0 = sd.seg_bos + static_cast<int64_t>(c) * kChunkSize;
    const int L = (c + 1 == sd.seg_chunks) ? sd.last_chunk_len : kChunkSize;
    const uint8_t* ws = ws_base + static_cast<size_t>((sd.chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;

    B4s ut[4];
    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int vt_idx = (v_tile_base + wave_s * 16) >> 4;
      BF* my_lds = wave_buf + wave_s * 1024;

      coop_load_16kb<kThreads>(buf_x, KdaChunkWs::w_cptr(ws), tid_s);
      if (is_first_seg) coop_load_5kb<kThreads>(tri_lds, KdaChunkWs::aqk_cptr(ws), tid_s);
      if (tid_s < 128) d_lds[tid_s] = KdaChunkWs::dlast_cptr(ws)[tid_s];
      __syncthreads();

      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(H_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(H_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        const B4 u0_b = __builtin_bit_cast(B4, u0_g[(vt_idx * 4 + I) * 64 + lane_s]);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[I][i] = bf_to_f32(u0_b[i]) - acc[I][i];
      }
      transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
      __syncthreads();
    }

    if (is_first_seg) {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int v_global = v_tile_base + wave_s * 16;
      BF* my_lds = wave_buf + wave_s * 1024;

      coop_load_16kb<kThreads>(buf_x, KdaChunkWs::q_cptr(ws), tid_s);
      __syncthreads();
      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(H_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(H_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int J = 0; J <= I; ++J)
          acc[I] = mmac_bf16_16x16x16(tri_lds[tri_blk_id(I, J) * 64 + lane_s], ut[J], acc[I]);
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        const int R = 16 * I + lr_s;
#pragma unroll
        for (int i = 0; i < 4; ++i) my_lds[R * 16 + i * 4 + lg_s] = f32_to_bf_rne(acc[I][i]);
      }
      __builtin_amdgcn_wave_barrier();
      const int half_l = lane_s & 1, r_half = lane_s >> 1, k0_v = v_global + half_l * 8;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int R = pass * 32 + r_half;
        if (R < L) {
          *reinterpret_cast<B8*>(a.out + (t0 + R) * a.out_stride_t + h * kHeadDim + k0_v) =
              *reinterpret_cast<const B8*>(my_lds + R * 16 + half_l * 8);
        }
      }
      __syncthreads();
    }

    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      coop_load_16kb<kThreads>(buf_x, KdaChunkWs::ktail_cptr(ws), tid_s);
      __syncthreads();
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) H_w[kt][i] *= d_lds[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) H_w[kt] = mmac_bf16_16x16x16(ut[J], buf_x[(kt * 4 + J) * 64 + lane_s], H_w[kt]);
      }
      pin_f4(H_w[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) H_w[kt][i] *= d_lds[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) H_w[kt] = mmac_bf16_16x16x16(ut[J], buf_x[(kt * 4 + J) * 64 + lane_s], H_w[kt]);
      }
      __syncthreads();
      if (is_first_seg && c == 0 && a.track_state != nullptr) {
        float* tr_h = a.track_state +
                      (static_cast<int64_t>(sd.seq_id) * a.heads + h) * kHeadDim * kHeadDim;
        store_state_wave(H_w, tr_h, v_tile_base + wave_s * 16, lr_s, lg_s);
      }
      if (is_first_seg && a.track_chunk_to_slot != nullptr && a.final_state != nullptr) {
        const int tslot = a.track_chunk_to_slot[sd.chunk_base + c];
        if ((a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots)) {
          float* tr_h = a.final_state +
                        static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                        static_cast<int64_t>(h) * kHeadDim * kHeadDim;
          store_state_wave(H_w, tr_h, v_tile_base + wave_s * 16, lr_s, lg_s);
        }
      }
    }
  }

  const int tid_e = hide_licm(static_cast<int>(threadIdx.x));
  const int wave_e = tid_e >> 6, lane_e = tid_e & 63;
  const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
  if (sd.num_segs_in_seq == 1) {
    if (a.final_state != nullptr && valid_slot) {
      float* fin_h = a.final_state +
                     static_cast<int64_t>(slot) * a.final_state_slot_stride +
                     static_cast<int64_t>(h) * kHeadDim * kHeadDim;
      store_state_wave(H_w, fin_h, v_tile_base + wave_e * 16, lr_e, lg_e);
    }
  } else {
    const int64_t seg_off =
        (static_cast<int64_t>(seg_global) * a.heads + h) * kHeadDim * kHeadDim;
    store_state_wave(H_w, seg_H + seg_off, v_tile_base + wave_e * 16, lr_e, lg_e);
  }
}

__global__ __launch_bounds__(256, 2) void kda_cp_r_reduce_bv64_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaSegmentDesc* __restrict__ r_segs, const int* __restrict__ r_global_ids,
    const uint8_t* __restrict__ ws_base, B4s* __restrict__ seg_R_packed) {
  if (plan->total_chunks <= 0 || !plan->use_cp || plan->bv != 64) return;
  constexpr int kThreads = 256;

  const int bid = blockIdx.x;
  const int v_tile = bid & 1;
  const int sh = bid >> 1;
  const int r_idx = sh / a.heads;
  const int h = sh % a.heads;
  if (r_idx >= plan->num_rsegs) return;

  const KdaSegmentDesc sd = r_segs[r_idx];
  const int seg_global = r_global_ids[r_idx];
  const int slot = sd.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);
  if (!valid_slot && a.state_ids != nullptr) return;

  alignas(16) __shared__ B4s buf_x[32 * 64];
  alignas(16) __shared__ BF wave_buf[4 * 1024];
  alignas(16) __shared__ float d_lds[128];

  F4 R_w[8];
  {
    const int tid0 = hide_licm(static_cast<int>(threadIdx.x));
    const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    const int row_blk = (v_tile * 64 + wave0 * 16) >> 4;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      R_w[kt] = {0.f, 0.f, 0.f, 0.f};
      if (kt == row_blk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i * 4 + lg0 == lr0) R_w[kt][i] = 1.f;
        }
      }
    }
  }

  for (int c = 0; c < sd.seg_chunks; ++c) {
    const int L = (c + 1 == sd.seg_chunks) ? sd.last_chunk_len : kChunkSize;
    const uint8_t* ws = ws_base + static_cast<size_t>((sd.chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;
    B4s rt[4];
    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      BF* my_lds = wave_buf + wave_s * 1024;
      coop_load_16kb<kThreads>(buf_x, KdaChunkWs::w_cptr(ws), tid_s);
      if (tid_s < 128) d_lds[tid_s] = KdaChunkWs::dlast_cptr(ws)[tid_s];
      __syncthreads();
      F4 neg_pred[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(R_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) neg_pred[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, neg_pred[I]);
      }
      pin_f4(neg_pred[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(R_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) neg_pred[I] = mmac_bf16_16x16x16(buf_x[(I * 8 + kt) * 64 + lane_s], sb, neg_pred[I]);
      }
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int i = 0; i < 4; ++i) neg_pred[I][i] = -neg_pred[I][i];
      transpose_u_wave_local(my_lds, neg_pred, L, rt, lr_s, lg_s);
      __syncthreads();
    }
    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int lane_s = tid_s & 63, lg_s = lane_s >> 4;
      coop_load_16kb<kThreads>(buf_x, KdaChunkWs::ktail_cptr(ws), tid_s);
      __syncthreads();
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) R_w[kt][i] *= d_lds[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) R_w[kt] = mmac_bf16_16x16x16(rt[J], buf_x[(kt * 4 + J) * 64 + lane_s], R_w[kt]);
      }
      pin_f4(R_w[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) R_w[kt][i] *= d_lds[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) R_w[kt] = mmac_bf16_16x16x16(rt[J], buf_x[(kt * 4 + J) * 64 + lane_s], R_w[kt]);
      }
      __syncthreads();
    }
  }

  const int tid_e = hide_licm(static_cast<int>(threadIdx.x));
  const int wave_e = tid_e >> 6, lane_e = tid_e & 63;
  const int lg_e = lane_e >> 4, lr_e = lane_e & 15;
  const int pt = v_tile * 4 + wave_e;
  B4s* seg_R_head = seg_R_packed +
                    (static_cast<int64_t>(seg_global) * a.heads + h) * 64 * 64;
  store_packed_seg_r_wave(wave_buf + wave_e * 1024, R_w, seg_R_head,
                          pt, lane_e, lr_e, lg_e);
}

// =========================================================================
// Zero-LDS / Zero-Barrier 1-Wave Segment Prefix Scan (BV=16, 64t, 0 B LDS, Occ>=4!)
//   - Streams pre-packed 32 KB BF16 seg_R directly into mmac_bf16_16x16x16!
//   - In-place Hg <-> S_w swap + pre-converted sa[8] keeps VGPR <= 64 with 0 spill!
// =========================================================================
__global__ __launch_bounds__(64, 3) void kda_cp_seg_scan_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaSegmentDesc* __restrict__ seq_first_segs,
    const KdaSegmentDesc* __restrict__ all_segs,
    float* __restrict__ seg_H, const B4s* __restrict__ seg_R_packed) {
  if (plan->total_chunks <= 0 || !plan->use_cp) return;
  const int bid = blockIdx.x;
  const int v_tile = bid & 7;   // 0..7 (each 1-wave CTA handles 16 V-rows!)
  const int sh = bid >> 3;
  const int ms_idx = sh / a.heads;
  const int h = sh % a.heads;
  if (ms_idx >= plan->num_mseqs) return;

  const KdaSegmentDesc sd0 = seq_first_segs[ms_idx];
  const int slot = sd0.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);
  if (!valid_slot && a.state_ids != nullptr) return;

  const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
  const int lg = lane >> 4;
  const int lr = lane & 15;
  const int v_local = v_tile * 16;

  const int G = sd0.num_segs_in_seq;
  if (G <= 0) return;
  const int base = sd0.global_seg_base;

  F4 S_w[8];
  const int64_t off0 = (static_cast<int64_t>(base) * a.heads + h) * kHeadDim * kHeadDim;
  load_state_wave(S_w, seg_H + off0, v_local, lr, lg);

  for (int g = 1; g < G; ++g) {
    // Snapshot last chunk of previous r_seg (g >= 2) if tracked in prefix cache
    if (g >= 2 && a.track_chunk_to_slot != nullptr && a.final_state != nullptr && all_segs != nullptr) {
      const KdaSegmentDesc prev_sd = all_segs[base + g - 1];
      const int last_ck = prev_sd.chunk_base + prev_sd.seg_chunks - 1;
      const int tslot = a.track_chunk_to_slot[last_ck];
      if ((a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots)) {
        float* tr_h = a.final_state +
                      static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                      static_cast<int64_t>(h) * kHeadDim * kHeadDim;
        store_state_wave(S_w, tr_h, v_local, lr, lg);
      }
    }
    const int64_t sh_idx = static_cast<int64_t>(base + g) * a.heads + h;
    const B4s* Rg = seg_R_packed + sh_idx * 64 * 64;
    float* Hg = seg_H + sh_idx * kHeadDim * kHeadDim;

    B4s sa[8];
#pragma unroll
    for (int pt = 0; pt < 8; ++pt) sa[pt] = f4_to_b4s(S_w[pt]);

    float* row_h = Hg + (v_local + lr) * 128;
#pragma unroll
    for (int ok = 0; ok < 8; ++ok) {
      F4 h_cur;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = ok * 16 + i * 4 + lg;
        h_cur[i] = row_h[col];
        row_h[col] = S_w[ok][i];
      }
      S_w[ok] = h_cur;
    }
    pin_f4(S_w[0]);

#pragma unroll
    for (int pt = 0; pt < 8; ++pt) {
      const int lane_p = hide_licm(lane);
      const B4s a_p = sa[pt];
#pragma unroll
      for (int ok = 0; ok < 4; ++ok) {
        const B4s rb = Rg[(pt * 8 + ok) * 64 + lane_p];
        S_w[ok] = mmac_bf16_16x16x16(a_p, rb, S_w[ok]);
      }
      pin_f4(S_w[0]);
#pragma unroll
      for (int ok = 4; ok < 8; ++ok) {
        const B4s rb = Rg[(pt * 8 + ok) * 64 + lane_p];
        S_w[ok] = mmac_bf16_16x16x16(a_p, rb, S_w[ok]);
      }
      pin_f4(S_w[4]);
    }
  }

  if (G >= 2 && a.track_chunk_to_slot != nullptr && a.final_state != nullptr && all_segs != nullptr) {
    const KdaSegmentDesc last_sd = all_segs[base + G - 1];
    const int last_ck = last_sd.chunk_base + last_sd.seg_chunks - 1;
    const int tslot = a.track_chunk_to_slot[last_ck];
    if ((a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots)) {
      float* tr_h = a.final_state +
                    static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                    static_cast<int64_t>(h) * kHeadDim * kHeadDim;
      store_state_wave(S_w, tr_h, v_local, lr, lg);
    }
  }

  if (a.final_state != nullptr && valid_slot) {
    float* fin_h = a.final_state +
                   static_cast<int64_t>(slot) * a.final_state_slot_stride +
                   static_cast<int64_t>(h) * kHeadDim * kHeadDim;
    store_state_wave(S_w, fin_h, v_local, lr, lg);
  }
}

// =========================================================================
// gfx946 Coalesced 4-Wave (BV=64, 256t, 64 KB LDS -> 2 CTAs/CU) Segment Prefix Scan!
//   - Eliminates 8x cache-line amplification on seg_H R+W (100% coalesced F4 via XOR-swizzled s_lds!)
//   - Eliminates 4x redundant seg_R_packed HBM reads via shared Ping-Pong MLS_32x32_b16(bps=true)!
//   - Zero-ALU constant-offset lswz[ok] for r_lds reads + full track_chunk_to_slot snapshot support!
// =========================================================================
__global__ __launch_bounds__(256, 2) void kda_cp_seg_scan_946_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaSegmentDesc* __restrict__ seq_first_segs,
    const KdaSegmentDesc* __restrict__ all_segs,
    float* __restrict__ seg_H, const B4s* __restrict__ seg_R_packed) {
#if defined(__gfx946__)
  if (plan->total_chunks <= 0 || !plan->use_cp) return;
  const int bid = blockIdx.x;
  const int v_tile = bid & 1;   // 0..1 (BV=64: 2 CTAs/head)
  const int sh = bid >> 1;
  const int ms_idx = sh / a.heads;
  const int h = sh % a.heads;
  if (ms_idx >= plan->num_mseqs) return;

  const KdaSegmentDesc sd0 = seq_first_segs[ms_idx];
  const int slot = sd0.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);
  if (!valid_slot && a.state_ids != nullptr) return;

  alignas(4096) __shared__ B4s r_lds[2][32 * 64];  // 32,768 B (2x 16 KB MLS ping-pong!)
  alignas(16)   __shared__ float s_lds[4][16 * 128]; // 32,768 B (total = 65,536 B = exact 64 KB -> 2 CTAs/CU!)

  const int wave = get_wave_id_uniform();
  const int lane = hide_licm(static_cast<int>(threadIdx.x) & 63);
  const int lg = lane >> 4, lr = lane & 15;
  const int c4 = lane & 31, r_half = lane >> 5;
  const int v_local = v_tile * 64 + wave * 16;
  float* my_s = s_lds[wave];
  F4* my_s_f4 = reinterpret_cast<F4*>(my_s);

  const int G = sd0.num_segs_in_seq;
  if (G <= 0) return;
  const int base = sd0.global_seg_base;
  const int lane_base = lane ^ ((lane >> 5) << 1);
  int lswz[8];
#pragma unroll
  for (int ok = 0; ok < 8; ++ok) lswz[ok] = lane_base ^ (ok << 2);

  // Coalesced F4 load of initial seg_H[base] -> XOR-swizzled s_lds -> S_w[0..7]
  F4 S_w[8];
  {
    const F4* h0_f4 = reinterpret_cast<const F4*>(
        seg_H + (static_cast<int64_t>(base) * a.heads + h) * kHeadDim * kHeadDim +
        v_local * 128);
#pragma unroll
    for (int rp = 0; rp < 8; ++rp) {
      const int r = rp * 2 + r_half;
      my_s_f4[r * 32 + (c4 ^ r)] = h0_f4[r * 32 + c4];
    }
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int ok = 0; ok < 8; ++ok) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col_c4 = (ok * 4 + i) ^ lr;
        S_w[ok][i] = my_s[lr * 128 + col_c4 * 4 + lg];
      }
    }
    __builtin_amdgcn_wave_barrier();
  }

  for (int g = 1; g < G; ++g) {
    // Snapshot last chunk of previous r_seg (g >= 2) if tracked in prefix cache
    if (g >= 2 && a.track_chunk_to_slot != nullptr && a.final_state != nullptr && all_segs != nullptr) {
      const KdaSegmentDesc prev_sd = all_segs[base + g - 1];
      const int last_ck = prev_sd.chunk_base + prev_sd.seg_chunks - 1;
      const int tslot = a.track_chunk_to_slot[last_ck];
      if ((a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots)) {
        float* tr_h = a.final_state +
                      static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                      static_cast<int64_t>(h) * kHeadDim * kHeadDim;
        store_state_wave(S_w, tr_h, v_local, lr, lg);
      }
    }
    const int64_t sh_idx = static_cast<int64_t>(base + g) * a.heads + h;
    const B4s* Rg = seg_R_packed + sh_idx * 64 * 64;
    F4* hg_f4 = reinterpret_cast<F4*>(
        seg_H + sh_idx * kHeadDim * kHeadDim + v_local * 128);

    // Overlap first 16KB of Rg (pt=0..3) MLS prefetch with coalesced seg_H <-> S_w swap!
    mls_load_16kb_946<4>(r_lds[0], Rg, wave);

    B4s sa[8];
#pragma unroll
    for (int pt = 0; pt < 8; ++pt) sa[pt] = f4_to_b4s(S_w[pt]);

#pragma unroll
    for (int ok = 0; ok < 8; ++ok) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col_c4 = (ok * 4 + i) ^ lr;
        my_s[lr * 128 + col_c4 * 4 + lg] = S_w[ok][i];
      }
    }
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int rp = 0; rp < 8; ++rp) {
      const int r = rp * 2 + r_half;
      const F4 h_in = hg_f4[r * 32 + c4];
      const int s_idx = r * 32 + (c4 ^ r);
      const F4 s_out = my_s_f4[s_idx];
      hg_f4[r * 32 + c4] = s_out;
      my_s_f4[s_idx] = h_in;
    }
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int ok = 0; ok < 8; ++ok) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col_c4 = (ok * 4 + i) ^ lr;
        S_w[ok][i] = my_s[lr * 128 + col_c4 * 4 + lg];
      }
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();  // r_lds[0] (pt=0..3) ready!

    // Overlap second 16KB of Rg (pt=4..7) MLS prefetch with pt=0..3 MMAC!
    mls_load_16kb_946<4>(r_lds[1], Rg + 32 * 64, wave);
#pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
      const B4s a_p = sa[pt];
#pragma unroll
      for (int ok = 0; ok < 8; ++ok)
        S_w[ok] = mmac_bf16_16x16x16(a_p, r_lds[0][(pt * 8 + ok) * 64 + lswz[ok]], S_w[ok]);
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();  // r_lds[1] (pt=4..7) ready, r_lds[0] free!
#pragma unroll
    for (int pt = 4; pt < 8; ++pt) {
      const B4s a_p = sa[pt];
#pragma unroll
      for (int ok = 0; ok < 8; ++ok)
        S_w[ok] = mmac_bf16_16x16x16(a_p, r_lds[1][((pt - 4) * 8 + ok) * 64 + lswz[ok]], S_w[ok]);
    }
    if (g + 1 < G) {
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      __syncthreads();  // Ensure all waves finish r_lds[1] before next g overwrites r_lds[0]/r_lds[1]
    }
  }

  if (G >= 2 && a.track_chunk_to_slot != nullptr && a.final_state != nullptr && all_segs != nullptr) {
    const KdaSegmentDesc last_sd = all_segs[base + G - 1];
    const int last_ck = last_sd.chunk_base + last_sd.seg_chunks - 1;
    const int tslot = a.track_chunk_to_slot[last_ck];
    if ((a.skip_zero_slot ? (tslot > 0) : (tslot >= 0)) && (tslot < a.num_state_slots)) {
      float* tr_h = a.final_state +
                    static_cast<int64_t>(tslot) * a.final_state_slot_stride +
                    static_cast<int64_t>(h) * kHeadDim * kHeadDim;
      store_state_wave(S_w, tr_h, v_local, lr, lg);
    }
  }

  if (a.final_state != nullptr && valid_slot) {
    F4* fin_f4 = reinterpret_cast<F4*>(
        a.final_state + static_cast<int64_t>(slot) * a.final_state_slot_stride +
        static_cast<int64_t>(h) * kHeadDim * kHeadDim + v_local * 128);
#pragma unroll
    for (int ok = 0; ok < 8; ++ok) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col_c4 = (ok * 4 + i) ^ lr;
        my_s[lr * 128 + col_c4 * 4 + lg] = S_w[ok][i];
      }
    }
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int rp = 0; rp < 8; ++rp) {
      const int r = rp * 2 + r_half;
      fin_f4[r * 32 + c4] = my_s_f4[r * 32 + (c4 ^ r)];
    }
  }
#else
  (void)a; (void)plan; (void)seq_first_segs; (void)all_segs; (void)seg_H; (void)seg_R_packed;
#endif
  return;
}

#if defined(__gfx946__)
template <int kBV>
__global__ __launch_bounds__(kBV * 4, 2) void kda_cp_seg_output_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaSegmentDesc* __restrict__ r_segs, const int* __restrict__ r_global_ids,
    const uint8_t* __restrict__ ws_base, const float* __restrict__ seg_S_in) {
  if (plan->total_chunks <= 0 || !plan->use_cp || plan->bv != kBV) return;
  constexpr int kNumVTiles = kHeadDim / kBV;
  constexpr int kWaves = kBV / 16;
  constexpr int kThreads = kBV * 4;

  const int bid = blockIdx.x;
  const int v_tile = (kNumVTiles == 1) ? 0 : (bid % kNumVTiles);
  const int sh = (kNumVTiles == 1) ? bid : (bid / kNumVTiles);
  const int r_idx = sh / a.heads;
  const int h = sh % a.heads;
  if (r_idx >= plan->num_rsegs) return;

  const KdaSegmentDesc sd = r_segs[r_idx];
  const int seg_global = r_global_ids[r_idx];
  const int slot = sd.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);
  if (!valid_slot && a.state_ids != nullptr) return;

  const int64_t seg_bos = sd.seg_bos;
  const int seg_chunks = sd.seg_chunks;
  const int chunk_base = sd.chunk_base;
  const int last_chunk_len = sd.last_chunk_len;
  const int v_tile_base = v_tile * kBV;

  alignas(4096) __shared__ B4s buf_x[2][32 * 64];
  alignas(16) __shared__ BF wave_buf[kWaves * 1024];
  alignas(16) __shared__ B4s tri_lds[10 * 64];
  alignas(16) __shared__ float d_lds[2][128];

  F4 S_w[8];
  {
    const int wave0 = get_wave_id_uniform();
    const int lane0 = hide_licm(static_cast<int>(threadIdx.x) & 63);
    const int tid0 = wave0 * 64 + lane0;
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    const int64_t seg_off =
        (static_cast<int64_t>(seg_global) * a.heads + h) * kHeadDim * kHeadDim;
    load_state_wave(S_w, seg_S_in + seg_off, v_tile_base + wave0 * 16, lr0, lg0);

    const uint8_t* ws0 = ws_base + static_cast<size_t>(chunk_base * a.heads + h) * KdaChunkWs::kBytesPerChunk;
    mls_load_16kb_946<kWaves>(buf_x[0], KdaChunkWs::w_cptr(ws0), wave0);
    coop_load_5kb<kThreads>(tri_lds, KdaChunkWs::aqk_cptr(ws0), tid0);
    if (tid0 < 128) d_lds[0][tid0] = KdaChunkWs::dlast_cptr(ws0)[tid0];
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
  }

  for (int c = 0; c < seg_chunks; ++c) {
    const int s0 = c & 1;
    const int s1 = s0 ^ 1;
    const int64_t t0 = seg_bos + static_cast<int64_t>(c) * kChunkSize;
    const int L = (c + 1 == seg_chunks) ? last_chunk_len : kChunkSize;
    const bool has_next = (c + 1 < seg_chunks);

    B4s ut[4];
    {
      const int wave_s = get_wave_id_uniform();
      const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int vt_idx = (v_tile_base + wave_s * 16) >> 4;
      BF* my_lds = wave_buf + wave_s * 1024;
      const uint8_t* ws = ws_base + static_cast<size_t>((chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;

      mls_load_16kb_946<kWaves>(buf_x[s1], KdaChunkWs::q_cptr(ws), wave_s);

      const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
        const int lswz_kt = lane_base ^ (kt << 2);
#pragma unroll
        for (int I = 0; I < 4; ++I)
          acc[I] = mmac_bf16_16x16x16(buf_x[s0][(I * 8 + kt) * 64 + lswz_kt], sb, acc[I]);
      }
      const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        const B4 u0_b = __builtin_bit_cast(B4, u0_g[(vt_idx * 4 + I) * 64 + lane_s]);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[I][i] = bf_to_f32(u0_b[i]) - acc[I][i];
      }
      transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
      asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
      __syncthreads();
    }

    {
      const int wave_s = get_wave_id_uniform();
      const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int v_global = v_tile_base + wave_s * 16;
      BF* my_lds = wave_buf + wave_s * 1024;
      const uint8_t* ws = ws_base + static_cast<size_t>((chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;

      if (has_next) {
        mls_load_16kb_946<kWaves>(buf_x[s0], KdaChunkWs::ktail_cptr(ws), wave_s);
      }

      const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
        const int lswz_kt = lane_base ^ (kt << 2);
#pragma unroll
        for (int I = 0; I < 4; ++I)
          acc[I] = mmac_bf16_16x16x16_lts1(buf_x[s1][(I * 8 + kt) * 64 + lswz_kt], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int J = 0; J <= I; ++J)
          acc[I] = mmac_bf16_16x16x16_lts1(tri_lds[tri_blk_id(I, J) * 64 + lane_s], ut[J], acc[I]);

      if (has_next) {
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
      }
      store_out_64x16_wave_946(
          acc, my_lds, a.out + t0 * a.out_stride_t + h * kHeadDim + v_global,
          a.out_stride_t, L, lane_s, lr_s, lg_s);
      if (has_next) {
        __syncthreads();
      }
    }

    if (has_next) {
      const int wave_s = get_wave_id_uniform();
      const int lane_s = hide_licm(static_cast<int>(threadIdx.x) & 63);
      const int tid_s = wave_s * 64 + lane_s;
      const int lg_s = lane_s >> 4;
      const uint8_t* ws_next =
          ws_base + static_cast<size_t>((chunk_base + c + 1) * a.heads + h) * KdaChunkWs::kBytesPerChunk;
      mls_load_16kb_946<kWaves>(buf_x[s1], KdaChunkWs::w_cptr(ws_next), wave_s);

      const int lane_base = lane_s ^ ((lane_s >> 5) << 1);
      int lswz_j[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) lswz_j[m] = lane_base ^ (m << 2);
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) S_w[kt][i] *= d_lds[s0][kt * 16 + i * 4 + lg_s];
        const int j_base = (kt & 1) << 2;
#pragma unroll
        for (int J = 0; J < 4; ++J)
          S_w[kt] = mmac_bf16_16x16x16(ut[J], buf_x[s0][(kt * 4 + J) * 64 + lswz_j[j_base + J]], S_w[kt]);
      }
      coop_load_5kb<kThreads>(tri_lds, KdaChunkWs::aqk_cptr(ws_next), tid_s);
      if (tid_s < 128) d_lds[s1][tid_s] = KdaChunkWs::dlast_cptr(ws_next)[tid_s];
      asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
      __syncthreads();
      if (a.track_chunk_to_slot != nullptr && a.final_state != nullptr) {
        const int tslot_c = a.track_chunk_to_slot[chunk_base + c];
        if ((a.skip_zero_slot ? (tslot_c > 0) : (tslot_c >= 0)) &&
            (tslot_c < a.num_state_slots)) {
          const int wave_t = get_wave_id_uniform();
          const int lane_t = hide_licm(static_cast<int>(threadIdx.x) & 63);
          float* tr_h = a.final_state +
                        static_cast<int64_t>(tslot_c) * a.final_state_slot_stride +
                        static_cast<int64_t>(h) * kHeadDim * kHeadDim;
          store_state_wave(S_w, tr_h, v_tile_base + wave_t * 16, lane_t & 15, lane_t >> 4);
        }
      }
    }
  }
}
#else
template <int kBV>
__global__ __launch_bounds__(kBV * 4, (kBV == 64) ? 2 : 1) void kda_cp_seg_output_kernel(
    KdaPrefillArgs a, const KdaDevicePlan* __restrict__ plan,
    const KdaSegmentDesc* __restrict__ r_segs, const int* __restrict__ r_global_ids,
    const uint8_t* __restrict__ ws_base, const float* __restrict__ seg_S_in) {
  if (plan->total_chunks <= 0 || !plan->use_cp || plan->use_fused || plan->bv != kBV) return;
  constexpr int kNumVTiles = kHeadDim / kBV;
  constexpr int kWaves = kBV / 16;
  constexpr int kThreads = kBV * 4;
  constexpr int kPfVecs = 1024 / kThreads;
  constexpr int kBufSlots = (kBV == 128) ? 2 : 1;
  constexpr int kTriSlots = (kBV == 128) ? 2 : 1;

  const int bid = blockIdx.x;
  const int v_tile = (kNumVTiles == 1) ? 0 : (bid % kNumVTiles);
  const int sh = (kNumVTiles == 1) ? bid : (bid / kNumVTiles);
  const int r_idx = sh / a.heads;
  const int h = sh % a.heads;
  if (r_idx >= plan->num_rsegs) return;

  const KdaSegmentDesc sd = r_segs[r_idx];
  const int seg_global = r_global_ids[r_idx];
  const int slot = sd.slot;
  const bool valid_slot =
      (a.skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < a.num_state_slots);
  if (!valid_slot && a.state_ids != nullptr) return;

  const int64_t seg_bos = sd.seg_bos;
  const int seg_chunks = sd.seg_chunks;
  const int chunk_base = sd.chunk_base;
  const int last_chunk_len = sd.last_chunk_len;
  const int v_tile_base = v_tile * kBV;

  alignas(16) __shared__ B4s buf_x[kBufSlots][32 * 64];
  alignas(16) __shared__ BF wave_buf[kWaves * 1024];
  alignas(16) __shared__ B4s tri_lds[kTriSlots][10 * 64];
  alignas(16) __shared__ float d_lds[kBufSlots][128];

  F4 S_w[8];
  {
    const int tid0 = hide_licm(static_cast<int>(threadIdx.x));
    const int wave0 = tid0 >> 6, lane0 = tid0 & 63;
    const int lg0 = lane0 >> 4, lr0 = lane0 & 15;
    const int64_t seg_off =
        (static_cast<int64_t>(seg_global) * a.heads + h) * kHeadDim * kHeadDim;
    load_state_wave(S_w, seg_S_in + seg_off, v_tile_base + wave0 * 16, lr0, lg0);

    const uint8_t* ws0 = ws_base + static_cast<size_t>(chunk_base * a.heads + h) * KdaChunkWs::kBytesPerChunk;
    coop_load_16kb<kThreads>(buf_x[0], KdaChunkWs::w_cptr(ws0), tid0);
    coop_load_5kb<kThreads>(tri_lds[0], KdaChunkWs::aqk_cptr(ws0), tid0);
    if (tid0 < 128) d_lds[0][tid0] = KdaChunkWs::dlast_cptr(ws0)[tid0];
    __syncthreads();
  }

  int cur_b = 0;
  for (int c = 0; c < seg_chunks; ++c) {
    const int64_t t0 = seg_bos + static_cast<int64_t>(c) * kChunkSize;
    const int L = (c + 1 == seg_chunks) ? last_chunk_len : kChunkSize;
    const bool has_next = (c + 1 < seg_chunks);
    const int cur_d = (kBV == 128) ? (c & 1) : 0;
    const int nxt_d = (kBV == 128) ? (cur_d ^ 1) : 0;
    const int cur_t = cur_d;
    const int nxt_t = nxt_d;
    const int nxt_b = (kBV == 128) ? (cur_b ^ 1) : 0;

    B4s ut[4];
    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int vt_idx = (v_tile_base + wave_s * 16) >> 4;
      BF* my_lds = wave_buf + wave_s * 1024;
      const uint8_t* ws = ws_base + static_cast<size_t>((chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;
      const B4s* bx_r = buf_x[cur_b];

      B8 pf[kPfVecs];
      prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::q_cptr(ws), tid_s);
      pin_b8(pf[0]);

      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(bx_r[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(bx_r[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      const B4s* u0_g = KdaChunkWs::u0_cptr(ws);
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        const B4 u0_b = __builtin_bit_cast(B4, u0_g[(vt_idx * 4 + I) * 64 + lane_s]);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[I][i] = bf_to_f32(u0_b[i]) - acc[I][i];
      }
      transpose_u_wave_local(my_lds, acc, L, ut, lr_s, lg_s);
      if constexpr (kBV == 128) {
        commit_16kb_to_lds<kThreads>(buf_x[nxt_b], pf, tid_s);
        __syncthreads();
      } else {
        __syncthreads();
        commit_16kb_to_lds<kThreads>(buf_x[0], pf, tid_s);
        __syncthreads();
      }
    }

    {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int wave_s = tid_s >> 6, lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4, lr_s = lane_s & 15;
      const int v_global = v_tile_base + wave_s * 16;
      BF* my_lds = wave_buf + wave_s * 1024;
      const uint8_t* ws = ws_base + static_cast<size_t>((chunk_base + c) * a.heads + h) * KdaChunkWs::kBytesPerChunk;
      const B4s* bx_r = buf_x[nxt_b];
      const B4s* tr_r = tri_lds[cur_t];

      B8 pf[kPfVecs];
      if (has_next) {
        prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::ktail_cptr(ws), tid_s);
        pin_b8(pf[0]);
      }

      F4 acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(bx_r[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        const B4s sb = f4_to_b4s(S_w[kt]);
#pragma unroll
        for (int I = 0; I < 4; ++I) acc[I] = mmac_bf16_16x16x16(bx_r[(I * 8 + kt) * 64 + lane_s], sb, acc[I]);
      }
      pin_f4(acc[0]);
#pragma unroll
      for (int I = 0; I < 4; ++I)
#pragma unroll
        for (int J = 0; J <= I; ++J)
          acc[I] = mmac_bf16_16x16x16(tr_r[tri_blk_id(I, J) * 64 + lane_s], ut[J], acc[I]);
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for (int I = 0; I < 4; ++I) {
        const int R = 16 * I + lr_s;
#pragma unroll
        for (int i = 0; i < 4; ++i) my_lds[R * 16 + i * 4 + lg_s] = f32_to_bf_rne(acc[I][i]);
      }
      __builtin_amdgcn_wave_barrier();
      const int half_l = lane_s & 1, r_half = lane_s >> 1, k0_v = v_global + half_l * 8;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int R = pass * 32 + r_half;
        if (R < L) {
          *reinterpret_cast<B8*>(a.out + (t0 + R) * a.out_stride_t + h * kHeadDim + k0_v) =
              *reinterpret_cast<const B8*>(my_lds + R * 16 + half_l * 8);
        }
      }
      if (has_next) {
        if constexpr (kBV == 128) {
          commit_16kb_to_lds<kThreads>(buf_x[cur_b], pf, tid_s);
          __syncthreads();
        } else {
          __syncthreads();
          commit_16kb_to_lds<kThreads>(buf_x[0], pf, tid_s);
          __syncthreads();
        }
      }
    }

    if (has_next) {
      const int tid_s = hide_licm(static_cast<int>(threadIdx.x));
      const int lane_s = tid_s & 63;
      const int lg_s = lane_s >> 4;
      const uint8_t* ws_next =
          ws_base + static_cast<size_t>((chunk_base + c + 1) * a.heads + h) * KdaChunkWs::kBytesPerChunk;
      const B4s* bx_r = buf_x[cur_b];
      const float* dl_r = d_lds[cur_d];

      B8 pf[kPfVecs];
      B8 pf_aqk0{};
      float pf_dl = 0.f;
      prefetch_16kb_to_reg<kThreads>(pf, KdaChunkWs::w_cptr(ws_next), tid_s);
      pin_b8(pf[0]);
      if constexpr (kBV == 128) {
        if (tid_s < 320) {
          pf_aqk0 = reinterpret_cast<const B8*>(KdaChunkWs::aqk_cptr(ws_next))[tid_s];
          pin_b8(pf_aqk0);
        }
        if (tid_s < 128) {
          pf_dl = KdaChunkWs::dlast_cptr(ws_next)[tid_s];
          asm volatile("" : "+v"(pf_dl));
        }
      }

#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) S_w[kt][i] *= dl_r[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) S_w[kt] = mmac_bf16_16x16x16(ut[J], bx_r[(kt * 4 + J) * 64 + lane_s], S_w[kt]);
      }
      pin_f4(S_w[0]);
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) S_w[kt][i] *= dl_r[kt * 16 + i * 4 + lg_s];
#pragma unroll
        for (int J = 0; J < 4; ++J) S_w[kt] = mmac_bf16_16x16x16(ut[J], bx_r[(kt * 4 + J) * 64 + lane_s], S_w[kt]);
      }
      if constexpr (kBV == 128) {
        commit_16kb_to_lds<kThreads>(buf_x[nxt_b], pf, tid_s);
        if (tid_s < 320) reinterpret_cast<B8*>(tri_lds[nxt_t])[tid_s] = pf_aqk0;
        if (tid_s < 128) d_lds[nxt_d][tid_s] = pf_dl;
        __syncthreads();
      } else {
        __syncthreads();
        commit_16kb_to_lds<kThreads>(buf_x[0], pf, tid_s);
        coop_load_5kb<kThreads>(tri_lds[0], KdaChunkWs::aqk_cptr(ws_next), tid_s);
        if (tid_s < 128) d_lds[0][tid_s] = KdaChunkWs::dlast_cptr(ws_next)[tid_s];
        __syncthreads();
      }
      if (a.track_chunk_to_slot != nullptr && a.final_state != nullptr) {
        const int tslot_c = a.track_chunk_to_slot[chunk_base + c];
        if ((a.skip_zero_slot ? (tslot_c > 0) : (tslot_c >= 0)) &&
            (tslot_c < a.num_state_slots)) {
          const int tid_t = hide_licm(static_cast<int>(threadIdx.x));
          const int wave_t = tid_t >> 6, lane_t = tid_t & 63;
          float* tr_h = a.final_state +
                        static_cast<int64_t>(tslot_c) * a.final_state_slot_stride +
                        static_cast<int64_t>(h) * kHeadDim * kHeadDim;
          store_state_wave(S_w, tr_h, v_tile_base + wave_t * 16, lane_t & 15, lane_t >> 4);
        }
      }
    }
    if constexpr (kBV == 128) cur_b = nxt_b;
  }
}
#endif

// =========================================================================
// 256-Thread Parallel Zero-Sync GPU Planner (CUDA-Graph safe, 63-way parallel CP search!)
//   Uses ONLY __syncthreads() (multi-arch gfx928/gfx936/gfx938/gfx946 safe) -> ~3-5 us!
// =========================================================================
__device__ __forceinline__ int choose_direct_bv_dev(int num_seqs, int heads, int effective_cus) {
#if defined(__gfx946__)
  // Matches choose_direct_bv_host: MLS recurrence<64> beats BV=128 whenever N*H < effective_cus.
  return (num_seqs * heads < effective_cus) ? 64 : 128;
#else
  const int ctas_128 = num_seqs * heads;
  const int full_128 = ctas_128 / effective_cus;
  const int rem_128 = ctas_128 % effective_cus;
  const float c128 = static_cast<float>(full_128) * 1.00f + (rem_128 > 0 ? 1.00f : 0.0f);

  const int ctas_64 = ctas_128 * 2;
  const int slots_64 = effective_cus * 2;
  const int full_64 = ctas_64 / slots_64;
  const int rem_64 = ctas_64 % slots_64;
  const float tail_64 = (rem_64 == 0) ? 0.0f : ((rem_64 <= effective_cus) ? 0.86f : 1.05f);
  const float c64 = static_cast<float>(full_64) * 1.01f + tail_64;
  return (c64 < c128) ? 64 : 128;
#endif
}

__global__ __launch_bounds__(256, 1) void kda_gpu_plan_kernel(
    KdaPrefillArgs a, int mode, int effective_cus, int cp_seg_chunks,
    int max_chunks_cap, int max_segs_cap, int allow_fused,
    KdaDevicePlan* __restrict__ plan,
    KdaChunkTask* __restrict__ tasks,
    int* __restrict__ seq_chunk_bases,
    int* __restrict__ direct_seq_order,
    KdaSegmentDesc* __restrict__ segs,
    KdaSegmentDesc* __restrict__ f_segs,
    int* __restrict__ f_gids,
    KdaSegmentDesc* __restrict__ r_segs,
    KdaSegmentDesc* __restrict__ mseqs,
    int* __restrict__ r_gids) {
  if (blockIdx.x != 0) return;
  const int tid = threadIdx.x;
  const int N = a.num_seqs;

  __shared__ int s_scan[256];
  __shared__ int s_max[256];
  __shared__ int lds_nch[256];
  __shared__ int lds_base[256];
  __shared__ int lds_slot[256];
  __shared__ int64_t lds_bos[256];
  __shared__ int64_t lds_eos[256];
  __shared__ float cand_cost[64];
  __shared__ int cand_segc[64];
  __shared__ int s_meta[8];  // [0]=total_chunks, [1]=max_chunks, [2]=use_cp, [3]=seg_c, [4..7]=counts

  if (tid == 0) {
    plan->total_chunks = 0;
    plan->use_cp = 0;
    plan->bv = 128;
    plan->num_segs = 0;
    plan->num_fsegs = 0;
    plan->num_rsegs = 0;
    plan->num_mseqs = 0;
    plan->max_chunks_seq = 0;
    plan->chosen_seg_c = 32;
    plan->use_fused = 0;
    plan->effective_cus = effective_cus;
    s_meta[0] = 0;
    s_meta[1] = 0;
  }
  __syncthreads();
  if (N <= 0) return;

  // Phase 1: Tiled 256-wide parallel prefix sum of sequence chunk counts + max_chunks
  const bool small_n = (N <= 256);
  int carry_chunks = 0;
  int global_max_c = 0;
  for (int base_s = 0; base_s < N; base_s += 256) {
    const int s = base_s + tid;
    int nch = 0;
    if (s < N) {
      const int64_t bos = a.cu_seqlens ? a.cu_seqlens[s] : 0;
      const int64_t eos = a.cu_seqlens ? a.cu_seqlens[s + 1] : a.total_tokens;
      const int64_t len = eos - bos;
      nch = (len > 0) ? static_cast<int>((len + kChunkSize - 1) / kChunkSize) : 0;
      if (small_n) {
        lds_bos[s] = bos;
        lds_eos[s] = eos;
        lds_nch[s] = nch;
        lds_slot[s] = a.state_ids ? a.state_ids[s] : s;
      }
    }
    s_scan[tid] = nch;
    s_max[tid] = nch;
    __syncthreads();

    // Inclusive Hillis-Steele scan (bounded by uniform tile_n -> 0 barriers when N==1!)
    const int tile_n = (N - base_s < 256) ? (N - base_s) : 256;
    for (int off = 1; off < tile_n; off <<= 1) {
      const int v_add = (tid >= off) ? s_scan[tid - off] : 0;
      const int v_mx  = (tid >= off) ? s_max[tid - off] : 0;
      __syncthreads();
      s_scan[tid] += v_add;
      if (v_mx > s_max[tid]) s_max[tid] = v_mx;
      __syncthreads();
    }
    if (s < N) {
      const int excl = carry_chunks + (s_scan[tid] - nch);
      seq_chunk_bases[s] = excl;
      if (small_n) lds_base[s] = excl;
    }
    carry_chunks += s_scan[tile_n - 1];
    if (s_max[tile_n - 1] > global_max_c) global_max_c = s_max[tile_n - 1];
    __syncthreads();
  }

  const int total_chunks = (carry_chunks > max_chunks_cap) ? max_chunks_cap : carry_chunks;
  const int max_chunks = global_max_c;
  if (tid == 0) {
    plan->total_chunks = total_chunks;
    plan->max_chunks_seq = max_chunks;
    s_meta[0] = total_chunks;
    s_meta[1] = max_chunks;
  }
  __syncthreads();
  if (total_chunks <= 0) return;

  // Phase 2: All 256 threads emit KdaChunkTask[0..total_chunks-1] in parallel via binary search!
  for (int idx = tid; idx < total_chunks; idx += 256) {
    int lo = 0, hi = N - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      const int mb = small_n ? lds_base[mid] : seq_chunk_bases[mid];
      if (mb <= idx) lo = mid;
      else hi = mid - 1;
    }
    const int s = lo;
    const int s_base = small_n ? lds_base[s] : seq_chunk_bases[s];
    const int c = idx - s_base;
    const int64_t bos = small_n ? lds_bos[s] : (a.cu_seqlens ? a.cu_seqlens[s] : 0);
    const int64_t eos = small_n ? lds_eos[s] : (a.cu_seqlens ? a.cu_seqlens[s + 1] : a.total_tokens);
    const int slot = small_n ? lds_slot[s] : (a.state_ids ? a.state_ids[s] : s);
    const int64_t t0 = bos + static_cast<int64_t>(c) * kChunkSize;
    const int64_t rem = eos - t0;
    const int L = static_cast<int>(rem < kChunkSize ? rem : kChunkSize);
    tasks[idx] = {s, slot, bos, t0, L, c};
  }
  __syncthreads();
  if (mode == -1) return;

  // Phase 3: 63-Way Parallel CP Candidate Cost Evaluation (tid = 0..62 -> g_max = tid + 2!)
#if defined(__gfx946__)
  // Use min_seg=4 ONLY for medium single/few-seq (max_chunks in [24..47], e.g. T=2048 N=1 H=12 -> G=8 fills 96 CUs!),
  // keeping min_seg=8 for max_chunks >= 48 (prevents T=4096 from oversplitting into 2 waves of hr_reduce!)
  const int cand_min_seg = (N * a.heads <= effective_cus / 2 && max_chunks < 48) ? 4 : 8;
  constexpr int kMaxCpSegC = 64;
#else
  const int cand_min_seg = 8;
  constexpr int kMaxCpSegC = 256;
#endif
  int max_g = max_chunks / cand_min_seg;
  if (max_g < 2) max_g = 2;
  if (max_g > 64) max_g = 64;

  if (tid < 64) {
    float my_cost = 1e30f;
    int my_seg_c = 32;
#if defined(__gfx946__)
    // Exhaustively evaluate every integer seg_c in [cand_min_seg, cand_min_seg + 63] capped by g_max <= max_g.
    const int seg_c = cand_min_seg + tid;
    const int g_max = (max_chunks + seg_c - 1) / seg_c;
    if (g_max >= 2 && g_max <= max_g && seg_c >= cand_min_seg && seg_c <= kMaxCpSegC) {
#else
    const int g_max = tid + 2;
    if (g_max <= max_g) {
      const int seg_c = (max_chunks + g_max - 1) / g_max;
      if (seg_c >= cand_min_seg && seg_c <= kMaxCpSegC) {
#endif
        int total_f_segs = 0, total_r_segs = 0, max_sc = 0;
        for (int i = 0; i < N; ++i) {
          int nch;
          if (small_n) {
            nch = lds_nch[i];
          } else {
            const int64_t bos = a.cu_seqlens ? a.cu_seqlens[i] : 0;
            const int64_t eos = a.cu_seqlens ? a.cu_seqlens[i + 1] : a.total_tokens;
            const int64_t len = eos - bos;
            nch = (len > 0) ? static_cast<int>((len + kChunkSize - 1) / kChunkSize) : 0;
          }
          if (nch <= 0) continue;
          int G = (nch + seg_c - 1) / seg_c;
          if (G < 1) G = 1;
          total_f_segs += 1;
          if (G > 1) total_r_segs += (G - 1);
          const int sc = (nch + G - 1) / G;
          if (sc > max_sc) max_sc = sc;
        }
#if defined(__gfx946__)
        const int f_pairs = (a.heads + 1) >> 1;
        const int hr_ctas = total_f_segs * f_pairs + total_r_segs * a.heads;
        const int out_ctas = total_r_segs * a.heads;
        const int waves_hr = (hr_ctas + effective_cus - 1) / effective_cus;
        const int slots_out = effective_cus * 2;
        const int waves_out = (out_ctas > 0) ? ((out_ctas + slots_out - 1) / slots_out) : 0;
        my_cost = (waves_hr * 0.85f + waves_out * 1.00f) * static_cast<float>(max_sc) +
                  static_cast<float>(g_max) * 0.08f;
        my_seg_c = seg_c;
    }
#else
        const int hr_ctas = (total_f_segs + 2 * total_r_segs) * a.heads;
        const int out_ctas = total_r_segs * a.heads;
        const int waves_hr = (hr_ctas + effective_cus - 1) / effective_cus;
        const int waves_out = (out_ctas > 0) ? ((out_ctas + effective_cus - 1) / effective_cus) : 0;
        // Calibrated against gfx938 3-barrier double-buffered hr_reduce + seg_scan (~4 chunk-units/seg)
        const float hr_w = (waves_hr * 0.65f > 1.00f) ? (waves_hr * 0.65f) : 1.00f;
        my_cost = (hr_w + waves_out * 1.00f) * static_cast<float>(max_sc) +
                  static_cast<float>(g_max) * 4.0f;
        my_seg_c = seg_c;
      }
    }
#endif
    cand_cost[tid] = my_cost;
    cand_segc[tid] = my_seg_c;
  }
  __syncthreads();

  // 6-step parallel min reduction over 64 candidates
#pragma unroll
  for (int stride = 32; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      if (cand_cost[tid + stride] < cand_cost[tid]) {
        cand_cost[tid] = cand_cost[tid + stride];
        cand_segc[tid] = cand_segc[tid + stride];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    // Populate LPT (Longest-Processing-Time-First) sequence order for Direct K2
    if (direct_seq_order != nullptr) {
      for (int i = 0; i < N; ++i) direct_seq_order[i] = i;
      if (small_n && N > 1 && N <= 64) {
        for (int i = 1; i < N; ++i) {
          int key = direct_seq_order[i];
          int kn = lds_nch[key];
          int j = i - 1;
          while (j >= 0 && lds_nch[direct_seq_order[j]] < kn) {
            direct_seq_order[j + 1] = direct_seq_order[j];
            --j;
          }
          direct_seq_order[j + 1] = key;
        }
      }
    }

#if defined(__gfx946__)
    const float best_cp_cost = cand_cost[0];
#else
    const float best_cp_cost = cand_cost[0] + 18.0f;
#endif
    int best_seg_c = cand_segc[0];
    if (cand_cost[0] >= 1e29f) {
      best_seg_c = max_chunks / 4;
      if (best_seg_c < 8) best_seg_c = 8;
      if (best_seg_c > kMaxCpSegC) best_seg_c = kMaxCpSegC;
    }

    bool use_cp = false;
    bool use_fused = false;
    int bv = 128;
    int chosen_seg_c = cp_seg_chunks;
    const int min_seg_c = (cp_seg_chunks > 0) ? (cp_seg_chunks < 2 ? 2 : cp_seg_chunks) : cand_min_seg;

    if (mode == 5) {
      if (allow_fused) {
        use_fused = true; use_cp = false; bv = 128;
      } else {
        use_cp = false; bv = 128;
      }
    } else if (mode == 1) {
      use_cp = false; bv = 128;
    } else if (mode == 2) {
      use_cp = false; bv = 64;
    } else if (mode == 3) {
      use_cp = (max_chunks >= 4 && max_segs_cap > 0);
      bv = use_cp ? 128 : choose_direct_bv_dev(N, a.heads, effective_cus);
      if (use_cp && chosen_seg_c <= 0) chosen_seg_c = best_seg_c;
    } else if (mode == 4) {
      use_cp = (max_chunks >= 4 && max_segs_cap > 0);
      bv = use_cp ? 64 : choose_direct_bv_dev(N, a.heads, effective_cus);
      if (use_cp && chosen_seg_c <= 0) chosen_seg_c = best_seg_c;
    } else {
      bv = choose_direct_bv_dev(N, a.heads, effective_cus);
#if defined(__gfx946__)
      const int ctas_128 = N * a.heads;
      const int slots_128 = effective_cus * 2;
      const int full_128 = ctas_128 / slots_128;
      const int rem_128 = ctas_128 % slots_128;
      const float tail_128 = (rem_128 == 0) ? 0.0f : ((rem_128 <= effective_cus) ? 0.72f : 1.00f);
      const float c128 = (static_cast<float>(full_128) + tail_128) * static_cast<float>(max_chunks);
      const int ctas_64 = ctas_128 * 2;
      const int slots_64 = effective_cus * 2;
      const int full_64 = ctas_64 / slots_64;
      const int rem_64 = ctas_64 % slots_64;
      const float tail_64 = (rem_64 == 0) ? 0.0f : ((rem_64 <= effective_cus) ? 0.72f : 0.82f);
      const float c64 = (static_cast<float>(full_64) * 1.06f + tail_64) * static_cast<float>(max_chunks);
      const float best_direct = (bv == 64) ? c64 : c128;
      if (max_chunks >= 24 && max_segs_cap > 0 && best_cp_cost < best_direct * 0.98f) {
        use_cp = true;
        bv = 128;
        chosen_seg_c = (chosen_seg_c > 0) ? chosen_seg_c : best_seg_c;
      }
#else
      const int ctas_128 = N * a.heads;
      const int ctas_64 = ctas_128 * 2;
      const int slots_64 = effective_cus * 2;
      float best_direct = 1e30f;
      if (small_n && N <= 64 && direct_seq_order != nullptr) {
        // Exact LPT + snake-fold wave-load simulation over CU slots (in LDS -> 0 scratch!)
        __shared__ int lds_loads[256];
        auto sim_cost = [&](int sim_bv) -> float {
          const int c_per_seq = a.heads * (kHeadDim / sim_bv);
          const int total_ctas = N * c_per_seq;
          if (sim_bv == 64 && N > 1 && total_ctas > effective_cus && total_ctas <= 2 * effective_cus) {
            const int over = total_ctas - effective_cus;
            auto task_d = [&](int tidx) -> int {
              const int rk = tidx / c_per_seq;
              return (rk < N) ? lds_nch[direct_seq_order[rk]] : 0;
            };
            float max_t = 0.f;
            for (int cu = 0; cu < effective_cus; ++cu) {
              if (cu < over) {
                const int d0 = task_d((total_ctas - 2 * over) + cu);
                const int d1 = task_d((total_ctas - 1) - cu);
                const int lo = (d0 < d1) ? d0 : d1;
                const int hi = (d0 > d1) ? d0 : d1;
                const float t = static_cast<float>(lo) * 1.01f + static_cast<float>(hi - lo) * 0.86f;
                if (t > max_t) max_t = t;
              } else {
                const float t = static_cast<float>(task_d(cu - over)) * 0.86f;
                if (t > max_t) max_t = t;
              }
            }
            return max_t;
          }
          const int slots = effective_cus * (sim_bv == 64 ? 2 : 1);
          const int eff_slots = (slots <= 256) ? slots : 256;
          for (int k = 0; k < eff_slots; ++k) lds_loads[k] = 0;
          int next_slot = 0;
          for (int r = 0; r < N; ++r) {
            const int d = lds_nch[direct_seq_order[r]];
            if (d <= 0) continue;
            for (int c = 0; c < c_per_seq; ++c) {
              if (next_slot < eff_slots) {
                lds_loads[next_slot++] += d;
              } else {
                int min_i = 0, min_v = lds_loads[0];
                for (int k = 1; k < eff_slots; ++k) {
                  if (lds_loads[k] < min_v) { min_v = lds_loads[k]; min_i = k; }
                }
                lds_loads[min_i] += d;
              }
            }
          }
          if (sim_bv == 128) {
            int makespan = 0;
            for (int k = 0; k < eff_slots; ++k)
              if (lds_loads[k] > makespan) makespan = lds_loads[k];
            return static_cast<float>(makespan);
          }
          const int pair_cus = (effective_cus <= 128) ? effective_cus : 128;
          float max_t = 0.f;
          for (int cu = 0; cu < pair_cus; ++cu) {
            const int s0 = lds_loads[cu];
            const int s1 = (cu + pair_cus < eff_slots) ? lds_loads[cu + pair_cus] : 0;
            const int lo = (s0 < s1) ? s0 : s1;
            const int hi = (s0 > s1) ? s0 : s1;
            const float t = static_cast<float>(lo) * 1.01f + static_cast<float>(hi - lo) * 0.86f;
            if (t > max_t) max_t = t;
          }
          return max_t;
        };
        const float c128 = sim_cost(128);
        const float c64 = sim_cost(64);
        bv = (c64 < c128) ? 64 : 128;
        best_direct = (bv == 64) ? c64 : c128;
      } else {
        const int full_128 = ctas_128 / effective_cus;
        const int rem_128 = ctas_128 % effective_cus;
        const float c128 = (static_cast<float>(full_128) + (rem_128 > 0 ? 1.0f : 0.0f)) *
                           static_cast<float>(max_chunks);
        const int full_64 = ctas_64 / slots_64;
        const int rem_64 = ctas_64 % slots_64;
        const float tail_64 = (rem_64 == 0) ? 0.0f : ((rem_64 <= effective_cus) ? 0.86f : 1.05f);
        const float c64 = (static_cast<float>(full_64) * 1.01f + tail_64) * static_cast<float>(max_chunks);
        best_direct = (bv == 64) ? c64 : c128;
      }

      if (max_chunks >= 24 && max_segs_cap > 0 && best_cp_cost < best_direct * 0.96f) {
        use_cp = true;
        bv = 128;
        chosen_seg_c = (chosen_seg_c > 0) ? chosen_seg_c : best_seg_c;
      }
#endif
    }

    int seg_c = (chosen_seg_c > 0) ? chosen_seg_c : 32;
    if (seg_c < min_seg_c) seg_c = min_seg_c;
    if (seg_c > kMaxCpSegC) seg_c = kMaxCpSegC;

    plan->use_cp = use_cp ? 1 : 0;
    plan->use_fused = use_fused ? 1 : 0;
    plan->bv = bv;
    plan->chosen_seg_c = seg_c;
    s_meta[2] = use_cp ? 1 : 0;
    s_meta[3] = seg_c;
  }
  __syncthreads();
  if (!s_meta[2]) return;

  // Phase 4: Parallel Segment Descriptor Emission (with strict max_segs_cap overflow guard!)
  const int seg_c = s_meta[3];
  int total_segs_needed = 0;
  for (int base_s = 0; base_s < N; base_s += 256) {
    const int s = base_s + tid;
    int G = 0;
    if (s < N) {
      int nch;
      if (small_n) {
        nch = lds_nch[s];
      } else {
        const int64_t bos = a.cu_seqlens ? a.cu_seqlens[s] : 0;
        const int64_t eos = a.cu_seqlens ? a.cu_seqlens[s + 1] : a.total_tokens;
        const int64_t len = eos - bos;
        nch = (len > 0) ? static_cast<int>((len + kChunkSize - 1) / kChunkSize) : 0;
      }
      if (nch > 0) {
        G = (nch + seg_c - 1) / seg_c;
        if (G < 1) G = 1;
      }
    }
    s_scan[tid] = G;
    __syncthreads();
    const int tile_n = (N - base_s < 256) ? (N - base_s) : 256;
    for (int off = 1; off < tile_n; off <<= 1) {
      const int v_add = (tid >= off) ? s_scan[tid - off] : 0;
      __syncthreads();
      s_scan[tid] += v_add;
      __syncthreads();
    }
    total_segs_needed += s_scan[tile_n - 1];
    __syncthreads();
  }

  if (total_segs_needed > max_segs_cap) {
    if (tid == 0) {
      plan->use_cp = 0;
      plan->bv = choose_direct_bv_dev(N, a.heads, effective_cus);
      plan->num_segs = 0;
      plan->num_fsegs = 0;
      plan->num_rsegs = 0;
      plan->num_mseqs = 0;
    }
    return;
  }

  // Emit KdaSegmentDesc arrays cleanly across tiles of 256 sequences (parallel across segments when small_n!)
  if (small_n) {
    // Compute per-seq G, f_cnt, r_cnt, m_cnt & exclusive prefix bases in LDS
    __shared__ int seg_base_lds[256], f_base_lds[256], r_base_lds[256], m_base_lds[256], G_lds[256];
    const int nch = (tid < N) ? lds_nch[tid] : 0;
    const int G = (nch > 0) ? (((nch + seg_c - 1) / seg_c) < 1 ? 1 : ((nch + seg_c - 1) / seg_c)) : 0;
    G_lds[tid] = G;
    const int fc = (G >= 1) ? 1 : 0;
    const int rc = (G > 1) ? (G - 1) : 0;
    const int mc = (G > 1) ? 1 : 0;
    seg_base_lds[tid] = G;
    f_base_lds[tid] = fc;
    r_base_lds[tid] = rc;
    m_base_lds[tid] = mc;
    __syncthreads();
    for (int off = 1; off < N; off <<= 1) {
      const int a0 = (tid >= off) ? seg_base_lds[tid - off] : 0;
      const int a1 = (tid >= off) ? f_base_lds[tid - off] : 0;
      const int a2 = (tid >= off) ? r_base_lds[tid - off] : 0;
      const int a3 = (tid >= off) ? m_base_lds[tid - off] : 0;
      __syncthreads();
      seg_base_lds[tid] += a0;
      f_base_lds[tid] += a1;
      r_base_lds[tid] += a2;
      m_base_lds[tid] += a3;
      __syncthreads();
    }
    const int tot_segs  = seg_base_lds[N - 1];
    const int tot_fsegs = f_base_lds[N - 1];
    const int tot_rsegs = r_base_lds[N - 1];
    const int tot_mseqs = m_base_lds[N - 1];
    const int my_sb = seg_base_lds[tid] - G;
    const int my_fb = f_base_lds[tid] - fc;
    const int my_rb = r_base_lds[tid] - rc;
    const int my_mb = m_base_lds[tid] - mc;
    __syncthreads();
    seg_base_lds[tid] = my_sb;
    f_base_lds[tid] = my_fb;
    r_base_lds[tid] = my_rb;
    m_base_lds[tid] = my_mb;
    __syncthreads();

    // All 256 threads emit all segments in parallel!
    for (int gid = tid; gid < tot_segs; gid += 256) {
      int lo = 0, hi = N - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (seg_base_lds[mid] <= gid) lo = mid;
        else hi = mid - 1;
      }
      const int s = lo;
      const int g = gid - seg_base_lds[s];
      const int Gs = G_lds[s];
      const int nch_s = lds_nch[s];
      const int64_t bos = lds_bos[s];
      const int64_t eos = lds_eos[s];
      const int c_start = (g * nch_s) / Gs;
      const int c_end = ((g + 1) * nch_s) / Gs;
      const int sc = c_end - c_start;
      const int64_t sbos = bos + static_cast<int64_t>(c_start) * kChunkSize;
      const int64_t seos_cand = sbos + static_cast<int64_t>(sc) * kChunkSize;
      const int64_t seos = (seos_cand < eos) ? seos_cand : eos;
      const int last_l = static_cast<int>(seos - (sbos + static_cast<int64_t>(sc - 1) * kChunkSize));
      KdaSegmentDesc d{};
      d.seq_id = s; d.slot = lds_slot[s]; d.seq_bos = bos; d.seg_bos = sbos;
      d.chunk_base = lds_base[s] + c_start;
      d.seg_chunks = sc; d.last_chunk_len = last_l;
      d.seg_idx_in_seq = g; d.num_segs_in_seq = Gs; d.global_seg_base = seg_base_lds[s];
      segs[gid] = d;
      if (g == 0) {
        const int fi = f_base_lds[s];
        f_segs[fi] = d;
        f_gids[fi] = gid;
        if (Gs > 1) mseqs[m_base_lds[s]] = d;
      } else {
        const int ri = r_base_lds[s] + (g - 1);
        r_segs[ri] = d;
        r_gids[ri] = gid;
      }
    }
    if (tid == 0) {
      plan->num_segs = tot_segs;
      plan->num_fsegs = tot_fsegs;
      plan->num_rsegs = tot_rsegs;
      plan->num_mseqs = tot_mseqs;
    }
  } else if (tid == 0) {
    // Large batch N > 256 fallback (rare in CP since N*H already saturates 64/72 CUs)
    int n_segs = 0, n_fsegs = 0, n_rsegs = 0, n_mseqs = 0;
    for (int i = 0; i < N; ++i) {
      const int64_t bos = a.cu_seqlens ? a.cu_seqlens[i] : 0;
      const int64_t eos = a.cu_seqlens ? a.cu_seqlens[i + 1] : a.total_tokens;
      const int64_t len = eos - bos;
      if (len <= 0) continue;
      const int slot = a.state_ids ? a.state_ids[i] : i;
      const int nch = static_cast<int>((len + kChunkSize - 1) / kChunkSize);
      int Gs = (nch + seg_c - 1) / seg_c;
      if (Gs < 1) Gs = 1;
      const int base_seg = n_segs;
      for (int g = 0; g < Gs && n_segs < max_segs_cap; ++g) {
        const int c_start = (g * nch) / Gs;
        const int c_end = ((g + 1) * nch) / Gs;
        const int sc = c_end - c_start;
        if (sc <= 0) continue;
        const int64_t sbos = bos + static_cast<int64_t>(c_start) * kChunkSize;
        const int64_t seos_cand = sbos + static_cast<int64_t>(sc) * kChunkSize;
        const int64_t seos = (seos_cand < eos) ? seos_cand : eos;
        const int last_l = static_cast<int>(seos - (sbos + static_cast<int64_t>(sc - 1) * kChunkSize));
        KdaSegmentDesc d{};
        d.seq_id = i; d.slot = slot; d.seq_bos = bos; d.seg_bos = sbos;
        d.chunk_base = seq_chunk_bases[i] + c_start;
        d.seg_chunks = sc; d.last_chunk_len = last_l;
        d.seg_idx_in_seq = g; d.num_segs_in_seq = Gs; d.global_seg_base = base_seg;
        const int gid = n_segs;
        segs[n_segs++] = d;
        if (g == 0) {
          f_segs[n_fsegs] = d;
          f_gids[n_fsegs] = gid;
          ++n_fsegs;
          if (Gs > 1) mseqs[n_mseqs++] = d;
        } else {
          r_segs[n_rsegs] = d;
          r_gids[n_rsegs] = gid;
          ++n_rsegs;
        }
      }
    }
    plan->num_segs = n_segs;
    plan->num_fsegs = n_fsegs;
    plan->num_rsegs = n_rsegs;
    plan->num_mseqs = n_mseqs;
  }
}

inline size_t align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

struct KdaPrefillWsLayout {
  int max_chunks;
  int max_segs;
  bool cp_possible;
  size_t off_plan;
  size_t off_tasks;
  size_t off_seq_bases;
  size_t off_seq_order;
  size_t off_segs;
  size_t off_fsegs;
  size_t off_fgids;
  size_t off_rsegs;
  size_t off_mseqs;
  size_t off_rgids;
  size_t meta_bytes;
  size_t off_ws_k1;
  size_t off_seg_H;
  size_t off_seg_R;
  size_t total_bytes;
};

KdaPrefillWsLayout compute_ws_layout(int64_t total_tokens, int num_seqs, int heads,
                                     int mode, int cp_seg_chunks) {
  KdaPrefillWsLayout L{};
  L.max_chunks = std::max(1, static_cast<int>(total_tokens / kChunkSize) + num_seqs);
  const int min_seg_c = (cp_seg_chunks > 0) ? std::max(2, cp_seg_chunks) : 4;
  L.cp_possible = (mode == 3 || mode == 4 || (mode == 0 && total_tokens >= 1536));
  L.max_segs = L.cp_possible ? ((L.max_chunks / min_seg_c) + num_seqs + 4) : 0;

  size_t cur = 0;
  L.off_plan = cur;       cur += align256(sizeof(KdaDevicePlan));
  L.off_tasks = cur;      cur += align256(static_cast<size_t>(L.max_chunks) * sizeof(KdaChunkTask));
  L.off_seq_bases = cur;  cur += align256(static_cast<size_t>(num_seqs) * sizeof(int));
  L.off_seq_order = cur;  cur += align256(static_cast<size_t>(num_seqs) * sizeof(int));
  L.off_segs = cur;       cur += L.cp_possible ? align256(static_cast<size_t>(L.max_segs) * sizeof(KdaSegmentDesc)) : 0;
  L.off_fsegs = cur;      cur += L.cp_possible ? align256(static_cast<size_t>(num_seqs + 4) * sizeof(KdaSegmentDesc)) : 0;
  L.off_fgids = cur;      cur += L.cp_possible ? align256(static_cast<size_t>(num_seqs + 4) * sizeof(int)) : 0;
  L.off_rsegs = cur;      cur += L.cp_possible ? align256(static_cast<size_t>(L.max_segs) * sizeof(KdaSegmentDesc)) : 0;
  L.off_mseqs = cur;      cur += L.cp_possible ? align256(static_cast<size_t>(num_seqs + 4) * sizeof(KdaSegmentDesc)) : 0;
  L.off_rgids = cur;      cur += L.cp_possible ? align256(static_cast<size_t>(L.max_segs) * sizeof(int)) : 0;
  L.meta_bytes = cur;
  L.off_ws_k1 = cur;      cur += align256(static_cast<size_t>(L.max_chunks) * heads * KdaChunkWs::kBytesPerChunk);
  const size_t h_bytes = L.cp_possible
      ? align256(static_cast<size_t>(L.max_segs) * heads * kHeadDim * kHeadDim * sizeof(float))
      : 0;
  const size_t r_bytes = L.cp_possible
      ? align256(static_cast<size_t>(L.max_segs) * heads * 64 * 64 * sizeof(B4s))
      : 0;
  L.off_seg_H = cur;      cur += h_bytes;
  L.off_seg_R = cur;      cur += r_bytes;
  L.total_bytes = cur;
  return L;
}

struct FallbackDeviceWs {
  uint8_t* ptr[16] = {};
  size_t cap[16] = {};
  hipError_t ensure(size_t bytes, uint8_t*& out_ptr) {
    int dev = 0;
    (void)hipGetDevice(&dev);
    const int d = (dev >= 0 && dev < 16) ? dev : 0;
    if (bytes > cap[d]) {
      if (ptr[d]) (void)hipFree(ptr[d]);
      cap[d] = bytes;
      hipError_t e = hipMalloc(&ptr[d], cap[d]);
      if (e != hipSuccess) { cap[d] = 0; ptr[d] = nullptr; out_ptr = nullptr; return e; }
    }
    out_ptr = ptr[d];
    return hipSuccess;
  }
};

FallbackDeviceWs& get_fallback_ws() {
  static FallbackDeviceWs ws;
  return ws;
}

int choose_direct_bv_host(int num_seqs, int heads, int effective_cus, bool is946) {
  if (is946) {
    // On gfx946 with MLS recurrence<64>, BV=64 empirically beats BV=128 whenever N*H < effective_cus.
    return (num_seqs * heads < effective_cus) ? 64 : 128;
  }
  const int ctas_128 = num_seqs * heads;
  const int full_128 = ctas_128 / effective_cus;
  const int rem_128 = ctas_128 % effective_cus;
  const float c128 = static_cast<float>(full_128) * 1.00f + (rem_128 > 0 ? 1.00f : 0.0f);
  const int ctas_64 = ctas_128 * 2;
  const int slots_64 = effective_cus * 2;
  const int full_64 = ctas_64 / slots_64;
  const int rem_64 = ctas_64 % slots_64;
  const float tail_64 = (rem_64 == 0) ? 0.0f : ((rem_64 <= effective_cus) ? 0.86f : 1.05f);
  const float c64 = static_cast<float>(full_64) * 1.01f + tail_64;
  return (c64 < c128) ? 64 : 128;
}

inline hipError_t launch_die_kernel(
    const void* fn, dim3 grid, dim3 block, void** kargs, hipStream_t stream,
    bool pin_die0, unsigned int linear_chunk) {
#if defined(LIGHTOP_HAS_MULTIDIE)
  hipLaunchMultiDieConfig cfg{};
  if (pin_die0) {
    cfg.blockMode.mode = hipDispatchBlockMode;
    cfg.blockMode.dieMask = hipDie0;
    cfg.blockMode.numMcmBlockX = 1;
    cfg.blockMode.numMcmBlockY = 1;
    return hipLaunchKernelMultiDie(fn, grid, block, kargs, 0, stream, &cfg);
  }
  if (linear_chunk > 1) {
    cfg.linearMode.mode = hipDispatchLinearMode;
    cfg.linearMode.dieMask = hipDieAll;
    cfg.linearMode.chunkSize = linear_chunk;
    return hipLaunchKernelMultiDie(fn, grid, block, kargs, 0, stream, &cfg);
  }
#else
  (void)pin_die0; (void)linear_chunk;
#endif
  return hipLaunchKernel(fn, grid, block, kargs, 0, stream);
}

}  // namespace

size_t kda_prefill_workspace_bytes(int64_t total_tokens, int num_seqs, int heads,
                                   int mode, int cp_seg_chunks) {
  if (total_tokens <= 0 || num_seqs <= 0 || heads <= 0) return 0;
  return compute_ws_layout(total_tokens, num_seqs, heads, mode, cp_seg_chunks).total_bytes;
}

hipError_t build_kda_prefill_plan(
    const int64_t* cu_seqlens_cpu, const int32_t* state_ids_cpu,
    int64_t total_tokens, int num_seqs, int heads, int mode, int num_cus,
    int cp_seg_chunks, void* ext_workspace, size_t ext_workspace_bytes,
    KdaHostPlanSummary* out_summary, hipStream_t stream) {
  if (out_summary == nullptr) return hipErrorInvalidValue;
  *out_summary = KdaHostPlanSummary{};
  if (total_tokens <= 0 || num_seqs <= 0 || heads <= 0 || cu_seqlens_cpu == nullptr)
    return hipSuccess;

  const bool is946 = is_device_gfx946();
  const int effective_cus = (num_cus > 0) ? num_cus : get_device_cu_count();
  const KdaPrefillWsLayout L = compute_ws_layout(
      total_tokens, num_seqs, heads, mode, cp_seg_chunks);

  uint8_t* base = nullptr;
  if (ext_workspace != nullptr && ext_workspace_bytes >= L.total_bytes) {
    base = static_cast<uint8_t*>(ext_workspace);
  } else {
    hipError_t err = get_fallback_ws().ensure(L.total_bytes, base);
    if (err != hipSuccess) return err;
  }

  static thread_local std::vector<uint8_t> h_meta;
  h_meta.assign(L.meta_bytes, 0);

  auto* h_plan      = reinterpret_cast<KdaDevicePlan*>(h_meta.data() + L.off_plan);
  auto* h_tasks     = reinterpret_cast<KdaChunkTask*>(h_meta.data() + L.off_tasks);
  auto* h_seq_bases = reinterpret_cast<int*>(h_meta.data() + L.off_seq_bases);
  auto* h_seq_order = reinterpret_cast<int*>(h_meta.data() + L.off_seq_order);
  auto* h_segs      = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(h_meta.data() + L.off_segs) : nullptr;
  auto* h_fsegs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(h_meta.data() + L.off_fsegs) : nullptr;
  auto* h_fgids     = L.cp_possible ? reinterpret_cast<int*>(h_meta.data() + L.off_fgids) : nullptr;
  auto* h_rsegs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(h_meta.data() + L.off_rsegs) : nullptr;
  auto* h_mseqs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(h_meta.data() + L.off_mseqs) : nullptr;
  auto* h_rgids     = L.cp_possible ? reinterpret_cast<int*>(h_meta.data() + L.off_rgids) : nullptr;

  std::vector<int> nch(num_seqs, 0);
  int total_chunks = 0;
  int max_chunks = 0;
  for (int i = 0; i < num_seqs; ++i) {
    const int64_t bos = cu_seqlens_cpu[i];
    const int64_t eos = cu_seqlens_cpu[i + 1];
    const int64_t len = eos - bos;
    const int nc = (len > 0) ? static_cast<int>((len + kChunkSize - 1) / kChunkSize) : 0;
    nch[i] = nc;
    h_seq_bases[i] = total_chunks;
    h_seq_order[i] = i;
    const int slot = state_ids_cpu ? state_ids_cpu[i] : i;
    for (int c = 0; c < nc && total_chunks < L.max_chunks; ++c) {
      const int64_t t0 = bos + static_cast<int64_t>(c) * kChunkSize;
      const int64_t rem = eos - t0;
      const int clen = static_cast<int>(rem < kChunkSize ? rem : kChunkSize);
      h_tasks[total_chunks++] = {i, slot, bos, t0, clen, c};
    }
    if (nc > max_chunks) max_chunks = nc;
  }

  std::stable_sort(h_seq_order, h_seq_order + num_seqs,
                   [&](int a, int b) { return nch[a] > nch[b]; });

  const int cand_min_seg =
      (is946 && num_seqs * heads <= effective_cus / 2 && max_chunks < 48) ? 4 : 8;

  const int max_cp_seg_c = is946 ? 64 : 256;
  float best_cp_raw = 1e30f;
  int best_seg_c = std::max(8, std::min(max_cp_seg_c, max_chunks / 4));
  if (L.cp_possible && max_chunks >= cand_min_seg) {
    const int max_g = std::max(2, std::min(64, max_chunks / cand_min_seg));
    if (is946) {
      const int seg_c_end = std::min(max_cp_seg_c, cand_min_seg + 63);
      for (int seg_c = cand_min_seg; seg_c <= seg_c_end; ++seg_c) {
        const int g_max = (max_chunks + seg_c - 1) / seg_c;
        if (g_max < 2 || g_max > max_g) continue;
        int total_f = 0, total_r = 0, max_sc = 0;
        for (int i = 0; i < num_seqs; ++i) {
          if (nch[i] <= 0) continue;
          const int G = std::max(1, (nch[i] + seg_c - 1) / seg_c);
          total_f += 1;
          if (G > 1) total_r += (G - 1);
          const int sc = (nch[i] + G - 1) / G;
          if (sc > max_sc) max_sc = sc;
        }
        const int f_pairs = (heads + 1) >> 1;
        const int hr_ctas = total_f * f_pairs + total_r * heads;
        const int out_ctas = total_r * heads;
        const int waves_hr = (hr_ctas + effective_cus - 1) / effective_cus;
        const int slots_out = effective_cus * 2;
        const int waves_out = (out_ctas > 0) ? ((out_ctas + slots_out - 1) / slots_out) : 0;
        const float cost = (waves_hr * 0.85f + waves_out * 1.00f) * static_cast<float>(max_sc) +
                           static_cast<float>(g_max) * 0.08f;
        if (cost < best_cp_raw) {
          best_cp_raw = cost;
          best_seg_c = seg_c;
        }
      }
    } else {
      for (int g_max = 2; g_max <= max_g; ++g_max) {
        const int seg_c = (max_chunks + g_max - 1) / g_max;
        if (seg_c < cand_min_seg || seg_c > max_cp_seg_c) continue;
        int total_f = 0, total_r = 0, max_sc = 0;
        for (int i = 0; i < num_seqs; ++i) {
          if (nch[i] <= 0) continue;
          const int G = std::max(1, (nch[i] + seg_c - 1) / seg_c);
          total_f += 1;
          if (G > 1) total_r += (G - 1);
          const int sc = (nch[i] + G - 1) / G;
          if (sc > max_sc) max_sc = sc;
        }
        const int hr_ctas = (total_f + 2 * total_r) * heads;
        const int out_ctas = total_r * heads;
        const int waves_hr = (hr_ctas + effective_cus - 1) / effective_cus;
        const int waves_out = (out_ctas > 0) ? ((out_ctas + effective_cus - 1) / effective_cus) : 0;
        const float hr_w = std::max(1.00f, waves_hr * 0.65f);
        const float cost = (hr_w + waves_out * 1.00f) * static_cast<float>(max_sc) +
                           static_cast<float>(g_max) * 4.0f;
        if (cost < best_cp_raw) {
          best_cp_raw = cost;
          best_seg_c = seg_c;
        }
      }
    }
  }
  const float best_cp_cost = is946 ? best_cp_raw : (best_cp_raw + 18.0f);

  auto sim_direct_cost_938 = [&](int sim_bv) -> float {
    const int c_per_seq = heads * (kHeadDim / sim_bv);
    const int total_ctas = num_seqs * c_per_seq;
    if (sim_bv == 64 && num_seqs > 1 && total_ctas > effective_cus && total_ctas <= 2 * effective_cus) {
      const int over = total_ctas - effective_cus;
      auto task_d = [&](int tidx) -> int {
        const int rk = tidx / c_per_seq;
        return (rk < num_seqs) ? nch[h_seq_order[rk]] : 0;
      };
      float max_t = 0.f;
      for (int cu = 0; cu < effective_cus; ++cu) {
        if (cu < over) {
          const int d0 = task_d((total_ctas - 2 * over) + cu);
          const int d1 = task_d((total_ctas - 1) - cu);
          const int lo = std::min(d0, d1);
          const int hi = std::max(d0, d1);
          max_t = std::max(max_t, static_cast<float>(lo) * 1.01f + static_cast<float>(hi - lo) * 0.86f);
        } else {
          max_t = std::max(max_t, static_cast<float>(task_d(cu - over)) * 0.86f);
        }
      }
      return max_t;
    }
    const int slots = effective_cus * (sim_bv == 64 ? 2 : 1);
    std::vector<int> loads(slots, 0);
    int next_slot = 0;
    for (int r = 0; r < num_seqs; ++r) {
      const int d = nch[h_seq_order[r]];
      if (d <= 0) continue;
      for (int c = 0; c < c_per_seq; ++c) {
        if (next_slot < slots) {
          loads[next_slot++] += d;
        } else {
          auto it = std::min_element(loads.begin(), loads.end());
          *it += d;
        }
      }
    }
    if (sim_bv == 128) {
      int makespan = 0;
      for (int k = 0; k < slots; ++k) makespan = std::max(makespan, loads[k]);
      return static_cast<float>(makespan);
    }
    float max_t = 0.f;
    for (int cu = 0; cu < effective_cus; ++cu) {
      const int s0 = loads[cu];
      const int s1 = loads[cu + effective_cus];
      const int lo = std::min(s0, s1);
      const int hi = std::max(s0, s1);
      max_t = std::max(max_t, static_cast<float>(lo) * 1.01f + static_cast<float>(hi - lo) * 0.86f);
    }
    return max_t;
  };

  bool use_cp = false;
  bool use_fused = false;
  int bv = 128;
  int chosen_seg_c = cp_seg_chunks;
  const int min_seg_c = (cp_seg_chunks > 0) ? std::max(2, cp_seg_chunks) : cand_min_seg;
  if (mode == 5) {
    use_fused = is946;
    use_cp = false;
    bv = 128;
  } else if (mode == 1) {
    use_cp = false; bv = 128;
  } else if (mode == 2) {
    use_cp = false; bv = 64;
  } else if (mode == 3) {
    use_cp = (max_chunks >= 4 && L.max_segs > 0);
    bv = use_cp ? 128 : choose_direct_bv_host(num_seqs, heads, effective_cus, is946);
    if (use_cp && chosen_seg_c <= 0) chosen_seg_c = best_seg_c;
  } else if (mode == 4) {
    use_cp = (max_chunks >= 4 && L.max_segs > 0);
    bv = use_cp ? 64 : choose_direct_bv_host(num_seqs, heads, effective_cus, is946);
    if (use_cp && chosen_seg_c <= 0) chosen_seg_c = best_seg_c;
  } else {
    float best_direct;
    if (is946) {
      bv = choose_direct_bv_host(num_seqs, heads, effective_cus, true);
      const int ctas_128 = num_seqs * heads;
      const int slots_128 = effective_cus * 2;
      const int full_128 = ctas_128 / slots_128;
      const int rem_128 = ctas_128 % slots_128;
      const float tail_128 = (rem_128 == 0) ? 0.0f : ((rem_128 <= effective_cus) ? 0.72f : 1.00f);
      const float c128 = (static_cast<float>(full_128) + tail_128) * static_cast<float>(max_chunks);
      const int ctas_64 = ctas_128 * 2;
      const int slots_64 = effective_cus * 2;
      const int full_64 = ctas_64 / slots_64;
      const int rem_64 = ctas_64 % slots_64;
      const float tail_64 = (rem_64 == 0) ? 0.0f : ((rem_64 <= effective_cus) ? 0.72f : 0.82f);
      const float c64 = (static_cast<float>(full_64) * 1.06f + tail_64) * static_cast<float>(max_chunks);
      best_direct = (bv == 64) ? c64 : c128;
    } else {
      const float c128 = sim_direct_cost_938(128);
      const float c64 = sim_direct_cost_938(64);
      bv = (c64 < c128) ? 64 : 128;
      best_direct = (bv == 64) ? c64 : c128;
    }
    const float cp_margin = is946 ? 0.98f : 0.96f;
    if (max_chunks >= 24 && L.max_segs > 0 && best_cp_cost < best_direct * cp_margin) {
      use_cp = true;
      bv = 128;
      chosen_seg_c = (chosen_seg_c > 0) ? chosen_seg_c : best_seg_c;
    }
  }

  int seg_c = (chosen_seg_c > 0) ? chosen_seg_c : 32;
  seg_c = std::max(min_seg_c, std::min(max_cp_seg_c, seg_c));

  int n_segs = 0, n_fsegs = 0, n_rsegs = 0, n_mseqs = 0;
  if (use_cp && L.cp_possible) {
    int total_segs_needed = 0;
    for (int i = 0; i < num_seqs; ++i) {
      if (nch[i] > 0) total_segs_needed += std::max(1, (nch[i] + seg_c - 1) / seg_c);
    }
    if (total_segs_needed > L.max_segs) {
      use_cp = false;
      bv = choose_direct_bv_host(num_seqs, heads, effective_cus, is946);
    } else {
      for (int i = 0; i < num_seqs; ++i) {
        const int nc = nch[i];
        if (nc <= 0) continue;
        const int64_t bos = cu_seqlens_cpu[i];
        const int64_t eos = cu_seqlens_cpu[i + 1];
        const int slot = state_ids_cpu ? state_ids_cpu[i] : i;
        const int Gs = std::max(1, (nc + seg_c - 1) / seg_c);
        const int base_seg = n_segs;
        for (int g = 0; g < Gs; ++g) {
          const int c_start = (g * nc) / Gs;
          const int c_end = ((g + 1) * nc) / Gs;
          const int sc = c_end - c_start;
          const int64_t sbos = bos + static_cast<int64_t>(c_start) * kChunkSize;
          const int64_t seos = std::min(eos, sbos + static_cast<int64_t>(sc) * kChunkSize);
          const int last_l = static_cast<int>(seos - (sbos + static_cast<int64_t>(sc - 1) * kChunkSize));
          KdaSegmentDesc d{};
          d.seq_id = i; d.slot = slot; d.seq_bos = bos; d.seg_bos = sbos;
          d.chunk_base = h_seq_bases[i] + c_start;
          d.seg_chunks = sc; d.last_chunk_len = last_l;
          d.seg_idx_in_seq = g; d.num_segs_in_seq = Gs; d.global_seg_base = base_seg;
          const int gid = n_segs;
          h_segs[n_segs++] = d;
          if (g == 0) {
            h_fsegs[n_fsegs] = d;
            h_fgids[n_fsegs] = gid;
            ++n_fsegs;
            if (Gs > 1) h_mseqs[n_mseqs++] = d;
          } else {
            h_rsegs[n_rsegs] = d;
            h_rgids[n_rsegs] = gid;
            ++n_rsegs;
          }
        }
      }
    }
  }

  h_plan->total_chunks = total_chunks;
  h_plan->use_cp = use_cp ? 1 : 0;
  h_plan->bv = bv;
  h_plan->num_segs = n_segs;
  h_plan->num_fsegs = n_fsegs;
  h_plan->num_rsegs = n_rsegs;
  h_plan->num_mseqs = n_mseqs;
  h_plan->max_chunks_seq = max_chunks;
  h_plan->chosen_seg_c = seg_c;
  h_plan->use_fused = use_fused ? 1 : 0;
  h_plan->effective_cus = effective_cus;

  out_summary->total_chunks = total_chunks;
  out_summary->use_cp = use_cp ? 1 : 0;
  out_summary->bv = bv;
  out_summary->num_segs = n_segs;
  out_summary->num_fsegs = n_fsegs;
  out_summary->num_rsegs = n_rsegs;
  out_summary->num_mseqs = n_mseqs;
  out_summary->chosen_seg_c = seg_c;
  out_summary->use_fused = use_fused ? 1 : 0;
  out_summary->valid = 1;

  return hipMemcpyAsync(base, h_meta.data(), L.meta_bytes, hipMemcpyHostToDevice, stream);
}

hipError_t launch_kda_prefill_planned(
    const KdaPrefillArgs& args, bool has_conv,
    const KdaHostPlanSummary& summary, int mode, int num_cus,
    int cp_seg_chunks, hipStream_t stream, void* ext_workspace,
    size_t ext_workspace_bytes) {
  if (args.total_tokens <= 0 || args.num_seqs <= 0 || args.heads <= 0)
    return hipSuccess;
  if (!summary.valid || summary.total_chunks <= 0)
    return hipSuccess;

  (void)num_cus;
  const bool is946 = is_device_gfx946();
  const KdaPrefillWsLayout L = compute_ws_layout(
      args.total_tokens, args.num_seqs, args.heads, mode, cp_seg_chunks);

  uint8_t* base = nullptr;
  if (ext_workspace != nullptr && ext_workspace_bytes >= L.total_bytes) {
    base = static_cast<uint8_t*>(ext_workspace);
  } else {
    hipError_t err = get_fallback_ws().ensure(L.total_bytes, base);
    if (err != hipSuccess) return err;
  }

  auto* d_plan      = reinterpret_cast<KdaDevicePlan*>(base + L.off_plan);
  auto* d_tasks     = reinterpret_cast<KdaChunkTask*>(base + L.off_tasks);
  auto* d_seq_bases = reinterpret_cast<int*>(base + L.off_seq_bases);
  auto* d_seq_order = reinterpret_cast<int*>(base + L.off_seq_order);
  auto* d_segs      = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(base + L.off_segs) : nullptr;
  auto* d_fsegs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(base + L.off_fsegs) : nullptr;
  auto* d_fgids     = L.cp_possible ? reinterpret_cast<int*>(base + L.off_fgids) : nullptr;
  auto* d_rsegs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(base + L.off_rsegs) : nullptr;
  auto* d_mseqs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(base + L.off_mseqs) : nullptr;
  auto* d_rgids     = L.cp_possible ? reinterpret_cast<int*>(base + L.off_rgids) : nullptr;
  auto* d_ws        = base + L.off_ws_k1;
  auto* d_seg_H     = L.cp_possible ? reinterpret_cast<float*>(base + L.off_seg_H) : nullptr;
  auto* d_seg_R     = L.cp_possible ? reinterpret_cast<B4s*>(base + L.off_seg_R) : nullptr;

  KdaPrefillArgs args_mut = args;
  hipError_t err = hipSuccess;

  if (summary.use_fused) {
    const bool allow_fused =
        is946 && (!has_conv) &&
        (args.track_chunk_to_slot == nullptr) && (args.track_state == nullptr) &&
        ((args.q_stride_t & 7) == 0) && ((args.k_stride_t & 7) == 0) &&
        ((args.v_stride_t & 7) == 0) && ((args.a_stride_t & 7) == 0);
    if (!allow_fused) return hipErrorInvalidValue;
    const int fused_grid = args.num_seqs * args.heads;
    const bool pin_fused_die0 =
        (fused_grid <= 48) && (static_cast<int64_t>(summary.total_chunks) * args.heads <= 192);
    void* f_args[] = {&args_mut, &d_plan};
    const void* f_fn = args.safe_gate
        ? (const void*)kda_prefill_fused_946_kernel<true>
        : (const void*)kda_prefill_fused_946_kernel<false>;
    if (pin_fused_die0) {
      return launch_die_kernel(f_fn, dim3(fused_grid, 1, 1), dim3(512, 1, 1), f_args, stream, true, 0);
    }
    if (args.safe_gate) {
      kda_prefill_fused_946_kernel<true><<<fused_grid, 512, 0, stream>>>(args, d_plan);
    } else {
      kda_prefill_fused_946_kernel<false><<<fused_grid, 512, 0, stream>>>(args, d_plan);
    }
    return hipGetLastError();
  }

  const bool pin_short_die0 =
      is946 && (static_cast<int64_t>(summary.total_chunks) * args.heads <= 104) &&
      (args.num_seqs * args.heads <= 48);

  // Exact-grid K1 (zero empty-exit padding blocks!)
  dim3 k1_grid(summary.total_chunks, args.heads);
  if (pin_short_die0) {
    void* k1_args[] = {&args_mut, &d_plan, &d_tasks, &d_ws};
    const void* k1_fn = has_conv
        ? (args.safe_gate ? (const void*)kda_prefill_prepare_conv_kernel<true>
                          : (const void*)kda_prefill_prepare_conv_kernel<false>)
        : (args.safe_gate ? (const void*)kda_prefill_prepare_f1_kernel<true>
                          : (const void*)kda_prefill_prepare_f1_kernel<false>);
    err = launch_die_kernel(k1_fn, k1_grid, dim3(256, 1, 1), k1_args, stream, true, 0);
  } else if (has_conv) {
    if (args.safe_gate) {
      kda_prefill_prepare_conv_kernel<true><<<k1_grid, 256, 0, stream>>>(
          args, d_plan, d_tasks, d_ws);
    } else {
      kda_prefill_prepare_conv_kernel<false><<<k1_grid, 256, 0, stream>>>(
          args, d_plan, d_tasks, d_ws);
    }
    err = hipGetLastError();
  } else {
    if (args.safe_gate) {
      kda_prefill_prepare_f1_kernel<true><<<k1_grid, 256, 0, stream>>>(
          args, d_plan, d_tasks, d_ws);
    } else {
      kda_prefill_prepare_f1_kernel<false><<<k1_grid, 256, 0, stream>>>(
          args, d_plan, d_tasks, d_ws);
    }
    err = hipGetLastError();
  }
  if (err != hipSuccess) return err;
  if (mode == -1) return hipSuccess;

  // Single-path exact-grid K2 dispatch (ZERO dead empty-exit kernels!)
  if (!summary.use_cp) {
    const int num_v_tiles = kHeadDim / summary.bv;
    const int grid_x = args.num_seqs * args.heads * num_v_tiles;
    void* rec_args[] = {&args_mut, &d_plan, &d_seq_bases, &d_seq_order, &d_ws};
    if (summary.bv == 128) {
      if (pin_short_die0) {
        err = launch_die_kernel((const void*)kda_prefill_recurrence_kernel<128>,
                                dim3(grid_x, 1, 1), dim3(512, 1, 1), rec_args, stream, true, 0);
      } else {
        kda_prefill_recurrence_kernel<128><<<grid_x, 512, 0, stream>>>(
            args, d_plan, d_seq_bases, d_seq_order, d_ws);
        err = hipGetLastError();
      }
    } else {
      if (is946) {
        err = launch_die_kernel((const void*)kda_prefill_recurrence_kernel<64>,
                                dim3(grid_x, 1, 1), dim3(256, 1, 1), rec_args, stream,
                                pin_short_die0, pin_short_die0 ? 0u : 2u);
      } else {
        kda_prefill_recurrence_kernel<64><<<grid_x, 256, 0, stream>>>(
            args, d_plan, d_seq_bases, d_seq_order, d_ws);
        err = hipGetLastError();
      }
    }
    if (err != hipSuccess) return err;
  } else if (summary.bv == 128) {
    const unsigned int grid_scan = static_cast<unsigned int>(summary.num_mseqs * args.heads * 8);
    const int out_grid = summary.num_rsegs * args.heads;
    if (is946) {
      const int f_pairs = (args.heads + 1) >> 1;
      const int hr_grid_946 = summary.num_fsegs * f_pairs + summary.num_rsegs * args.heads;
      if (hr_grid_946 > 0) {
        kda_cp_hr_reduce_946_kernel<<<hr_grid_946, 1024, 0, stream>>>(
            args, d_plan, d_fsegs, d_fgids, d_rsegs, d_rgids, d_ws, d_seg_H, d_seg_R);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
      const unsigned int grid_scan_946 = static_cast<unsigned int>(summary.num_mseqs * args.heads * 2);
      if (grid_scan_946 > 0) {
        kda_cp_seg_scan_946_kernel<<<grid_scan_946, 256, 0, stream>>>(
            args, d_plan, d_mseqs, d_segs, d_seg_H, d_seg_R);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
    } else {
      const int hr_grid = (summary.num_fsegs + 2 * summary.num_rsegs) * args.heads;
      if (hr_grid > 0) {
        kda_cp_hr_reduce_kernel<<<hr_grid, 512, 0, stream>>>(
            args, d_plan, d_fsegs, d_fgids, d_rsegs, d_rgids, d_ws, d_seg_H, d_seg_R);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
      if (grid_scan > 0) {
        kda_cp_seg_scan_kernel<<<grid_scan, 64, 0, stream>>>(
            args, d_plan, d_mseqs, d_segs, d_seg_H, d_seg_R);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
    }
    if (out_grid > 0) {
      kda_cp_seg_output_kernel<128><<<out_grid, 512, 0, stream>>>(
          args, d_plan, d_rsegs, d_rgids, d_ws, d_seg_H);
      err = hipGetLastError(); if (err != hipSuccess) return err;
    }
  } else {
    const int seg_grid = summary.num_segs * args.heads * 2;
    const int r_grid = summary.num_rsegs * args.heads * 2;
    const unsigned int grid_scan = static_cast<unsigned int>(summary.num_mseqs * args.heads * 8);
    if (is946) {
      void* h_args[] = {&args_mut, &d_plan, &d_segs, &d_ws, &d_seg_H};
      void* r_args[] = {&args_mut, &d_plan, &d_rsegs, &d_rgids, &d_ws, &d_seg_R};
      void* o_args[] = {&args_mut, &d_plan, &d_rsegs, &d_rgids, &d_ws, &d_seg_H};
      if (seg_grid > 0) {
        err = launch_die_kernel((const void*)kda_cp_h_reduce_bv64_kernel, dim3(seg_grid, 1, 1), dim3(256, 1, 1), h_args, stream, false, 2u);
        if (err != hipSuccess) return err;
      }
      if (r_grid > 0) {
        err = launch_die_kernel((const void*)kda_cp_r_reduce_bv64_kernel, dim3(r_grid, 1, 1), dim3(256, 1, 1), r_args, stream, false, 2u);
        if (err != hipSuccess) return err;
      }
      const unsigned int grid_scan_946 = static_cast<unsigned int>(summary.num_mseqs * args.heads * 2);
      if (grid_scan_946 > 0) {
        kda_cp_seg_scan_946_kernel<<<grid_scan_946, 256, 0, stream>>>(
            args, d_plan, d_mseqs, d_segs, d_seg_H, d_seg_R);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
      if (r_grid > 0) {
        err = launch_die_kernel((const void*)kda_cp_seg_output_kernel<64>, dim3(r_grid, 1, 1), dim3(256, 1, 1), o_args, stream, false, 2u);
        if (err != hipSuccess) return err;
      }
    } else {
      if (seg_grid > 0) {
        kda_cp_h_reduce_bv64_kernel<<<seg_grid, 256, 0, stream>>>(
            args, d_plan, d_segs, d_ws, d_seg_H);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
      if (r_grid > 0) {
        kda_cp_r_reduce_bv64_kernel<<<r_grid, 256, 0, stream>>>(
            args, d_plan, d_rsegs, d_rgids, d_ws, d_seg_R);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
      if (grid_scan > 0) {
        kda_cp_seg_scan_kernel<<<grid_scan, 64, 0, stream>>>(
            args, d_plan, d_mseqs, d_segs, d_seg_H, d_seg_R);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
      if (r_grid > 0) {
        kda_cp_seg_output_kernel<64><<<r_grid, 256, 0, stream>>>(
            args, d_plan, d_rsegs, d_rgids, d_ws, d_seg_H);
        err = hipGetLastError(); if (err != hipSuccess) return err;
      }
    }
  }

  if (has_conv && args.update_conv_state && args.conv_state != nullptr && args.cu_seqlens != nullptr) {
    err = launch_kda_conv_state_commit_varlen(
        args.mixed_qkv, args.conv_state, args.cu_seqlens, args.state_ids,
        args.has_initial_conv_state, args.qkv_stride_t, args.cs_stride_slot,
        args.cs_stride_win, 0, 3 * args.heads * kHeadDim, args.num_seqs,
        args.num_conv_slots, args.skip_zero_slot, stream);
  }
  return err;
}

// mode: 0 = AUTO (64-CU / 72-CU / 96-CU gfx946 planner), 1 = Direct BV128, 2 = Direct BV64, 3 = CP (BV128), 4 = CP (BV64), 5 = gfx946 Fused
hipError_t launch_kda_prefill(const KdaPrefillArgs& args, bool has_conv,
                              const int64_t* cu_seqlens_cpu,
                              const int32_t* state_ids_cpu, int mode,
                              int num_cus, int cp_seg_chunks,
                              hipStream_t stream,
                              void* ext_workspace,
                              size_t ext_workspace_bytes) {
  if (args.total_tokens <= 0 || args.num_seqs <= 0 || args.heads <= 0)
    return hipSuccess;

  const bool is946 = is_device_gfx946();
  const bool allow_fused_v4_946 =
      is946 && has_conv && (mode == 0) && (cp_seg_chunks <= 0) &&
      (args.mixed_qkv != nullptr) && (args.conv_weights != nullptr) &&
      (args.track_chunk_to_slot == nullptr) && (args.track_state == nullptr) &&
      ((args.qkv_stride_t & 3) == 0) && ((args.a_stride_t & 3) == 0) &&
      ((args.out_stride_t & 3) == 0) &&
      (args.conv_state == nullptr ||
       (((args.cs_stride_slot & 3) == 0) && ((args.cs_stride_win & 3) == 0)));

  if (allow_fused_v4_946) {
    if (cu_seqlens_cpu != nullptr) {
      return launch_kda_prefill_v4_946(
          args, cu_seqlens_cpu, ext_workspace, ext_workspace_bytes, stream);
    }
    if (args.cu_seqlens == nullptr) {
      const int64_t single_cu[2] = {0, args.total_tokens};
      return launch_kda_prefill_v4_946(
          args, single_cu, ext_workspace, ext_workspace_bytes, stream);
    }
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    const hipError_t cap_err = hipStreamIsCapturing(stream, &cap_status);
    if (cap_err == hipSuccess && cap_status == hipStreamCaptureStatusNone) {
      std::vector<int64_t> cu_host(static_cast<size_t>(args.num_seqs) + 1, 0);
      hipError_t cp_err = hipMemcpyAsync(
          cu_host.data(), args.cu_seqlens,
          cu_host.size() * sizeof(int64_t), hipMemcpyDeviceToHost, stream);
      if (cp_err != hipSuccess) return cp_err;
      cp_err = hipStreamSynchronize(stream);
      if (cp_err != hipSuccess) return cp_err;
      return launch_kda_prefill_v4_946(
          args, cu_host.data(), ext_workspace, ext_workspace_bytes, stream);
    }
  }

  const bool allow_fused =
      is946 && (mode == 5) && (!has_conv) &&
      (args.track_chunk_to_slot == nullptr) && (args.track_state == nullptr) &&
      ((args.q_stride_t & 7) == 0) && ((args.k_stride_t & 7) == 0) &&
      ((args.v_stride_t & 7) == 0) && ((args.a_stride_t & 7) == 0);

  // Fast Eager Host-Planned path (0 gpu_plan launches, 0 empty-exit kernels!)
  if (cu_seqlens_cpu != nullptr) {
    const int eff_mode = (mode == 5 && !allow_fused) ? 1 : mode;
    KdaHostPlanSummary summary{};
    hipError_t err = build_kda_prefill_plan(
        cu_seqlens_cpu, state_ids_cpu, args.total_tokens, args.num_seqs,
        args.heads, eff_mode, num_cus, cp_seg_chunks, ext_workspace,
        ext_workspace_bytes, &summary, stream);
    if (err != hipSuccess) return err;
    return launch_kda_prefill_planned(
        args, has_conv, summary, eff_mode, num_cus, cp_seg_chunks, stream,
        ext_workspace, ext_workspace_bytes);
  }

  const int effective_cus = (num_cus > 0) ? num_cus : get_device_cu_count();
  const KdaPrefillWsLayout L = compute_ws_layout(
      args.total_tokens, args.num_seqs, args.heads, mode, cp_seg_chunks);

  uint8_t* base = nullptr;
  if (ext_workspace != nullptr && ext_workspace_bytes >= L.total_bytes) {
    base = static_cast<uint8_t*>(ext_workspace);
  } else {
    hipError_t err = get_fallback_ws().ensure(L.total_bytes, base);
    if (err != hipSuccess) return err;
  }

  auto* d_plan      = reinterpret_cast<KdaDevicePlan*>(base + L.off_plan);
  auto* d_tasks     = reinterpret_cast<KdaChunkTask*>(base + L.off_tasks);
  auto* d_seq_bases = reinterpret_cast<int*>(base + L.off_seq_bases);
  auto* d_seq_order = reinterpret_cast<int*>(base + L.off_seq_order);
  auto* d_segs      = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(base + L.off_segs) : nullptr;
  auto* d_fsegs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(base + L.off_fsegs) : nullptr;
  auto* d_fgids     = L.cp_possible ? reinterpret_cast<int*>(base + L.off_fgids) : nullptr;
  auto* d_rsegs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(base + L.off_rsegs) : nullptr;
  auto* d_mseqs     = L.cp_possible ? reinterpret_cast<KdaSegmentDesc*>(base + L.off_mseqs) : nullptr;
  auto* d_rgids     = L.cp_possible ? reinterpret_cast<int*>(base + L.off_rgids) : nullptr;
  auto* d_ws        = base + L.off_ws_k1;
  auto* d_seg_H     = L.cp_possible ? reinterpret_cast<float*>(base + L.off_seg_H) : nullptr;
  auto* d_seg_R     = L.cp_possible ? reinterpret_cast<B4s*>(base + L.off_seg_R) : nullptr;

  kda_gpu_plan_kernel<<<1, 256, 0, stream>>>(
      args, mode, effective_cus, cp_seg_chunks, L.max_chunks, L.max_segs,
      allow_fused ? 1 : 0,
      d_plan, d_tasks, d_seq_bases, d_seq_order, d_segs, d_fsegs, d_fgids, d_rsegs, d_mseqs, d_rgids);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return err;

  KdaPrefillArgs args_mut = args;
  // Launch device-predicated 0-Workspace Fused K1+K2 on gfx946 (no-op if !plan->use_fused!)
  if (allow_fused && (mode == 0 || mode == 5)) {
    const int fused_grid = args.num_seqs * args.heads;
    const bool pin_fused_die0 =
        (fused_grid <= 48) && (static_cast<int64_t>(L.max_chunks) * args.heads <= 192);
    void* f_args[] = {&args_mut, &d_plan};
    const void* f_fn = args.safe_gate
        ? (const void*)kda_prefill_fused_946_kernel<true>
        : (const void*)kda_prefill_fused_946_kernel<false>;
    if (pin_fused_die0) {
      err = launch_die_kernel(f_fn, dim3(fused_grid, 1, 1), dim3(512, 1, 1), f_args, stream, true, 0);
    } else if (args.safe_gate) {
      kda_prefill_fused_946_kernel<true><<<fused_grid, 512, 0, stream>>>(args, d_plan);
      err = hipGetLastError();
    } else {
      kda_prefill_fused_946_kernel<false><<<fused_grid, 512, 0, stream>>>(args, d_plan);
      err = hipGetLastError();
    }
    if (err != hipSuccess) return err;
    if (mode == 5) return hipSuccess;
  }

  // Short-sequence single-Die L2 residency on gfx946: when ws <= ~6 MB (<= 84 chunk-heads)
  // and seq-heads <= 48, pin K1 + K2 onto Die 0 so K2 hits K1's hot ws in Die 0's 8 MB L2!
  const bool pin_short_die0 =
      is946 && (static_cast<int64_t>(L.max_chunks) * args.heads <= 104) &&
      (args.num_seqs * args.heads <= 48);

  dim3 k1_grid(L.max_chunks, args.heads);
  if (pin_short_die0) {
    void* k1_args[] = {&args_mut, &d_plan, &d_tasks, &d_ws};
    const void* k1_fn = has_conv
        ? (args.safe_gate ? (const void*)kda_prefill_prepare_conv_kernel<true>
                          : (const void*)kda_prefill_prepare_conv_kernel<false>)
        : (args.safe_gate ? (const void*)kda_prefill_prepare_f1_kernel<true>
                          : (const void*)kda_prefill_prepare_f1_kernel<false>);
    err = launch_die_kernel(k1_fn, k1_grid, dim3(256, 1, 1), k1_args, stream, true, 0);
  } else if (has_conv) {
    if (args.safe_gate) {
      kda_prefill_prepare_conv_kernel<true><<<k1_grid, 256, 0, stream>>>(
          args, d_plan, d_tasks, d_ws);
    } else {
      kda_prefill_prepare_conv_kernel<false><<<k1_grid, 256, 0, stream>>>(
          args, d_plan, d_tasks, d_ws);
    }
    err = hipGetLastError();
  } else {
    if (args.safe_gate) {
      kda_prefill_prepare_f1_kernel<true><<<k1_grid, 256, 0, stream>>>(
          args, d_plan, d_tasks, d_ws);
    } else {
      kda_prefill_prepare_f1_kernel<false><<<k1_grid, 256, 0, stream>>>(
          args, d_plan, d_tasks, d_ws);
    }
    err = hipGetLastError();
  }
  if (err != hipSuccess) return err;
  if (mode == -1) return hipSuccess;

  const int fallback_bv = choose_direct_bv_host(args.num_seqs, args.heads, effective_cus, is946);
  const bool launch_cp_128 = (L.cp_possible && (mode == 0 || mode == 3));
  const bool launch_cp_64  = (L.cp_possible && mode == 4);
  const bool launch_d128 = (mode == 1) || (mode == 0) ||
                           ((mode == 3 || mode == 4) && !L.cp_possible && fallback_bv == 128);
  const bool launch_d64  = (mode == 2) || (mode == 0) ||
                           ((mode == 3 || mode == 4) && !L.cp_possible && fallback_bv == 64);

  // Always launch device-predicated Direct kernel(s) so any GPU-side BV choice or CP fallback runs seamlessly!
  if (launch_d128) {
    const int grid_x = args.num_seqs * args.heads;
    void* rec_args[] = {&args_mut, &d_plan, &d_seq_bases, &d_seq_order, &d_ws};
    if (pin_short_die0) {
      err = launch_die_kernel((const void*)kda_prefill_recurrence_kernel<128>,
                              dim3(grid_x, 1, 1), dim3(512, 1, 1), rec_args, stream, true, 0);
    } else {
      kda_prefill_recurrence_kernel<128><<<grid_x, 512, 0, stream>>>(
          args, d_plan, d_seq_bases, d_seq_order, d_ws);
      err = hipGetLastError();
    }
    if (err != hipSuccess) return err;
  }
  if (launch_d64) {
    const int grid_x = args.num_seqs * args.heads * 2;
    void* rec_args[] = {&args_mut, &d_plan, &d_seq_bases, &d_seq_order, &d_ws};
    if (is946) {
      // Pair v_tile=0/1 on the same Die (linearMode chunkSize=2 -> 100% same-Die L2 sharing!)
      err = launch_die_kernel((const void*)kda_prefill_recurrence_kernel<64>,
                              dim3(grid_x, 1, 1), dim3(256, 1, 1), rec_args, stream,
                              pin_short_die0, pin_short_die0 ? 0u : 2u);
    } else {
      kda_prefill_recurrence_kernel<64><<<grid_x, 256, 0, stream>>>(
          args, d_plan, d_seq_bases, d_seq_order, d_ws);
      err = hipGetLastError();
    }
    if (err != hipSuccess) return err;
  }

  const unsigned int grid_scan = static_cast<unsigned int>(args.num_seqs * args.heads * 8);
  if (launch_cp_128) {
    const int seg_grid = L.max_segs * args.heads;
    if (is946) {
      const int f_pairs = (args.heads + 1) >> 1;
      const int hr_grid_946 = args.num_seqs * f_pairs + L.max_segs * args.heads;
      kda_cp_hr_reduce_946_kernel<<<hr_grid_946, 1024, 0, stream>>>(
          args, d_plan, d_fsegs, d_fgids, d_rsegs, d_rgids, d_ws, d_seg_H, d_seg_R);
      err = hipGetLastError(); if (err != hipSuccess) return err;
      const unsigned int grid_scan_946 = static_cast<unsigned int>(args.num_seqs * args.heads * 2);
      kda_cp_seg_scan_946_kernel<<<grid_scan_946, 256, 0, stream>>>(
          args, d_plan, d_mseqs, d_segs, d_seg_H, d_seg_R);
      err = hipGetLastError(); if (err != hipSuccess) return err;
    } else {
      const int hr_grid = (L.max_segs * 2) * args.heads;
      kda_cp_hr_reduce_kernel<<<hr_grid, 512, 0, stream>>>(
          args, d_plan, d_fsegs, d_fgids, d_rsegs, d_rgids, d_ws, d_seg_H, d_seg_R);
      err = hipGetLastError(); if (err != hipSuccess) return err;
      kda_cp_seg_scan_kernel<<<grid_scan, 64, 0, stream>>>(
          args, d_plan, d_mseqs, d_segs, d_seg_H, d_seg_R);
      err = hipGetLastError(); if (err != hipSuccess) return err;
    }
    kda_cp_seg_output_kernel<128><<<seg_grid, 512, 0, stream>>>(
        args, d_plan, d_rsegs, d_rgids, d_ws, d_seg_H);
    err = hipGetLastError(); if (err != hipSuccess) return err;
  } else if (launch_cp_64) {
    const int seg_grid = L.max_segs * args.heads * 2;
    if (is946) {
      void* h_args[] = {&args_mut, &d_plan, &d_segs, &d_ws, &d_seg_H};
      void* r_args[] = {&args_mut, &d_plan, &d_rsegs, &d_rgids, &d_ws, &d_seg_R};
      void* o_args[] = {&args_mut, &d_plan, &d_rsegs, &d_rgids, &d_ws, &d_seg_H};
      err = launch_die_kernel((const void*)kda_cp_h_reduce_bv64_kernel, dim3(seg_grid, 1, 1), dim3(256, 1, 1), h_args, stream, false, 2u);
      if (err != hipSuccess) return err;
      err = launch_die_kernel((const void*)kda_cp_r_reduce_bv64_kernel, dim3(seg_grid, 1, 1), dim3(256, 1, 1), r_args, stream, false, 2u);
      if (err != hipSuccess) return err;
      const unsigned int grid_scan_946 = static_cast<unsigned int>(args.num_seqs * args.heads * 2);
      kda_cp_seg_scan_946_kernel<<<grid_scan_946, 256, 0, stream>>>(
          args, d_plan, d_mseqs, d_segs, d_seg_H, d_seg_R);
      err = hipGetLastError(); if (err != hipSuccess) return err;
      err = launch_die_kernel((const void*)kda_cp_seg_output_kernel<64>, dim3(seg_grid, 1, 1), dim3(256, 1, 1), o_args, stream, false, 2u);
      if (err != hipSuccess) return err;
    } else {
      kda_cp_h_reduce_bv64_kernel<<<seg_grid, 256, 0, stream>>>(
          args, d_plan, d_segs, d_ws, d_seg_H);
      err = hipGetLastError(); if (err != hipSuccess) return err;
      kda_cp_r_reduce_bv64_kernel<<<seg_grid, 256, 0, stream>>>(
          args, d_plan, d_rsegs, d_rgids, d_ws, d_seg_R);
      err = hipGetLastError(); if (err != hipSuccess) return err;
      kda_cp_seg_scan_kernel<<<grid_scan, 64, 0, stream>>>(
          args, d_plan, d_mseqs, d_segs, d_seg_H, d_seg_R);
      err = hipGetLastError(); if (err != hipSuccess) return err;
      kda_cp_seg_output_kernel<64><<<seg_grid, 256, 0, stream>>>(
          args, d_plan, d_rsegs, d_rgids, d_ws, d_seg_H);
      err = hipGetLastError(); if (err != hipSuccess) return err;
    }
  }

  if (has_conv && args.update_conv_state && args.conv_state != nullptr && args.cu_seqlens != nullptr) {
    err = launch_kda_conv_state_commit_varlen(
        args.mixed_qkv, args.conv_state, args.cu_seqlens, args.state_ids,
        args.has_initial_conv_state, args.qkv_stride_t, args.cs_stride_slot,
        args.cs_stride_win, 0, 3 * args.heads * kHeadDim, args.num_seqs,
        args.num_conv_slots, args.skip_zero_slot, stream);
  }
  return err;
}

hipError_t launch_kda_prefill(const KdaPrefillArgs& args, bool has_conv,
                              const int64_t* cu_seqlens_cpu,
                              const int32_t* state_ids_cpu, int mode,
                              int num_cus, int cp_seg_chunks,
                              hipStream_t stream) {
  return launch_kda_prefill(args, has_conv, cu_seqlens_cpu, state_ids_cpu,
                            mode, num_cus, cp_seg_chunks, stream, nullptr, 0);
}

}  // namespace kda
}  // namespace lightop
