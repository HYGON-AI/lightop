// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Internal common definitions for gfx946 fused Conv1D + K1 + K2 KDA prefill
// (chunk=16 producer + 8-wave WDRA recurrence + 8-wave TF32 segment scan).
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>
#include "kda_common.cuh"

namespace lightop {
namespace kda {
namespace v4 {

constexpr int kChunkC = 16;

using V2i = int32_t __attribute__((ext_vector_type(2)));

struct PrefillV4Args {
  const BF* mixed_qkv;
  const float* conv_weights;
  const float* conv_bias;
  BF* conv_state;
  const uint8_t* has_init_cs;
  const BF* a;
  const BF* b;
  const float* A_log;
  const float* dt_bias;
  const float* initial_state;
  float* final_state;
  const int64_t* cu_seqlens;
  const int32_t* state_ids;
  BF* out;

  int64_t qkv_stride_t;
  int64_t a_stride_t;
  int64_t b_stride_t;
  int64_t out_stride_t;
  int64_t cs_stride_slot;
  int64_t cs_stride_win;
  int64_t init_state_slot_stride;
  int64_t final_state_slot_stride;
  int64_t total_tokens;
  int B;
  int H;
  int num_state_slots;
  int num_conv_slots;
  float q_scale;
  float lower_bound;
  float beta_scale;
  int safe_gate;
  int beta_sigmoid;
  int silu_conv;
  int update_conv_state;
  int skip_zero_slot;
};

struct ProdBlkDescV4 {
  int seq_id;
  int head;
  int64_t seq_bos;
  int64_t seq_eos;
  int64_t blk_bos;
  int64_t blk_eos;
  int64_t rec_chunk_offset;
};

struct SegDescV4 {
  int seq_id;
  int head;
  int64_t seq_bos;
  int64_t seq_eos;
  int64_t seg_bos;
  int64_t seg_eos;
  int seg_idx;
  int num_segs_in_seq;
  int global_seg_id;
  int64_t rec_chunk_offset;
};

struct SeqScanDescV4 {
  int seq_id;
  int head;
  int num_segs;
  int global_seg_base;
};

struct alignas(256) FastStageV4 {
  B4s   k_dec[8][64];   //  4,096 B (off     0)
  B4s   k_res[8][64];   //  4,096 B (off  4096)
  B4s   v_tr[8][64];    //  4,096 B (off  8192)
  B4s   inv[64];        //    512 B (off 12288)
  float g_end[128];     //    512 B (off 12800)
  float beta[16];       //     64 B (off 13312)
  int   len;            //      4 B (off 13376)
  uint32_t pad_hr[111]; //    444 B (off 13380..13823 -> exact 13,824 B = 864 U4s)
  B4s   q_dec[8][64];   //  4,096 B (off 13824)
  B4s   mqk[64];        //    512 B (off 17920)
};
static_assert(sizeof(FastStageV4) == 18432, "FastStageV4 must be 18,432 bytes");
constexpr int kRecU4Full = sizeof(FastStageV4) / 16;  // 1152
constexpr int kRecU4HR   = 13824 / 16;                // 864

#if defined(__gfx946__)
using GlobalU8C  = const uint8_t __attribute__((address_space(1))) *;
using GlobalU8   = uint8_t       __attribute__((address_space(1))) *;
using GlobalU2CP = const U2      __attribute__((address_space(1))) *;
using GlobalF4CP = const F4      __attribute__((address_space(1))) *;
using GlobalB4sP = B4s           __attribute__((address_space(1))) *;
using GlobalF4P  = F4            __attribute__((address_space(1))) *;
using GlobalF32P = float         __attribute__((address_space(1))) *;
using GlobalI32P = int32_t       __attribute__((address_space(1))) *;
using GlobalBFP  = const BF      __attribute__((address_space(1))) *;

__device__ __forceinline__ GlobalU8C pin_sptr_c(GlobalU8C p) {
  asm("" : "+s"(p));
  return p;
}
__device__ __forceinline__ GlobalU8 pin_sptr(GlobalU8 p) {
  asm("" : "+s"(p));
  return p;
}
__device__ __forceinline__ GlobalU8C as_gptr_c(const void* p) {
  uint64_t b = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
  uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(b));
  uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(b >> 32));
  return pin_sptr_c((GlobalU8C)(uintptr_t)((uint64_t(hi) << 32) | uint64_t(lo)));
}
__device__ __forceinline__ GlobalU8 as_gptr(void* p) {
  uint64_t b = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
  uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(b));
  uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(b >> 32));
  return pin_sptr((GlobalU8)(uintptr_t)((uint64_t(hi) << 32) | uint64_t(lo)));
}
template <int kImmOff = 0>
__device__ __forceinline__ U2 gload_u2_saddr(GlobalU8C base, uint32_t byte_off) {
  return *reinterpret_cast<GlobalU2CP>((base + byte_off) + kImmOff);
}
template <int kImmOff = 0>
__device__ __forceinline__ F4 gload_f4_saddr(GlobalU8C base, uint32_t byte_off) {
  return *reinterpret_cast<GlobalF4CP>((base + byte_off) + kImmOff);
}
template <int kImmOff = 0>
__device__ __forceinline__ BF gload_bf_saddr(GlobalU8C base, uint32_t byte_off) {
  return *reinterpret_cast<GlobalBFP>((base + byte_off) + kImmOff);
}
template <int kImmOff = 0>
__device__ __forceinline__ void gstore_b4s_saddr(GlobalU8 base, uint32_t byte_off, B4s val) {
  *reinterpret_cast<GlobalB4sP>((base + byte_off) + kImmOff) = val;
}
template <int kImmOff = 0>
__device__ __forceinline__ void gstore_f4_saddr(GlobalU8 base, uint32_t byte_off, F4 val) {
  *reinterpret_cast<GlobalF4P>((base + byte_off) + kImmOff) = val;
}
template <int kImmOff = 0>
__device__ __forceinline__ void gstore_f32_saddr(GlobalU8 base, uint32_t byte_off, float val) {
  *reinterpret_cast<GlobalF32P>((base + byte_off) + kImmOff) = val;
}
template <int kImmOff = 0>
__device__ __forceinline__ void gstore_i32_saddr(GlobalU8 base, uint32_t byte_off, int32_t val) {
  *reinterpret_cast<GlobalI32P>((base + byte_off) + kImmOff) = val;
}

__device__ __forceinline__ F2 u32_to_f2(uint32_t u) {
  return F2{__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u)};
}
__device__ __forceinline__ uint32_t f2_to_u32(F2 v) {
  auto p = __builtin_hcu_cvt_pk_bf16_f32(0, v[0], 0, v[1], false);
  return __builtin_bit_cast(uint32_t, p);
}
__device__ __forceinline__ B4s f4_to_b4s_v4(F4 v) {
  U2 u = {f2_to_u32(F2{v[0], v[1]}), f2_to_u32(F2{v[2], v[3]})};
  return __builtin_bit_cast(B4s, u);
}
__device__ __forceinline__ B4 f4_to_b4_v4(F4 v) {
  U2 u = {f2_to_u32(F2{v[0], v[1]}), f2_to_u32(F2{v[2], v[3]})};
  return __builtin_bit_cast(B4, u);
}
__device__ __forceinline__ float fast_sigmoid_1rcp(float x) {
  return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-kLog2E * x));
}
__device__ __forceinline__ F2 fast_silu_f2(F2 x) {
  F2 nx = x * F2{-kLog2E, -kLog2E};
  F2 ex = {__builtin_amdgcn_exp2f(nx[0]), __builtin_amdgcn_exp2f(nx[1])};
  F2 dn = ex + F2{1.f, 1.f};
  F2 rc = {__builtin_amdgcn_rcpf(dn[0]), __builtin_amdgcn_rcpf(dn[1])};
  return x * rc;
}
__device__ __forceinline__ float sum_over_g4(float x) {
  uint32_t a = __float_as_uint(x), b = a;
  asm volatile("v_permlane16_swap_b32 %0, %1" : "+v"(a), "+v"(b));
  float s16 = __uint_as_float(a) + __uint_as_float(b);
  uint32_t c = __float_as_uint(s16), d = c;
  asm volatile("v_permlane32_swap_b32 %0, %1" : "+v"(c), "+v"(d));
  return __uint_as_float(c) + __uint_as_float(d);
}
__device__ __forceinline__ void dpp_prefix_sum16_bc1_x4(float& a, float& b, float& c, float& d) {
  // s_nop 1 covers GFX9 2-cycle VALU->DPP wait-state on %0; 4-way interleaving hides subsequent stages.
  asm volatile(
    "s_nop 1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %1, %1, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %2, %2, %2 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %3, %3, %3 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %1, %1, %1 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %2, %2, %2 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %3, %3, %3 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %2, %2, %2 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %3, %3, %3 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %2, %2, %2 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
    "v_add_f32_dpp %3, %3, %3 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
    : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
}
__device__ __forceinline__ float bcast_m15(float x) {
  return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x01F0));
}
__device__ __forceinline__ void dpp_4tap_bc1(uint32_t cur, uint32_t prev, uint32_t& t0, uint32_t& t1, uint32_t& t2) {
  uint32_t p1 = __builtin_amdgcn_mov_dpp(prev, 0x10F, 15, 15, true);
  t2 = __builtin_amdgcn_update_dpp(p1, cur, 0x111, 15, 15, false);
  uint32_t p2 = __builtin_amdgcn_mov_dpp(prev, 0x10E, 15, 15, true);
  t1 = __builtin_amdgcn_update_dpp(p2, cur, 0x112, 15, 15, false);
  uint32_t p3 = __builtin_amdgcn_mov_dpp(prev, 0x10D, 15, 15, true);
  t0 = __builtin_amdgcn_update_dpp(p3, cur, 0x113, 15, 15, false);
}
__device__ __forceinline__ U2 load_qkv_tap_u2(
    const PrefillV4Args* ap, int64_t seq_bos, int64_t t_src, int64_t seq_eos,
    int slot, bool use_init_cs, int gc_off)
{
  if (t_src >= seq_bos) {
    if (t_src < seq_eos) return *reinterpret_cast<const U2*>(ap->mixed_qkv + t_src * ap->qkv_stride_t + gc_off);
  } else if (use_init_cs) {
    const int cs_idx = static_cast<int>(3 + (t_src - seq_bos));
    if (cs_idx >= 0 && cs_idx < 3) {
      return *reinterpret_cast<const U2*>(
          ap->conv_state + int64_t(slot) * ap->cs_stride_slot + cs_idx * ap->cs_stride_win + gc_off);
    }
  }
  return U2{0u, 0u};
}
#endif  // defined(__gfx946__)

hipError_t launch_v4_prod_rec(
    const PrefillV4Args* d_args, const ProdBlkDescV4* d_blk, int nblk, FastStageV4* d_rec,
    int safe_gate, int has_bias, int silu_conv, hipStream_t stream);

hipError_t launch_v4_scan_tf32_8w(
    const SeqScanDescV4* d_sc, int nsc, const float* d_H, const float* d_RT, float* d_Si,
    hipStream_t stream);

}  // namespace v4
}  // namespace kda
}  // namespace lightop
