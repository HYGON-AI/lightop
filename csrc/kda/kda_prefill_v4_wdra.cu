// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// gfx946 8-Wave WDRA Recurrence Pass 1 & Output Kernels + Host Launcher for fused Conv1D + K1 + K2 prefill.
// Compiled with AICC (-O2 -mllvm -support-512-vgprs=true -mllvm -vgpr-greedy-alloc-mode=local-wave) when
// targeting gfx946 so WDRA hits exact 4W-DMA@32 + 4C-BV32@224 -> 128 VGPR/wave, 2 CTA/CU, 0 scratch spill.

#include "kda_kernels.h"
#include "kda_prefill_v4_common.cuh"

#include <algorithm>
#include <cstring>
#include <vector>

namespace lightop {
namespace kda {
namespace v4 {

#if defined(__gfx946__)
#define LIGHTOP_KDA_V4_WDRA_ATTR __attribute__((hcu_wdra_waves_per_tg(8)))
namespace {

__device__ __forceinline__ void commit_conv_state_4p(
    const PrefillV4Args* ap, int head, int slot, bool use_init_cs,
    int64_t seq_bos, int64_t seq_eos, int pwid, int m, int g)
{
  if (!ap->update_conv_state || ap->conv_state == nullptr) return;
  const bool valid_slot = (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < ap->num_conv_slots);
  if (!valid_slot) return;
  if (m >= 13) {
    const int r = m - 13;
    const int64_t t_src = seq_eos - 3 + r;
    const int c0 = (pwid * 2) * 16 + g * 4;
    const int H = ap->H;
    // Stage all 6 taps into registers before writing conv_state so len < 3 never races on in-place shift.
    U2 v0[3], v1[3];
    #pragma unroll
    for (int sid = 0; sid < 3; ++sid) {
      const int gc0 = (sid * H + head) * kHeadDim + c0;
      v0[sid] = load_qkv_tap_u2(ap, seq_bos, t_src, seq_eos, slot, use_init_cs, gc0);
      v1[sid] = load_qkv_tap_u2(ap, seq_bos, t_src, seq_eos, slot, use_init_cs, gc0 + 16);
    }
    __builtin_amdgcn_wave_barrier();
    BF* dst_row = ap->conv_state + int64_t(slot) * ap->cs_stride_slot + r * ap->cs_stride_win;
    #pragma unroll
    for (int sid = 0; sid < 3; ++sid) {
      const int gc0 = (sid * H + head) * kHeadDim + c0;
      *reinterpret_cast<U2*>(dst_row + gc0)      = v0[sid];
      *reinterpret_cast<U2*>(dst_row + gc0 + 16) = v1[sid];
    }
  }
}

__device__ __forceinline__ void zero_out_seg_4c(
    const PrefillV4Args* ap, const SegDescV4& seg, int vt0, int vt1, int m, int g)
{
  BF* out_col0 = ap->out + int64_t(seg.head) * kHeadDim + vt0 * 16 + g * 4;
  BF* out_col1 = ap->out + int64_t(seg.head) * kHeadDim + vt1 * 16 + g * 4;
  const int64_t out_st = ap->out_stride_t;
  const B4 zero4 = {0, 0, 0, 0};
  for (int64_t t = seg.seg_bos + m; t < seg.seg_eos; t += kChunkC) {
    const int64_t row_off = t * out_st;
    *reinterpret_cast<B4*>(out_col0 + row_off) = zero4;
    *reinterpret_cast<B4*>(out_col1 + row_off) = zero4;
  }
}

__device__ __forceinline__ void load_state_tile_wpriv(
    F4 (&st)[8], const float* __restrict__ state_h, float* w_lds_4k, int v0, int lane, int m, int g)
{
  if (state_h == nullptr) {
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) st[kt] = F4{0.f, 0.f, 0.f, 0.f};
    return;
  }
  const int r_sub = lane >> 5;
  const int c4    = lane & 31;
  F4* lds_f4 = reinterpret_cast<F4*>(w_lds_4k);
  const F4* g_f4 = reinterpret_cast<const F4*>(state_h + v0 * kHeadDim);
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int r = 0; r < 8; r += 2) {
      lds_f4[(r + r_sub) * 32 + c4] = g_f4[(half * 8 + r + r_sub) * 32 + c4];
    }
    __builtin_amdgcn_wave_barrier();
    if ((m >> 3) == half) {
      const int lm = m & 7;
      #pragma unroll
      for (int kt = 0; kt < 8; ++kt) st[kt] = lds_f4[lm * 32 + kt * 4 + g];
    }
    __builtin_amdgcn_wave_barrier();
  }
}

__device__ __forceinline__ void store_state_tile_wpriv(
    const F4 (&st)[8], float* __restrict__ state_h, float* w_lds_8k, int v0, int lane, int m, int g)
{
  if (state_h == nullptr) return;
  F4* lds_f4 = reinterpret_cast<F4*>(w_lds_8k);
  #pragma unroll
  for (int kt = 0; kt < 8; ++kt) lds_f4[m * 32 + kt * 4 + g] = st[kt];
  __builtin_amdgcn_wave_barrier();
  const int r_sub = lane >> 5;
  const int c4    = lane & 31;
  F4* g_f4 = reinterpret_cast<F4*>(state_h + v0 * kHeadDim);
  #pragma unroll
  for (int r = 0; r < 16; r += 2) {
    g_f4[(r + r_sub) * 32 + c4] = lds_f4[(r + r_sub) * 32 + c4];
  }
  __builtin_amdgcn_wave_barrier();
}

__device__ __forceinline__ void store_rt_wpriv(
    const F4 (&R0)[8], const F4 (&R1)[8], float* __restrict__ RT_dst,
    float* w_lds_8k, int vt0, int lane, int m, int g)
{
  float (*rt_tmp)[32] = reinterpret_cast<float (*)[32]>(w_lds_8k);
  const int r_sub = lane >> 3;
  const int c4    = lane & 7;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int tk = half * 4 + kt;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        rt_tmp[kt * 16 + g * 4 + i][ 0 + m] = R0[tk][i];
        rt_tmp[kt * 16 + g * 4 + i][16 + m] = R1[tk][i];
      }
    }
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (int r = 0; r < 64; r += 8) {
      const int gr = half * 64 + r + r_sub;
      *reinterpret_cast<F4*>(RT_dst + gr * kHeadDim + vt0 * 16 + c4 * 4) =
          *reinterpret_cast<const F4*>(&rt_tmp[r + r_sub][c4 * 4]);
    }
    __builtin_amdgcn_wave_barrier();
  }
}

__device__ __forceinline__ void cons_4c_bv32_step(
    const FastStageV4& S, F4 (&st0)[8], F4 (&st1)[8],
    BF* out_col0, BF* out_col1, int64_t out_st, int64_t t0,
    int vt0, int vt1, int lane, int m, int g)
{
  B4s bf0[8], bf1[8];
  #pragma unroll
  for (int kt = 0; kt < 8; ++kt) { bf0[kt] = f4_to_b4s_v4(st0[kt]); bf1[kt] = f4_to_b4s_v4(st1[kt]); }
  F4 pk0 = {0, 0, 0, 0}, pk1 = {0, 0, 0, 0};
  #pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    B4s kd = S.k_dec[kt][lane];
    pk0 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(bf0[kt], kd, pk0, true, false);
    pk1 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(bf1[kt], kd, pk1, true, false);
  }
  const B4 vb0 = __builtin_bit_cast(B4, S.v_tr[vt0][lane]);
  const B4 vb1 = __builtin_bit_cast(B4, S.v_tr[vt1][lane]);
  const F4 bt  = *reinterpret_cast<const F4*>(S.beta + g * 4);
  F4 R0, R1;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    R0[i] = (bf_to_f32(vb0[i]) - pk0[i]) * bt[i];
    R1[i] = (bf_to_f32(vb1[i]) - pk1[i]) * bt[i];
  }
  const B4s inv_b = S.inv[lane], mqk_b = S.mqk[lane];
  B4s ub0 = f4_to_b4s_v4(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(R0), inv_b, F4{0, 0, 0, 0}, true, false));
  B4s ub1 = f4_to_b4s_v4(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(R1), inv_b, F4{0, 0, 0, 0}, true, false));
  F4 O0 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(ub0, mqk_b, F4{0, 0, 0, 0}, true, true);
  F4 O1 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(ub1, mqk_b, F4{0, 0, 0, 0}, true, true);
  #pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    B4s qd = S.q_dec[kt][lane];
    O0 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(bf0[kt], qd, O0, true, true);
    O1 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(bf1[kt], qd, O1, true, true);
  }
  if (m < S.len) {
    const int64_t row_off = (t0 + m) * out_st;
    *reinterpret_cast<B4*>(out_col0 + row_off) = f4_to_b4_v4(O0);
    *reinterpret_cast<B4*>(out_col1 + row_off) = f4_to_b4_v4(O1);
  }
  #pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    F4 gd = *reinterpret_cast<const F4*>(S.g_end + kt * 16 + g * 4);
    B4s kr = S.k_res[kt][lane];
    st0[kt] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(ub0, kr, st0[kt] * gd, true, false);
    st1[kt] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(ub1, kr, st1[kt] * gd, true, false);
  }
}

}  // namespace
#else
#define LIGHTOP_KDA_V4_WDRA_ATTR
#endif  // defined(__gfx946__)

__global__ __launch_bounds__(512, 2) LIGHTOP_KDA_V4_WDRA_ATTR
void kda_v4_k2_pass1_recdma_wdra8w_kernel(
    const PrefillV4Args* __restrict__ ap, const SegDescV4* __restrict__ segs, int num_segs,
    float* __restrict__ seg_H, float* __restrict__ seg_RT, const U4* __restrict__ rec_buf)
{
#if defined(__gfx946__)
  __builtin_hcu_wdra_init(32, 224);
  __shared__ FastStageV4 stages[2];
  const int wid = __builtin_hcu_get_wave_id();

  if (wid < 4) {
    __builtin_hcu_s_set_vgpr_size(32);
    const int idx = blockIdx.x;
    if (idx < num_segs) {
      const SegDescV4 seg = segs[idx];
      const int slot = ap->state_ids ? ap->state_ids[seg.seq_id] : seg.seq_id;
      const bool valid_st = (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < ap->num_state_slots);
      const bool skip_seq = (!valid_st && ap->state_ids != nullptr);
      if (!skip_seq) {
        const int n_chunks = static_cast<int>((seg.seg_eos - seg.seg_bos + kChunkC - 1) / kChunkC);
        const int tid = wid * 64 + (threadIdx.x & 63);
        const U4* src = rec_buf + seg.rec_chunk_offset * kRecU4Full;
        if (seg.seg_idx == 0) {
          for (int ch = 0; ch <= n_chunks; ++ch) {
            if (ch < n_chunks) {
              U4* d = reinterpret_cast<U4*>(&stages[ch & 1]);
              U4 r0 = src[tid +   0], r1 = src[tid + 256], r2 = src[tid + 512], r3 = src[tid + 768];
              U4 r4 = {0, 0, 0, 0};
              if (tid < 128) r4 = src[tid + 1024];
              d[tid +   0] = r0; d[tid + 256] = r1; d[tid + 512] = r2; d[tid + 768] = r3;
              if (tid < 128) d[tid + 1024] = r4;
              src += kRecU4Full;
            }
            __syncthreads();
          }
          if (seg.num_segs_in_seq == 1 && n_chunks > 0) {
            const bool valid_cs = (ap->conv_state != nullptr) &&
                                  (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) &&
                                  (slot < ap->num_conv_slots);
            const bool use_ics = valid_cs && (ap->has_init_cs == nullptr || ap->has_init_cs[seg.seq_id] != 0);
            const int lane = threadIdx.x & 63;
            commit_conv_state_4p(ap, seg.head, slot, use_ics,
                                 seg.seq_bos, seg.seq_eos, wid, lane & 15, lane >> 4);
          }
        } else {
          for (int ch = 0; ch <= n_chunks; ++ch) {
            if (ch < n_chunks) {
              U4* d = reinterpret_cast<U4*>(&stages[ch & 1]);
              U4 r0 = src[tid +   0], r1 = src[tid + 256], r2 = src[tid + 512];
              U4 r3 = {0, 0, 0, 0};
              if (tid < 96) r3 = src[tid + 768];
              d[tid +   0] = r0; d[tid + 256] = r1; d[tid + 512] = r2;
              if (tid < 96) d[tid + 768] = r3;
              src += kRecU4Full;
            }
            __syncthreads();
          }
        }
      }
    }
  } else {
    __builtin_hcu_s_set_vgpr_size(224);
    const int idx = blockIdx.x;
    if (idx < num_segs) {
      const SegDescV4 seg = segs[idx];
      const int cw = wid - 4, lane = threadIdx.x & 63, m = lane & 15, g = lane >> 4;
      const int vt0 = cw * 2, vt1 = cw * 2 + 1;
      const int slot = ap->state_ids ? ap->state_ids[seg.seq_id] : seg.seq_id;
      const bool valid_st = (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < ap->num_state_slots);
      const bool skip_seq = (!valid_st && ap->state_ids != nullptr);

      if (skip_seq) {
        if (seg.seg_idx == 0) {
          zero_out_seg_4c(ap, seg, vt0, vt1, m, g);
        }
      } else {
        const int n_chunks = static_cast<int>((seg.seg_eos - seg.seg_bos + kChunkC - 1) / kChunkC);
        float* w_lds_4k = reinterpret_cast<float*>(&stages[1]) + cw * 1024;
        float* w_lds_8k = reinterpret_cast<float*>(&stages[0]) + cw * 2048;

        if (seg.seg_idx == 0) {
          const float* init_h = (ap->initial_state && valid_st)
              ? (ap->initial_state + int64_t(slot) * ap->init_state_slot_stride + int64_t(seg.head) * kHeadDim * kHeadDim) : nullptr;
          float* out_s_h = (seg.num_segs_in_seq == 1)
              ? ((ap->final_state && valid_st)
                     ? (ap->final_state + int64_t(slot) * ap->final_state_slot_stride + int64_t(seg.head) * kHeadDim * kHeadDim) : nullptr)
              : (seg_H + int64_t(seg.global_seg_id) * kHeadDim * kHeadDim);
          F4 st0[8], st1[8];
          load_state_tile_wpriv(st0, init_h, w_lds_4k, vt0 * 16, lane, m, g);
          load_state_tile_wpriv(st1, init_h, w_lds_4k, vt1 * 16, lane, m, g);
          BF* out_col0 = ap->out + int64_t(seg.head) * kHeadDim + vt0 * 16 + g * 4;
          BF* out_col1 = ap->out + int64_t(seg.head) * kHeadDim + vt1 * 16 + g * 4;
          const int64_t out_st = ap->out_stride_t;
          for (int ch = 0; ch <= n_chunks; ++ch) {
            if (ch > 0) {
              cons_4c_bv32_step(stages[(ch - 1) & 1], st0, st1, out_col0, out_col1, out_st,
                                seg.seg_bos + int64_t(ch - 1) * kChunkC, vt0, vt1, lane, m, g);
            }
            __syncthreads();
          }
          store_state_tile_wpriv(st0, out_s_h, w_lds_8k, vt0 * 16, lane, m, g);
          store_state_tile_wpriv(st1, out_s_h, w_lds_8k, vt1 * 16, lane, m, g);
        } else {
          F4 H0[8], H1[8], R0[8], R1[8];
          #pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
            H0[kt] = F4{0, 0, 0, 0}; H1[kt] = F4{0, 0, 0, 0};
            R0[kt] = F4{(kt == vt0 && g * 4 + 0 == m) ? 1.f : 0.f, (kt == vt0 && g * 4 + 1 == m) ? 1.f : 0.f,
                        (kt == vt0 && g * 4 + 2 == m) ? 1.f : 0.f, (kt == vt0 && g * 4 + 3 == m) ? 1.f : 0.f};
            R1[kt] = F4{(kt == vt1 && g * 4 + 0 == m) ? 1.f : 0.f, (kt == vt1 && g * 4 + 1 == m) ? 1.f : 0.f,
                        (kt == vt1 && g * 4 + 2 == m) ? 1.f : 0.f, (kt == vt1 && g * 4 + 3 == m) ? 1.f : 0.f};
          }
          for (int ch = 0; ch <= n_chunks; ++ch) {
            if (ch > 0) {
              const FastStageV4& S = stages[(ch - 1) & 1];
              F4 pkh0 = {0, 0, 0, 0}, pkh1 = {0, 0, 0, 0}, pkr0 = {0, 0, 0, 0}, pkr1 = {0, 0, 0, 0};
              #pragma unroll
              for (int kt = 0; kt < 8; ++kt) {
                B4s kd = S.k_dec[kt][lane];
                pkh0 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(H0[kt]), kd, pkh0, true, false);
                pkh1 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(H1[kt]), kd, pkh1, true, false);
                pkr0 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(R0[kt]), kd, pkr0, true, false);
                pkr1 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(R1[kt]), kd, pkr1, true, false);
              }
              const B4 vb0 = __builtin_bit_cast(B4, S.v_tr[vt0][lane]);
              const B4 vb1 = __builtin_bit_cast(B4, S.v_tr[vt1][lane]);
              const F4 bt  = *reinterpret_cast<const F4*>(S.beta + g * 4);
              F4 rh0, rh1, rr0, rr1;
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                rh0[i] = (bf_to_f32(vb0[i]) - pkh0[i]) * bt[i]; rh1[i] = (bf_to_f32(vb1[i]) - pkh1[i]) * bt[i];
                rr0[i] = (-pkr0[i]) * bt[i];                    rr1[i] = (-pkr1[i]) * bt[i];
              }
              const B4s inv_b = S.inv[lane];
              B4s uh0 = f4_to_b4s_v4(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(rh0), inv_b, F4{0, 0, 0, 0}, true, false));
              B4s uh1 = f4_to_b4s_v4(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(rh1), inv_b, F4{0, 0, 0, 0}, true, false));
              B4s ur0 = f4_to_b4s_v4(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(rr0), inv_b, F4{0, 0, 0, 0}, true, false));
              B4s ur1 = f4_to_b4s_v4(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(rr1), inv_b, F4{0, 0, 0, 0}, true, false));
              #pragma unroll
              for (int kt = 0; kt < 8; ++kt) {
                F4 gd = *reinterpret_cast<const F4*>(S.g_end + kt * 16 + g * 4);
                B4s kr = S.k_res[kt][lane];
                H0[kt] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(uh0, kr, H0[kt] * gd, true, false);
                H1[kt] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(uh1, kr, H1[kt] * gd, true, false);
                R0[kt] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(ur0, kr, R0[kt] * gd, true, false);
                R1[kt] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(ur1, kr, R1[kt] * gd, true, false);
              }
            }
            __syncthreads();
          }
          float* H_dst  = seg_H  + int64_t(seg.global_seg_id) * kHeadDim * kHeadDim;
          float* RT_dst = seg_RT + int64_t(seg.global_seg_id) * kHeadDim * kHeadDim;
          store_state_tile_wpriv(H0, H_dst, w_lds_8k, vt0 * 16, lane, m, g);
          store_state_tile_wpriv(H1, H_dst, w_lds_8k, vt1 * 16, lane, m, g);
          store_rt_wpriv(R0, R1, RT_dst, w_lds_8k, vt0, lane, m, g);
        }
      }
    }
  }
  __syncthreads();
#else
  (void)ap; (void)segs; (void)num_segs; (void)seg_H; (void)seg_RT; (void)rec_buf;
#endif
}

__global__ __launch_bounds__(512, 2) LIGHTOP_KDA_V4_WDRA_ATTR
void kda_v4_k2_out_recdma_wdra8w_kernel(
    const PrefillV4Args* __restrict__ ap, const SegDescV4* __restrict__ segs, int num_segs,
    const float* __restrict__ seg_S_in, const U4* __restrict__ rec_buf)
{
#if defined(__gfx946__)
  __builtin_hcu_wdra_init(32, 224);
  __shared__ FastStageV4 stages[2];
  const int wid = __builtin_hcu_get_wave_id();

  if (wid < 4) {
    __builtin_hcu_s_set_vgpr_size(32);
    const int idx = blockIdx.x;
    if (idx < num_segs) {
      const SegDescV4 seg = segs[idx];
      const int slot = ap->state_ids ? ap->state_ids[seg.seq_id] : seg.seq_id;
      const bool valid_st = (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < ap->num_state_slots);
      const bool skip_seq = (!valid_st && ap->state_ids != nullptr);
      if (!skip_seq) {
        const int n_chunks = static_cast<int>((seg.seg_eos - seg.seg_bos + kChunkC - 1) / kChunkC);
        const int tid = wid * 64 + (threadIdx.x & 63);
        const U4* src = rec_buf + seg.rec_chunk_offset * kRecU4Full;
        for (int ch = 0; ch <= n_chunks; ++ch) {
          if (ch < n_chunks) {
            U4* d = reinterpret_cast<U4*>(&stages[ch & 1]);
            U4 r0 = src[tid +   0], r1 = src[tid + 256], r2 = src[tid + 512], r3 = src[tid + 768];
            U4 r4 = {0, 0, 0, 0};
            if (tid < 128) r4 = src[tid + 1024];
            d[tid +   0] = r0; d[tid + 256] = r1; d[tid + 512] = r2; d[tid + 768] = r3;
            if (tid < 128) d[tid + 1024] = r4;
            src += kRecU4Full;
          }
          __syncthreads();
        }
        if (seg.seg_idx == seg.num_segs_in_seq - 1 && n_chunks > 0) {
          const bool valid_cs = (ap->conv_state != nullptr) &&
                                (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) &&
                                (slot < ap->num_conv_slots);
          const bool use_ics = valid_cs && (ap->has_init_cs == nullptr || ap->has_init_cs[seg.seq_id] != 0);
          const int lane = threadIdx.x & 63;
          commit_conv_state_4p(ap, seg.head, slot, use_ics,
                               seg.seq_bos, seg.seq_eos, wid, lane & 15, lane >> 4);
        }
      }
    }
  } else {
    __builtin_hcu_s_set_vgpr_size(224);
    const int idx = blockIdx.x;
    if (idx < num_segs) {
      const SegDescV4 seg = segs[idx];
      const int cw = wid - 4, lane = threadIdx.x & 63, m = lane & 15, g = lane >> 4;
      const int vt0 = cw * 2, vt1 = cw * 2 + 1;
      const int slot = ap->state_ids ? ap->state_ids[seg.seq_id] : seg.seq_id;
      const bool valid_st = (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < ap->num_state_slots);
      const bool skip_seq = (!valid_st && ap->state_ids != nullptr);

      if (skip_seq) {
        zero_out_seg_4c(ap, seg, vt0, vt1, m, g);
      } else {
        const int n_chunks = static_cast<int>((seg.seg_eos - seg.seg_bos + kChunkC - 1) / kChunkC);
        const bool is_last = (seg.seg_idx == seg.num_segs_in_seq - 1);
        const float* init_h = (seg.seg_idx == 0)
            ? ((ap->initial_state && valid_st)
                   ? (ap->initial_state + int64_t(slot) * ap->init_state_slot_stride + int64_t(seg.head) * kHeadDim * kHeadDim) : nullptr)
            : (seg_S_in + int64_t(seg.global_seg_id) * kHeadDim * kHeadDim);
        float* fin_h = (is_last && ap->final_state && valid_st)
            ? (ap->final_state + int64_t(slot) * ap->final_state_slot_stride + int64_t(seg.head) * kHeadDim * kHeadDim) : nullptr;
        float* w_lds_4k = reinterpret_cast<float*>(&stages[1]) + cw * 1024;
        float* w_lds_8k = reinterpret_cast<float*>(&stages[0]) + cw * 2048;
        F4 st0[8], st1[8];
        load_state_tile_wpriv(st0, init_h, w_lds_4k, vt0 * 16, lane, m, g);
        load_state_tile_wpriv(st1, init_h, w_lds_4k, vt1 * 16, lane, m, g);
        BF* out_col0 = ap->out + int64_t(seg.head) * kHeadDim + vt0 * 16 + g * 4;
        BF* out_col1 = ap->out + int64_t(seg.head) * kHeadDim + vt1 * 16 + g * 4;
        const int64_t out_st = ap->out_stride_t;
        for (int ch = 0; ch <= n_chunks; ++ch) {
          if (ch > 0) {
            cons_4c_bv32_step(stages[(ch - 1) & 1], st0, st1, out_col0, out_col1, out_st,
                              seg.seg_bos + int64_t(ch - 1) * kChunkC, vt0, vt1, lane, m, g);
          }
          __syncthreads();
        }
        store_state_tile_wpriv(st0, fin_h, w_lds_8k, vt0 * 16, lane, m, g);
        store_state_tile_wpriv(st1, fin_h, w_lds_8k, vt1 * 16, lane, m, g);
      }
    }
  }
  __syncthreads();
#else
  (void)ap; (void)segs; (void)num_segs; (void)seg_S_in; (void)rec_buf;
#endif
}

namespace {

inline size_t align256_v4(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

struct FallbackDeviceWsV4 {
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

FallbackDeviceWsV4& get_fallback_ws_v4() {
  static FallbackDeviceWsV4 ws;
  return ws;
}

}  // namespace

}  // namespace v4

hipError_t launch_kda_prefill_v4_946(
    const KdaPrefillArgs& args, const int64_t* cu_seqlens_cpu,
    void* ext_workspace, size_t ext_workspace_bytes, hipStream_t stream)
{
  using namespace v4;
  if (args.total_tokens <= 0 || args.num_seqs <= 0 || args.heads <= 0) {
    return hipSuccess;
  }
  if (cu_seqlens_cpu == nullptr) {
    return hipErrorInvalidValue;
  }

  const int B = args.num_seqs;
  const int H = args.heads;

  PrefillV4Args a{};
  a.mixed_qkv               = args.mixed_qkv;
  a.conv_weights            = args.conv_weights;
  a.conv_bias               = args.conv_bias;
  a.conv_state              = args.conv_state;
  a.has_init_cs             = args.has_initial_conv_state;
  a.a                       = args.a;
  a.b                       = args.b;
  a.A_log                   = args.A_log;
  a.dt_bias                 = args.dt_bias;
  a.initial_state           = args.initial_state;
  a.final_state             = args.final_state;
  a.cu_seqlens              = args.cu_seqlens;
  a.state_ids               = args.state_ids;
  a.out                     = args.out;
  a.qkv_stride_t            = args.qkv_stride_t;
  a.a_stride_t              = args.a_stride_t;
  a.b_stride_t              = args.b_stride_t;
  a.out_stride_t            = args.out_stride_t;
  a.cs_stride_slot          = args.cs_stride_slot;
  a.cs_stride_win           = args.cs_stride_win;
  a.init_state_slot_stride  = args.init_state_slot_stride;
  a.final_state_slot_stride = args.final_state_slot_stride;
  a.total_tokens            = args.total_tokens;
  a.B                       = B;
  a.H                       = H;
  a.num_state_slots         = args.num_state_slots;
  a.num_conv_slots          = args.num_conv_slots;
  a.q_scale                 = args.q_scale;
  a.lower_bound             = args.lower_bound;
  a.beta_scale              = args.beta_scale;
  a.safe_gate               = args.safe_gate ? 1 : 0;
  a.beta_sigmoid            = args.beta_sigmoid ? 1 : 0;
  a.silu_conv               = args.silu_conv ? 1 : 0;
  a.update_conv_state       = args.update_conv_state ? 1 : 0;
  a.skip_zero_slot          = args.skip_zero_slot ? 1 : 0;

  std::vector<int64_t> seq_ch(B, 0);
  int64_t total_chunks_all_heads = 0;
  int active_seqs = 0;
  for (int i = 0; i < B; ++i) {
    const int64_t len = cu_seqlens_cpu[i + 1] - cu_seqlens_cpu[i];
    if (len > 0) {
      seq_ch[i] = (len + kChunkC - 1) / kChunkC;
      total_chunks_all_heads += seq_ch[i] * H;
      active_seqs++;
    }
  }
  if (active_seqs == 0) return hipSuccess;

  // Per-sequence minimax chunk-block partitioning targeting multiples of 768 CTAs (96 CU x 8 CTA/CU).
  std::vector<int> seq_nblks(B, 0);
  for (int i = 0; i < B; ++i) {
    if (seq_ch[i] > 0) seq_nblks[i] = 1;
  }
  {
    const int prod_waves = static_cast<int>(std::max<int64_t>(1, (total_chunks_all_heads + 768 * 36 - 1) / (768 * 36)));
    const int prod_target = std::max(active_seqs * H, prod_waves * 768);
    int cur_ctas = active_seqs * H;
    auto max_blk_load = [&](const std::vector<int>& nb) {
      int64_t mx = 0;
      for (int i = 0; i < B; ++i) if (seq_ch[i] > 0) mx = std::max(mx, (seq_ch[i] + nb[i] - 1) / nb[i]);
      return mx;
    };
    std::vector<int> cand = seq_nblks;
    int64_t best_mx = max_blk_load(seq_nblks);
    while (cur_ctas + H <= prod_target) {
      int best_i = -1;
      int64_t cur_mx = 0;
      for (int i = 0; i < B; ++i) {
        if (seq_ch[i] <= 8) continue;
        const int64_t ld = (seq_ch[i] + cand[i] - 1) / cand[i];
        if (ld > cur_mx && seq_ch[i] / (cand[i] + 1) >= 4) {
          cur_mx = ld;
          best_i = i;
        }
      }
      if (best_i < 0) break;
      cand[best_i]++;
      cur_ctas += H;
      const int64_t new_mx = max_blk_load(cand);
      if (new_mx < best_mx) {
        best_mx = new_mx;
        seq_nblks = cand;
      }
    }
  }

  std::vector<ProdBlkDescV4> blks;
  std::vector<int64_t> seq_head_rec_base(static_cast<size_t>(B) * H, 0);
  int64_t rec_cursor = 0;
  for (int seq_id = 0; seq_id < B; ++seq_id) {
    const int64_t bos = cu_seqlens_cpu[seq_id], eos = cu_seqlens_cpu[seq_id + 1];
    if (eos <= bos) continue;
    const int64_t n_ch = seq_ch[seq_id];
    const int nb = seq_nblks[seq_id];
    const int64_t base_ch = n_ch / nb;
    const int64_t extra   = n_ch % nb;
    for (int head = 0; head < H; ++head) {
      seq_head_rec_base[static_cast<size_t>(seq_id) * H + head] = rec_cursor;
      int64_t c = 0;
      for (int b = 0; b < nb; ++b) {
        const int64_t sz = base_ch + (b < extra ? 1 : 0);
        const int64_t bb = bos + c * kChunkC;
        const int64_t be = (b == nb - 1) ? eos : std::min(eos, bb + sz * kChunkC);
        blks.push_back(ProdBlkDescV4{seq_id, head, bos, eos, bb, be, rec_cursor + c});
        c += sz;
      }
      rec_cursor += n_ch;
    }
  }

  // Minimax CP192 vs Direct segment partitioning (96 CU x 2 CTA/CU = 192 WDRA slots).
  std::vector<int> seq_nsegs(B, 1);
  bool use_direct = false;
  {
    const int target = 192;
    auto count_p1 = [&](const std::vector<int>& ns) {
      int c = 0;
      for (int i = 0; i < B; ++i) if (seq_ch[i] > 0) c += (ns[i] == 1 ? 1 : ns[i] - 1) * H;
      return c;
    };
    auto count_p2 = [&](const std::vector<int>& ns) {
      int c = 0;
      for (int i = 0; i < B; ++i) if (seq_ch[i] > 0) c += (ns[i] - 1) * H;
      return c;
    };
    auto max_load_of = [&](const std::vector<int>& ns) {
      int64_t mx = 0;
      for (int i = 0; i < B; ++i) if (seq_ch[i] > 0) {
        const int64_t ld = (seq_ch[i] + ns[i] - 1) / ns[i];
        if (ld > mx) mx = ld;
      }
      return mx;
    };
    std::vector<int> cand = seq_nsegs;
    int64_t best_max = max_load_of(seq_nsegs);
    while (true) {
      int best_i = -1;
      int64_t cur_mx = 0;
      for (int i = 0; i < B; ++i) {
        if (seq_ch[i] <= 24) continue;
        const int cur_n = cand[i];
        const int add_p1 = (cur_n == 1) ? 0 : H;
        const int add_p2 = H;
        if (count_p1(cand) + add_p1 <= target && count_p2(cand) + add_p2 <= target) {
          const int64_t ld = (seq_ch[i] + cur_n - 1) / cur_n;
          if (ld > cur_mx && seq_ch[i] / (cur_n + 1) >= 12) {
            cur_mx = ld;
            best_i = i;
          }
        }
      }
      if (best_i < 0) break;
      cand[best_i]++;
      const int64_t new_mx = max_load_of(cand);
      if (new_mx < best_max) {
        best_max = new_mx;
        seq_nsegs = cand;
      }
    }

    int max_ns = 1;
    int64_t raw_mx = 0;
    for (int i = 0; i < B; ++i) {
      if (seq_ch[i] > 0) {
        max_ns = std::max(max_ns, seq_nsegs[i]);
        raw_mx = std::max(raw_mx, seq_ch[i]);
      }
    }
    if (max_ns <= 1 ||
        (active_seqs * H >= 72 && active_seqs * H <= 96 && best_max * 33 >= raw_mx * 10) ||
        (active_seqs * H >= 64 && best_max * 22 >= raw_mx * 10)) {
      use_direct = true;
    }
  }

  std::vector<SegDescV4> p1_segs, p2_segs;
  std::vector<SeqScanDescV4> scans;
  int global_seg_cursor = 0;

  if (use_direct) {
    for (int seq_id = 0; seq_id < B; ++seq_id) {
      const int64_t bos = cu_seqlens_cpu[seq_id], eos = cu_seqlens_cpu[seq_id + 1];
      if (eos <= bos) continue;
      for (int head = 0; head < H; ++head) {
        const int64_t rbase = seq_head_rec_base[static_cast<size_t>(seq_id) * H + head];
        p2_segs.push_back(SegDescV4{seq_id, head, bos, eos, bos, eos, 0, 1, 0, rbase});
      }
    }
  } else {
    for (int seq_id = 0; seq_id < B; ++seq_id) {
      const int64_t bos = cu_seqlens_cpu[seq_id], eos = cu_seqlens_cpu[seq_id + 1];
      if (eos <= bos) continue;
      const int64_t n_ch = seq_ch[seq_id];
      const int n_segs = seq_nsegs[seq_id];
      std::vector<int64_t> seg_lens(n_segs, 0);
      if (n_segs == 1) {
        seg_lens[0] = n_ch;
      } else if (n_segs == 2) {
        seg_lens[0] = (n_ch + 1) / 2;
        seg_lens[1] = n_ch - seg_lens[0];
      } else {
        const int64_t W = int64_t(n_segs) * 100 + 16;
        int64_t s0 = (n_ch * 116 + W / 2) / W;
        s0 = std::max<int64_t>(1, std::min<int64_t>(n_ch - (n_segs - 1), s0));
        const int64_t rem = n_ch - s0;
        const int64_t base_r = rem / (n_segs - 1);
        int64_t extra = rem % (n_segs - 1);
        seg_lens[0] = s0;
        for (int s = 1; s < n_segs; ++s) seg_lens[s] = base_r;
        for (int s = n_segs - 1; s >= 1 && extra > 0; --s, --extra) seg_lens[s]++;
      }
      for (int head = 0; head < H; ++head) {
        const int base = global_seg_cursor;
        global_seg_cursor += n_segs;
        if (n_segs > 1) scans.push_back(SeqScanDescV4{seq_id, head, n_segs, base});
        const int64_t rbase = seq_head_rec_base[static_cast<size_t>(seq_id) * H + head];
        int64_t c0 = 0;
        for (int s = 0; s < n_segs; ++s) {
          const int64_t sl = seg_lens[s];
          int64_t sb = bos + c0 * kChunkC;
          const int64_t se = (s == n_segs - 1) ? eos : std::min(eos, bos + (c0 + sl) * kChunkC);
          if (sb >= eos) sb = eos;
          SegDescV4 d{seq_id, head, bos, eos, sb, se, s, n_segs, base + s, rbase + c0};
          if (s < n_segs - 1 || n_segs == 1) p1_segs.push_back(d);
          if (s > 0) p2_segs.push_back(d);
          c0 += sl;
        }
      }
    }
  }

  // Pack all host-built metadata at offset 0 for a single async H2D upload.
  const size_t sz_args = align256_v4(sizeof(PrefillV4Args));
  const size_t sz_blk  = align256_v4(std::max<size_t>(1, blks.size())    * sizeof(ProdBlkDescV4));
  const size_t sz_p1   = align256_v4(std::max<size_t>(1, p1_segs.size()) * sizeof(SegDescV4));
  const size_t sz_p2   = align256_v4(std::max<size_t>(1, p2_segs.size()) * sizeof(SegDescV4));
  const size_t sz_sc   = align256_v4(std::max<size_t>(1, scans.size())   * sizeof(SeqScanDescV4));
  const size_t meta_bytes = sz_args + sz_blk + sz_p1 + sz_p2 + sz_sc;

  const size_t sz_H   = (global_seg_cursor > 0)
      ? align256_v4(static_cast<size_t>(global_seg_cursor) * kHeadDim * kHeadDim * sizeof(float)) : 256u;
  const size_t sz_Si  = sz_H;
  const size_t sz_RT  = sz_H;
  const size_t sz_rec = align256_v4(static_cast<size_t>(rec_cursor) * sizeof(FastStageV4));
  const size_t need   = meta_bytes + sz_H + sz_Si + sz_RT + sz_rec;

  uint8_t* ws_dev = nullptr;
  if (ext_workspace != nullptr && ext_workspace_bytes >= need) {
    ws_dev = static_cast<uint8_t*>(ext_workspace);
  } else {
    hipError_t err = get_fallback_ws_v4().ensure(need, ws_dev);
    if (err != hipSuccess) return err;
  }

  static thread_local std::vector<uint8_t> h_meta;
  h_meta.assign(meta_bytes, 0);
  size_t moff = 0;
  std::memcpy(h_meta.data() + moff, &a, sizeof(PrefillV4Args));
  const size_t off_args = moff; moff += sz_args;
  const size_t off_blk  = moff;
  if (!blks.empty()) std::memcpy(h_meta.data() + moff, blks.data(), blks.size() * sizeof(ProdBlkDescV4));
  moff += sz_blk;
  const size_t off_p1 = moff;
  if (!p1_segs.empty()) std::memcpy(h_meta.data() + moff, p1_segs.data(), p1_segs.size() * sizeof(SegDescV4));
  moff += sz_p1;
  const size_t off_p2 = moff;
  if (!p2_segs.empty()) std::memcpy(h_meta.data() + moff, p2_segs.data(), p2_segs.size() * sizeof(SegDescV4));
  moff += sz_p2;
  const size_t off_sc = moff;
  if (!scans.empty()) std::memcpy(h_meta.data() + moff, scans.data(), scans.size() * sizeof(SeqScanDescV4));

  hipError_t err = hipMemcpyAsync(ws_dev, h_meta.data(), meta_bytes, hipMemcpyHostToDevice, stream);
  if (err != hipSuccess) return err;

  const auto* d_args = reinterpret_cast<const PrefillV4Args*>(ws_dev + off_args);
  const auto* d_blk  = reinterpret_cast<const ProdBlkDescV4*>(ws_dev + off_blk);
  const auto* d_p1   = reinterpret_cast<const SegDescV4*>(ws_dev + off_p1);
  const auto* d_p2   = reinterpret_cast<const SegDescV4*>(ws_dev + off_p2);
  const auto* d_sc   = reinterpret_cast<const SeqScanDescV4*>(ws_dev + off_sc);

  size_t doff = meta_bytes;
  float* d_H  = reinterpret_cast<float*>(ws_dev + doff); doff += sz_H;
  float* d_Si = reinterpret_cast<float*>(ws_dev + doff); doff += sz_Si;
  float* d_RT = reinterpret_cast<float*>(ws_dev + doff); doff += sz_RT;
  auto*  d_rec    = reinterpret_cast<FastStageV4*>(ws_dev + doff);
  const auto* d_rec_u4 = reinterpret_cast<const U4*>(d_rec);

  const int nblk = static_cast<int>(blks.size());
  const int np1  = static_cast<int>(p1_segs.size());
  const int nsc  = static_cast<int>(scans.size());
  const int np2  = static_cast<int>(p2_segs.size());

  if (nblk > 0) {
    err = launch_v4_prod_rec(
        d_args, d_blk, nblk, d_rec,
        args.safe_gate ? 1 : 0, (args.conv_bias != nullptr) ? 1 : 0,
        args.silu_conv ? 1 : 0, stream);
    if (err != hipSuccess) return err;
  }
  if (np1 > 0) {
    kda_v4_k2_pass1_recdma_wdra8w_kernel<<<np1, 512, 0, stream>>>(d_args, d_p1, np1, d_H, d_RT, d_rec_u4);
    err = hipGetLastError();
    if (err != hipSuccess) return err;
  }
  if (nsc > 0) {
    err = launch_v4_scan_tf32_8w(d_sc, nsc, d_H, d_RT, d_Si, stream);
    if (err != hipSuccess) return err;
  }
  if (np2 > 0) {
    kda_v4_k2_out_recdma_wdra8w_kernel<<<np2, 512, 0, stream>>>(d_args, d_p2, np2, d_Si, d_rec_u4);
    err = hipGetLastError();
    if (err != hipSuccess) return err;
  }
  return hipSuccess;
}

}  // namespace kda
}  // namespace lightop
