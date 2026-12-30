// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// gfx946 non-WDRA high-efficiency fused Conv1D + K1 Producer (8 CTA/CU, 16 KB LDS, VGPR <= 64)
// and 8-Wave Cooperative TF32 Segment Scan (4-way ko + cross-step HBM overlap).
// Compiled with AICC (-O3 -mllvm -support-512-vgprs=true, without local-wave) when targeting gfx946.

#include "kda_prefill_v4_common.cuh"

namespace lightop {
namespace kda {
namespace v4 {

#if defined(__gfx946__)
namespace {

struct alignas(256) Scratch4PA {
  float sq_w[16][4];               //    256 B
  float sk_w[16][4];               //    256 B
  float etau[128];                 //    512 B
  float beta[16];                  //     64 B
  U2    prev_lds[3][4][2][12];     //  2,304 B
  F2    cw_tap[3][4][2][4][2][4];  //  6,144 B
  F4    dt_lds[4][2][4];           //    512 B
  struct {
    union {
      F4       vec[64];            //  1,024 B
      uint32_t tr_u32[16][9];      //    576 B
    };
  } mqk_slots[3];                  //  3,072 B
  union {
    struct {
      union {
        F4       vec[64];          //  1,024 B
        uint32_t tr_u32[16][9];    //    576 B
      };
    } gkk_slots[3];                //  3,072 B
    struct {
      float L_mat[16][17];         //  1,088 B
      float M_mat[16][17];         //  1,088 B
    } inv;                         //  2,176 B
  } u;
};
static_assert(sizeof(Scratch4PA) <= 16384, "Scratch4PA must fit 16 KB for 8 CTA/CU on gfx946");

__device__ __forceinline__ B4s transpose_16x16_u2(uint32_t tr_u32[16][9], U2 v, int m, int g) {
  tr_u32[m][g * 2 + 0] = v[0];
  tr_u32[m][g * 2 + 1] = v[1];
  __builtin_amdgcn_wave_barrier();
  const BF* base = reinterpret_cast<const BF*>(tr_u32);
  B4 t = {base[(g * 4 + 0) * 18 + m], base[(g * 4 + 1) * 18 + m],
          base[(g * 4 + 2) * 18 + m], base[(g * 4 + 3) * 18 + m]};
  return __builtin_bit_cast(B4s, t);
}

template <bool kSafeGate>
__device__ __forceinline__ F2 compute_log2_decay_v42_f2(F2 a_val, F2 dt_val, F2 neg_ka2, F2 lb_k2) {
  if constexpr (kSafeGate) {
    // dt_val is pre-multiplied by neg_ka in prologue -> single v_pk_fma_f32!
    F2 nx = a_val * neg_ka2 + dt_val;
    F2 ex = {__builtin_amdgcn_exp2f(nx[0]), __builtin_amdgcn_exp2f(nx[1])};
    F2 dn = ex + F2{1.f, 1.f};
    F2 rc = {__builtin_amdgcn_rcpf(dn[0]), __builtin_amdgcn_rcpf(dn[1])};
    return lb_k2 * rc;
  } else {
    F2 x = a_val + dt_val;
    return F2{neg_ka2[0] * softplus_f32(x[0]), neg_ka2[1] * softplus_f32(x[1])};
  }
}

struct ProdCtxV4 {
  GlobalU8C s_q_base;
  GlobalU8C s_k_base;
  GlobalU8C s_v_base;
  GlobalU8C s_a_base;
  GlobalU8C s_b_base;
  const float* conv_bias;
  uint32_t qkv_st_bytes;
  uint32_t a_st_bytes;
  uint32_t b_st_bytes;
  int head;
  int H;
  float neg_ka;
  float lb_k;
  float q_scale;
  float b_scale;
  int beta_sig;
};

template <bool kSafeGate, bool kHasBias, bool kSiluConv, bool kPartial>
__device__ __forceinline__ void prod_direct_rec_step(
    Scratch4PA& ps, GlobalU8 rec_p, GlobalU8 rec_p_w,
    const ProdCtxV4& ctx, int L, int pwid)
{
  int lane = threadIdx.x & 63;
  asm volatile("" : "+v"(lane));
  const int m = lane & 15, g = lane >> 4;
  const uint32_t lane_x8 = static_cast<uint32_t>(lane) * 8u;
  const int kt0 = pwid * 2, kt1 = pwid * 2 + 1;
  const int c0 = kt0 * 16 + g * 4, c1 = kt1 * 16 + g * 4;

  uint32_t (*my_tr)[9] = (pwid == 0) ? ps.mqk_slots[0].tr_u32
                       : (pwid == 1) ? ps.u.gkk_slots[0].tr_u32
                       : (pwid == 2) ? ps.mqk_slots[1].tr_u32
                                     : ps.mqk_slots[2].tr_u32;

  GlobalU8 rec_tail = pin_sptr(rec_p + 12288);
  if (pwid == 0 && lane == 0) {
    gstore_i32_saddr<1088>(rec_tail, 0u, kPartial ? L : kChunkC);
  }

  const uint32_t m_eff = kPartial ? uint32_t((m < L) ? m : 0) : uint32_t(m);
  const uint32_t q_boff = m_eff * ctx.qkv_st_bytes + static_cast<uint32_t>(g * 8);
  const uint32_t a_boff = m_eff * ctx.a_st_bytes   + static_cast<uint32_t>(g * 8);

  GlobalU8C s_v = pin_sptr_c(ctx.s_v_base);
  GlobalU8C s_k = pin_sptr_c(ctx.s_k_base);
  U2 cur_v0 = gload_u2_saddr<0>(s_v, q_boff);
  U2 cur_v1 = gload_u2_saddr<32>(s_v, q_boff);
  U2 cur_k0 = gload_u2_saddr<0>(s_k, q_boff);
  U2 cur_k1 = gload_u2_saddr<32>(s_k, q_boff);

  if (pwid == 0 && lane < 16) {
    float bv_out = 0.f;
    if (!kPartial || lane < L) {
      float bv = bf_to_f32(gload_bf_saddr<0>(pin_sptr_c(ctx.s_b_base), static_cast<uint32_t>(lane) * ctx.b_st_bytes));
      bv_out = (ctx.beta_sig ? fast_sigmoid_1rcp(bv) : bv) * ctx.b_scale;
    }
    ps.beta[lane] = bv_out;
    gstore_f32_saddr<1024>(rec_tail, static_cast<uint32_t>(lane) * 4u, bv_out);
  }

  const int pslot_r = (m >= 13) ? (m - 13) : 0;
  const int pslot = g * 3 + pslot_r;
  const bool is_tail3 = (m >= 13);

  auto do_conv_lds = [&](int sid, int sub, U2 cur, F2& o0, F2& o1) {
    U2 prev = ps.prev_lds[sid][pwid][sub][pslot];
    if (is_tail3) ps.prev_lds[sid][pwid][sub][pslot] = cur;
    uint32_t a0, a1, a2, b0, b1, b2;
    dpp_4tap_bc1(cur[0], prev[0], a0, a1, a2);
    dpp_4tap_bc1(cur[1], prev[1], b0, b1, b2);

    const F2* wt0 = ps.cw_tap[sid][pwid][sub][g][0];
    F2 y0 = u32_to_f2(a0) * wt0[0] + u32_to_f2(a1) * wt0[1]
          + u32_to_f2(a2) * wt0[2] + u32_to_f2(cur[0]) * wt0[3];
    const F2* wt1 = ps.cw_tap[sid][pwid][sub][g][1];
    F2 y1 = u32_to_f2(b0) * wt1[0] + u32_to_f2(b1) * wt1[1]
          + u32_to_f2(b2) * wt1[2] + u32_to_f2(cur[1]) * wt1[3];

    if constexpr (kHasBias) {
      // L1-cached bias load keeps Scratch4PA <= 16 KB (8 CTA/CU) even when conv_bias != nullptr.
      const int gc = (sid * ctx.H + ctx.head) * kHeadDim + (pwid * 2 + sub) * 16 + g * 4;
      const F4 cb4 = *reinterpret_cast<const F4*>(ctx.conv_bias + gc);
      y0 = y0 + F2{cb4[0], cb4[1]};
      y1 = y1 + F2{cb4[2], cb4[3]};
    }
    if constexpr (kSiluConv) {
      y0 = fast_silu_f2(y0);
      y1 = fast_silu_f2(y1);
    }
    if constexpr (kPartial) {
      if (m >= L) { y0 = F2{0.f, 0.f}; y1 = F2{0.f, 0.f}; }
    }
    o0 = y0; o1 = y1;
  };

  // 1. V -> coalesced SADDR global store
  {
    GlobalU8 rec_vtr = pin_sptr(rec_p_w + 8192);
    F2 y0, y1;
    do_conv_lds(2, 0, cur_v0, y0, y1);
    gstore_b4s_saddr<0>(rec_vtr, lane_x8, transpose_16x16_u2(my_tr, U2{f2_to_u32(y0), f2_to_u32(y1)}, m, g));
    do_conv_lds(2, 1, cur_v1, y0, y1);
    gstore_b4s_saddr<512>(rec_vtr, lane_x8, transpose_16x16_u2(my_tr, U2{f2_to_u32(y0), f2_to_u32(y1)}, m, g));
  }

  GlobalU8C s_q = pin_sptr_c(ctx.s_q_base);
  U2 cur_q0 = gload_u2_saddr<0>(s_q, q_boff);
  U2 cur_q1 = gload_u2_saddr<32>(s_q, q_boff);

  // 2. K
  U2 kp_u0, kp_u1;
  {
    F2 y0, y1;
    do_conv_lds(1, 0, cur_k0, y0, y1);
    kp_u0 = {f2_to_u32(y0), f2_to_u32(y1)};
    F2 ss = y0 * y0 + y1 * y1;
    do_conv_lds(1, 1, cur_k1, y0, y1);
    kp_u1 = {f2_to_u32(y0), f2_to_u32(y1)};
    ss = ss + y0 * y0 + y1 * y1;
    float sk = sum_over_g4(ss[0] + ss[1]);
    if (g == 0) ps.sk_w[m][pwid] = sk;
  }

  GlobalU8C s_a = pin_sptr_c(ctx.s_a_base);
  U2 cur_a0 = gload_u2_saddr<0>(s_a, a_boff);
  U2 cur_a1 = gload_u2_saddr<32>(s_a, a_boff);

  // 3. Q
  U2 qp_u0, qp_u1;
  {
    F2 y0, y1;
    do_conv_lds(0, 0, cur_q0, y0, y1);
    qp_u0 = {f2_to_u32(y0), f2_to_u32(y1)};
    F2 ss = y0 * y0 + y1 * y1;
    do_conv_lds(0, 1, cur_q1, y0, y1);
    qp_u1 = {f2_to_u32(y0), f2_to_u32(y1)};
    ss = ss + y0 * y0 + y1 * y1;
    float sq = sum_over_g4(ss[0] + ss[1]);
    if (g == 0) ps.sq_w[m][pwid] = sq;
  }

  // 4. Gate DPP prefix sum
  const F2 neg_ka2 = {ctx.neg_ka, ctx.neg_ka};
  const F2 lb_k2   = {ctx.lb_k, ctx.lb_k};
  auto gate_tile = [&](U2 ca, int sub, int c_off) -> F4 {
    const F4 dt4 = ps.dt_lds[pwid][sub][g];
    F2 g01 = compute_log2_decay_v42_f2<kSafeGate>(u32_to_f2(ca[0]), F2{dt4[0], dt4[1]}, neg_ka2, lb_k2);
    F2 g23 = compute_log2_decay_v42_f2<kSafeGate>(u32_to_f2(ca[1]), F2{dt4[2], dt4[3]}, neg_ka2, lb_k2);
    if constexpr (kPartial) {
      if (m >= L) { g01 = F2{0.f, 0.f}; g23 = F2{0.f, 0.f}; }
    }
    float cg0 = g01[0], cg1 = g01[1], cg2 = g23[0], cg3 = g23[1];
    dpp_prefix_sum16_bc1_x4(cg0, cg1, cg2, cg3);
    F2 cg01 = {cg0, cg1}, cg23 = {cg2, cg3};
    F2 t01 = F2{0.5f, 0.5f} * F2{bcast_m15(cg0), bcast_m15(cg1)};
    F2 t23 = F2{0.5f, 0.5f} * F2{bcast_m15(cg2), bcast_m15(cg3)};
    F2 d01 = cg01 - t01, d23 = cg23 - t23;
    F4 ev = {__builtin_amdgcn_exp2f(d01[0]), __builtin_amdgcn_exp2f(d01[1]),
             __builtin_amdgcn_exp2f(d23[0]), __builtin_amdgcn_exp2f(d23[1])};
    if (m == 15) {
      *reinterpret_cast<F4*>(ps.etau + c_off) = ev;
      F2 e01 = {ev[0], ev[1]}, e23 = {ev[2], ev[3]};
      F2 ge01 = e01 * e01, ge23 = e23 * e23;
      gstore_f4_saddr<512>(rec_tail, static_cast<uint32_t>(c_off) * 4u, F4{ge01[0], ge01[1], ge23[0], ge23[1]});
    }
    return ev;
  };
  F4 e_t0 = gate_tile(cur_a0, 0, c0);
  F4 e_t1 = gate_tile(cur_a1, 1, c1);
  __syncthreads();

  // 5. P2
  F4 sk4 = *reinterpret_cast<const F4*>(ps.sk_w[m]);
  float inv_k = __builtin_amdgcn_rsqf((sk4[0] + sk4[1]) + (sk4[2] + sk4[3]) + 1.e-6f);
  F2 inv_k2 = {inv_k, inv_k};
  F4 sq4 = *reinterpret_cast<const F4*>(ps.sq_w[m]);
  float inv_q = __builtin_amdgcn_rsqf((sq4[0] + sq4[1]) + (sq4[2] + sq4[3]) + 1.e-6f) * ctx.q_scale;
  F2 inv_q2 = {inv_q, inv_q};

  GlobalU8 rec_kdec = pin_sptr(rec_p_w);
  GlobalU8 rec_kres = pin_sptr(rec_p_w + 4096);
  GlobalU8 rec_qdec = pin_sptr(rec_p_w + 13824);

  F4 acc_kk = {0, 0, 0, 0}, acc_qk = {0, 0, 0, 0};
  auto run_p2 = [&](auto imm_tag, int c_off, U2 ku, U2 qu, F4 ev) {
    constexpr int kTileImm = decltype(imm_tag)::value;
    F4 et = *reinterpret_cast<const F4*>(ps.etau + c_off);
    F2 e01 = {ev[0], ev[1]}, e23 = {ev[2], ev[3]};
    F2 ie01 = {__builtin_amdgcn_rcpf(ev[0]), __builtin_amdgcn_rcpf(ev[1])};
    F2 ie23 = {__builtin_amdgcn_rcpf(ev[2]), __builtin_amdgcn_rcpf(ev[3])};
    F2 et01 = {et[0], et[1]}, et23 = {et[2], et[3]};
    F2 kn0 = u32_to_f2(ku[0]) * inv_k2, kn1 = u32_to_f2(ku[1]) * inv_k2;
    F2 kp0 = kn0 * e01, kp1 = kn1 * e23;
    F2 km0 = kn0 * ie01, km1 = kn1 * ie23;
    U2 kd_u = {f2_to_u32(kp0 * et01), f2_to_u32(kp1 * et23)};
    U2 kp_u = {f2_to_u32(kp0), f2_to_u32(kp1)};
    U2 km_u = {f2_to_u32(km0), f2_to_u32(km1)};
    gstore_b4s_saddr<kTileImm>(rec_kdec, lane_x8, __builtin_bit_cast(B4s, kd_u));
    acc_kk = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        __builtin_bit_cast(B4s, kp_u), __builtin_bit_cast(B4s, km_u), acc_kk, true, false);

    F2 qn0 = u32_to_f2(qu[0]) * inv_q2, qn1 = u32_to_f2(qu[1]) * inv_q2;
    F2 qp0 = qn0 * e01, qp1 = qn1 * e23;
    U2 qd_u = {f2_to_u32(qp0 * et01), f2_to_u32(qp1 * et23)};
    U2 qp_u = {f2_to_u32(qp0), f2_to_u32(qp1)};
    gstore_b4s_saddr<kTileImm>(rec_qdec, lane_x8, __builtin_bit_cast(B4s, qd_u));
    acc_qk = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        __builtin_bit_cast(B4s, qp_u), __builtin_bit_cast(B4s, km_u), acc_qk, true, false);

    U2 kr_u = {f2_to_u32(km0 * et01), f2_to_u32(km1 * et23)};
    gstore_b4s_saddr<kTileImm>(rec_kres, lane_x8, transpose_16x16_u2(my_tr, kr_u, m, g));
  };
  struct Imm0 { enum { value = 0 }; };
  struct Imm512 { enum { value = 512 }; };
  run_p2(Imm0{},   c0, kp_u0, qp_u0, e_t0);
  run_p2(Imm512{}, c1, kp_u1, qp_u1, e_t1);
  __builtin_amdgcn_wave_barrier();

  if (pwid == 0) {
    ps.mqk_slots[0].vec[lane] = acc_qk;
  } else if (pwid == 1) {
    ps.u.gkk_slots[0].vec[lane] = acc_kk;
  } else if (pwid == 2) {
    ps.mqk_slots[1].vec[lane] = acc_qk;
    ps.u.gkk_slots[1].vec[lane] = acc_kk;
  } else {
    ps.mqk_slots[2].vec[lane] = acc_qk;
    ps.u.gkk_slots[2].vec[lane] = acc_kk;
  }
  __syncthreads();

  // 6. P3 (exact 16x16 nilpotent inverse + causal Mqk)
  if (pwid == 0) {
    int l3 = lane;
    asm volatile("" : "+v"(l3));
    const int m3 = l3 & 15, g3 = l3 >> 4;
    F4 s = (acc_kk + ps.u.gkk_slots[0].vec[l3]) + (ps.u.gkk_slots[1].vec[l3] + ps.u.gkk_slots[2].vec[l3]);
    __builtin_amdgcn_wave_barrier();
    const float bm = ps.beta[m3];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      ps.u.inv.L_mat[m3][g3 * 4 + i] = ((g3 * 4 + i) < m3) ? (bm * s[i]) : 0.f;
      ps.u.inv.M_mat[m3][g3 * 4 + i] = 0.f;
    }
    __builtin_amdgcn_wave_barrier();
    if (l3 < 4) {
      const int o = l3 * 4;
      const float l10 = ps.u.inv.L_mat[o + 1][o + 0], l20 = ps.u.inv.L_mat[o + 2][o + 0], l21 = ps.u.inv.L_mat[o + 2][o + 1];
      const float l30 = ps.u.inv.L_mat[o + 3][o + 0], l31 = ps.u.inv.L_mat[o + 3][o + 1], l32 = ps.u.inv.L_mat[o + 3][o + 2];
      const float m10 = -l10, m21 = -l21, m32 = -l32, m20 = -l20 - l21 * m10, m31 = -l31 - l32 * m21, m30 = -l30 - l31 * m10 - l32 * m20;
      ps.u.inv.M_mat[o + 0][o + 0] = 1.f; ps.u.inv.M_mat[o + 1][o + 0] = m10; ps.u.inv.M_mat[o + 1][o + 1] = 1.f;
      ps.u.inv.M_mat[o + 2][o + 0] = m20; ps.u.inv.M_mat[o + 2][o + 1] = m21; ps.u.inv.M_mat[o + 2][o + 2] = 1.f;
      ps.u.inv.M_mat[o + 3][o + 0] = m30; ps.u.inv.M_mat[o + 3][o + 1] = m31; ps.u.inv.M_mat[o + 3][o + 2] = m32; ps.u.inv.M_mat[o + 3][o + 3] = 1.f;
    }
    __builtin_amdgcn_wave_barrier();
    const int bm_blk = m3 >> 2, bo = bm_blk * 4;
    const float d0 = ps.u.inv.M_mat[m3][bo + 0], d1 = ps.u.inv.M_mat[m3][bo + 1],
                d2 = ps.u.inv.M_mat[m3][bo + 2], d3 = ps.u.inv.M_mat[m3][bo + 3];
    const float b_mask = (g3 < bm_blk) ? -1.f : 0.f;
    F4 B_row;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int c = g3 * 4 + i;
      B_row[i] = b_mask * fmaf(d0, ps.u.inv.L_mat[bo + 0][c],
                               fmaf(d1, ps.u.inv.L_mat[bo + 1][c],
                                    fmaf(d2, ps.u.inv.L_mat[bo + 2][c], d3 * ps.u.inv.L_mat[bo + 3][c])));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) ps.u.inv.L_mat[m3][g3 * 4 + i] = B_row[i];
    __builtin_amdgcn_wave_barrier();
    F4 Bt = {ps.u.inv.L_mat[g3 * 4 + 0][m3], ps.u.inv.L_mat[g3 * 4 + 1][m3],
             ps.u.inv.L_mat[g3 * 4 + 2][m3], ps.u.inv.L_mat[g3 * 4 + 3][m3]};
    F4 Dt = {ps.u.inv.M_mat[g3 * 4 + 0][m3], ps.u.inv.M_mat[g3 * 4 + 1][m3],
             ps.u.inv.M_mat[g3 * 4 + 2][m3], ps.u.inv.M_mat[g3 * 4 + 3][m3]};
    B4s B_bf = f4_to_b4s_v4(B_row), Bt_bf = f4_to_b4s_v4(Bt);
    F4 B2 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(B_bf, Bt_bf, F4{0, 0, 0, 0}, true, false);
    F4 P  = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(B2), Bt_bf, B_row + B2, true, false);
    #pragma unroll
    for (int i = 0; i < 4; ++i) if (g3 * 4 + i == m3) P[i] += 1.f;
    F4 Inv = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(f4_to_b4s_v4(P), f4_to_b4s_v4(Dt), F4{0, 0, 0, 0}, true, false);
    gstore_b4s_saddr<0>(rec_tail, static_cast<uint32_t>(l3) * 8u, f4_to_b4s_v4(Inv));
  } else if (pwid == 1) {
    F4 s = (acc_qk + ps.mqk_slots[0].vec[lane]) + (ps.mqk_slots[1].vec[lane] + ps.mqk_slots[2].vec[lane]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) if (g * 4 + i > m) s[i] = 0.f;
    gstore_b4s_saddr<0>(pin_sptr(rec_p + 17920), lane_x8, f4_to_b4s_v4(s));
  }
  __syncthreads();
}

__device__ __forceinline__ void scan_gemm_4ko_pipelined(
    const V2i* s_row, const float (&rt_lds)[64][132], int m, int g,
    F4& out0, F4& out1, F4& out2, F4& out3)
{
  const V2i* r0 = reinterpret_cast<const V2i*>(&rt_lds[ 0 + m][0]);
  const V2i* r1 = reinterpret_cast<const V2i*>(&rt_lds[16 + m][0]);
  const V2i* r2 = reinterpret_cast<const V2i*>(&rt_lds[32 + m][0]);
  const V2i* r3 = reinterpret_cast<const V2i*>(&rt_lds[48 + m][0]);

  F4 c0 = {0.f, 0.f, 0.f, 0.f}, c1 = {0.f, 0.f, 0.f, 0.f};
  F4 c2 = {0.f, 0.f, 0.f, 0.f}, c3 = {0.f, 0.f, 0.f, 0.f};

  V2i aA0  = s_row[0 * 4 + g], aA1  = s_row[1 * 4 + g];
  V2i b0A0 = r0[0 * 4 + g],    b0A1 = r0[1 * 4 + g];
  V2i b1A0 = r1[0 * 4 + g],    b1A1 = r1[1 * 4 + g];
  V2i b2A0 = r2[0 * 4 + g],    b2A1 = r2[1 * 4 + g];
  V2i b3A0 = r3[0 * 4 + g],    b3A1 = r3[1 * 4 + g];

  #pragma unroll
  for (int kp2 = 0; kp2 < 7; ++kp2) {
    const int nk = (kp2 + 1) * 2;
    V2i aB0  = s_row[(nk + 0) * 4 + g], aB1  = s_row[(nk + 1) * 4 + g];
    V2i b0B0 = r0[(nk + 0) * 4 + g],    b0B1 = r0[(nk + 1) * 4 + g];
    V2i b1B0 = r1[(nk + 0) * 4 + g],    b1B1 = r1[(nk + 1) * 4 + g];
    V2i b2B0 = r2[(nk + 0) * 4 + g],    b2B1 = r2[(nk + 1) * 4 + g];
    V2i b3B0 = r3[(nk + 0) * 4 + g],    b3B1 = r3[(nk + 1) * 4 + g];
    __builtin_amdgcn_sched_barrier(0);

    c0 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA0, b0A0, c0, true, false);
    c1 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA0, b1A0, c1, true, false);
    c2 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA0, b2A0, c2, true, false);
    c3 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA0, b3A0, c3, true, false);
    c0 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA1, b0A1, c0, true, false);
    c1 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA1, b1A1, c1, true, false);
    c2 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA1, b2A1, c2, true, false);
    c3 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA1, b3A1, c3, true, false);
    __builtin_amdgcn_sched_barrier(0);

    aA0 = aB0; aA1 = aB1;
    b0A0 = b0B0; b0A1 = b0B1; b1A0 = b1B0; b1A1 = b1B1;
    b2A0 = b2B0; b2A1 = b2B1; b3A0 = b3B0; b3A1 = b3B1;
  }
  c0 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA0, b0A0, c0, true, false);
  c1 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA0, b1A0, c1, true, false);
  c2 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA0, b2A0, c2, true, false);
  c3 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA0, b3A0, c3, true, false);
  c0 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA1, b0A1, c0, true, false);
  c1 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA1, b1A1, c1, true, false);
  c2 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA1, b2A1, c2, true, false);
  c3 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(aA1, b3A1, c3, true, false);

  out0 = c0; out1 = c1; out2 = c2; out3 = c3;
}

}  // namespace
#endif  // defined(__gfx946__)

template <bool kSafeGate, bool kHasBias, bool kSiluConv>
#if defined(__gfx946__)
__global__ __launch_bounds__(256, 8) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
__global__ __launch_bounds__(256, 1)
#endif
void kda_v4_prod_rec_kernel(
    const PrefillV4Args* __restrict__ ap,
    const ProdBlkDescV4* __restrict__ blks, int num_blks,
    FastStageV4* __restrict__ rec_buf)
{
#if defined(__gfx946__)
  const int idx = blockIdx.x;
  if (idx >= num_blks) return;

  __shared__ Scratch4PA ps;
  const ProdBlkDescV4 blk = blks[idx];
  const int slot = ap->state_ids ? ap->state_ids[blk.seq_id] : blk.seq_id;
  const bool valid_st = (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) && (slot < ap->num_state_slots);
  if (!valid_st && ap->state_ids != nullptr) return;

  const bool valid_cs = (ap->conv_state != nullptr) &&
                        (ap->skip_zero_slot ? (slot > 0) : (slot >= 0)) &&
                        (slot < ap->num_conv_slots);
  const bool use_ics = valid_cs && (ap->has_init_cs == nullptr || ap->has_init_cs[blk.seq_id] != 0);

  const int pwid = __builtin_amdgcn_readfirstlane(__builtin_hcu_get_wave_id());
  const int lane = threadIdx.x & 63, m = lane & 15, g = lane >> 4;
  const int H = ap->H;

  const float a_exp  = fast_expf_safe(ap->A_log[blk.head]);
  const float neg_ka = -kLog2E * a_exp;

  if (m == 0) {
    const float* cw_p = ap->conv_weights;
    const float* dt_p = ap->dt_bias;
    const F4 nka4 = {neg_ka, neg_ka, neg_ka, neg_ka};
    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const int c_off = (pwid * 2 + sub) * 16 + g * 4;
      F4 dt4 = *reinterpret_cast<const F4*>(dt_p + int64_t(blk.head) * kHeadDim + c_off);
      if constexpr (kSafeGate) dt4 = dt4 * nka4;
      ps.dt_lds[pwid][sub][g] = dt4;
      #pragma unroll 1
      for (int sid = 0; sid < 3; ++sid) {
        const int gc = (sid * H + blk.head) * kHeadDim + c_off;
        const F4 w0 = *reinterpret_cast<const F4*>(cw_p + int64_t(gc + 0) * 4);
        const F4 w1 = *reinterpret_cast<const F4*>(cw_p + int64_t(gc + 1) * 4);
        const F4 w2 = *reinterpret_cast<const F4*>(cw_p + int64_t(gc + 2) * 4);
        const F4 w3 = *reinterpret_cast<const F4*>(cw_p + int64_t(gc + 3) * 4);
        #pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
          ps.cw_tap[sid][pwid][sub][g][0][tp] = F2{w0[tp], w1[tp]};
          ps.cw_tap[sid][pwid][sub][g][1][tp] = F2{w2[tp], w3[tp]};
        }
      }
    }
  }
  if (m >= 13) {
    const int r = m - 13;
    const int64_t t_src = blk.blk_bos - 3 + r;
    const int c0 = (pwid * 2) * 16 + g * 4;
    #pragma unroll 1
    for (int sid = 0; sid < 3; ++sid) {
      const int gc0 = (sid * H + blk.head) * kHeadDim + c0;
      ps.prev_lds[sid][pwid][0][g * 3 + r] = load_qkv_tap_u2(ap, blk.seq_bos, t_src, blk.seq_eos, slot, use_ics, gc0);
      ps.prev_lds[sid][pwid][1][g * 3 + r] = load_qkv_tap_u2(ap, blk.seq_bos, t_src, blk.seq_eos, slot, use_ics, gc0 + 16);
    }
  }
  __builtin_amdgcn_wave_barrier();

  ProdCtxV4 ctx;
  const int64_t qk_off = int64_t(H) * kHeadDim;
  const int64_t qkv_st = ap->qkv_stride_t;
  const int64_t a_st   = ap->a_stride_t;
  const int64_t b_st   = ap->b_stride_t;
  ctx.qkv_st_bytes = static_cast<uint32_t>(qkv_st * 2);
  ctx.a_st_bytes   = static_cast<uint32_t>(a_st * 2);
  ctx.b_st_bytes   = static_cast<uint32_t>(b_st * 2);
  const BF* q_p = ap->mixed_qkv + blk.blk_bos * qkv_st + int64_t(blk.head) * kHeadDim + pwid * 32;
  ctx.s_q_base  = as_gptr_c(q_p);
  ctx.s_k_base  = as_gptr_c(q_p + qk_off);
  ctx.s_v_base  = as_gptr_c(q_p + qk_off * 2);
  ctx.s_a_base  = as_gptr_c(ap->a + blk.blk_bos * a_st + int64_t(blk.head) * kHeadDim + pwid * 32);
  ctx.s_b_base  = as_gptr_c(ap->b + blk.blk_bos * b_st + blk.head);
  ctx.conv_bias = ap->conv_bias;
  ctx.head      = blk.head;
  ctx.H         = H;
  ctx.neg_ka    = neg_ka;
  ctx.lb_k      = ap->lower_bound * kLog2E;
  ctx.q_scale   = ap->q_scale;
  ctx.b_scale   = ap->beta_scale;
  ctx.beta_sig  = ap->beta_sigmoid;

  const int64_t qkv_ch_bytes = kChunkC * qkv_st * 2;
  const int64_t a_ch_bytes   = kChunkC * a_st * 2;
  const int64_t b_ch_bytes   = kChunkC * b_st * 2;
  const int total_toks = static_cast<int>(blk.blk_eos - blk.blk_bos);
  const int n_full = total_toks / kChunkC;
  const int rem    = total_toks - n_full * kChunkC;
  GlobalU8 rec_p   = as_gptr(rec_buf + blk.rec_chunk_offset);
  GlobalU8 rec_p_w = rec_p + pwid * 1024;

  for (int ch = 0; ch < n_full; ++ch) {
    prod_direct_rec_step<kSafeGate, kHasBias, kSiluConv, false>(ps, rec_p, rec_p_w, ctx, kChunkC, pwid);
    ctx.s_q_base += qkv_ch_bytes;
    ctx.s_k_base += qkv_ch_bytes;
    ctx.s_v_base += qkv_ch_bytes;
    ctx.s_a_base += a_ch_bytes;
    ctx.s_b_base += b_ch_bytes;
    rec_p        += sizeof(FastStageV4);
    rec_p_w      += sizeof(FastStageV4);
  }
  if (rem > 0) {
    prod_direct_rec_step<kSafeGate, kHasBias, kSiluConv, true>(ps, rec_p, rec_p_w, ctx, rem, pwid);
  }
#else
  (void)ap; (void)blks; (void)num_blks; (void)rec_buf;
#endif
}

__global__ __launch_bounds__(512, 1)
void kda_v4_cp_scan_tf32_8w_kernel(
    const SeqScanDescV4* __restrict__ scans, int num_scans,
    const float* __restrict__ seg_H, const float* __restrict__ seg_RT,
    float* __restrict__ seg_S_in)
{
#if defined(__gfx946__)
  const int scan_id = blockIdx.x;
  if (scan_id >= num_scans) return;
  const SeqScanDescV4 sc = scans[scan_id];
  if (sc.num_segs <= 1) return;

  const int wid  = __builtin_amdgcn_readfirstlane(__builtin_hcu_get_wave_id());
  const int lane = threadIdx.x & 63;
  const int m = lane & 15, g = lane >> 4;
  const int v0 = wid * 16;
  const int tid = wid * 64 + lane;
  const int c_r = tid >> 5;
  const int c_c4 = tid & 31;
  const uint32_t c_boff = static_cast<uint32_t>((c_r * kHeadDim + c_c4 * 4) * 4);

  __shared__ alignas(16) float s_lds[128][132];
  __shared__ alignas(16) float rt_lds[64][132];

  const int64_t mat_bytes = int64_t(kHeadDim * kHeadDim) * sizeof(float);
  GlobalU8C H_base  = as_gptr_c(seg_H    + int64_t(sc.global_seg_base) * kHeadDim * kHeadDim);
  GlobalU8C RT_base = as_gptr_c(seg_RT   + int64_t(sc.global_seg_base) * kHeadDim * kHeadDim);
  GlobalU8  Si_base = as_gptr  (seg_S_in + int64_t(sc.global_seg_base) * kHeadDim * kHeadDim);

  auto load_8slabs = [&](GlobalU8C base, F4 (&dst)[8]) {
    #pragma unroll
    for (int rb = 0; rb < 8; ++rb) {
      dst[rb] = gload_f4_saddr<0>(pin_sptr_c(base + rb * 8192), c_boff);
    }
  };
  auto store_8slabs = [&](GlobalU8 base, const F4 (&src)[8]) {
    #pragma unroll
    for (int rb = 0; rb < 8; ++rb) {
      gstore_f4_saddr<0>(pin_sptr(base + rb * 8192), c_boff, src[rb]);
    }
  };

  F4 h0[8], rt_cur[8];
  load_8slabs(H_base, h0);
  if (sc.num_segs == 2) {
    store_8slabs(Si_base + mat_bytes, h0);
    return;
  }
  load_8slabs(RT_base + mat_bytes, rt_cur);
  store_8slabs(Si_base + mat_bytes, h0);
  #pragma unroll
  for (int rb = 0; rb < 8; ++rb) {
    *reinterpret_cast<F4*>(&s_lds[rb * 16 + c_r][c_c4 * 4]) = h0[rb];
  }

  GlobalU8C cur_H  = H_base  + mat_bytes;
  GlobalU8C cur_RT = RT_base + mat_bytes;
  GlobalU8  nxt_Si = Si_base + mat_bytes * 2;
  const V2i* s_row = reinterpret_cast<const V2i*>(&s_lds[v0 + m][0]);

  for (int s = 1; s < sc.num_segs - 1; ++s) {
    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      *reinterpret_cast<F4*>(&rt_lds[rb * 16 + c_r][c_c4 * 4]) = rt_cur[rb];
    }
    __syncthreads();

    F4 h_cur[8];
    load_8slabs(cur_H, h_cur);
    __builtin_amdgcn_sched_barrier(0);

    F4 acc[8];
    scan_gemm_4ko_pipelined(s_row, rt_lds, m, g, acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();

    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      *reinterpret_cast<F4*>(&rt_lds[rb * 16 + c_r][c_c4 * 4]) = rt_cur[rb + 4];
    }
    __syncthreads();

    const bool has_next = (s + 1 < sc.num_segs - 1);
    if (has_next) {
      load_8slabs(cur_RT + mat_bytes, rt_cur);
      __builtin_amdgcn_sched_barrier(0);
    }

    scan_gemm_4ko_pipelined(s_row, rt_lds, m, g, acc[4], acc[5], acc[6], acc[7]);
    __syncthreads();

    #pragma unroll
    for (int ko = 0; ko < 8; ++ko) {
      *reinterpret_cast<F4*>(&s_lds[v0 + m][ko * 16 + g * 4]) = acc[ko];
    }
    __syncthreads();

    F4 sv[8];
    #pragma unroll
    for (int rb = 0; rb < 8; ++rb) {
      sv[rb] = *reinterpret_cast<const F4*>(&s_lds[rb * 16 + c_r][c_c4 * 4]);
    }
    #pragma unroll
    for (int rb = 0; rb < 8; ++rb) {
      sv[rb] = sv[rb] + h_cur[rb];
    }
    store_8slabs(nxt_Si, sv);
    if (has_next) {
      #pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        *reinterpret_cast<F4*>(&s_lds[rb * 16 + c_r][c_c4 * 4]) = sv[rb];
      }
    }
    cur_H  += mat_bytes;
    cur_RT += mat_bytes;
    nxt_Si += mat_bytes;
  }
#else
  (void)scans; (void)num_scans; (void)seg_H; (void)seg_RT; (void)seg_S_in;
#endif
}

hipError_t launch_v4_scan_tf32_8w(
    const SeqScanDescV4* d_sc, int nsc, const float* d_H, const float* d_RT, float* d_Si,
    hipStream_t stream)
{
  kda_v4_cp_scan_tf32_8w_kernel<<<nsc, 512, 0, stream>>>(d_sc, nsc, d_H, d_RT, d_Si);
  return hipGetLastError();
}

hipError_t launch_v4_prod_rec(
    const PrefillV4Args* d_args, const ProdBlkDescV4* d_blk, int nblk, FastStageV4* d_rec,
    int sg, int hb, int scv, hipStream_t stream)
{
  const int key = ((sg ? 1 : 0) << 2) | ((hb ? 1 : 0) << 1) | (scv ? 1 : 0);
  switch (key) {
    case 5:
      kda_v4_prod_rec_kernel<true, false, true><<<nblk, 256, 0, stream>>>(d_args, d_blk, nblk, d_rec);
      break;
    case 7:
      kda_v4_prod_rec_kernel<true, true, true><<<nblk, 256, 0, stream>>>(d_args, d_blk, nblk, d_rec);
      break;
    case 4:
      kda_v4_prod_rec_kernel<true, false, false><<<nblk, 256, 0, stream>>>(d_args, d_blk, nblk, d_rec);
      break;
    case 6:
      kda_v4_prod_rec_kernel<true, true, false><<<nblk, 256, 0, stream>>>(d_args, d_blk, nblk, d_rec);
      break;
    case 1:
      kda_v4_prod_rec_kernel<false, false, true><<<nblk, 256, 0, stream>>>(d_args, d_blk, nblk, d_rec);
      break;
    case 3:
      kda_v4_prod_rec_kernel<false, true, true><<<nblk, 256, 0, stream>>>(d_args, d_blk, nblk, d_rec);
      break;
    case 0:
      kda_v4_prod_rec_kernel<false, false, false><<<nblk, 256, 0, stream>>>(d_args, d_blk, nblk, d_rec);
      break;
    default:
      kda_v4_prod_rec_kernel<false, true, false><<<nblk, 256, 0, stream>>>(d_args, d_blk, nblk, d_rec);
      break;
  }
  return hipGetLastError();
}

}  // namespace v4
}  // namespace kda
}  // namespace lightop
