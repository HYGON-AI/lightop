// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/memory/fragment_repack_ab.cuh
// Original SHA256: f19a11c83c1bce28eb110336d537b9593f464f2b213a4016666d949310a69f12
// SPDX-License-Identifier: MIT
// Copyright (c) FlashKDA contributors.
//
// C -> A -> B fragment remap for one 16x16 MMAC tile on wave64.
//
// "A" and "B" describe physical MMAC operand layouts. No mathematical
// transpose is executed here.
#pragma once

#include "../arch/mmac.cuh"
#include "fragment_repack.cuh"

namespace lightop::glm_xt_kda_detail {
namespace memory {
namespace fragment_ab {

using fragment::CFragF32;
using fragment::Packed2i;
using fragment::PackCtx;
using fragment::bpermute;
using fragment::lane_id;
using fragment::make_pack_ctx;
using fragment::pack_c_f32;
using fragment::pack_c_f32_to_half2_words_fused;

using F16Frag = lightop::glm_xt_kda_detail::arch::Fp16x4;

static_assert(sizeof(F16Frag) == sizeof(Packed2i),
              "packed FP16 fragment must occupy two dwords");

__host__ __device__ inline constexpr int c_m(int lane) {
    return lane % 16;
}

__host__ __device__ inline constexpr int c_n(int lane, int elem) {
    return (lane / 16) + elem * 4;
}

__host__ __device__ inline constexpr int a_m(int lane) {
    return lane % 16;
}

__host__ __device__ inline constexpr int a_k(int lane, int elem) {
    return (lane / 16) * 4 + elem;
}

__host__ __device__ inline constexpr int b_k(int lane, int elem) {
    return (lane / 16) * 4 + elem;
}

__host__ __device__ inline constexpr int b_n(int lane) {
    return lane % 16;
}

struct QuadPackCtx {
    int lane;
    int a;
    int off1;
    int off2;
    int off3;
};

__device__ __forceinline__ QuadPackCtx make_quad_pack_ctx(int lane) {
    QuadPackCtx ctx;
    ctx.lane = lane;
    ctx.a = lane & 3;
    ctx.off1 = (lane ^ 1) << 2;
    ctx.off2 = (lane ^ 2) << 2;
    ctx.off3 = (lane ^ 3) << 2;
    return ctx;
}

__device__ __forceinline__ QuadPackCtx make_quad_pack_ctx() {
    return make_quad_pack_ctx(lane_id());
}

template <typename T>
__device__ __forceinline__ void pack_interleaved4_quad(
    const QuadPackCtx& ctx, T input[4], T output[4]) {
    const int a = ctx.a;
    T r0 = input[0];
    T r1 = input[1];
    T r2 = input[2];
    T r3 = input[3];

    fragment::pack_xor_permute4(a, r0, r1, r2, r3);
    r1 = bpermute(r1, ctx.off1, 1);
    r2 = bpermute(r2, ctx.off2, 2);
    r3 = bpermute(r3, ctx.off3, 3);
    fragment::pack_xor_permute4(a, r0, r1, r2, r3);

    output[0] = r0;
    output[1] = r1;
    output[2] = r2;
    output[3] = r3;
}

__device__ __forceinline__ int block_transpose_src_lane(int lane) {
    const int elem_row = lane & 3;
    const int block_col = (lane >> 2) & 3;
    const int block_row = lane >> 4;
    return elem_row + 4 * block_row + 16 * block_col;
}

__device__ __forceinline__ CFragF32 c_to_a_f32(
    const PackCtx& ctx, CFragF32 c) {
    return pack_c_f32(ctx, c);
}

__device__ __forceinline__ CFragF32 c_to_a_f32(CFragF32 c) {
    return c_to_a_f32(make_pack_ctx(), c);
}

__device__ __forceinline__ CFragF32 a_to_b_f32(
    const QuadPackCtx& ctx, CFragF32 a) {
    float tmp[4];
    pack_interleaved4_quad(ctx, a.v, tmp);

    const int source_byte_offset = block_transpose_src_lane(ctx.lane) << 2;
    CFragF32 b;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b.v[i] = bpermute(tmp[i], source_byte_offset, 0);
    }
    return b;
}

__device__ __forceinline__ CFragF32 a_to_b_f32(CFragF32 a) {
    return a_to_b_f32(make_quad_pack_ctx(), a);
}

// gfx936 FP16 MMAC always returns FP32 C.  Convert that result exactly once
// while repacking C -> A, then derive B from the packed FP16 A fragment.
__device__ __forceinline__ F16Frag c_f32_to_a_f16(
    const PackCtx& ctx, CFragF32 c) {
    const Packed2i words = pack_c_f32_to_half2_words_fused(ctx, c);
    return lightop::glm_xt_kda_detail::arch::bit_cast<F16Frag>(words);
}

__device__ __forceinline__ F16Frag c_f32_to_a_f16(CFragF32 c) {
    return c_f32_to_a_f16(make_pack_ctx(), c);
}

template <int Ctrl>
__device__ __forceinline__ uint32_t dpp_quad_move(uint32_t value) {
    return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
        0, static_cast<int32_t>(value), Ctrl,
        0xF, 0xF, false));
}

__device__ __forceinline__ F16Frag c_to_a_f16(
    const PackCtx& ctx, F16Frag c) {
    const Packed2i input = lightop::glm_xt_kda_detail::arch::bit_cast<Packed2i>(c);
    const Packed2i output = fragment::pack_pair_words_c_to_a(
        ctx, static_cast<uint32_t>(input.x),
        static_cast<uint32_t>(input.y));
    return lightop::glm_xt_kda_detail::arch::bit_cast<F16Frag>(output);
}

__device__ __forceinline__ F16Frag c_to_a_f16(F16Frag c) {
    return c_to_a_f16(make_pack_ctx(), c);
}

__device__ __forceinline__ F16Frag a_to_b_f16(
    const QuadPackCtx& ctx, F16Frag a) {
    const Packed2i input = lightop::glm_xt_kda_detail::arch::bit_cast<Packed2i>(a);
    const uint32_t word01 = static_cast<uint32_t>(input.x);
    const uint32_t word23 = static_cast<uint32_t>(input.y);

    // Transpose each packed half2 pair within its four-lane quad using VALU
    // DPP, then perform only the final arbitrary-lane block transpose on DS.
    const uint32_t peer01 = dpp_quad_move<0xB1>(word01);
    const uint32_t peer23 = dpp_quad_move<0xB1>(word23);
    const uint32_t selector =
        (ctx.a & 1) != 0
            ? UINT32_C(0x03020706)
            : UINT32_C(0x05040100);
    const uint32_t transposed01 =
        fragment::pack_byte_perm(peer01, word01, selector);
    const uint32_t transposed23 =
        fragment::pack_byte_perm(peer23, word23, selector);

    const bool bit1 = (ctx.a & 2) != 0;
    const uint32_t cross = dpp_quad_move<0x4E>(
        bit1 ? transposed01 : transposed23);
    const uint32_t quad01 = bit1 ? cross : transposed01;
    const uint32_t quad23 = bit1 ? transposed23 : cross;
    const int source_byte_offset = block_transpose_src_lane(ctx.lane) << 2;
    const Packed2i output = {
        static_cast<int>(fragment::pack_bpermute(
            quad01, source_byte_offset, 0)),
        static_cast<int>(fragment::pack_bpermute(
            quad23, source_byte_offset, 0)),
    };
    return lightop::glm_xt_kda_detail::arch::bit_cast<F16Frag>(output);
}

__device__ __forceinline__ F16Frag a_to_b_f16(F16Frag a) {
    return a_to_b_f16(make_quad_pack_ctx(), a);
}

}  // namespace fragment_ab
}  // namespace memory
}  // namespace gfx936
