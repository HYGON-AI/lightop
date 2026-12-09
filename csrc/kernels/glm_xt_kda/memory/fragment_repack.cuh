// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/memory/fragment_repack.cuh
// Original SHA256: 7d2fff08235f8df4ffa927f12ba408c2c5e414e9d2f0149ade047221729eb2b9
// SPDX-License-Identifier: MIT
// Copyright (c) FlashKDA contributors.
//
// C-fragment repack for one 16x16 MMAC tile on wave64.
//
// C is interleaved in N:
//   m = lane % 16
//   n = (lane / 16) + elem * 4
//
// pack_interleaved4 transposes the 4x4 block distributed over lanes
// {lane, lane+16, lane+32, lane+48}. The result is suitable for a following
// MMAC operand or a coalesced vector store.
#pragma once

#include "../numeric_conversion.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace lightop::glm_xt_kda_detail {
namespace memory {
namespace fragment {

inline constexpr int kWaveSize = 64;

struct CFragF32 {
    float v[4];
};

struct Packed2i {
    int x;
    int y;
};

__device__ __forceinline__ int lane_id() {
    return static_cast<int>(
        __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)));
}

__device__ __forceinline__ int subgroup_a(int lane) {
    return (lane >> 4) & 3;
}

struct PackCtx {
    int lane;
    int a;
    int off16;
    int off32;
    int off48;
};

__device__ __forceinline__ PackCtx make_pack_ctx(int lane) {
    PackCtx ctx;
    ctx.lane = lane;
    ctx.a = subgroup_a(lane);
    ctx.off16 = (lane ^ 16) << 2;
    ctx.off32 = (lane ^ 32) << 2;
    ctx.off48 = (lane ^ 48) << 2;
    return ctx;
}

__device__ __forceinline__ PackCtx make_pack_ctx() {
    return make_pack_ctx(lane_id());
}

template <typename T>
__device__ __forceinline__ T bpermute(T v, int byte_offset, int xor_mask) {
    if constexpr (sizeof(T) == 4) {
        int bits;
        __builtin_memcpy(&bits, &v, 4);
        bits = __builtin_amdgcn_ds_bpermute(byte_offset, bits);
        T out;
        __builtin_memcpy(&out, &bits, 4);
        return out;
    } else {
        (void)byte_offset;
        return __shfl_xor(v, xor_mask);
    }
}

template <typename T>
__device__ __forceinline__ T pack_bpermute(
    T v, int byte_offset, int xor_mask) {
    return bpermute(v, byte_offset, xor_mask);
}

template <typename T>
__device__ __forceinline__ void pack_conditional_swap(
    bool condition, T& x, T& y) {
    const T old_x = x;
    const T old_y = y;
    x = condition ? old_y : old_x;
    y = condition ? old_x : old_y;
}

// Apply r[k] <- r[k xor idx] with two predicates shared by all four outputs.
// This is self-inverse, so the same network prepares the route inputs and
// restores the routed values to physical output order.
template <typename T>
__device__ __forceinline__ void pack_xor_permute4(
    int idx, T& r0, T& r1, T& r2, T& r3) {
    const bool bit0 = (idx & 1) != 0;
    pack_conditional_swap(bit0, r0, r1);
    pack_conditional_swap(bit0, r2, r3);

    const bool bit1 = (idx & 2) != 0;
    pack_conditional_swap(bit1, r0, r2);
    pack_conditional_swap(bit1, r1, r3);
}

template <typename T>
__device__ __forceinline__ T pack_xor16(T v, int byte_offset) {
#if defined(__gfx936__) || defined(__gfx938__)
    if constexpr (sizeof(T) == 4) {
        int bits;
        __builtin_memcpy(&bits, &v, sizeof(bits));
        bits = __builtin_amdgcn_ds_swizzle(bits, 0x401F);
        T output;
        __builtin_memcpy(&output, &bits, sizeof(output));
        return output;
    } else {
        (void)byte_offset;
        return __shfl_xor(v, 16);
    }
#else
    return pack_bpermute(v, byte_offset, 16);
#endif
}

__device__ __forceinline__ uint32_t pack_byte_perm(
    uint32_t src1, uint32_t src0, uint32_t selector) {
    return static_cast<uint32_t>(__builtin_amdgcn_perm(
        static_cast<int32_t>(src1), static_cast<int32_t>(src0),
        static_cast<int32_t>(selector)));
}

// Pack two already-converted 16-bit values into one word, then perform the
// C->A lane exchange at word granularity.  The pair representation retains
// both bit0 candidates in each word, so only bit1 needs a pre-route swap and
// one shared bit0 selector is needed after the DS routes.
__device__ __forceinline__ Packed2i pack_pair_words_c_to_a(
    const PackCtx& ctx, uint32_t pair01, uint32_t pair23) {
    const bool bit1 = (ctx.a & 2) != 0;
    const uint32_t route01 = bit1 ? pair23 : pair01;
    const uint32_t route23 = bit1 ? pair01 : pair23;

    const uint32_t r0 = route01;
    const uint32_t r1 = pack_xor16(route01, ctx.off16);
    const uint32_t r2 = pack_bpermute(route23, ctx.off32, 32);
    const uint32_t r3 = pack_bpermute(route23, ctx.off48, 48);

    const bool bit0 = (ctx.a & 1) != 0;
    const uint32_t selector =
        bit0 ? UINT32_C(0x03020706) : UINT32_C(0x05040100);
    uint32_t word01 = pack_byte_perm(r1, r0, selector);
    uint32_t word23 = pack_byte_perm(r3, r2, selector);
    pack_conditional_swap(bit1, word01, word23);

    return Packed2i{
        static_cast<int>(word01), static_cast<int>(word23)};
}

template <typename T>
__device__ __forceinline__ void pack_interleaved4(
    const PackCtx& ctx, T input[4], T output[4]) {
    const int a = ctx.a;
    T r0 = input[0];
    T r1 = input[1];
    T r2 = input[2];
    T r3 = input[3];

    pack_xor_permute4(a, r0, r1, r2, r3);
    r1 = pack_xor16(r1, ctx.off16);
    r2 = pack_bpermute(r2, ctx.off32, 32);
    r3 = pack_bpermute(r3, ctx.off48, 48);
    pack_xor_permute4(a, r0, r1, r2, r3);

    output[0] = r0;
    output[1] = r1;
    output[2] = r2;
    output[3] = r3;
}

template <typename T>
__device__ __forceinline__ void pack_interleaved4(T input[4], T output[4]) {
    pack_interleaved4(make_pack_ctx(), input, output);
}

__device__ __forceinline__ CFragF32 pack_c_f32(
    const PackCtx& ctx, CFragF32 input) {
    CFragF32 output;
    pack_interleaved4(ctx, input.v, output.v);
    return output;
}

__device__ __forceinline__ CFragF32 pack_c_f32(CFragF32 input) {
    return pack_c_f32(make_pack_ctx(), input);
}

__device__ __forceinline__ uint32_t pack_f32x2_to_half2_word(
    float lo, float hi) {
    return numeric::NumericArrayConverter<fp16_t, float, 2, numeric::Rne>::pack(lo, hi);
}

// Fused FP32 -> FP16 C->A path.  Conversion happens before the lane route,
// so the route carries two half values per 32-bit word instead of four FP32
// registers.  The conversion primitive intentionally matches the existing
// c_f32_to_a_f16() path: __float22half2_rn.
__device__ __forceinline__ Packed2i pack_c_f32_to_half2_words_fused(
    const PackCtx& ctx, CFragF32 input) {
    const uint32_t pair01 =
        pack_f32x2_to_half2_word(input.v[0], input.v[1]);
    const uint32_t pair23 =
        pack_f32x2_to_half2_word(input.v[2], input.v[3]);
    return pack_pair_words_c_to_a(ctx, pair01, pair23);
}

__device__ __forceinline__ Packed2i pack_c_f32_to_half2_words_fused(
    CFragF32 input) {
    return pack_c_f32_to_half2_words_fused(make_pack_ctx(), input);
}

// Fused FP32 -> BF16 C->A path.  Conversion mode is supplied by the caller
// from FLASH_KDA_BF16_CVT_MODE.  Scalar and packed paths share bf16_conversion.
template <int ConversionMode>
__device__ __forceinline__ Packed2i pack_c_f32_to_bf16x2_words_mode(
    const PackCtx& ctx, CFragF32 input) {
    const uint32_t pair01 =
        numeric::NumericArrayConverter<bf16_t, float, 2,
            numeric::Bf16Mode<ConversionMode>>::pack(input.v[0], input.v[1]);
    const uint32_t pair23 =
        numeric::NumericArrayConverter<bf16_t, float, 2,
            numeric::Bf16Mode<ConversionMode>>::pack(input.v[2], input.v[3]);
    return pack_pair_words_c_to_a(ctx, pair01, pair23);
}

template <int ConversionMode>
__device__ __forceinline__ Packed2i pack_c_f32_to_bf16x2_words_mode(
    CFragF32 input) {
    return pack_c_f32_to_bf16x2_words_mode<ConversionMode>(
        make_pack_ctx(), input);
}

__host__ __device__ inline constexpr int c_n_interleaved(
    int lane, int vgpr_id) {
    return (lane / 16) + vgpr_id * 4;
}

__host__ __device__ inline constexpr int c_n_packed(int lane, int elem) {
    return 4 * (lane / 16) + elem;
}

__host__ __device__ inline constexpr int c_m(int lane) {
    return lane % 16;
}

}  // namespace fragment
}  // namespace memory
}  // namespace gfx936
