// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/arch/mmac.cuh
// Original SHA256: d2f4333d26856c4adec94425f12cc54e91de7a00a13e0742c1f95f3fec66338d
#pragma once

#include "../types.h"

#include <hip/hip_runtime.h>

#include <type_traits>

namespace lightop::glm_xt_kda_detail {
namespace arch {

using Fp16x4 = __fp16 __attribute__((ext_vector_type(4)));
using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float32x2 = float __attribute__((ext_vector_type(2)));
using Float32x4 = float __attribute__((ext_vector_type(4)));

template <typename To, typename From>
__device__ __forceinline__ To bit_cast(const From& input) {
    static_assert(sizeof(To) == sizeof(From));
    To output;
    __builtin_memcpy(&output, &input, sizeof(output));
    return output;
}

// Scalar project types select the instruction. Compiler-native vectors and
// their packed bit representations are confined to this builtin boundary.
template <typename Element, bool Lit, bool Lts, typename Operand>
__device__ __forceinline__ void mmac_f32_16x16x16(
    const Operand& a, const Operand& b, Float32x4& accumulator) {
    static_assert(std::is_same_v<Element, bf16_t> ||
                  std::is_same_v<Element, fp16_t>);
    static_assert(sizeof(Operand) == sizeof(Fp16x4));

#if defined(__gfx938__)
    if constexpr (std::is_same_v<Element, bf16_t>) {
        accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
            bit_cast<Bf16x4>(a), bit_cast<Bf16x4>(b), accumulator, Lit, Lts);
    } else {
        accumulator = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(
            bit_cast<Fp16x4>(a), bit_cast<Fp16x4>(b), accumulator, Lit, Lts);
    }
#elif defined(__gfx936__)
    static_assert(!Lit && !Lts,
                  "gfx936 MMAC requires normal, non-transposed C/D layout");
    if constexpr (std::is_same_v<Element, bf16_t>) {
        accumulator = __builtin_amdgcn_mmac_f32_16x16x16bf16(
            bit_cast<Bf16x4>(a), bit_cast<Bf16x4>(b), accumulator);
    } else {
        accumulator = __builtin_hcu_mmac_f32_16x16x16_f16(
            bit_cast<Fp16x4>(a), bit_cast<Fp16x4>(b), accumulator);
    }
#elif defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    static_assert(sizeof(Element) == 0,
                  "MMAC helpers require a gfx936/gfx938 device target");
#else
    (void)a;
    (void)b;
    (void)accumulator;
#endif
}

// FP32 operands (full FP32 products, not TF32) with an FP32 accumulator in the
// normal C/D layout on both targets. A and B slot (lane, e) carry
// K = lane / 16 + 4 * e, so elements 0/1 (or 2/3) of a normal C fragment are
// directly an operand for the corresponding eight K columns.
__device__ __forceinline__ void mmac_f32_16x16x8_f32(
    const Float32x2& a, const Float32x2& b, Float32x4& accumulator) {
#if defined(__gfx936__) || defined(__gfx938__)
    accumulator = __builtin_hcu_mmac_f32_16x16x8f32(a, b, accumulator);
#elif defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#error "MMAC helpers require a gfx936/gfx938 device target"
#else
    (void)a;
    (void)b;
    (void)accumulator;
#endif
}

}  // namespace arch
}  // namespace gfx936
