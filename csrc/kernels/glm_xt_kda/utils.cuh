// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/utils.cuh
// Original SHA256: b2d41e08af55089b6a9506d90d88edcece833a31b28041be285e4c95719ab2cc
#pragma once

#include "arch/mmac.cuh"
#include "arch/traits.cuh"
#include "workspace.h"
#include "numeric_conversion.cuh"
#include "memory/fragment_repack.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace lightop::glm_xt_kda_detail {

using floatx2 = float __attribute__((ext_vector_type(2)));
using floatx4 = float __attribute__((ext_vector_type(4)));
using halfx4 = arch::Fp16x4;
using uint32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using uint32x4_t = uint32_t __attribute__((ext_vector_type(4)));

inline constexpr int kWaveSize = 64;
inline constexpr float kLog2E = 0x1.715476p+0f;
inline constexpr float kNegLog2E = -0x1.715476p+0f;

template <int D, int Chunk = 16>
struct FwdTraits {
    static constexpr int kDim = D;
    static constexpr int kChunk = Chunk;
    static constexpr int kThreads = 256;
    static constexpr int kTileElements = D * Chunk;
    static constexpr int kSmallMatrixElements = Chunk * Chunk;
};

__device__ __forceinline__ floatx4 zero4() {
    return {0.0f, 0.0f, 0.0f, 0.0f};
}

// Elementwise add over a 4-wide fragment via two v_pk_add_f32.  The halves of
// a floatx4 are already aligned VGPR pairs, so the shuffles are free and the
// per-element association order is identical to the scalar form.
__device__ __forceinline__ floatx4 pk_add4(
    const floatx4& a, const floatx4& b) {
    const floatx2 sum_lo = __builtin_hcu_pk_add_f32(
        __builtin_shufflevector(a, a, 0, 1),
        __builtin_shufflevector(b, b, 0, 1));
    const floatx2 sum_hi = __builtin_hcu_pk_add_f32(
        __builtin_shufflevector(a, a, 2, 3),
        __builtin_shufflevector(b, b, 2, 3));
    return __builtin_shufflevector(sum_lo, sum_hi, 0, 1, 2, 3);
}

__device__ __forceinline__ void schedule_barrier() {
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_lds() {
    schedule_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    schedule_barrier();
}

__device__ __forceinline__ void block_barrier() {
    wait_lds();
    asm volatile("s_barrier" ::: "memory");
}

__device__ __forceinline__ void async_mark() {
    __builtin_amdgcn_asyncmark();
}

template <unsigned short PendingMarks>
__device__ __forceinline__ void wait_async_mark() {
    static_assert(PendingMarks <= 15, "invalid async mark depth");
    __builtin_amdgcn_wait_asyncmark(PendingMarks);
}

__device__ __forceinline__ float exp2_f32(float x) {
    return __builtin_amdgcn_exp2f(x);
}

// gfx936 has no native tanh instruction.  Map sigmoid to the native exp2
// sequence:
//   exp2(-log2(e) * x) -> 1 + exp(-x) -> reciprocal.
// Keep the surrounding arithmetic in C++ so aicc can schedule it without
// hand-written s_nop instructions.
__device__ __forceinline__ float sigmoid_exp2(float x) {
    const float exp_neg_x = exp2_f32(kNegLog2E * x);
    return 1.0f / (1.0f + exp_neg_x);
}

__device__ __forceinline__ uint16_t bf16_bits(bf16_t x) {
    return arch::bit_cast<uint16_t>(x);
}

__device__ __forceinline__ bf16_t bf16_from_bits(uint16_t bits) {
    return arch::bit_cast<bf16_t>(bits);
}

__device__ __forceinline__ bf16_t float_to_bf16(float value) {
    return numeric::NumericConverter<bf16_t, float>::convert(value);
}

template <typename T>
struct Packed16x4 {
    static_assert(std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>);
    uint32_t lo;
    uint32_t hi;
};
using PackedBf16x4 = Packed16x4<bf16_t>;
using PackedFp16x4 = Packed16x4<fp16_t>;

template <typename T>
__device__ __forceinline__ uint16_t element_bits(T value) {
    static_assert(sizeof(T) == sizeof(uint16_t));
    return arch::bit_cast<uint16_t>(value);
}

template <typename T>
__device__ __forceinline__ T element_from_bits(uint16_t bits) {
    static_assert(sizeof(T) == sizeof(uint16_t));
    return arch::bit_cast<T>(bits);
}

template <typename T>
__device__ __forceinline__ float element_to_float(T value) {
    return numeric::NumericConverter<float, T>::convert(value);
}

template <typename T>
__device__ __forceinline__ T float_to_element(float value) {
    return numeric::NumericConverter<T, float>::convert(value);
}

template <typename T>
__device__ __forceinline__ uint32_t pack_compute_pair(float lo, float hi) {
    return numeric::NumericArrayConverter<T, float, 2>::pack(lo, hi);
}

template <typename T>
__device__ __forceinline__ memory::fragment::Packed2i pack_c_to_compute_words(
    const memory::fragment::PackCtx& ctx,
    const memory::fragment::CFragF32& c) {
    if constexpr (std::is_same_v<T, bf16_t>) {
        return memory::fragment::pack_c_f32_to_bf16x2_words_mode<
            FLASH_KDA_BF16_CVT_MODE>(ctx, c);
    } else {
        static_assert(std::is_same_v<T, fp16_t>);
        return memory::fragment::pack_c_f32_to_half2_words_fused(ctx, c);
    }
}

template <typename T>
__device__ __forceinline__ Packed16x4<T> pack_compute4(
    T b0, T b1, T b2, T b3) {
    return {
        static_cast<uint32_t>(element_bits(b0)) |
            (static_cast<uint32_t>(element_bits(b1)) << 16),
        static_cast<uint32_t>(element_bits(b2)) |
            (static_cast<uint32_t>(element_bits(b3)) << 16)};
}

// Matching 16-bit compute/state types share the same quantized recurrence.
// Mixed types keep an FP32 accumulator separate from the compute-type mirror.
template <typename DTypeCompute, typename DTypeSSM>
inline constexpr bool kUseFP32Accumulator =
    std::is_same_v<DTypeSSM, float> ||
    !std::is_same_v<DTypeCompute, DTypeSSM>;

__device__ __forceinline__ PackedBf16x4 pack_bf16x4(
    bf16_t b0, bf16_t b1, bf16_t b2, bf16_t b3) {
    return pack_compute4(b0, b1, b2, b3);
}

template <typename>
inline constexpr bool kAlwaysFalse = false;

enum class CDLayout {
    Normal,
    Interleaved4,
};

enum class Transpose {
    No,
    Yes,
};

// The layout chosen by the architecture-specialized main K1/K2 dataflow.
// Conversion/repack helpers take this value as an explicit template argument;
// they must not infer the input fragment layout from the target architecture.
inline constexpr CDLayout kMainCDLayout =
    arch::kUseMmacLit ? CDLayout::Interleaved4 : CDLayout::Normal;

template <
    CDLayout Layout = CDLayout::Normal,
    Transpose TransposeResult = Transpose::No,
    typename Operand>
__device__ __forceinline__ void mmac_f32_16x16x16(
    const Operand& a, const Operand& b, floatx4& accumulator) {
    static_assert(
        std::is_same_v<Operand, PackedBf16x4> ||
            std::is_same_v<Operand, PackedFp16x4> ||
            std::is_same_v<Operand, halfx4>,
        "unsupported gfx936 MMAC operand type");

    using Element = std::conditional_t<
        std::is_same_v<Operand, PackedBf16x4>, bf16_t, fp16_t>;
    arch::mmac_f32_16x16x16<
        Element, Layout == CDLayout::Interleaved4,
        TransposeResult == Transpose::Yes>(a, b, accumulator);
}

}  // namespace gfx936
