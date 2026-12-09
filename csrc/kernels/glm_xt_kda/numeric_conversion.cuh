// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/numeric_conversion.cuh
// Original SHA256: 86e640468e874da5538b971508458a581f1f9e895c640d33175a1ed2983184ef
#pragma once

#include "types.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

// ---- BF16 conversion primitives ---------------------------------------------

namespace lightop::glm_xt_kda_detail {
namespace memory {
namespace bf16_conversion {

using short2_t = short __attribute__((ext_vector_type(2)));

template <int ConversionMode>
__device__ __forceinline__ uint16_t float_to_bf16_bits(float value) {
    static_assert(
        ConversionMode >= 0 && ConversionMode <= 3,
        "invalid FP32 -> BF16 conversion mode");

#if defined(__gfx938__)
    const short converted =
        __builtin_hcu_cvt_bf16_f32(value, false, false);
    uint16_t output = 0;
    __builtin_memcpy(&output, &converted, sizeof(output));
    return output;
#else
    if constexpr (ConversionMode == 2) {
        uint32_t bits = 0;
        __builtin_memcpy(&bits, &value, sizeof(bits));
        const uint32_t tie = (bits >> 16) & UINT32_C(1);
        return static_cast<uint16_t>(
            (bits + UINT32_C(0x7fff) + tie) >> 16);
    } else if constexpr (ConversionMode == 3) {
        uint32_t bits = 0;
        __builtin_memcpy(&bits, &value, sizeof(bits));
        return static_cast<uint16_t>(
            (bits + UINT32_C(0x8000)) >> 16);
    } else {
        uint32_t bits = 0;
        __builtin_memcpy(&bits, &value, sizeof(bits));
        if constexpr (ConversionMode == 1) {
            bits += UINT32_C(0x800);
        }
        return static_cast<uint16_t>(bits >> 16);
    }
#endif
}

// All software modes finish by retaining the high 16 bits, so both halves can
// be extracted and packed by one v_perm_b32 instead of shifts plus a merge.
template <int ConversionMode>
__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2_word(
    float lo, float hi) {
#if defined(__gfx938__)
    const short2_t converted =
        __builtin_hcu_cvt_pk_bf16_f32(lo, hi, false);
    uint32_t output = 0;
    __builtin_memcpy(&output, &converted, sizeof(output));
    return output;
#else
    if constexpr (ConversionMode == 2) {
        uint32_t lo_bits = 0;
        uint32_t hi_bits = 0;
        __builtin_memcpy(&lo_bits, &lo, sizeof(lo_bits));
        __builtin_memcpy(&hi_bits, &hi, sizeof(hi_bits));
        lo_bits += UINT32_C(0x7fff) + ((lo_bits >> 16) & UINT32_C(1));
        hi_bits += UINT32_C(0x7fff) + ((hi_bits >> 16) & UINT32_C(1));
        return static_cast<uint32_t>(__builtin_amdgcn_perm(
            static_cast<int32_t>(hi_bits),
            static_cast<int32_t>(lo_bits),
            static_cast<int32_t>(UINT32_C(0x07060302))));
    } else if constexpr (ConversionMode == 3) {
        uint32_t lo_bits = 0;
        uint32_t hi_bits = 0;
        __builtin_memcpy(&lo_bits, &lo, sizeof(lo_bits));
        __builtin_memcpy(&hi_bits, &hi, sizeof(hi_bits));
        lo_bits += UINT32_C(0x8000);
        hi_bits += UINT32_C(0x8000);
        return static_cast<uint32_t>(__builtin_amdgcn_perm(
            static_cast<int32_t>(hi_bits),
            static_cast<int32_t>(lo_bits),
            static_cast<int32_t>(UINT32_C(0x07060302))));
    } else {
        uint32_t lo_bits = 0;
        uint32_t hi_bits = 0;
        __builtin_memcpy(&lo_bits, &lo, sizeof(lo_bits));
        __builtin_memcpy(&hi_bits, &hi, sizeof(hi_bits));
        if constexpr (ConversionMode == 1) {
            lo_bits += UINT32_C(0x800);
            hi_bits += UINT32_C(0x800);
        }
        return static_cast<uint32_t>(__builtin_amdgcn_perm(
            static_cast<int32_t>(hi_bits),
            static_cast<int32_t>(lo_bits),
            static_cast<int32_t>(UINT32_C(0x07060302))));
    }
#endif
}

}  // namespace bf16_conversion
}  // namespace memory
}  // namespace gfx936

// ---- FP16 conversion primitives ---------------------------------------------

namespace lightop::glm_xt_kda_detail {
namespace memory {
namespace fp16_conversion {

template <typename Half2>
__device__ __forceinline__ uint32_t pack_bits(Half2 value) {
    static_assert(sizeof(Half2) == sizeof(uint32_t));
    uint32_t bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    return bits;
}

__device__ __forceinline__ fp16_t float_to_fp16_rne(float value) {
    return __float2half_rn(value);
}

__device__ __forceinline__ uint32_t pack_f32x2_to_fp16x2_word(float lo, float hi) {
    return pack_bits(__float22half2_rn(make_float2(lo, hi)));
}

// A random word serves one pair: bits [12:0] for the low value and [28:16]
// for the high value. Random words are supplied by the caller.
inline constexpr uint32_t kMinNormal = 0x38800000u;  // 2^-14

__device__ __forceinline__ uint32_t magnitude_bits(float x) {
    return __float_as_uint(x) & 0x7fffffffu;
}

// Carry of (13-bit field of |x| on the FP16 grid) + r13. Normal values use the
// low 13 mantissa bits; smaller values shift the significand (hidden bit
// included) to the fixed 2^-24 grid, and |x| < 2^-37 leaves a zero field.
__device__ __forceinline__ uint32_t carry13(float x, uint32_t r13) {
    const uint32_t a = magnitude_bits(x);
    const int shift = min(max(113 - static_cast<int>(a >> 23), 0), 24);
    const uint32_t significand = (a & 0x7fffffu) | 0x800000u;
    return (__builtin_amdgcn_ubfe(significand, shift, 13) + r13) >> 13;
}

// FlashInfer cvt_rs_f16_sw as fixed by FlashInfer PR #6114: subnormals round
// on the fixed 2^-24 grid, finite |x| >= 2^16 becomes Inf, and Inf/NaN are
// classified on the input (NaN -> 0x7e00 with its sign). Specials are first
// mapped to Inf or a canonical NaN, whose carry field is zero; packed RTZ then
// gives the truncated half and carry13 the stochastic increment. Before the
// carry every finite half is at most 0x7bff, so no carry crosses halves.
__device__ __forceinline__ uint32_t sw_subnormal_clamp(float x) {
    const uint32_t a = magnitude_bits(x);
    const uint32_t t = a >= 0x47800000u ? 0x7f800000u : a;
    return a > 0x7f800000u ? 0x7fc00000u : t;
}

__device__ __forceinline__ uint32_t pair_sw_subnormal(float x0, float x1, uint32_t word) {
    const uint32_t t0 = sw_subnormal_clamp(x0), t1 = sw_subnormal_clamp(x1);
    const uint32_t base = pack_bits(__builtin_amdgcn_cvt_pkrtz(
        __uint_as_float(t0 | (__float_as_uint(x0) & 0x80000000u)),
        __uint_as_float(t1 | (__float_as_uint(x1) & 0x80000000u))));
    return base + (carry13(__uint_as_float(t0), word & 0x1fffu) |
                   (carry13(__uint_as_float(t1), (word >> 16) & 0x1fffu) << 16));
}

// FlashInfer cvt_rs_f16_sw: classify z = |x| bits + r13, then map to an FP32
// value whose packed RTZ is the exact FP16 result. Inf/NaN are classified on
// the input as in FlashInfer PR #6114, so noise cannot turn Inf or FLT_MAX into
// NaN, nor carry a NaN payload into bit 31. Values below 2^-14 still flush.
__device__ __forceinline__ float sw_perturb(float x, uint32_t r13) {
    const uint32_t a = magnitude_bits(x);
    const uint32_t z = a + r13;
    uint32_t t = z >= 0x47800000u ? 0x7f800000u : z;
    t = a > 0x7f800000u ? 0x7fc00000u : t;
    t = z < kMinNormal ? 0u : t;
    return __uint_as_float(t | (__float_as_uint(x) & 0x80000000u));
}

__device__ __forceinline__ uint32_t pair_sw(float x0, float x1, uint32_t word) {
    return pack_bits(__builtin_amdgcn_cvt_pkrtz(
        sw_perturb(x0, word & 0x1fffu), sw_perturb(x1, (word >> 16) & 0x1fffu)));
}

template <int N, typename Policy>
__device__ __forceinline__ void convert_sr(
    const float (&x)[N], const uint32_t* words, uint32_t (&out)[N / 2]) {
    static_assert(N > 0 && N % 2 == 0, "FP16 SR requires a positive even element count");
    static_assert(std::is_same_v<Policy, numeric::FlashInferSw> ||
                  std::is_same_v<Policy, numeric::FlashInferSwSubnormal>,
                  "unsupported FP16 stochastic conversion policy");
    if constexpr (std::is_same_v<Policy, numeric::FlashInferSw>) {
#pragma unroll
        for (int i = 0; i < N / 2; ++i) out[i] = pair_sw(x[2 * i], x[2 * i + 1], words[i]);
    } else {
#pragma unroll
        for (int i = 0; i < N / 2; ++i) out[i] = pair_sw_subnormal(x[2 * i], x[2 * i + 1], words[i]);
    }
}

}  // namespace fp16_conversion
}  // namespace memory
}  // namespace gfx936

// ---- Numeric conversion interfaces ------------------------------------------

namespace lightop::glm_xt_kda_detail {
namespace numeric {

namespace detail {
template <typename...>
inline constexpr bool kUnsupported = false;

template <typename T>
__device__ __forceinline__ T from_bits(uint16_t bits) {
    static_assert(sizeof(T) == sizeof(bits));
    T value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}
}  // namespace detail

template <typename T, typename S>
using DefaultPolicy = std::conditional_t<
    std::is_same_v<T, bf16_t> && std::is_same_v<S, float>,
    Bf16Mode<FLASH_KDA_BF16_CVT_MODE>, Rne>;

// Unsupported combinations fail instead of silently ignoring the policy in
// a generic static_cast. These converters do not own layout or RNG state.
template <typename T, typename S, typename Policy = DefaultPolicy<T, S>>
struct NumericConverter {
    static_assert(detail::kUnsupported<T, S, Policy>, "unsupported numeric conversion");
};

template <typename T>
struct NumericConverter<T, T, Rne> {
    __device__ __forceinline__ static T convert(T value) { return value; }
};

template <>
struct NumericConverter<float, fp16_t, Rne> {
    __device__ __forceinline__ static float convert(fp16_t value) { return __half2float(value); }
};

template <>
struct NumericConverter<float, bf16_t, Rne> {
    __device__ __forceinline__ static float convert(bf16_t value) { return static_cast<float>(value); }
};

template <>
struct NumericConverter<fp16_t, float, Rne> {
    __device__ __forceinline__ static fp16_t convert(float value) {
        return memory::fp16_conversion::float_to_fp16_rne(value);
    }
};

template <int Mode>
struct NumericConverter<bf16_t, float, Bf16Mode<Mode>> {
    static_assert(Mode >= 0 && Mode <= 3, "invalid BF16 conversion mode");
    __device__ __forceinline__ static bf16_t convert(float value) {
        return detail::from_bits<bf16_t>(
            memory::bf16_conversion::float_to_bf16_bits<Mode>(value));
    }
};

namespace detail {
template <typename T, typename Policy>
struct FloatPairConverter;

template <>
struct FloatPairConverter<fp16_t, Rne> {
    __device__ __forceinline__ static uint32_t pack(float lo, float hi) {
        return memory::fp16_conversion::pack_f32x2_to_fp16x2_word(lo, hi);
    }
};

template <int Mode>
struct FloatPairConverter<bf16_t, Bf16Mode<Mode>> {
    __device__ __forceinline__ static uint32_t pack(float lo, float hi) {
        return memory::bf16_conversion::pack_f32x2_to_bf16x2_word<Mode>(lo, hi);
    }
};

template <typename T, int N, typename Policy>
struct FloatArrayConverter {
    static_assert(N > 0, "numeric array conversion requires a positive element count");

    __device__ __forceinline__ static void convert(const float (&src)[N], T (&dst)[N]) {
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const uint32_t word = FloatPairConverter<T, Policy>::pack(src[2 * i], src[2 * i + 1]);
            dst[2 * i] = from_bits<T>(static_cast<uint16_t>(word));
            dst[2 * i + 1] = from_bits<T>(static_cast<uint16_t>(word >> 16));
        }
        if constexpr (N % 2 != 0) dst[N - 1] = NumericConverter<T, float, Policy>::convert(src[N - 1]);
    }

    __device__ __forceinline__ static void pack(const float (&src)[N], uint32_t (&words)[(N + 1) / 2]) {
        static_assert(N % 2 == 0, "packed conversion requires an even element count");
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            words[i] = FloatPairConverter<T, Policy>::pack(src[2 * i], src[2 * i + 1]);
        }
    }

    __device__ __forceinline__ static uint32_t pack(float lo, float hi) {
        static_assert(N == 2, "scalar pair packing requires N = 2");
        return FloatPairConverter<T, Policy>::pack(lo, hi);
    }
};
}  // namespace detail

template <typename T, typename S, int N, typename Policy = DefaultPolicy<T, S>>
struct NumericArrayConverter {
    static_assert(detail::kUnsupported<T, S, Policy>, "unsupported numeric array conversion");
};

template <int N>
struct NumericArrayConverter<fp16_t, float, N, Rne>
    : detail::FloatArrayConverter<fp16_t, N, Rne> {};

template <int N, int Mode>
struct NumericArrayConverter<bf16_t, float, N, Bf16Mode<Mode>>
    : detail::FloatArrayConverter<bf16_t, N, Bf16Mode<Mode>> {
    static_assert(Mode >= 0 && Mode <= 3, "invalid BF16 conversion mode");
};

template <typename T, typename S, int N, typename Policy = DefaultSrPolicy>
struct StochasticArrayConverter {
    static_assert(detail::kUnsupported<T, S, Policy>, "unsupported stochastic array conversion");
};

template <int N, typename Policy>
struct StochasticArrayConverter<fp16_t, float, N, Policy> {
    static_assert(N > 0 && N % 2 == 0, "FP16 SR requires a positive even element count");
    static_assert(std::is_same_v<Policy, FlashInferSw> || std::is_same_v<Policy, FlashInferSwSubnormal>,
                  "unsupported FP16 stochastic conversion policy");

    __device__ __forceinline__ static void convert(
        const float (&src)[N], const uint32_t* words, uint32_t (&out)[N / 2]) {
        memory::fp16_conversion::convert_sr<N, Policy>(src, words, out);
    }
};

}  // namespace numeric
}  // namespace gfx936

// ---- State writeback random words --------------------------------------------
// Random generation stays explicit: the converters above consume caller-owned
// words and do not advance a generator or choose state addresses.

namespace lightop::glm_xt_kda_detail {
namespace sr {

// ---- RNG layout v1 ----------------------------------------------------------
//
// key = seed64, counter low64 = PyTorch offset / 4 (32-bit words), counter
// high64 = group | domain << 61 | 1 << 63. The top bit keeps the subsequences
// apart from PyTorch kernels that use small thread indices as subsequence.
enum Domain : uint64_t { kSnapshot = 1, kFinal = 2 };

__host__ __device__ constexpr uint64_t subsequence(Domain domain, uint64_t group) {
    return group | (static_cast<uint64_t>(domain) << kGroupBits) | (uint64_t{1} << 63);
}

struct Key {
    uint32_t k0, k1;  // seed
    uint32_t c0, c1;  // counter low64
};

__device__ __forceinline__ Key unpack(const SrRngArgs& args) {
    uint64_t seed = args.seed, offset = args.offset;
    if (args.captured) {
        seed = static_cast<uint64_t>(*args.seed_ptr);
        offset = static_cast<uint64_t>(*args.offset_ptr) + args.offset_intragraph;
    }
    const uint64_t counter = offset / 4;
    return {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
            static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32)};
}

struct Block {
    uint32_t w[4];
};

template <int Rounds = 10>
__device__ __forceinline__ Block philox(const Key& key, uint64_t high) {
    static_assert(Rounds == 7 || Rounds == 10, "Philox4x32-7 or -10");
    constexpr uint32_t kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;
    uint32_t c0 = key.c0, c1 = key.c1;
    uint32_t c2 = static_cast<uint32_t>(high), c3 = static_cast<uint32_t>(high >> 32);
    uint32_t k0 = key.k0, k1 = key.k1;
    // The key schedule and the uniform first-round product are loop
    // invariant; hoisted out of the K2 chunk loop they would keep ~24 SGPRs
    // live for the whole kernel. Recompute them per block (SALU only).
    asm volatile("" : "+s"(k0), "+s"(k1), "+s"(c0), "+s"(c1));
#pragma unroll
    for (int round = 0; round < Rounds; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
        const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
        const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        c1 = static_cast<uint32_t>(p1);
        c3 = static_cast<uint32_t>(p0);
        c0 = n0;
        c2 = n2;
        k0 += kW0;
        k1 += kW1;
    }
    return {{c0, c1, c2, c3}};
}

// The same key schedule precomputed once per kernel and pinned in VGPRs: the
// values are wave-uniform, but in SGPRs the SALU schedule and readfirstlane
// would be paid per block. Meant for kernels with VGPR headroom that issue one
// wave per SIMD (gfx936 BV16), where SALU issue slots are not free. Round 0
// folds the uniform counter low64: c1 ^ k0, hi(M0 * c0) ^ k1 and lo(M0 * c0).
template <int Rounds = 10>
struct RoundKeys {
    uint32_t c1_k0, p0_hi_k1, p0_lo;
    uint32_t k0[Rounds], k1[Rounds];  // index 0 is folded above
};

template <int Rounds = 10>
__device__ __forceinline__ RoundKeys<Rounds> make_round_keys(const Key& key) {
    static_assert(Rounds == 7 || Rounds == 10, "Philox4x32-7 or -10");
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;
    RoundKeys<Rounds> rk;
    const uint64_t p0 = static_cast<uint64_t>(kM0) * key.c0;
    rk.c1_k0 = key.c1 ^ key.k0;
    rk.p0_hi_k1 = static_cast<uint32_t>(p0 >> 32) ^ key.k1;
    rk.p0_lo = static_cast<uint32_t>(p0);
    asm volatile("" : "+v"(rk.c1_k0), "+v"(rk.p0_hi_k1), "+v"(rk.p0_lo));
    rk.k0[0] = rk.k1[0] = 0u;
#pragma unroll
    for (int round = 1; round < Rounds; ++round) {
        rk.k0[round] = key.k0 + static_cast<uint32_t>(round) * kW0;
        rk.k1[round] = key.k1 + static_cast<uint32_t>(round) * kW1;
        asm volatile("" : "+v"(rk.k0[round]), "+v"(rk.k1[round]));
    }
    return rk;
}

// Bit-identical to philox(key, high) for rk = make_round_keys(key).
template <int Rounds = 10>
__device__ __forceinline__ Block philox(const RoundKeys<Rounds>& rk, uint64_t high) {
    constexpr uint32_t kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u;
    uint32_t c2 = static_cast<uint32_t>(high), c3 = static_cast<uint32_t>(high >> 32);
    const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
    uint32_t c0 = static_cast<uint32_t>(p1 >> 32) ^ rk.c1_k0;
    uint32_t c1 = static_cast<uint32_t>(p1);
    c2 = rk.p0_hi_k1 ^ c3;
    c3 = rk.p0_lo;
#pragma unroll
    for (int round = 1; round < Rounds; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
        const uint64_t q1 = static_cast<uint64_t>(kM1) * c2;
        const uint32_t n0 = static_cast<uint32_t>(q1 >> 32) ^ c1 ^ rk.k0[round];
        const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ rk.k1[round];
        c1 = static_cast<uint32_t>(q1);
        c3 = static_cast<uint32_t>(p0);
        c0 = n0;
        c2 = n2;
    }
    return {{c0, c1, c2, c3}};
}

}  // namespace sr
}  // namespace gfx936
