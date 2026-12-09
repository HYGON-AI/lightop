// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/types.h
// Original SHA256: 0c0d3f1135daa3e6b2dcc8731c18f96b0d4ea92aab697a4e199dac8d985abaf3
#pragma once

// gfx936 FP32 -> BF16, raw uint32 bits b (gfx938 always uses native conversion):
// 0: b >> 16; 1: (b + 0x800) >> 16 (historical bias, not RNE).
// 2: (b + 0x7fff + ((b >> 16) & 1)) >> 16 (RNE for finite inputs).
// 3: (b + 0x8000) >> 16 (default; nearest, ties away for finite inputs).
// Special values retain these bit rules rather than a separate IEEE repair.
#ifndef FLASH_KDA_BF16_CVT_MODE
#define FLASH_KDA_BF16_CVT_MODE 3
#endif
#if FLASH_KDA_BF16_CVT_MODE < 0 || FLASH_KDA_BF16_CVT_MODE > 3
#error "FLASH_KDA_BF16_CVT_MODE must be 0, 1, 2, or 3"
#endif

// FP32 -> FP16 state SR policy, for both architectures:
// 0: FlashInfer software (default; flush FP16 subnormals; Inf/NaN and finite
//    overflow handled as in FlashInfer PR #6114).
// 1: FlashInfer software as fixed by FlashInfer PR #6114 (subnormals on the
//    2^-24 grid, Inf/NaN classified on the input, finite overflow -> Inf).
// Neither mode claims hardware cvt.rs equivalence.
// Runtime enable_stochastic_rounding still chooses whether a call uses SR.
#ifndef FLASH_KDA_FP16_CVT_MODE
#define FLASH_KDA_FP16_CVT_MODE 0
#endif
#if FLASH_KDA_FP16_CVT_MODE < 0 || FLASH_KDA_FP16_CVT_MODE > 1
#error "FLASH_KDA_FP16_CVT_MODE must be 0 or 1"
#endif

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cstdint>

namespace lightop::glm_xt_kda_detail {

using bf16_t = __hip_bfloat16;
// HIP's half supports both the host binding and device compilation.
using fp16_t = __half;

static_assert(sizeof(bf16_t) == 2 && sizeof(fp16_t) == 2);

// Rounding of the FP16 state writeback (final state, snapshots): RNE, or
// stochastic rounding drawing from Philox4x32-10 (SR) or Philox4x32-7 (SR7),
// as sglang's --mamba-cache-philox-rounds selects. Internal recurrence state
// and compute-type mirrors are not affected.
enum class Rounding { RNE, SR, SR7 };

constexpr bool is_stochastic(Rounding r) { return r != Rounding::RNE; }
constexpr int philox_rounds(Rounding r) { return r == Rounding::SR7 ? 7 : 10; }

// Philox key/counter of one call, a copy of at::PhiloxCudaState that keeps
// the kernels free of ATen headers. Graph-captured values are read on the
// device, so a replay consumes the generator's current offset.
struct SrRngArgs {
    uint64_t seed = 0;
    uint64_t offset = 0;
    const int64_t* seed_ptr = nullptr;
    const int64_t* offset_ptr = nullptr;
    uint64_t offset_intragraph = 0;
    uint32_t captured = 0;
};

// Segment mapping for direct CP final-state writeback, independent of rounding.
// Segments of each raw sequence are contiguous; only its last segment writes
// the final state. SR uses the raw sequence as its identity, never the segment.
struct CpSegArgs {
    const int32_t* raw_seq = nullptr;      // [segments] raw sequence of each segment
    const int32_t* final_slots = nullptr;  // [raw sequences] final-state slot, null: raw index
};

// Each random subsequence draws one Philox4x32 block per call.
inline constexpr uint64_t kSrOffsetIncrement = 4;

namespace sr {

// RNG layout v1 reserves two domain bits and the top bit above the group.
inline constexpr int kGroupBits = 61;

}  // namespace sr

namespace numeric {

struct Rne {};

// These are the existing gfx936 bit rules, including their special-value
// behavior. gfx938 continues to use native BF16 conversion for every mode.
template <int Mode>
struct Bf16Mode {
    static_assert(Mode >= 0 && Mode <= 3, "invalid BF16 conversion mode");
    static constexpr int mode = Mode;
};

// FlashInfer's software fallback flushes FP16 subnormals; Inf and NaN are
// classified on the input (PR #6114). It is not the hardware SR policy.
struct FlashInferSw {};
// cvt_rs_f16_sw after FlashInfer PR #6114: 13-bit SR down to the FP16
// subnormal grid, and noise never turns Inf/FLT_MAX into NaN.
struct FlashInferSwSubnormal {};

#if FLASH_KDA_FP16_CVT_MODE == 0
using DefaultSrPolicy = FlashInferSw;
#else
using DefaultSrPolicy = FlashInferSwSubnormal;
#endif

}  // namespace numeric

}  // namespace gfx936
