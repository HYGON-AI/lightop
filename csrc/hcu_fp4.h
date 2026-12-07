// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(__gfx946__) && __has_builtin(__builtin_hcu_cvt_scale_pk_bf16_fp4)
#define LIGHTOP_GFX946_FP4_CVT 1

#include <hip/hip_runtime.h>

namespace lightop {

// The HCU selector is 4 + byte index for a pair of E2M1 nibbles.
// Scale is the raw UE8M0 byte, selected from byte 0 of the second operand.
template <unsigned Byte>
__device__ __forceinline__ unsigned fp4_pair_to_bf16(unsigned packed, unsigned scale) {
    static_assert(Byte < 4);
    return __builtin_bit_cast(unsigned,
        __builtin_hcu_cvt_scale_pk_bf16_fp4(packed, scale, 4 + Byte, false, 0));
}

}  // namespace lightop
#endif
