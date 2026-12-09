// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/arch/traits.cuh
// Original SHA256: d1e2f0d892e9e01aaf6ad117422d7986b30ef7e96d13c6ecde92ed920cf28d75
#pragma once

#include <hip/hip_runtime.h>

namespace lightop::glm_xt_kda_detail {
namespace arch {

struct Gfx936Arch {
    static constexpr bool kHasLitLts = false;
    static constexpr bool kHasNativeBf16Cvt = false;
};

struct Gfx938Arch {
    static constexpr bool kHasLitLts = true;
    static constexpr bool kHasNativeBf16Cvt = true;
};

#if defined(__gfx938__)
using ActiveArch = Gfx938Arch;
#else
// The host compilation pass and gfx936 device pass both use the legacy
// contract. Device-only gfx938 code selects Gfx938Arch above.
using ActiveArch = Gfx936Arch;
#endif

inline constexpr bool kUseMmacLit = ActiveArch::kHasLitLts;
inline constexpr bool kUseNativeBf16Cvt =
    ActiveArch::kHasNativeBf16Cvt;

// Logical column owned by a C/D register element in the architecture's main
// MMAC layout. gfx938 LIT matches the physical A-operand layout.
__host__ __device__ inline constexpr int main_cd_column(
    int lane, int elem) {
    return kUseMmacLit
               ? 4 * (lane >> 4) + elem
               : (lane >> 4) + 4 * elem;
}

}  // namespace arch
}  // namespace gfx936
