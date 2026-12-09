// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/fwd_kernel2.cuh
// Original SHA256: 3dfcad4abd9a054a5dccc6f6994350a6a8e81579986b9d0e63932569316264ac
#pragma once

// The BV128, BV64, BV32, and BV16 recurrence kernels are independent tuning units.
// Keep their control flow and scheduling helpers separate even when their
// current source forms look similar.
#include "k2/common.cuh"
#include "k2/bv128.cuh"
#include "k2/bv64.cuh"
#include "k2/bv32.cuh"
#include "k2/bv16.cuh"
#include "k2/state_only_bv64.cuh"
