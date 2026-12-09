// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/fwd.h
// Original SHA256: 9fb6e04ebda2016b88a4e0634f4acbd2cd08f74b218030a13530fbf20a649a4b
#pragma once

#include "types.h"
#include "workspace.h"

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

// Launch API for the Hygon DCU gfx936/gfx938 backend.

using flash_kda_bf16_t = lightop::glm_xt_kda_detail::bf16_t;
using flash_kda_fp16_t = lightop::glm_xt_kda_detail::fp16_t;

// Compatibility query for callers inspecting the production workspace stride.
inline int64_t flash_kda_workspace_record_stride(int64_t tiles) {
    return lightop::glm_xt_kda_detail::workspace_record_stride(tiles);
}

// Output follows the compute type and keeps its ordinary rounding.
// WritebackRounding::SR / SR7 round only the FP16 state writeback with
// Philox4x32-10 / -7 (BF16 compute, FP16 state). SR uses BV16/BV64;
// only stochastic state writeback reads rng.
template <int D, typename DTypeCompute, typename DTypeSSM,
          bool HasStateIn = true, bool HasStateOut = true, bool IsVarlen = true,
          bool HasIntermediateState = false,
          lightop::glm_xt_kda_detail::Rounding WritebackRounding = lightop::glm_xt_kda_detail::Rounding::RNE>
void launch_fwd(
    DTypeCompute const* q_ptr,
    DTypeCompute const* k_ptr,
    DTypeCompute const* v_ptr,
    DTypeCompute const* g_ptr,
    DTypeCompute const* beta_ptr,
    void const* initial_state_ptr,
    float scale,
    void* final_state_ptr,
    DTypeCompute* out_ptr,
    void* workspace_ptr,
    int workspace_record_stride,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens_ptr,
    float const* A_log_ptr,
    float const* dt_bias_ptr,
    float gate_scale,
    int k2_bv,
    int32_t const* state_indices_ptr,
    void* intermediate_states_ptr,
    lightop::glm_xt_kda_detail::SrRngArgs const& rng,
    hipStream_t stream
);

// CP-only BV64 recurrence over a prepared full workspace. EntranceT controls
// pool loads, StateT controls final/snapshot storage, and R controls rounding.
// DirectFinal selects last-segment writeback using CpSegArgs; otherwise every
// segment writes its own pool entry for the caller's scatter step.
// With mixed entrance/storage types, the caller copies raw initial snapshots
// before this launch; continuation snapshots use R at their token boundaries.
template <typename EntranceT, typename StateT, lightop::glm_xt_kda_detail::Rounding R,
          bool DirectFinal, bool HasStateOut, bool HasIntermediateState>
void launch_cp_k2_bv64(
    flash_kda_bf16_t const* v_ptr,
    flash_kda_bf16_t const* beta_ptr,
    EntranceT const* entrance_pool_ptr,
    StateT* final_state_ptr,
    flash_kda_bf16_t* out_ptr,
    void* workspace_ptr,
    int workspace_record_stride,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens_ptr,
    int32_t const* pool_indices_ptr,
    StateT* intermediate_states_ptr,
    lightop::glm_xt_kda_detail::CpSegArgs const& cp,
    lightop::glm_xt_kda_detail::SrRngArgs const& rng,
    hipStream_t stream
);

// CP-only primitive: prepare the normal full K1 workspace once, then compute
// each CP segment's affine summary Delta and M (FP32) with BV64.  DTypeDelta
// is BF16 for BF16 state (quantized recurrence) and FP32 for FP16 state
// (FP32-accumulator recurrence).
template <typename DTypeDelta>
void launch_state_only_full_ws_bv64(
    flash_kda_bf16_t const* q_ptr,
    flash_kda_bf16_t const* k_ptr,
    flash_kda_bf16_t const* v_ptr,
    flash_kda_bf16_t const* g_ptr,
    flash_kda_bf16_t const* beta_ptr,
    float scale,
    void* workspace_ptr,
    int workspace_record_stride,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens_ptr,
    float const* A_log_ptr,
    float const* dt_bias_ptr,
    float gate_scale,
    DTypeDelta* final_delta_ptr,
    float* final_m_ptr,
    hipStream_t stream
);
