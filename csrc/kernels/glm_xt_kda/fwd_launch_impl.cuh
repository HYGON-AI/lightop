// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/fwd_launch_impl.cuh
// Original SHA256: e3eeb51fded808f068940f60f8602755b81cce0383674e44842e8e6b67d6e4da
#pragma once

// Launch templates shared by the instantiation units (fwd_launch*.cu), which
// are split so the extension's device code compiles in parallel.
#include "fwd.h"
#include "fwd_kernel1.cuh"
#include "fwd_kernel2.cuh"  // includes the CP BV64 state-only specialization

#include <type_traits>

namespace lightop::glm_xt_kda_detail {
namespace launch_detail {

template <typename C, typename S, Rounding R, bool HasStateIn, bool HasStateOut,
          bool IsVarlen, bool HasIntermediateState, bool Full, bool Buffer,
          typename EntranceT, bool DirectFinal>
void launch_bv64_specialized(
    const C* v_ptr, const C* beta_ptr, const void* initial_state_ptr,
    void* final_state_ptr, C* out_ptr, void* workspace_ptr, int workspace_record_stride,
    int total_tokens, int heads, int sequences, const int64_t* cu_seqlens_ptr,
    const int32_t* state_indices_ptr, void* intermediate_states_ptr,
    const SrRngArgs& rng, const CpSegArgs& cp, hipStream_t stream) {
    using Feat = k2::Bv64Features<HasStateIn, HasStateOut, IsVarlen,
                                    HasIntermediateState, Full, Buffer, DirectFinal>;
    const dim3 grid(sequences * k2::kBV64Splits, heads, 1);
    const dim3 block(k2::kThreads, 1, 1);
    hipLaunchKernelGGL((k2::_flash_kda_fwd_recurrence_bv64<C, S, Feat, R, EntranceT>),
        grid, block, 0, stream, v_ptr, beta_ptr, initial_state_ptr, final_state_ptr,
        out_ptr, workspace_ptr, workspace_record_stride, total_tokens, heads, sequences,
        cu_seqlens_ptr, state_indices_ptr, intermediate_states_ptr, rng, cp);
}

template <typename C, typename S, Rounding R, bool HasStateIn, bool HasStateOut,
          bool IsVarlen, bool HasIntermediateState, typename EntranceT = S,
          bool DirectFinal = false>
void launch_bv64(
    const C* v_ptr, const C* beta_ptr, const void* initial_state_ptr,
    void* final_state_ptr, C* out_ptr, void* workspace_ptr, int workspace_record_stride,
    int total_tokens, int heads, int sequences, const int64_t* cu_seqlens_ptr,
    const int32_t* state_indices_ptr, void* intermediate_states_ptr,
    const SrRngArgs& rng, const CpSegArgs& cp, hipStream_t stream) {
#define FLASH_KDA_LAUNCH_BV64(FULL, BUFFER)                                      \
    launch_bv64_specialized<C, S, R, HasStateIn, HasStateOut, IsVarlen,      \
                               HasIntermediateState, FULL, BUFFER, EntranceT, DirectFinal>( \
        v_ptr, beta_ptr, initial_state_ptr, final_state_ptr, out_ptr,          \
        workspace_ptr, workspace_record_stride, total_tokens, heads, sequences,            \
        cu_seqlens_ptr, state_indices_ptr, intermediate_states_ptr, rng, cp, stream)
    const bool fits_buffer = static_cast<uint64_t>(total_tokens) * heads *
        k2::kDim * sizeof(C) <= 0x7fffffffULL;
    if constexpr (!IsVarlen) {
        if (sequences > 0 && (total_tokens / sequences) % k2::kChunk == 0) {
            if (fits_buffer) FLASH_KDA_LAUNCH_BV64(true, true);
            else FLASH_KDA_LAUNCH_BV64(true, false);
            return;
        }
    }
    if (fits_buffer) FLASH_KDA_LAUNCH_BV64(false, true);
    else FLASH_KDA_LAUNCH_BV64(false, false);
#undef FLASH_KDA_LAUNCH_BV64
}

template <typename DTypeCompute, bool IsVarlen>
void launch_k1(
    const DTypeCompute* q_ptr,
    const DTypeCompute* k_ptr,
    const DTypeCompute* g_ptr,
    const DTypeCompute* beta_ptr,
    float scale,
    void* workspace_ptr,
    int workspace_record_stride,
    int total_tokens,
    int heads,
    int sequences,
    const int64_t* cu_seqlens_ptr,
    const float* A_log_ptr,
    const float* dt_bias_ptr,
    float gate_scale,
    hipStream_t stream) {
    int fixed_sequence_length = 0;
    int fixed_chunks = 0;
    dim3 grid;
    if constexpr (IsVarlen) {
        // Keep the existing padded launch upper bound. Storage stride and
        // launch coverage are separate concepts even when their values match.
        const int launch_tile_capacity = workspace_record_stride;
        grid = dim3(launch_tile_capacity, heads, 1);
    } else {
        fixed_sequence_length = total_tokens / sequences;
        fixed_chunks =
            (fixed_sequence_length + k1::kChunk - 1) / k1::kChunk;
        grid = dim3(fixed_chunks, heads, sequences);
    }
    const dim3 block(k1::kThreads, 1, 1);
    hipLaunchKernelGGL(
        (k1::_flash_kda_fwd_prepare<DTypeCompute, IsVarlen>),
        grid, block, 0, stream,
        q_ptr, k_ptr, g_ptr, beta_ptr, A_log_ptr, dt_bias_ptr,
        scale, workspace_ptr, workspace_record_stride, total_tokens, heads,
        sequences, fixed_sequence_length, fixed_chunks,
        cu_seqlens_ptr, gate_scale);
}

// Stochastic state writeback is implemented by BV16 and BV64.
template <
    int D, typename DTypeCompute, typename DTypeSSM,
    bool HasStateIn, bool HasStateOut, bool IsVarlen, bool HasIntermediateState,
    Rounding R>
void launch_k2(
    const DTypeCompute* v_ptr,
    const DTypeCompute* beta_ptr,
    const void* initial_state_ptr,
    void* final_state_ptr,
    DTypeCompute* out_ptr,
    void* workspace_ptr,
    int workspace_record_stride,
    int total_tokens,
    int heads,
    int sequences,
    const int64_t* cu_seqlens_ptr,
    int k2_bv,
    const int32_t* state_indices_ptr,
    void* intermediate_states_ptr,
    const SrRngArgs& rng,
    hipStream_t stream) {
    static_assert(!is_stochastic(R) || HasStateOut,
                  "stochastic state writeback requires final state");
    const dim3 block(k2::kThreads, 1, 1);
    if (k2_bv == k2::kBV16) {
        const dim3 grid(sequences * k2::kBV16Splits, heads, 1);
        hipLaunchKernelGGL(
            (k2::_flash_kda_fwd_recurrence_bv16<
                D, DTypeCompute, DTypeSSM, HasStateIn, HasStateOut, IsVarlen,
                HasIntermediateState, R>),
            grid, block, 0, stream,
            v_ptr, beta_ptr, initial_state_ptr, final_state_ptr,
            out_ptr, workspace_ptr, workspace_record_stride, total_tokens, heads,
            sequences, cu_seqlens_ptr, state_indices_ptr,
            intermediate_states_ptr, rng);
    } else if constexpr (R != Rounding::RNE) {
        // Only BV16 (handled above) and BV64 implement FP16 state SR/SR7.
        // Keep this compile-time branch before the RNE-only BV32/BV128
        // launches: they have no rounding/RNG interface, so all remaining
        // stochastic requests must use BV64.
        launch_bv64<DTypeCompute, DTypeSSM, R, HasStateIn, HasStateOut,
                       IsVarlen, HasIntermediateState>(
            v_ptr, beta_ptr, initial_state_ptr, final_state_ptr, out_ptr,
            workspace_ptr, workspace_record_stride, total_tokens, heads, sequences,
            cu_seqlens_ptr, state_indices_ptr, intermediate_states_ptr, rng, CpSegArgs{}, stream);
    } else if (k2_bv == k2::kBV32) {
        const dim3 grid(sequences * k2::kBV32Splits, heads, 1);
        hipLaunchKernelGGL(
            (k2::_flash_kda_fwd_recurrence_bv32<
                D, DTypeCompute, DTypeSSM, HasStateIn, HasStateOut, IsVarlen,
                HasIntermediateState>),
            grid, block, 0, stream,
            v_ptr, beta_ptr, initial_state_ptr, final_state_ptr,
            out_ptr, workspace_ptr, workspace_record_stride, total_tokens, heads,
            sequences, cu_seqlens_ptr, state_indices_ptr,
            intermediate_states_ptr);
    } else if (k2_bv == k2::kBV64 || kUseFP32Accumulator<DTypeCompute, DTypeSSM>) {
        // Under RNE, BV16/BV32 above still support FP32 accumulation.
        // BV128 would exceed LDS capacity with an FP32 state accumulator
        // plus its 16-bit compute mirror, so route that case to BV64.
        launch_bv64<DTypeCompute, DTypeSSM, R, HasStateIn, HasStateOut,
                       IsVarlen, HasIntermediateState>(
            v_ptr, beta_ptr, initial_state_ptr, final_state_ptr, out_ptr,
            workspace_ptr, workspace_record_stride, total_tokens, heads, sequences,
            cu_seqlens_ptr, state_indices_ptr, intermediate_states_ptr, rng, CpSegArgs{}, stream);
    } else if constexpr (!kUseFP32Accumulator<DTypeCompute, DTypeSSM>) {
        const dim3 grid(sequences, heads, 1);
        hipLaunchKernelGGL(
            (k2::_flash_kda_fwd_recurrence<
                D, DTypeCompute, DTypeSSM, HasStateIn, HasStateOut, IsVarlen,
                HasIntermediateState>),
            grid, block, 0, stream,
            v_ptr, beta_ptr, initial_state_ptr, final_state_ptr,
            out_ptr, workspace_ptr, workspace_record_stride, total_tokens, heads,
            sequences, cu_seqlens_ptr, state_indices_ptr,
            intermediate_states_ptr);
    }
}

}  // namespace launch_detail
}  // namespace gfx936

// CP RNE and SR share one typed launch. RNE retains its per-segment pool
// writeback; SR selects FP32 entrances and direct raw-sequence final writeback.
template <typename EntranceT, typename StateT, lightop::glm_xt_kda_detail::Rounding R,
          bool DirectFinal, bool HasStateOut, bool HasIntermediateState>
void launch_cp_k2_bv64(
    flash_kda_bf16_t const* v_ptr, flash_kda_bf16_t const* beta_ptr,
    EntranceT const* entrance_pool_ptr, StateT* final_state_ptr,
    flash_kda_bf16_t* out_ptr, void* workspace_ptr, int workspace_record_stride,
    int T_total, int H, int N, int64_t const* cu_seqlens_ptr,
    int32_t const* pool_indices_ptr, StateT* intermediate_states_ptr,
    lightop::glm_xt_kda_detail::CpSegArgs const& cp, lightop::glm_xt_kda_detail::SrRngArgs const& rng,
    hipStream_t stream) {
    static_assert(!HasIntermediateState || HasStateOut,
                  "CP snapshots require final state");
    static_assert(!lightop::glm_xt_kda_detail::is_stochastic(R) ||
                  (HasStateOut && std::is_same_v<StateT, flash_kda_fp16_t>),
                  "CP stochastic writeback requires FP16 final state");
    lightop::glm_xt_kda_detail::launch_detail::launch_bv64<
        flash_kda_bf16_t, StateT, R, true, HasStateOut, true,
        HasIntermediateState, EntranceT, DirectFinal>(
        v_ptr, beta_ptr, entrance_pool_ptr, final_state_ptr, out_ptr,
        workspace_ptr, workspace_record_stride, T_total, H, N,
        cu_seqlens_ptr, pool_indices_ptr, intermediate_states_ptr, rng, cp, stream);
}

#define FLASH_KDA_INSTANTIATE_CP_K2(I, S, R, DIRECT, HO, HIS)                 \
    template void launch_cp_k2_bv64<I, S, R, DIRECT, HO, HIS>(              \
        flash_kda_bf16_t const*, flash_kda_bf16_t const*, I const*, S*,      \
        flash_kda_bf16_t*, void*, int, int, int, int,                       \
        int64_t const*, int32_t const*, S*,                                \
        lightop::glm_xt_kda_detail::CpSegArgs const&, lightop::glm_xt_kda_detail::SrRngArgs const&, hipStream_t);

template <int D, typename DTypeCompute, typename DTypeSSM,
          bool HasStateIn, bool HasStateOut, bool IsVarlen, bool HasIntermediateState,
          lightop::glm_xt_kda_detail::Rounding WritebackRounding>
void launch_fwd(
    DTypeCompute const* q_ptr, DTypeCompute const* k_ptr,
    DTypeCompute const* v_ptr, DTypeCompute const* g_ptr,
    DTypeCompute const* beta_ptr, void const* initial_state_ptr,
    float scale, void* final_state_ptr, DTypeCompute* out_ptr,
    void* workspace_ptr, int workspace_record_stride, int T_total, int H, int N,
    int64_t const* cu_seqlens_ptr, float const* A_log_ptr,
    float const* dt_bias_ptr, float gate_scale, int k2_bv,
    int32_t const* state_indices_ptr,
    void* intermediate_states_ptr,
    lightop::glm_xt_kda_detail::SrRngArgs const& rng,
    hipStream_t stream) {
    lightop::glm_xt_kda_detail::launch_detail::launch_k1<DTypeCompute, IsVarlen>(
        q_ptr, k_ptr, g_ptr, beta_ptr, scale, workspace_ptr,
        workspace_record_stride, T_total, H, N, cu_seqlens_ptr, A_log_ptr,
        dt_bias_ptr, gate_scale, stream);
    lightop::glm_xt_kda_detail::launch_detail::launch_k2<
        D, DTypeCompute, DTypeSSM, HasStateIn, HasStateOut, IsVarlen,
        HasIntermediateState, WritebackRounding>(
        v_ptr, beta_ptr, initial_state_ptr, final_state_ptr, out_ptr,
        workspace_ptr, workspace_record_stride, T_total, H, N, cu_seqlens_ptr,
        k2_bv, state_indices_ptr, intermediate_states_ptr, rng, stream);
}

#define FLASH_KDA_INSTANTIATE_FWD(C, S, HI, HO, VL, HIS, R)                 \
    template void launch_fwd<128, C, S, HI, HO, VL, HIS, R>(                \
        C const*, C const*, C const*, C const*, C const*,                 \
        void const*, float, void*, C*, void*, int, int, int, int,          \
        int64_t const*, float const*, float const*, float, int,            \
        int32_t const*, void*, lightop::glm_xt_kda_detail::SrRngArgs const&, hipStream_t);

// The eight state variants of one compute/state/rounding combination.
#define FLASH_KDA_INSTANTIATE_STATES(C, S, R)                              \
    FLASH_KDA_INSTANTIATE_FWD(C, S, false, true, false, false, R)          \
    FLASH_KDA_INSTANTIATE_FWD(C, S, true, false, false, false, R)          \
    FLASH_KDA_INSTANTIATE_FWD(C, S, true, true, false, false, R)           \
    FLASH_KDA_INSTANTIATE_FWD(C, S, false, true, true, false, R)           \
    FLASH_KDA_INSTANTIATE_FWD(C, S, true, false, true, false, R)           \
    FLASH_KDA_INSTANTIATE_FWD(C, S, true, true, true, false, R)            \
    FLASH_KDA_INSTANTIATE_FWD(C, S, true, true, false, true, R)            \
    FLASH_KDA_INSTANTIATE_FWD(C, S, true, true, true, true, R)
