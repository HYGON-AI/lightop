// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/k2/state_only_bv64.cuh
// Original SHA256: f745ea1c9f5fc31729c17dc6ba8eb58a8a9ad719c21408249948811a128684cf
#pragma once

// CP state-only recurrence (affine segment summary) on the BV64 v3 pipeline.
//
// For every CP segment and head, a BV64 CTA pair computes
//   Delta = segment-end state from a zero entry state with the real V, and
//   M     = segment transition, the end state from an identity entry state
//           with V = 0,
// so that the entry state of the next segment is Delta + H @ M.
//
// Both recurrences reuse the BV64 v3 operators unchanged. Delta follows the
// state type of the K2 recurrence it summarizes: a QuantizedState (BF16, VGPR)
// for BF16 state, or an FP32 AccumulatorState for FP16 state (the RAW
// BF16-compute/FP16-state path keeps an FP32 recurrence and rounds to FP16 only
// on I/O). M is an FP32 AccumulatorState (value + BF16 MMAC mirror, VGPR);
// next to an FP32 Delta both use LazyAccumulatorState, which re-rounds the
// mirror on use instead of keeping it resident, and both updates share one
// KR/G operand stream (update_both_pipelined). They share one staged
// workspace pipeline (two 16 KiB LDS stages, one VGPR staging set, one CTA
// barrier per chunk), the projection key grouping of the K2 recurrence, and
// its residual/U rounding points, so Delta is the same computation as the
// zero-state BV64 recurrence of that state type.
#include "common.cuh"
#include "bv64.cuh"
#include <type_traits>

namespace lightop::glm_xt_kda_detail {
namespace k2 {
namespace state_only_v3_detail {

// FP32 accumulator without a resident compute-type mirror: the projection
// rounds the value when it reads it. AccumulatorState keeps the mirror to save
// those conversions, but two of them (FP32 Delta and M) exceed the VGPR budget
// and spill. commit() would have stored pack_c of the same unchanged value, so
// the projection operands are bit-identical.
template <typename ArchT, typename C>
struct LazyAccumulatorState {
    using Base = bv64_detail::AccumulatorState<ArchT, C, float>;
    using Arch = ArchT;
    using Elem = float;
    using ComputeElem = C;
    using Raw = typename Base::Raw;
    static constexpr bool kFp32 = true;

    struct Regs {
        bv64_detail::Frag8<floatx4> value;
    };

    __device__ __forceinline__ static int offset(int k) { return Base::offset(k); }

    template <int K>
    __device__ __forceinline__ static floatx4 value(const Regs& r) {
        return r.value.template get<K>();
    }
    template <int K>
    __device__ __forceinline__ static void commit(Regs& r, const floatx4& next) {
        r.value.template get<K>() = next;
    }
    template <int K>
    __device__ __forceinline__ static Packed16x4<C> mirror(const Regs& r) {
        return bv64_detail::pack_c<C>(r.value.template get<K>());
    }

    template <int K = 0>
    __device__ __forceinline__ static void zero(Regs& r) {
        r.value.template get<K>() = zero4();
        if constexpr (K + 1 < 8) zero<K + 1>(r);
    }

    __device__ __forceinline__ static void finish_load(
        Regs& r, const Raw& raw, const c_repack::PackCtx& ctx) {
        typename Base::Regs full;
        Base::finish_load(full, raw, ctx);
        r.value = full.value;
    }

    // Base::store reads only the FP32 values.
    __device__ __forceinline__ static void store(
        const Regs& r, Elem* row, const c_repack::PackCtx& ctx) {
        typename Base::Regs full;
        full.value = r.value;
        Base::store(full, row, ctx);
    }
};

// Delta and M updates of one chunk with one shared KR/G operand stream. Both
// states consume the same KR and G operands, so each KPair's operands are read
// from LDS once and applied to both states, with the one-KPair lookahead of
// update_state_pipelined. Per state the operations and their order are
// unchanged, so the result is bit-identical to two update_state_pipelined
// calls; it halves the LDS reads of the update and the operands in flight.
//
// Why the sched_barrier (gfx938 only): the gfx938 LIT/pi path has no
// cross-lane LDS traffic (ds_bpermute/ds_swizzle) in the chunk loop. On gfx936
// those route instructions share the in-order lgkmcnt counter with the KR/G
// reads and force frequent lgkmcnt(0..2) waits, which incidentally caps how far
// ahead the scheduler can issue LDS reads. Without them the gfx938 scheduler
// hoists the KR/G reads of later KPairs (4 + 8 VGPRs per KPair) far ahead
// (up to 13 LDS operations in flight vs at most 5 on gfx936). Next to two FP32
// accumulators (64 VGPRs) that pushed the kernel past 256 VGPRs: 25 spills,
// whose scratch reloads wait on vmcnt, which retires in order and so also
// drains the chunk+2 workspace prefetch, making state-only 25-30 % slower.
// The barrier after each KPair keeps the lookahead at one KPair as written.
// Measured on gfx938: 252 VGPRs, no spill; without it 256 VGPRs (at the
// limit, no spill), equally fast, so the barrier only buys headroom against
// scheduling changes. gfx936 already serializes on its route instructions
// and is left to the scheduler (237 VGPRs).
template <typename DState, typename MState, int KPair = 0, typename Storage, typename C>
__device__ __forceinline__ void update_both_pipelined(
    Storage& smem, typename DState::Regs& delta, typename MState::Regs& m,
    Packed16x4<C> u_delta, Packed16x4<C> u_m, const bv64_detail::panels::UpdateOperands& current) {
    using Arch = typename DState::Arch;
    static_assert(std::is_same_v<Arch, typename MState::Arch>);
    if constexpr (KPair + 1 < 4) {
        const auto next = bv64_detail::load_update_operands<Arch, KPair + 1>(smem);
        bv64_detail::apply_update_operands<DState, KPair>(delta, u_delta, current);
        bv64_detail::apply_update_operands<MState, KPair>(m, u_m, current);
        if constexpr (Arch::kPiState) {
            // Nothing may be scheduled across: the reads of KPair + 2 stay
            // behind this KPair's MMACs and state updates (see above).
            __builtin_amdgcn_sched_barrier(0);
        }
        update_both_pipelined<DState, MState, KPair + 1>(smem, delta, m, u_delta, u_m, next);
    } else {
        bv64_detail::apply_update_operands<DState, KPair>(delta, u_delta, current);
        bv64_detail::apply_update_operands<MState, KPair>(m, u_m, current);
    }
}

// Identity M in the architecture's fragment layout: lane row `row` (global
// d_v index) holds 1.0 in the column that equals its row.
template <typename MState>
__device__ __forceinline__ void identity_m(
    typename MState::Regs& m, int row, const c_repack::PackCtx& ctx) {
    typename MState::Raw raw;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int col0 = MState::offset(k);
        floatx4 v;
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = col0 + e == row ? 1.0f : 0.0f;
        raw.v[k] = v;
    }
    MState::finish_load(m, raw, ctx);
}

}  // namespace state_only_v3_detail

// DeltaElem: bf16_t (quantized Delta) or float (FP32-accumulator Delta).
template <class Arch, typename DeltaElem>
__device__ __forceinline__ void state_only_v3_body(
    const bf16_t* v_ptr, const bf16_t* beta_ptr,
    DeltaElem* final_delta_ptr, float* final_m_ptr,
    void* workspace_ptr, int workspace_record_stride, int H, int N,
    const int64_t* cu_seqlens_ptr) {
    using C = bf16_t;
    static_assert(std::is_same_v<DeltaElem, C> || std::is_same_v<DeltaElem, float>);
    constexpr bool kFp32Delta = std::is_same_v<DeltaElem, float>;
    // With an FP32 Delta both accumulators drop their resident mirror (see
    // LazyAccumulatorState); the BF16-Delta kernel is unchanged.
    using DState = std::conditional_t<kFp32Delta,
        state_only_v3_detail::LazyAccumulatorState<Arch, C>, bv64_detail::QuantizedState<Arch, C>>;
    using MState = std::conditional_t<kFp32Delta,
        state_only_v3_detail::LazyAccumulatorState<Arch, C>,
        bv64_detail::AccumulatorState<Arch, C, float>>;
    using Storage = bv64_detail::panels::SharedStorageFull<C>;
    constexpr bool kTau = Arch::kTau16, kSwizzleG = !Arch::kPiState;
    constexpr int kStages = 2;
    static_assert(sizeof(Storage) == 16 * 1024, "one stage is 16 KiB of LDS");

    // Same grid mapping as the host launch: x = segment * splits + split.
    const int linear_block = static_cast<int>(blockIdx.x);
    const int d_v_block_base = (linear_block % kBV64Splits) * kBV64;
    const int seq_idx = linear_block / kBV64Splits;
    const int head_idx = static_cast<int>(blockIdx.y);
    if (seq_idx >= N || head_idx >= H) return;

    const int bos = static_cast<int>(cu_seqlens_ptr[seq_idx]);
    const int eos = static_cast<int>(cu_seqlens_ptr[seq_idx + 1]);
    int tile_base = 0;
    for (int s = 0; s < seq_idx; ++s) {
        const int len = static_cast<int>(cu_seqlens_ptr[s + 1] - cu_seqlens_ptr[s]);
        tile_base += (len + kChunk - 1) / kChunk;
    }
    const int seq_len = eos - bos;
    const int t_tiles = (seq_len + kChunk - 1) / kChunk;

    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const auto ctx = c_repack::make_pack_ctx(lane);
    const int row = bv64_detail::state_row(d_v_block_base);
    const size_t row_offset =
        bv64_detail::state_offset(seq_idx, head_idx, H) + static_cast<size_t>(row) * kDim;

    typename DState::Regs delta;
    DState::zero(delta);
    typename MState::Regs m;
    state_only_v3_detail::identity_m<MState>(m, row, ctx);

    const auto store_results = [&]() __attribute__((always_inline)) {
        DState::store(delta, final_delta_ptr + row_offset, ctx);
        MState::store(m, final_m_ptr + row_offset, ctx);
    };
    if (t_tiles == 0) {
        store_results();
        return;
    }

    __shared__ Storage stages[kStages];
    const auto workspace = make_workspace_view<kDim, kChunk, C>(
        static_cast<const void*>(workspace_ptr), H, workspace_record_stride);
    const uint32_t low_selector = (ctx.a & 1) ? 0x01000504 : 0x05040100;
    const uint32_t high_selector = (ctx.a & 1) ? 0x03020706 : 0x07060302;
    const int record_base = workspace.record_index(head_idx, tile_base);

    const auto chunk_len = [&](int chunk) __attribute__((always_inline)) {
        return min(kChunk, seq_len - chunk * kChunk);
    };
    const auto issue = [&](Storage& smem, int chunk) __attribute__((always_inline)) {
        const int record = record_base + chunk;
        bv64_detail::panels::issue_project_panels_async<kTau>(smem, workspace, record);
        bv64_detail::panels::issue_update_panels_async<kSwizzleG>(smem, workspace, record);
        bv64_detail::panels::issue_aux_panels_async<false, kTau>(
            smem, v_ptr, beta_ptr, workspace, record, bos + chunk * kChunk,
            chunk_len(chunk), head_idx, H, d_v_block_base);
    };

    bv64_detail::Staging staged;
    // Indices are clamped to the last chunk instead of guarded, so every path
    // issues the same VMEM sequence; surplus loads are never consumed.
    const auto stage_load = [&](bv64_detail::Staging& s, int chunk) __attribute__((always_inline)) {
        bv64_detail::load_staging<Arch>(s, workspace, record_base + min(chunk, t_tiles - 1));
    };
    if constexpr (Arch::kPiState) {
        // KR is rearranged on its way into LDS, so chunk 0 is staged through
        // VGPRs too; only V and beta use DirectToLDS.
        bv64_detail::Staging first;
        stage_load(first, 0);
        bv64_detail::issue_v_beta_async<false>(stages[0], v_ptr, beta_ptr, bos,
            chunk_len(0), head_idx, H, d_v_block_base);
        async_mark();
        stage_load(staged, 1);
        bv64_detail::store_staging<Arch>(stages[0], first);
    } else {
        issue(stages[0], 0);
        async_mark();
        stage_load(staged, 1);
    }
    wait_async_mark<0>();
    block_barrier();

    // One chunk: Delta and M projections, their residual/U, then both updates.
    // Stage parity is compile-time; only the last chunk may be partial.
    const auto process = [&](int chunk, auto parity_tag, auto last_tag) __attribute__((always_inline)) {
        constexpr int p = decltype(parity_tag)::value;
        constexpr bool kLast = decltype(last_tag)::value;
        auto& smem = stages[p];
        auto& next = stages[1 - p];
        const int actual_len = kLast ? chunk_len(chunk) : kChunk;
        const auto loads = bv64_detail::panels::load_chunk_inputs<kTau>(smem);
        // Stage 1-p was retired by the previous barrier. On the last chunk
        // these writes land in a stage nothing reads again.
        const int next_chunk = kLast ? chunk : chunk + 1;
        bv64_detail::issue_v_beta_async<false>(next, v_ptr, beta_ptr,
            bos + next_chunk * kChunk, chunk_len(next_chunk), head_idx, H, d_v_block_base);
        async_mark();

        floatx4 pk_delta = zero4(), pq_delta = zero4();
        bv64_detail::project_state<DState>(smem, delta, ctx, low_selector, high_selector,
            pk_delta, pq_delta);
        floatx4 pk_m = zero4(), pq_m = zero4();
        bv64_detail::project_state<MState>(smem, m, ctx, low_selector, high_selector,
            pk_m, pq_m);
        (void)pq_delta; (void)pq_m;
        bv64_detail::store_staging<Arch>(next, staged);
        stage_load(staged, chunk + 2);

        const auto residual_delta = bv64_detail::build_residual_a<Arch>(loads, actual_len, pk_delta);
        const auto u_delta = bv64_detail::compute_u<Arch>(loads.inv_b, residual_delta);
        // M evolves with V = 0.
        bv64_detail::panels::ChunkInputs<C> zero_v = loads;
#pragma unroll
        for (int e = 0; e < 4; ++e) zero_v.v_raw_bits[e] = 0u;
        const auto residual_m = bv64_detail::build_residual_a<Arch>(zero_v, actual_len, pk_m);
        const auto u_m = bv64_detail::compute_u<Arch>(loads.inv_b, residual_m);

        if constexpr (kFp32Delta) {
            // One shared KR/G stream for both FP32 accumulators (VGPR budget).
            const auto first = bv64_detail::load_update_operands<Arch, 0>(smem);
            state_only_v3_detail::update_both_pipelined<DState, MState>(
                smem, delta, m, u_delta, u_m, first);
        } else {
            const auto first_delta = bv64_detail::load_update_operands<Arch, 0>(smem);
            bv64_detail::update_state_pipelined<DState, 0>(smem, delta, u_delta, first_delta);
            const auto first_m = bv64_detail::load_update_operands<Arch, 0>(smem);
            bv64_detail::update_state_pipelined<MState, 0>(smem, m, u_m, first_m);
        }
        if constexpr (!kLast) {
            wait_async_mark<0>();
            block_barrier();
        }
    };

    using P0 = std::integral_constant<int, 0>;
    using P1 = std::integral_constant<int, 1>;
    using Body = std::false_type;
    using Last = std::true_type;
    // Chunks 0/1 are peeled so the loop is entered only from a steady-state
    // chunk (see the BV64 v3 driver); the last chunk is peeled after it.
    if (t_tiles >= 3) {
        process(0, P0{}, Body{});
        process(1, P1{}, Body{});
        int chunk = 2;
        for (; chunk + 2 < t_tiles; chunk += 2) {
            process(chunk, P0{}, Body{});
            process(chunk + 1, P1{}, Body{});
        }
        if (t_tiles - chunk == 2) {
            process(chunk, P0{}, Body{});
            process(chunk + 1, P1{}, Last{});
        } else {
            process(chunk, P0{}, Last{});
        }
    } else if (t_tiles == 2) {
        process(0, P0{}, Body{});
        process(1, P1{}, Last{});
    } else {
        process(0, P0{}, Last{});
    }
    // The last chunk's surplus V/beta DirectToLDS must land before the
    // workgroup releases its LDS.
    wait_async_mark<0>();
    store_results();
}

template <typename DeltaElem>
__global__ __launch_bounds__(kThreads)
void _flash_kda_cp_state_only_bv64(
    const bf16_t* v_ptr, const bf16_t* beta_ptr,
    DeltaElem* final_delta_ptr, float* final_m_ptr,
    void* workspace_ptr, int workspace_record_stride, int T_total, int H, int N,
    const int64_t* cu_seqlens_ptr) {
    (void)T_total;
#if defined(__gfx938__)
    using Arch = bv64_detail::Gfx938Lit;
#else
    using Arch = bv64_detail::Gfx936NormalC;
#endif
    state_only_v3_body<Arch, DeltaElem>(v_ptr, beta_ptr, final_delta_ptr, final_m_ptr,
        workspace_ptr, workspace_record_stride, H, N, cu_seqlens_ptr);
}

}  // namespace k2
}  // namespace gfx936
