// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/k2/bv128.cuh
// Original SHA256: 8ac162fedc5ff7959d9d4c318b4f1cfc2cdd9e282b7412a3ddf877838d0d97d2
#pragma once

#include "common.cuh"

namespace lightop::glm_xt_kda_detail {
namespace k2 {

template <typename DTypeCompute>
struct SharedStorageK2BV128T {
    alignas(1024) DTypeCompute state0[kStatePanelElems];
    alignas(1024) DTypeCompute state1[kStatePanelElems];
    alignas(1024) DTypeCompute k_decayed[kTileElems];
    alignas(1024) DTypeCompute q_decayed[kTileElems];
    alignas(1024) DTypeCompute k_restored[kTileElems];
    alignas(128) float g_total_exp[kDim];
};

static_assert(sizeof(SharedStorageK2BV128T<bf16_t>) <= 64 * 1024,
              "gfx936 K2 SharedStorage exceeds 64 KiB");

static_assert(
    common_detail::fp32_store_pair_layout_supported<
        memory::kmajor::Classic, kDim, kStatePanelCols>(),
    "gfx936 K2 BV128 FP32 store requires row-pair LDS spacing of 512 B");

using SharedStorageK2BV128 = SharedStorageK2BV128T<bf16_t>;
static_assert(sizeof(SharedStorageK2BV128T<fp16_t>) == sizeof(SharedStorageK2BV128));
namespace bv128_detail {

template <typename DTypeCompute>
struct ChunkVgprLoadsT {
    uint32_t beta_raw_bits;
    uint32_t v_raw_bits[2][4];
    Packed16x4<DTypeCompute> inv_b;
    Packed16x4<DTypeCompute> mqk_b;
};

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ ChunkVgprLoadsT<DTypeCompute> issue_chunk_vgpr_loads(
    const DTypeCompute* v_ptr, const DTypeCompute* beta_ptr,
    const ConstWorkspaceView<kDim, kChunk, DTypeCompute>& workspace,
    int record, int global_t0, int actual_len, int head_idx, int H) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int d_v_lane = lane & 15;
    ChunkVgprLoadsT<DTypeCompute> loads;

    // First-issued-first-used GMEM->VGPR packet.  Keep all issue sites ahead
    // of the async LDS batches and let aicc place dependency waitcnts.
    loads.beta_raw_bits = common_detail::issue_beta_raw_load<DTypeCompute>(
        beta_ptr, global_t0, actual_len, head_idx, H);
#pragma unroll
    for (int mmac_d = 0; mmac_d < 2; ++mmac_d) {
        const int d_v = wave * 32 + mmac_d * 16 + d_v_lane;
#pragma unroll
        for (int elem = 0; elem < 4; ++elem) {
            const int t = arch::main_cd_column(lane, elem);
            loads.v_raw_bits[mmac_d][elem] = common_detail::issue_v_raw_load<DTypeCompute>(
                v_ptr, global_t0, actual_len, head_idx, H, d_v, t);
        }
    }

    loads.inv_b = common_detail::issue_lm_b_raw_load<DTypeCompute>(workspace.inv(record));
    loads.mqk_b = common_detail::issue_lm_b_raw_load<DTypeCompute>(workspace.mqk(record));
    return loads;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ DTypeCompute* state_panel(
    SharedStorageK2BV128T<DTypeCompute>& smem, int panel) {
    return panel == 0 ? smem.state0 : smem.state1;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ const DTypeCompute* state_panel(
    const SharedStorageK2BV128T<DTypeCompute>& smem, int panel) {
    return panel == 0 ? smem.state0 : smem.state1;
}

template <typename DTypeCompute = bf16_t, typename DTypeSSM = bf16_t, bool HasStateIn, bool UseFP32Accumulator>
__device__ __forceinline__ void initialize_state(
    SharedStorageK2BV128T<DTypeCompute>& smem, const void* initial_state_ptr,
    int state_idx, int head_idx, int H) {
    const int tid = static_cast<int>(threadIdx.x);
    const size_t state_offset =
        (static_cast<size_t>(state_idx) * H + head_idx) * kDim * kDim;

    if constexpr (!HasStateIn) {
        for (int x = tid; x < kStatePanelElems; x += kThreads) {
            smem.state0[x] = element_from_bits<DTypeCompute>(0);
            smem.state1[x] = element_from_bits<DTypeCompute>(0);
        }
        block_barrier();
    } else if constexpr (!UseFP32Accumulator) {
        auto* src = const_cast<DTypeCompute*>(
            reinterpret_cast<const DTypeCompute*>(initial_state_ptr) + state_offset);
        memory::kmajor::prefetch_panel<
            memory::kmajor::Classic, DTypeCompute, 128, 128, 64, 4>(
                smem.state0, src, 128, 0);
        memory::kmajor::prefetch_panel<
            memory::kmajor::Classic, DTypeCompute, 128, 128, 64, 4>(
                smem.state1, src, 128, 1);
        block_barrier();
    } else {
        const DTypeSSM* src =
            reinterpret_cast<const DTypeSSM*>(initial_state_ptr) + state_offset;
        for (int x = tid; x < kDim * kDim; x += kThreads) {
            const int d_v = x / kDim;
            const int d_k = x % kDim;
            const int panel = d_k / kStatePanelCols;
            const int k_local = d_k % kStatePanelCols;
            const int lds_idx = memory::kmajor::element_index<
                memory::kmajor::Classic, DTypeCompute, 128, 128, 64, 4>(
                    d_v, k_local);
            state_panel<DTypeCompute>(smem, panel)[lds_idx] = float_to_element<DTypeCompute>(src[x]);
        }
        block_barrier();
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void issue_project_panels_async(
    SharedStorageK2BV128T<DTypeCompute>& smem,
    const ConstWorkspaceView<kDim, kChunk, DTypeCompute>& workspace,
    int record) {
    memory::kmajor::prefetch_panel_async<
        memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
            smem.k_decayed,
            const_cast<DTypeCompute*>(workspace.k_decayed(record)),
            128, 0);
    memory::kmajor::prefetch_panel_async<
        memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
            smem.q_decayed,
            const_cast<DTypeCompute*>(workspace.q_decayed(record)),
            128, 0);
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void issue_update_panels_async(
    SharedStorageK2BV128T<DTypeCompute>& smem,
    const ConstWorkspaceView<kDim, kChunk, DTypeCompute>& workspace,
    int record) {
    memory::mn_major::prefetch_panel_async<
        memory::mn_major::MajorN128, DTypeCompute, 128, 16, 16, 4>(
            smem.k_restored,
            const_cast<DTypeCompute*>(workspace.k_restored(record)),
            128, 0);

    const int tid = static_cast<int>(threadIdx.x);
    const float* ws_g_total_exp =
        workspace.g_total_exp(record);
    const auto srd = memory::arch::make_raw_buffer_srd(ws_g_total_exp);
    if (tid < kDim) {
        int* const lds_target =
            reinterpret_cast<int*>(smem.g_total_exp + tid);
        __builtin_amdgcn_raw_buffer_load_async_lds(
            srd,
            (__attribute__((address_space(3))) int*)lds_target,
            static_cast<int>(sizeof(float)),
            tid * static_cast<int>(sizeof(float)),
            0, 0, 0);
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void project_state(
    SharedStorageK2BV128T<DTypeCompute>& smem, floatx4 pk[2], floatx4 pq[2]) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    pk[0] = zero4();
    pk[1] = zero4();
    pq[0] = zero4();
    pq[1] = zero4();

#pragma unroll
    for (int panel = 0; panel < 2; ++panel) {
#pragma unroll
        for (int k_local = 0; k_local < 64; k_local += 32) {
            const int k_global = panel * 64 + k_local;
            const auto kv = memory::kmajor::ds_read_mmac_tile<
                memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
                    smem.k_decayed, 0, k_global);
            const auto hv0 = memory::kmajor::ds_read_mmac_tile<
                memory::kmajor::Classic, DTypeCompute, 128, 128, 64, 4>(
                    state_panel<DTypeCompute>(smem, panel), wave * 32, k_local);
            const auto qv = memory::kmajor::ds_read_mmac_tile<
                memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
                    smem.q_decayed, 0, k_global);
            const auto hv1 = memory::kmajor::ds_read_mmac_tile<
                memory::kmajor::Classic, DTypeCompute, 128, 128, 64, 4>(
                    state_panel<DTypeCompute>(smem, panel), wave * 32 + 16, k_local);

            const Packed16x4<DTypeCompute> k0 = {kv[0], kv[1]};
            const Packed16x4<DTypeCompute> k1 = {kv[2], kv[3]};
            const Packed16x4<DTypeCompute> q0 = {qv[0], qv[1]};
            const Packed16x4<DTypeCompute> q1 = {qv[2], qv[3]};
            const Packed16x4<DTypeCompute> h00 = {hv0[0], hv0[1]};
            const Packed16x4<DTypeCompute> h01 = {hv0[2], hv0[3]};
            const Packed16x4<DTypeCompute> h10 = {hv1[0], hv1[1]};
            const Packed16x4<DTypeCompute> h11 = {hv1[2], hv1[3]};

            // Issue order is kv -> hv0 -> qv -> hv1, matching the first-use
            // order in the LGKM domain while leaving waitcnt placement to aicc.
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h00, k0, pk[0]);
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h00, q0, pq[0]);
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h01, k1, pk[0]);
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h01, q1, pq[0]);
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h10, k0, pk[1]);
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h10, q0, pq[1]);
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h11, k1, pk[1]);
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h11, q1, pq[1]);
        }
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void build_residual_a(
    const ChunkVgprLoadsT<DTypeCompute>& loads, int actual_len,
    const floatx4 pk[2], Packed16x4<DTypeCompute> residual_a[2],
    const c_repack::PackCtx& pack_ctx) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;

    // Consume in the same order as issue_chunk_vgpr_loads.
    DTypeCompute beta_source = element_from_bits<DTypeCompute>(0);
    if (lane < actual_len) {
        const DTypeCompute beta_raw = element_from_bits<DTypeCompute>(
            static_cast<uint16_t>(loads.beta_raw_bits));
        beta_source = float_to_element<DTypeCompute>(
            sigmoid_exp2(element_to_float(beta_raw)));
    }

    DTypeCompute beta_a[4];
    common_detail::broadcast_beta_active<DTypeCompute>(beta_source, beta_a);
    floatx4 sub_a[2];

#pragma unroll
    for (int mmac_d = 0; mmac_d < 2; ++mmac_d) {
        c_repack::CFragF32 sub_c;
#pragma unroll
        for (int elem = 0; elem < 4; ++elem) {
            const DTypeCompute v = element_from_bits<DTypeCompute>(
                static_cast<uint16_t>(loads.v_raw_bits[mmac_d][elem]));
            sub_c.v[elem] = element_to_float(v) - pk[mmac_d][elem];
        }
        const c_repack::CFragF32 packed_sub =
            common_detail::c_to_a_f32<kMainCDLayout>(sub_c, pack_ctx);
#pragma unroll
        for (int elem = 0; elem < 4; ++elem) {
            sub_a[mmac_d][elem] = packed_sub.v[elem];
        }

        residual_a[mmac_d] = pack_compute4(
            float_to_element<DTypeCompute>(
                sub_a[mmac_d][0] * element_to_float(beta_a[0])),
            float_to_element<DTypeCompute>(
                sub_a[mmac_d][1] * element_to_float(beta_a[1])),
            float_to_element<DTypeCompute>(
                sub_a[mmac_d][2] * element_to_float(beta_a[2])),
            float_to_element<DTypeCompute>(
                sub_a[mmac_d][3] * element_to_float(beta_a[3])));
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void compute_u(
    const Packed16x4<DTypeCompute> inv_b, const Packed16x4<DTypeCompute> residual_a[2],
    floatx4 u_c[2], Packed16x4<DTypeCompute> u_a[2],
    const c_repack::PackCtx& pack_ctx) {
#pragma unroll
    for (int mmac_d = 0; mmac_d < 2; ++mmac_d) {
        u_c[mmac_d] = zero4();
        mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(
            residual_a[mmac_d], inv_b, u_c[mmac_d]);
        u_a[mmac_d] =
            common_detail::c_to_a_compute<DTypeCompute, kMainCDLayout>(
                u_c[mmac_d], pack_ctx);
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void compute_and_store_output(
    const Packed16x4<DTypeCompute> mqk_b, DTypeCompute* out_ptr,
    int global_t0, int actual_len, int head_idx, int H,
    const floatx4 pq[2], const Packed16x4<DTypeCompute> u_a[2]) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;

#pragma unroll
    for (int mmac_d = 0; mmac_d < 2; ++mmac_d) {
        floatx4 corr = zero4();
        mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(
            u_a[mmac_d], mqk_b, corr);
        const int d_v = wave * 32 + mmac_d * 16 + (lane & 15);
#pragma unroll
        for (int elem = 0; elem < 4; ++elem) {
            const int t = arch::main_cd_column(lane, elem);
            if (t < actual_len) {
                const DTypeCompute out_value = float_to_element<DTypeCompute>(pq[mmac_d][elem] + corr[elem]);
                out_ptr[(static_cast<size_t>(global_t0 + t) * H * kDim) +
                        head_idx * kDim + d_v] = out_value;
            }
        }
    }
}

// Debug fallback for the state epilogue.
template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void update_state_tile_scalar(
    SharedStorageK2BV128T<DTypeCompute>& smem, int d_v_base, int d_k_base,
    const floatx4& delta) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int d_v = d_v_base + (lane & 15);
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const int d_k = d_k_base + (lane >> 4) + elem * 4;
        const int panel = d_k / kStatePanelCols;
        const int k_local = d_k % kStatePanelCols;
        const int lds_idx = memory::kmajor::element_index<
            memory::kmajor::Classic, DTypeCompute, 128, 128, 64, 4>(
                d_v, k_local);
        DTypeCompute* ptr = state_panel<DTypeCompute>(smem, panel) + lds_idx;
        const float next = fmaf(
            element_to_float(*ptr), smem.g_total_exp[d_k], delta[elem]);
        *ptr = float_to_element<DTypeCompute>(next);
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ DTypeCompute* state_dwordx4_ptr(
    SharedStorageK2BV128T<DTypeCompute>& smem, int d_v_base, int d_k_cmd,
    int lane) {
    const int d_v = d_v_base + (lane & 15);
    const int panel = d_k_cmd / kStatePanelCols;
    const int k_local = (d_k_cmd % kStatePanelCols) + (lane >> 4) * 8;
    const int lds_idx = memory::kmajor::element_index<
        memory::kmajor::Classic, DTypeCompute, 128, 128, 64, 4>(
            d_v, k_local);
    return state_panel<DTypeCompute>(smem, panel) + lds_idx;
}


template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void update_state_delta(
    SharedStorageK2BV128T<DTypeCompute>& smem, const Packed16x4<DTypeCompute> u_a[2],
    const c_repack::PackCtx& pack_ctx) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;

#pragma unroll
    for (int d_k_cmd = 0; d_k_cmd < kDim; d_k_cmd += 32) {
        const auto br = memory::mn_major::ds_read_m32x16_tile<
            memory::mn_major::MajorN128, DTypeCompute, 128, 16, 16, 4>(
                smem.k_restored, d_k_cmd, 0);
#if defined(FLASH_KDA_K2_SCALAR_STATE_UPDATE)
        const short* rs = reinterpret_cast<const short*>(&br);
        const Packed16x4<DTypeCompute> b0 = common_detail::pack_short4<DTypeCompute>(rs + 0);
        const Packed16x4<DTypeCompute> b1 = common_detail::pack_short4<DTypeCompute>(rs + 4);
#pragma unroll
        for (int mmac_d = 0; mmac_d < 2; ++mmac_d) {
            floatx4 c0 = zero4();
            floatx4 c1 = zero4();
            mmac_f32_16x16x16(u_a[mmac_d], b0, c0);
            mmac_f32_16x16x16(u_a[mmac_d], b1, c1);
            const int d_v_base = wave * 32 + mmac_d * 16;
            update_state_tile_scalar<DTypeCompute>(smem, d_v_base, d_k_cmd, c0);
            update_state_tile_scalar<DTypeCompute>(smem, d_v_base, d_k_cmd + 16, c1);
        }
#else
        // Source order issues g_total_exp and old-state reads before the
        // br-dependent MMACs.  aicc chooses waits and overlap; verify the
        // resulting schedule in ISA rather than inferring it from this code.
        const int lane = static_cast<int>(threadIdx.x) % kWave;
        const int g_base = d_k_cmd + (lane >> 4) * 8;
        const floatx4 g_lo =
            *reinterpret_cast<const floatx4*>(
                smem.g_total_exp + g_base);
        const floatx4 g_hi =
            *reinterpret_cast<const floatx4*>(
                smem.g_total_exp + g_base + 4);
        DTypeCompute* state_ptrs[2] = {
            state_dwordx4_ptr<DTypeCompute>(smem, wave * 32, d_k_cmd, lane),
            state_dwordx4_ptr<DTypeCompute>(smem, wave * 32 + 16, d_k_cmd, lane)};
        const uint32x4_t old_words[2] = {
            *reinterpret_cast<const uint32x4_t*>(state_ptrs[0]),
            *reinterpret_cast<const uint32x4_t*>(state_ptrs[1])};

        const short* rs = reinterpret_cast<const short*>(&br);
        const Packed16x4<DTypeCompute> b0 = common_detail::pack_short4<DTypeCompute>(rs + 0);
        const Packed16x4<DTypeCompute> b1 = common_detail::pack_short4<DTypeCompute>(rs + 4);
#pragma unroll
        for (int mmac_d = 0; mmac_d < 2; ++mmac_d) {
            floatx4 c0 = zero4();
            floatx4 c1 = zero4();
            mmac_f32_16x16x16(u_a[mmac_d], b0, c0);
            mmac_f32_16x16x16(u_a[mmac_d], b1, c1);
            const common_detail::DeltaPairShuffle shuffle =
                common_detail::issue_delta_pair_shuffle(c0, c1, pack_ctx);
            float delta8[8];
            common_detail::consume_delta_pair_shuffle(shuffle, pack_ctx, delta8);
            common_detail::store_state_dwordx4<DTypeCompute>(
                state_ptrs[mmac_d], old_words[mmac_d],
                delta8, g_lo, g_hi);
        }
#endif
    }
}

template <typename DTypeCompute = bf16_t, typename DTypeSSM = bf16_t, bool UseFP32Accumulator>
__device__ __forceinline__ void store_state(
    SharedStorageK2BV128T<DTypeCompute>& smem, void* state_ptr,
    int64_t outer_idx, int head_idx, int H) {
    if constexpr (UseFP32Accumulator) {
        const size_t state_offset =
            (static_cast<size_t>(outer_idx) * H + head_idx) * kDim * kDim;
        DTypeSSM* dst = reinterpret_cast<DTypeSSM*>(state_ptr) + state_offset;
        common_detail::store_fp32_state_coalesced<DTypeCompute, memory::kmajor::Classic, kDim, kStatePanelCols>(
                smem.state0, smem.state1, dst, 0);
    } else {
        const size_t state_offset =
            (static_cast<size_t>(outer_idx) * H + head_idx) * kDim * kDim;
        DTypeCompute* dst =
            reinterpret_cast<DTypeCompute*>(state_ptr) + state_offset;
        common_detail::store_compute_state_coalesced_dwordx4<DTypeCompute, memory::kmajor::Classic, kDim, kStatePanelCols>(
                smem.state0, smem.state1, dst, 0);
    }
}

template <typename DTypeCompute = bf16_t, typename DTypeSSM = bf16_t, bool HasStateOut, bool UseFP32Accumulator>
__device__ __forceinline__ void drain_state(
    SharedStorageK2BV128T<DTypeCompute>& smem, void* final_state_ptr,
    int state_idx, int head_idx, int H) {
    if constexpr (HasStateOut) {
        store_state<DTypeCompute, DTypeSSM, UseFP32Accumulator>(
            smem, final_state_ptr, state_idx, head_idx, H);
    }
}



using ChunkVgprLoads = ChunkVgprLoadsT<bf16_t>;
}  // namespace bv128_detail

template <int D, typename DTypeCompute, typename DTypeSSM,
          bool HasStateIn, bool HasStateOut, bool IsVarlen, bool HasIntermediateState>
__global__ __launch_bounds__(kThreads) void _flash_kda_fwd_recurrence(
    const DTypeCompute* v_ptr, const DTypeCompute* beta_ptr,
    const void* initial_state_ptr, void* final_state_ptr,
    DTypeCompute* out_ptr, void* workspace_ptr,
    int workspace_record_stride, int T_total, int H, int N,
    const int64_t* cu_seqlens_ptr,
    const int32_t* state_indices_ptr,
    void* intermediate_states_ptr) {
    constexpr bool UseFP32Accumulator = kUseFP32Accumulator<DTypeCompute, DTypeSSM>;
    static_assert(D == kDim, "gfx936 K2 currently requires D=128");
    const int seq_idx = static_cast<int>(blockIdx.x);
    const int head_idx = static_cast<int>(blockIdx.y);
    if (seq_idx >= N || head_idx >= H) return;

    int64_t bos = 0;
    int64_t eos = 0;
    int tile_base = 0;
    int64_t dump_base = 0;
    if constexpr (IsVarlen) {
        bos = cu_seqlens_ptr[seq_idx];
        eos = cu_seqlens_ptr[seq_idx + 1];
        for (int s = 0; s < seq_idx; ++s) {
            const int len =
                static_cast<int>(cu_seqlens_ptr[s + 1] - cu_seqlens_ptr[s]);
            tile_base += (len + kChunk - 1) / kChunk;
            if constexpr (HasIntermediateState) {
                dump_base += (len + 63) / 64;
            }
        }
    } else {
        const int T_seq = T_total / N;
        bos = static_cast<int64_t>(seq_idx) * T_seq;
        eos = bos + T_seq;
        tile_base = seq_idx * ((T_seq + kChunk - 1) / kChunk);
        if constexpr (HasIntermediateState) {
            dump_base = static_cast<int64_t>(seq_idx) *
                ((T_seq + 63) / 64);
        }
    }
    const int seq_len = static_cast<int>(eos - bos);
    const int t_tiles = (seq_len + kChunk - 1) / kChunk;
    int state_idx = seq_idx;
    if constexpr (HasStateIn) {
        if (state_indices_ptr != nullptr) {
            state_idx = static_cast<int>(state_indices_ptr[seq_idx]);
        }
    }

    __shared__ SharedStorageK2BV128T<DTypeCompute> smem;
    bv128_detail::initialize_state<DTypeCompute, DTypeSSM, HasStateIn, UseFP32Accumulator>(
        smem, initial_state_ptr, state_idx, head_idx, H);

    if (t_tiles == 0) {
        block_barrier();
        bv128_detail::drain_state<DTypeCompute, DTypeSSM, HasStateOut, UseFP32Accumulator>(
            smem, final_state_ptr, state_idx, head_idx, H);
        return;
    }

    if constexpr (HasIntermediateState) {
        bv128_detail::store_state<DTypeCompute, DTypeSSM, UseFP32Accumulator>(
            smem, intermediate_states_ptr, dump_base, head_idx, H);
    }

    const auto workspace = make_workspace_view<D, kChunk, DTypeCompute>(
        static_cast<const void*>(workspace_ptr), H, workspace_record_stride);

    const c_repack::PackCtx pack_ctx =
        c_repack::make_pack_ctx(static_cast<int>(threadIdx.x) % kWave);
    const int record_base = workspace.record_index(head_idx, tile_base);

    // Prologue: P_0 is the only outstanding async LDS batch.
    bv128_detail::issue_project_panels_async<DTypeCompute>(smem, workspace, record_base);
    async_mark();
    wait_async_mark<0>();
    block_barrier();

    // Steady state.  Entry owns a completed P_i and no outstanding mark.
    for (int chunk_idx = 0; chunk_idx + 1 < t_tiles; ++chunk_idx) {
        const int record = record_base + chunk_idx;
        const int global_t0 =
            static_cast<int>(bos) + chunk_idx * kChunk;
        const int actual_len = min(kChunk, seq_len - chunk_idx * kChunk);

        const bv128_detail::ChunkVgprLoadsT<DTypeCompute> loads =
            bv128_detail::issue_chunk_vgpr_loads<DTypeCompute>(
                v_ptr, beta_ptr, workspace, record, global_t0, actual_len,
                head_idx, H);
        floatx4 pk[2];
        floatx4 pq[2];
        bv128_detail::project_state<DTypeCompute>(smem, pk, pq);
        // Every wave has finished reading P_i and the old state before either
        // region can be overwritten.
        block_barrier();

        bv128_detail::issue_update_panels_async<DTypeCompute>(smem, workspace, record);
        async_mark();  // MU_i
        bv128_detail::issue_project_panels_async<DTypeCompute>(smem, workspace, record + 1);
        async_mark();  // MP_i+1

        Packed16x4<DTypeCompute> residual_a[2];
        bv128_detail::build_residual_a<DTypeCompute>(
            loads, actual_len, pk, residual_a, pack_ctx);

        floatx4 u_c[2];
        Packed16x4<DTypeCompute> u_a[2];
        bv128_detail::compute_u<DTypeCompute>(loads.inv_b, residual_a, u_c, u_a, pack_ctx);
        bv128_detail::compute_and_store_output<DTypeCompute>(
            loads.mqk_b, out_ptr, global_t0, actual_len, head_idx, H,
            pq, u_a);

        // Retire the older U_i batch while leaving P_i+1 in flight.
        wait_async_mark<1>();
        __syncthreads();
        bv128_detail::update_state_delta<DTypeCompute>(smem, u_a, pack_ctx);

        // The same CTA barrier protects completed state writes/U reads and
        // publishes P_i+1 to every wave.
        wait_async_mark<0>();
        block_barrier();
        if constexpr (HasIntermediateState) {
            constexpr int kDumpTiles = 4;
            const int completed_tiles = chunk_idx + 1;
            if (completed_tiles % kDumpTiles == 0 &&
                completed_tiles < t_tiles) {
                bv128_detail::store_state<DTypeCompute, DTypeSSM, UseFP32Accumulator>(
                    smem, intermediate_states_ptr,
                    dump_base + completed_tiles / kDumpTiles,
                    head_idx, H);
            }
        }
    }

    // Last chunk: no P_next batch and therefore no wait_async_mark<1>().
    const int last_chunk = t_tiles - 1;
    const int last_record = record_base + last_chunk;
    const int last_global_t0 =
        static_cast<int>(bos) + last_chunk * kChunk;
    const int last_actual_len =
        min(kChunk, seq_len - last_chunk * kChunk);

    const bv128_detail::ChunkVgprLoadsT<DTypeCompute> last_loads =
        bv128_detail::issue_chunk_vgpr_loads<DTypeCompute>(
            v_ptr, beta_ptr, workspace, last_record,
            last_global_t0, last_actual_len, head_idx, H);
    floatx4 last_pk[2];
    floatx4 last_pq[2];
    bv128_detail::project_state<DTypeCompute>(smem, last_pk, last_pq);
    block_barrier();

    bv128_detail::issue_update_panels_async<DTypeCompute>(smem, workspace, last_record);
    async_mark();  // MU_last

    Packed16x4<DTypeCompute> last_residual_a[2];
    bv128_detail::build_residual_a<DTypeCompute>(
        last_loads, last_actual_len, last_pk, last_residual_a, pack_ctx);

    floatx4 last_u_c[2];
    Packed16x4<DTypeCompute> last_u_a[2];
    bv128_detail::compute_u<DTypeCompute>(
        last_loads.inv_b, last_residual_a, last_u_c, last_u_a, pack_ctx);
    bv128_detail::compute_and_store_output<DTypeCompute>(
        last_loads.mqk_b, out_ptr, last_global_t0, last_actual_len,
        head_idx, H, last_pq, last_u_a);

    wait_async_mark<0>();
    block_barrier();
    bv128_detail::update_state_delta<DTypeCompute>(smem, last_u_a, pack_ctx);
    block_barrier();
    bv128_detail::drain_state<DTypeCompute, DTypeSSM, HasStateOut, UseFP32Accumulator>(
        smem, final_state_ptr, state_idx, head_idx, H);
}

}  // namespace k2
}  // namespace gfx936
