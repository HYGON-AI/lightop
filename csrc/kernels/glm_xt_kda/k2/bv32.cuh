// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/k2/bv32.cuh
// Original SHA256: 57c041d2e3f91f8fe34374f616e46fa27e16a8bd1a14d33099a170b32e34b353
#pragma once

#include "common.cuh"
#include <type_traits>

namespace lightop::glm_xt_kda_detail {
namespace k2 {

template <typename DTypeCompute>
struct SharedStorageK2BV32T {
    static constexpr bool kUseFP32Accumulator = false;
    alignas(1024) DTypeCompute state0[kBV32StatePanelElems];
    alignas(1024) DTypeCompute state1[kBV32StatePanelElems];
    alignas(1024) DTypeCompute k_decayed[kTileElems];
    alignas(1024) DTypeCompute q_decayed[kTileElems];
    alignas(1024) DTypeCompute k_restored[kTileElems];
    alignas(128) float g_total_exp[kDim];
    alignas(1024) float pk_partial[kProjectFragmentElems];
    alignas(1024) float pq_partial[kProjectFragmentElems];
};

static_assert(kDim % kBV32 == 0, "gfx936 K2 BV32 must divide D");
static_assert(
    memory::kmajor::is_supported_v<
        memory::kmajor::Classic, bf16_t, kBV32, 128, 64, 4>,
    "gfx936 K2 BV32 Classic state layout is unsupported");
static_assert(sizeof(SharedStorageK2BV32T<bf16_t>) == 29 * 1024,
              "gfx936 K2 BV32 SharedStorage must stay at 29 KiB");
static_assert(sizeof(SharedStorageK2BV32T<bf16_t>) <= 32 * 1024,
              "gfx936 K2 BV32 SharedStorage exceeds 32 KiB");

static_assert(
    common_detail::fp32_store_pair_layout_supported<
        memory::kmajor::Classic, kBV32, kStatePanelCols>(),
    "gfx936 K2 BV32 FP32 store requires row-pair LDS spacing of 512 B");

// FP32 accumulator with a compute-type MMAC mirror, as in the BV16 specialization.
template <typename DTypeCompute>
struct SharedStorageK2BV32FP32T : SharedStorageK2BV32T<DTypeCompute> {
    static constexpr bool kUseFP32Accumulator = true;
    float state_fp32[2 * kBV32StatePanelElems];
};
static_assert(sizeof(SharedStorageK2BV32FP32T<bf16_t>) <= 64 * 1024);

using SharedStorageK2BV32 = SharedStorageK2BV32T<bf16_t>;
static_assert(sizeof(SharedStorageK2BV32T<fp16_t>) == sizeof(SharedStorageK2BV32));
using SharedStorageK2BV32FP32 = SharedStorageK2BV32FP32T<bf16_t>;
static_assert(sizeof(SharedStorageK2BV32FP32T<fp16_t>) == sizeof(SharedStorageK2BV32FP32));
namespace bv32_detail {

template <typename DTypeCompute>
struct ChunkVgprLoadsT {
    uint32_t beta_raw_bits;
    uint32_t v_raw_bits[4];
    Packed16x4<DTypeCompute> inv_b;
    Packed16x4<DTypeCompute> mqk_b;
};

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ ChunkVgprLoadsT<DTypeCompute> issue_chunk_vgpr_loads(
    const DTypeCompute* v_ptr, const DTypeCompute* beta_ptr,
    const ConstWorkspaceView<kDim, kChunk, DTypeCompute>& workspace,
    int record, int global_t0, int actual_len, int head_idx, int H,
    int d_v_block_base) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int d_v_tile = wave >> 1;
    const int d_v =
        d_v_block_base + d_v_tile * 16 + (lane & 15);
    ChunkVgprLoadsT<DTypeCompute> loads;

    loads.beta_raw_bits = common_detail::issue_beta_raw_load<DTypeCompute>(
        beta_ptr, global_t0, actual_len, head_idx, H);
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const int t = arch::main_cd_column(lane, elem);
        loads.v_raw_bits[elem] = common_detail::issue_v_raw_load<DTypeCompute>(
            v_ptr, global_t0, actual_len, head_idx, H, d_v, t);
    }

    loads.inv_b =
        common_detail::issue_lm_b_raw_load<DTypeCompute>(workspace.inv(record));
    loads.mqk_b =
        common_detail::issue_lm_b_raw_load<DTypeCompute>(workspace.mqk(record));
    return loads;
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ DTypeCompute* state_panel(
    Storage& smem, int panel) {
    return panel == 0 ? smem.state0 : smem.state1;
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ const DTypeCompute* state_panel(
    const Storage& smem, int panel) {
    return panel == 0 ? smem.state0 : smem.state1;
}

template <typename DTypeCompute = bf16_t, typename DTypeSSM = bf16_t, bool HasStateIn, bool UseFP32Accumulator, typename Storage>
__device__ __forceinline__ void initialize_state(
    Storage& smem, const void* initial_state_ptr,
    int state_idx, int head_idx, int H, int d_v_block_base) {
    const int tid = static_cast<int>(threadIdx.x);
    const size_t state_offset =
        (static_cast<size_t>(state_idx) * H + head_idx) * kDim * kDim;

    if constexpr (!HasStateIn) {
        for (int x = tid; x < kBV32StatePanelElems; x += kThreads) {
            smem.state0[x] = element_from_bits<DTypeCompute>(0);
            smem.state1[x] = element_from_bits<DTypeCompute>(0);
            if constexpr (UseFP32Accumulator) {
                smem.state_fp32[x] = 0.0f;
                smem.state_fp32[kBV32StatePanelElems + x] = 0.0f;
            }
        }
        block_barrier();
    } else if constexpr (!UseFP32Accumulator) {
        auto* src = const_cast<DTypeCompute*>(
            reinterpret_cast<const DTypeCompute*>(initial_state_ptr) +
            state_offset + static_cast<size_t>(d_v_block_base) * kDim);
        memory::kmajor::prefetch_panel<
            memory::kmajor::Classic, DTypeCompute, kBV32, 128, 64, 4>(
                smem.state0, src, 128, 0);
        memory::kmajor::prefetch_panel<
            memory::kmajor::Classic, DTypeCompute, kBV32, 128, 64, 4>(
                smem.state1, src, 128, 1);
        block_barrier();
    } else {
        const DTypeSSM* src =
            reinterpret_cast<const DTypeSSM*>(initial_state_ptr) + state_offset;
        for (int x = tid; x < kBV32 * kDim; x += kThreads) {
            const int d_v_local = x / kDim;
            const int d_k = x % kDim;
            const int panel = d_k / kStatePanelCols;
            const int k_local = d_k % kStatePanelCols;
            const int lds_idx = memory::kmajor::element_index<
                memory::kmajor::Classic, DTypeCompute, kBV32, 128, 64, 4>(
                    d_v_local, k_local);
            const size_t src_idx =
                static_cast<size_t>(d_v_block_base + d_v_local) * kDim + d_k;
            state_panel<DTypeCompute>(smem, panel)[lds_idx] =
                float_to_element<DTypeCompute>(element_to_float(src[src_idx]));
            smem.state_fp32[panel * kBV32StatePanelElems + lds_idx] = element_to_float(src[src_idx]);
        }
        block_barrier();
    }
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ void issue_project_panels_async(
    Storage& smem,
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

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ void issue_update_panels_async(
    Storage& smem,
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

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ void project_state_partials(
    Storage& smem, floatx4& pk, floatx4& pq) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int d_v_tile = wave >> 1;
    const int bk_half = wave & 1;
    pk = zero4();
    pq = zero4();

#pragma unroll
    for (int k_local = 0; k_local < 64; k_local += 32) {
        const int k_global = bk_half * 64 + k_local;
        const auto kv = memory::kmajor::ds_read_mmac_tile<
            memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
                smem.k_decayed, 0, k_global);
        const auto hv = memory::kmajor::ds_read_mmac_tile<
            memory::kmajor::Classic, DTypeCompute, kBV32, 128, 64, 4>(
                state_panel<DTypeCompute>(smem, bk_half), d_v_tile * 16, k_local);
        const auto qv = memory::kmajor::ds_read_mmac_tile<
            memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
                smem.q_decayed, 0, k_global);

        const Packed16x4<DTypeCompute> k0 = {kv[0], kv[1]};
        const Packed16x4<DTypeCompute> k1 = {kv[2], kv[3]};
        const Packed16x4<DTypeCompute> q0 = {qv[0], qv[1]};
        const Packed16x4<DTypeCompute> q1 = {qv[2], qv[3]};
        const Packed16x4<DTypeCompute> h0 = {hv[0], hv[1]};
        const Packed16x4<DTypeCompute> h1 = {hv[2], hv[3]};

        mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h0, k0, pk);
        mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h0, q0, pq);
        mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h1, k1, pk);
        mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(h1, q1, pq);
    }

    const int tid = static_cast<int>(threadIdx.x);
    *reinterpret_cast<floatx4*>(smem.pk_partial + tid * 4) = pk;
    *reinterpret_cast<floatx4*>(smem.pq_partial + tid * 4) = pq;
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ void reduce_project_partials(
    Storage& smem, floatx4& pk, floatx4& pq) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int bk_half = wave & 1;
    const int peer_tid = (wave ^ 1) * kWave + lane;
    const floatx4 peer_pk =
        *reinterpret_cast<const floatx4*>(
            smem.pk_partial + peer_tid * 4);
    floatx4 peer_pq = zero4();
    if (bk_half == 0) {
        peer_pq =
            *reinterpret_cast<const floatx4*>(
                smem.pq_partial + peer_tid * 4);
    }
    wait_lds();

#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        pk[elem] =
            bk_half == 0 ? pk[elem] + peer_pk[elem]
                         : peer_pk[elem] + pk[elem];
        if (bk_half == 0) {
            pq[elem] += peer_pq[elem];
        }
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ Packed16x4<DTypeCompute> build_residual_a(
    const ChunkVgprLoadsT<DTypeCompute>& loads, int actual_len, const floatx4& pk,
    const c_repack::PackCtx& pack_ctx) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    DTypeCompute beta_source = element_from_bits<DTypeCompute>(0);
    if (lane < actual_len) {
        const DTypeCompute beta_raw = element_from_bits<DTypeCompute>(
            static_cast<uint16_t>(loads.beta_raw_bits));
        beta_source = float_to_element<DTypeCompute>(
            sigmoid_exp2(element_to_float(beta_raw)));
    }

    DTypeCompute beta_a[4];
    common_detail::broadcast_beta_active<DTypeCompute>(beta_source, beta_a);
    c_repack::CFragF32 sub_c;
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const DTypeCompute v = element_from_bits<DTypeCompute>(
            static_cast<uint16_t>(loads.v_raw_bits[elem]));
        sub_c.v[elem] = element_to_float(v) - pk[elem];
    }
    const c_repack::CFragF32 sub_a =
        common_detail::c_to_a_f32<kMainCDLayout>(sub_c, pack_ctx);
    return pack_compute4(
        float_to_element<DTypeCompute>(sub_a.v[0] * element_to_float(beta_a[0])),
        float_to_element<DTypeCompute>(sub_a.v[1] * element_to_float(beta_a[1])),
        float_to_element<DTypeCompute>(sub_a.v[2] * element_to_float(beta_a[2])),
        float_to_element<DTypeCompute>(sub_a.v[3] * element_to_float(beta_a[3])));
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ Packed16x4<DTypeCompute> compute_u(
    const Packed16x4<DTypeCompute> inv_b, const Packed16x4<DTypeCompute> residual_a,
    const c_repack::PackCtx& pack_ctx) {
    floatx4 u_c = zero4();
    mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(
        residual_a, inv_b, u_c);
    return common_detail::c_to_a_compute<DTypeCompute, kMainCDLayout>(u_c, pack_ctx);
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void compute_and_store_output(
    const Packed16x4<DTypeCompute> mqk_b, DTypeCompute* out_ptr,
    int global_t0, int actual_len, int head_idx, int H,
    int d_v_block_base, const floatx4& pq, const Packed16x4<DTypeCompute> u_a) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int bk_half = wave & 1;
    if (bk_half != 0) {
        return;
    }

    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int d_v_tile = wave >> 1;
    floatx4 corr = zero4();
    mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(u_a, mqk_b, corr);
    const int d_v =
        d_v_block_base + d_v_tile * 16 + (lane & 15);
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const int t = arch::main_cd_column(lane, elem);
        if (t < actual_len) {
            const DTypeCompute out_value = float_to_element<DTypeCompute>(pq[elem] + corr[elem]);
            out_ptr[(static_cast<size_t>(global_t0 + t) * H * kDim) +
                    head_idx * kDim + d_v] = out_value;
        }
    }
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ void update_state_tile_scalar(
    Storage& smem, int d_v_base, int d_k_base,
    const floatx4& delta) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int d_v_local = d_v_base + (lane & 15);
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const int d_k = d_k_base + (lane >> 4) + elem * 4;
        const int panel = d_k / kStatePanelCols;
        const int k_local = d_k % kStatePanelCols;
        const int lds_idx = memory::kmajor::element_index<
            memory::kmajor::Classic, DTypeCompute, kBV32, 128, 64, 4>(
                d_v_local, k_local);
        DTypeCompute* ptr = state_panel<DTypeCompute>(smem, panel) + lds_idx;
        const int fp32_idx = panel * kBV32StatePanelElems + lds_idx;
        float old;
        if constexpr (Storage::kUseFP32Accumulator) old = smem.state_fp32[fp32_idx];
        else old = element_to_float(*ptr);
        const float next = fmaf(old, smem.g_total_exp[d_k], delta[elem]);
        if constexpr (Storage::kUseFP32Accumulator) smem.state_fp32[fp32_idx] = next;
        *ptr = float_to_element<DTypeCompute>(next);
    }
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ DTypeCompute* state_dwordx4_ptr(
    Storage& smem, int d_v_base, int d_k_cmd,
    int lane) {
    const int d_v_local = d_v_base + (lane & 15);
    const int panel = d_k_cmd / kStatePanelCols;
    const int k_local = (d_k_cmd % kStatePanelCols) + (lane >> 4) * 8;
    const int lds_idx = memory::kmajor::element_index<
        memory::kmajor::Classic, DTypeCompute, kBV32, 128, 64, 4>(
            d_v_local, k_local);
    return state_panel<DTypeCompute>(smem, panel) + lds_idx;
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ void update_state_delta(
    Storage& smem, const Packed16x4<DTypeCompute> u_a,
    const c_repack::PackCtx& pack_ctx) {
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int d_v_tile = wave >> 1;
    const int bk_half = wave & 1;
    const int d_k_begin = bk_half * 64;

#pragma unroll
    for (int d_k_cmd = d_k_begin;
         d_k_cmd < d_k_begin + 64;
         d_k_cmd += 32) {
        const auto br = memory::mn_major::ds_read_m32x16_tile<
            memory::mn_major::MajorN128, DTypeCompute, 128, 16, 16, 4>(
                smem.k_restored, d_k_cmd, 0);
#if defined(FLASH_KDA_K2_SCALAR_STATE_UPDATE)
        const short* rs = reinterpret_cast<const short*>(&br);
        const Packed16x4<DTypeCompute> b0 = common_detail::pack_short4<DTypeCompute>(rs + 0);
        const Packed16x4<DTypeCompute> b1 = common_detail::pack_short4<DTypeCompute>(rs + 4);
        floatx4 c0 = zero4();
        floatx4 c1 = zero4();
        mmac_f32_16x16x16(u_a, b0, c0);
        mmac_f32_16x16x16(u_a, b1, c1);
        const int d_v_base = d_v_tile * 16;
        update_state_tile_scalar<DTypeCompute>(smem, d_v_base, d_k_cmd, c0);
        update_state_tile_scalar<DTypeCompute>(smem, d_v_base, d_k_cmd + 16, c1);
#else
        const int lane = static_cast<int>(threadIdx.x) % kWave;
        const int g_base = d_k_cmd + (lane >> 4) * 8;
        const floatx4 g_lo =
            *reinterpret_cast<const floatx4*>(
                smem.g_total_exp + g_base);
        const floatx4 g_hi =
            *reinterpret_cast<const floatx4*>(
                smem.g_total_exp + g_base + 4);
        DTypeCompute* state_ptr =
            state_dwordx4_ptr<DTypeCompute>(
                smem, d_v_tile * 16, d_k_cmd, lane);
        const uint32x4_t old_words =
            *reinterpret_cast<const uint32x4_t*>(state_ptr);

        const short* rs = reinterpret_cast<const short*>(&br);
        const Packed16x4<DTypeCompute> b0 = common_detail::pack_short4<DTypeCompute>(rs + 0);
        const Packed16x4<DTypeCompute> b1 = common_detail::pack_short4<DTypeCompute>(rs + 4);
        floatx4 c0 = zero4();
        floatx4 c1 = zero4();
        mmac_f32_16x16x16(u_a, b0, c0);
        mmac_f32_16x16x16(u_a, b1, c1);
        const common_detail::DeltaPairShuffle shuffle =
            common_detail::issue_delta_pair_shuffle(c0, c1, pack_ctx);
        float delta8[8];
        common_detail::consume_delta_pair_shuffle(shuffle, pack_ctx, delta8);
        if constexpr (Storage::kUseFP32Accumulator) {
            const int panel = d_k_cmd / kStatePanelCols;
            const int base = panel * kBV32StatePanelElems +
                static_cast<int>(state_ptr - state_panel<DTypeCompute>(smem, panel));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float decay = i < 4 ? g_lo[i] : g_hi[i - 4];
                const float next = fmaf(smem.state_fp32[base + i], decay, delta8[i]);
                smem.state_fp32[base + i] = next;
                state_ptr[i] = float_to_element<DTypeCompute>(next);
            }
        } else {
            common_detail::store_state_dwordx4<DTypeCompute>(
                state_ptr, old_words, delta8, g_lo, g_hi);
        }
#endif
    }
}

template <typename DTypeCompute = bf16_t, typename DTypeSSM = bf16_t, bool UseFP32Accumulator, typename Storage>
__device__ __forceinline__ void store_state(
    Storage& smem, void* state_ptr,
    int64_t outer_idx, int head_idx, int H, int d_v_block_base) {
    if constexpr (UseFP32Accumulator) {
        const size_t state_offset =
            (static_cast<size_t>(outer_idx) * H + head_idx) * kDim * kDim;
        DTypeSSM* dst =
            reinterpret_cast<DTypeSSM*>(state_ptr) + state_offset;
        const int tid = static_cast<int>(threadIdx.x);
        for (int x = tid; x < kBV32 * kDim; x += kThreads) {
            const int row = x / kDim;
            const int col = x % kDim;
            const int panel = col / kStatePanelCols;
            const int lds_idx = memory::kmajor::element_index<
                memory::kmajor::Classic, DTypeCompute, kBV32, 128, 64, 4>(
                    row, col % kStatePanelCols);
            dst[static_cast<size_t>(d_v_block_base + row) * kDim + col] =
                float_to_element<DTypeSSM>(smem.state_fp32[panel * kBV32StatePanelElems + lds_idx]);
        }
    } else {
        const size_t state_offset =
            (static_cast<size_t>(outer_idx) * H + head_idx) * kDim * kDim;
        DTypeCompute* dst =
            reinterpret_cast<DTypeCompute*>(state_ptr) + state_offset;
        common_detail::store_compute_state_coalesced_b64_pairs<DTypeCompute, memory::kmajor::Classic, kBV32, kStatePanelCols>(
                smem.state0, smem.state1, dst, d_v_block_base);
    }
}

template <typename DTypeCompute = bf16_t, typename DTypeSSM = bf16_t, bool HasStateOut, bool UseFP32Accumulator, typename Storage>
__device__ __forceinline__ void drain_state(
    Storage& smem, void* final_state_ptr,
    int state_idx, int head_idx, int H, int d_v_block_base) {
    if constexpr (HasStateOut) {
        store_state<DTypeCompute, DTypeSSM, UseFP32Accumulator>(
            smem, final_state_ptr, state_idx, head_idx, H,
            d_v_block_base);
    }
}



using ChunkVgprLoads = ChunkVgprLoadsT<bf16_t>;
}  // namespace bv32_detail

template <int D, typename DTypeCompute, typename DTypeSSM,
          bool HasStateIn, bool HasStateOut, bool IsVarlen, bool HasIntermediateState>
__global__ __launch_bounds__(kThreads)
void _flash_kda_fwd_recurrence_bv32(
    const DTypeCompute* v_ptr, const DTypeCompute* beta_ptr,
    const void* initial_state_ptr, void* final_state_ptr,
    DTypeCompute* out_ptr, void* workspace_ptr,
    int workspace_record_stride, int T_total, int H, int N,
    const int64_t* cu_seqlens_ptr,
    const int32_t* state_indices_ptr,
    void* intermediate_states_ptr) {
    constexpr bool UseFP32Accumulator = kUseFP32Accumulator<DTypeCompute, DTypeSSM>;
    static_assert(D == kDim, "gfx936 K2 BV32 currently requires D=128");
    const int linear_block = static_cast<int>(blockIdx.x);
    const int d_v_block = linear_block % kBV32Splits;
    const int seq_idx = linear_block / kBV32Splits;
    const int head_idx = static_cast<int>(blockIdx.y);
    if (seq_idx >= N || head_idx >= H) return;
    const int d_v_block_base = d_v_block * kBV32;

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

    using Storage = typename std::conditional<UseFP32Accumulator,
        SharedStorageK2BV32FP32T<DTypeCompute>, SharedStorageK2BV32T<DTypeCompute>>::type;
    __shared__ Storage smem;
    bv32_detail::initialize_state<DTypeCompute, DTypeSSM, HasStateIn, UseFP32Accumulator>(
        smem, initial_state_ptr, state_idx, head_idx, H, d_v_block_base);

    if (t_tiles == 0) {
        block_barrier();
        bv32_detail::drain_state<DTypeCompute, DTypeSSM, HasStateOut, UseFP32Accumulator>(
            smem, final_state_ptr, state_idx, head_idx, H, d_v_block_base);
        return;
    }

    if constexpr (HasIntermediateState) {
        bv32_detail::store_state<DTypeCompute, DTypeSSM, UseFP32Accumulator>(
            smem, intermediate_states_ptr, dump_base, head_idx, H,
            d_v_block_base);
    }

    const auto workspace = make_workspace_view<D, kChunk, DTypeCompute>(
        static_cast<const void*>(workspace_ptr), H, workspace_record_stride);
    const c_repack::PackCtx pack_ctx =
        c_repack::make_pack_ctx(static_cast<int>(threadIdx.x) % kWave);
    const int record_base = workspace.record_index(head_idx, tile_base);

    bv32_detail::issue_project_panels_async<DTypeCompute>(
        smem, workspace, record_base);
    async_mark();
    wait_async_mark<0>();
    block_barrier();

    for (int chunk_idx = 0; chunk_idx + 1 < t_tiles; ++chunk_idx) {
        const int record = record_base + chunk_idx;
        const int global_t0 =
            static_cast<int>(bos) + chunk_idx * kChunk;
        const int actual_len =
            min(kChunk, seq_len - chunk_idx * kChunk);

        const bv32_detail::ChunkVgprLoadsT<DTypeCompute> loads =
            bv32_detail::issue_chunk_vgpr_loads<DTypeCompute>(
                v_ptr, beta_ptr, workspace, record, global_t0, actual_len,
                head_idx, H, d_v_block_base);
        floatx4 pk;
        floatx4 pq;
        bv32_detail::project_state_partials<DTypeCompute>(smem, pk, pq);
        // This existing post-projection barrier also publishes the FP32
        // pairwise-reduction scratch and retires all old-state/P_i reads.
        block_barrier();
        bv32_detail::reduce_project_partials<DTypeCompute>(smem, pk, pq);

        bv32_detail::issue_update_panels_async<DTypeCompute>(smem, workspace, record);
        async_mark();
        bv32_detail::issue_project_panels_async<DTypeCompute>(
            smem, workspace, record + 1);
        async_mark();

        const Packed16x4<DTypeCompute> residual_a =
            bv32_detail::build_residual_a<DTypeCompute>(
                loads, actual_len, pk, pack_ctx);
        const Packed16x4<DTypeCompute> u_a =
            bv32_detail::compute_u<DTypeCompute>(loads.inv_b, residual_a, pack_ctx);
        bv32_detail::compute_and_store_output<DTypeCompute>(
            loads.mqk_b, out_ptr, global_t0, actual_len, head_idx, H,
            d_v_block_base, pq, u_a);

        wait_async_mark<1>();
        __syncthreads();
        bv32_detail::update_state_delta<DTypeCompute>(smem, u_a, pack_ctx);

        // Besides publishing state/P_i+1, this prevents a fast wave from
        // overwriting reduction scratch still being consumed by its peer.
        wait_async_mark<0>();
        block_barrier();
        if constexpr (HasIntermediateState) {
            constexpr int kDumpTiles = 4;
            const int completed_tiles = chunk_idx + 1;
            if (completed_tiles % kDumpTiles == 0 &&
                completed_tiles < t_tiles) {
                bv32_detail::store_state<DTypeCompute, DTypeSSM, UseFP32Accumulator>(
                    smem, intermediate_states_ptr,
                    dump_base + completed_tiles / kDumpTiles,
                    head_idx, H, d_v_block_base);
            }
        }
    }

    const int last_chunk = t_tiles - 1;
    const int last_record = record_base + last_chunk;
    const int last_global_t0 =
        static_cast<int>(bos) + last_chunk * kChunk;
    const int last_actual_len =
        min(kChunk, seq_len - last_chunk * kChunk);

    const bv32_detail::ChunkVgprLoadsT<DTypeCompute> last_loads =
        bv32_detail::issue_chunk_vgpr_loads<DTypeCompute>(
            v_ptr, beta_ptr, workspace, last_record,
            last_global_t0, last_actual_len, head_idx, H, d_v_block_base);
    floatx4 last_pk;
    floatx4 last_pq;
    bv32_detail::project_state_partials<DTypeCompute>(smem, last_pk, last_pq);
    block_barrier();
    bv32_detail::reduce_project_partials<DTypeCompute>(smem, last_pk, last_pq);

    bv32_detail::issue_update_panels_async<DTypeCompute>(
        smem, workspace, last_record);
    async_mark();

    const Packed16x4<DTypeCompute> last_residual_a =
        bv32_detail::build_residual_a<DTypeCompute>(
            last_loads, last_actual_len, last_pk, pack_ctx);
    const Packed16x4<DTypeCompute> last_u_a =
        bv32_detail::compute_u<DTypeCompute>(
            last_loads.inv_b, last_residual_a, pack_ctx);
    bv32_detail::compute_and_store_output<DTypeCompute>(
        last_loads.mqk_b, out_ptr, last_global_t0, last_actual_len,
        head_idx, H, d_v_block_base, last_pq, last_u_a);

    wait_async_mark<0>();
    block_barrier();
    bv32_detail::update_state_delta<DTypeCompute>(smem, last_u_a, pack_ctx);
    block_barrier();
    bv32_detail::drain_state<DTypeCompute, DTypeSSM, HasStateOut, UseFP32Accumulator>(
        smem, final_state_ptr, state_idx, head_idx, H, d_v_block_base);
}

}  // namespace k2
}  // namespace gfx936
