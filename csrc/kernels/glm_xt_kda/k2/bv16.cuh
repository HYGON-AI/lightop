// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/k2/bv16.cuh
// Original SHA256: da462db7867e9cbfda5066a58da2d38e35b8dc5d5db8fe0b6d3ac66d271484a0
#pragma once

#include "common.cuh"
#include <type_traits>

namespace lightop::glm_xt_kda_detail {
namespace k2 {

inline constexpr int kBV16PStages = 2;
inline constexpr int kBV16MUStages = 2;
inline constexpr int kBV16PqLeaderWave = 2;
inline constexpr int kBV16OutputWave = 1;
// Uses the A->B window to prepare the next beta, then publishes it into the
// dedicated beta_c buffer before the next barrier A.  beta_c must not share
// storage with u_a: every wave reads u_a right after barrier B, with no
// barrier before the beta wave's next-tile store.
inline constexpr int kBV16BetaWave = 3;
inline constexpr int kBV16PeerFragments = 3;
inline constexpr int kBV16WaveFragmentElems = kWave * 4;
// The Pq handoff uses the output wave's own pq_peer slot (the slot that
// project_state_partials fills with that wave's partial every tile).  The
// handoff read after barrier B and the next tile's partial store then belong
// to one wave, so program order (load_pq_handoff waits for LDS) is enough.
inline constexpr int kBV16HandoffSlot =
    kBV16OutputWave < kBV16PqLeaderWave ? kBV16OutputWave : kBV16OutputWave - 1;
static_assert(kBV16OutputWave != kBV16PqLeaderWave,
              "the output wave must have its own Pq peer slot");
static_assert(kBV16HandoffSlot >= 0 && kBV16HandoffSlot < kBV16PeerFragments);

__device__ __forceinline__ int wave_id() {
    return __builtin_amdgcn_readfirstlane(
        static_cast<int>(threadIdx.x) / kWave);
}

// The recurrent state lives in VGPRs (see bv16_detail::StateRegs); LDS holds
// only the workspace panels and the cross-wave projection/U exchange.
template <typename DTypeCompute>
struct alignas(1024) SharedStorageK2BV16T {
    static constexpr bool kUseFP32Accumulator = false;
    alignas(1024) DTypeCompute p_k[kBV16PStages * kTileElems];
    alignas(1024) DTypeCompute p_q[kBV16PStages * kTileElems];
    alignas(1024) DTypeCompute mu_k[kBV16MUStages * kTileElems];
    alignas(1024) float pk_peer[
        kBV16PeerFragments * kBV16WaveFragmentElems];
    alignas(1024) float pq_peer[
        kBV16PeerFragments * kBV16WaveFragmentElems];
    alignas(128) float g[kBV16MUStages * kDim];
    alignas(8) Packed16x4<DTypeCompute> u_a[kWave];
    alignas(8) Packed16x4<DTypeCompute> beta_c[kWave];
};

static_assert(kDim % kBV16 == 0, "gfx936 K2 BV16 must divide D");
static_assert(
    memory::kmajor::is_supported_v<
        memory::kmajor::WideK, bf16_t, kBV16, 128, 128, 4>,
    "gfx936 K2 BV16 WideK projection panel layout is unsupported");
static_assert(offsetof(SharedStorageK2BV16T<bf16_t>, p_k) == 0);
static_assert(offsetof(SharedStorageK2BV16T<bf16_t>, p_q) == 8 * 1024);
static_assert(offsetof(SharedStorageK2BV16T<bf16_t>, mu_k) == 16 * 1024);
static_assert(offsetof(SharedStorageK2BV16T<bf16_t>, pk_peer) == 24 * 1024);
static_assert(offsetof(SharedStorageK2BV16T<bf16_t>, pq_peer) == 27 * 1024);
static_assert(offsetof(SharedStorageK2BV16T<bf16_t>, g) == 30 * 1024);
static_assert(offsetof(SharedStorageK2BV16T<bf16_t>, u_a) == 31 * 1024);
static_assert(offsetof(SharedStorageK2BV16T<bf16_t>, beta_c) == 31 * 1024 + 512);
static_assert(sizeof(SharedStorageK2BV16T<bf16_t>) == 32 * 1024,
              "gfx936 K2 BV16 SharedStorage must stay at 32 KiB");
static_assert(sizeof(SharedStorageK2BV16T<bf16_t>) <= 64 * 1024,
              "gfx936 K2 BV16 SharedStorage exceeds 64 KiB");

// Keep an FP32 recurrent accumulator for mixed or FP32 state. Each thread
// owns eight FP32 values next to the packed compute-type MMAC mirror.
template <typename DTypeCompute>
struct SharedStorageK2BV16FP32T : SharedStorageK2BV16T<DTypeCompute> {
    static constexpr bool kUseFP32Accumulator = true;
};
static_assert(sizeof(SharedStorageK2BV16FP32T<bf16_t>) <= 64 * 1024);

using SharedStorageK2BV16 = SharedStorageK2BV16T<bf16_t>;
static_assert(sizeof(SharedStorageK2BV16T<fp16_t>) == sizeof(SharedStorageK2BV16));
using SharedStorageK2BV16FP32 = SharedStorageK2BV16FP32T<bf16_t>;
static_assert(sizeof(SharedStorageK2BV16FP32T<fp16_t>) == sizeof(SharedStorageK2BV16FP32));
namespace bv16_detail {

template <typename DTypeCompute>
struct Wave0ChunkLoadsT {
    uint32_t v_raw_bits[4];
    Packed16x4<DTypeCompute> inv_b;
};

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ Wave0ChunkLoadsT<DTypeCompute> issue_wave0_chunk_loads(
    const DTypeCompute* v_ptr,
    const ConstWorkspaceView<kDim, kChunk, DTypeCompute>& workspace,
    int record, int global_t0, int actual_len, int head_idx, int H,
    int d_v_block_base) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int d_v = d_v_block_base + (lane & 15);
    Wave0ChunkLoadsT<DTypeCompute> loads;
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const int t = arch::main_cd_column(lane, elem);
        loads.v_raw_bits[elem] = common_detail::issue_v_raw_load<DTypeCompute>(
            v_ptr, global_t0, actual_len, head_idx, H, d_v, t);
    }
    loads.inv_b = common_detail::issue_lm_b_raw_load<DTypeCompute>(
        workspace.inv(record));
    return loads;
}

// Consume a previously issued beta raw load and pack the C-layout fragment.
// Keeping this separate from the LDS publish lets wave3 prepare beta_{i+1}
// in tile i's A->B slack and carry only two packed VGPRs into the next tile.
template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ Packed16x4<DTypeCompute> prepare_beta_c(
    uint32_t beta_raw_bits, int actual_len) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    DTypeCompute beta_source = element_from_bits<DTypeCompute>(0);
    if (lane < actual_len) {
        const DTypeCompute beta_raw = element_from_bits<DTypeCompute>(
            static_cast<uint16_t>(beta_raw_bits));
        beta_source = float_to_element<DTypeCompute>(
            sigmoid_exp2(element_to_float(beta_raw)));
    }
    DTypeCompute beta_c[4];
    common_detail::broadcast_beta<DTypeCompute, kMainCDLayout>(beta_source, beta_c);
    return pack_compute4(
        beta_c[0], beta_c[1], beta_c[2], beta_c[3]);
}

// beta_c has its own buffer: u_a is read by every wave right after barrier B,
// so the next tile's beta store must not touch it.  The value is read by
// wave0 after the next barrier A and stays valid until the following store,
// which is ordered after wave0's read by barrier B.
template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void store_beta_c(
    SharedStorageK2BV16T<DTypeCompute>& smem, int lane,
    const Packed16x4<DTypeCompute>& beta_c) {
    smem.beta_c[lane] = beta_c;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ Packed16x4<DTypeCompute> issue_mqk_load(
    const ConstWorkspaceView<kDim, kChunk, DTypeCompute>& workspace, int record) {
    return common_detail::issue_lm_b_raw_load<DTypeCompute>(
        workspace.mqk(record));
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ DTypeCompute* p_k_panel(
    Storage& smem, int slot) {
    return smem.p_k + slot * kTileElems;
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ DTypeCompute* p_q_panel(
    Storage& smem, int slot) {
    return smem.p_q + slot * kTileElems;
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ DTypeCompute* mu_k_panel(
    Storage& smem, int slot) {
    return smem.mu_k + slot * kTileElems;
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ float* g_panel(
    Storage& smem, int slot) {
    return smem.g + slot * kDim;
}

// Per-lane state: row d_v = lane & 15 of this block, columns
// d_k = 32 * wave + 8 * (lane >> 4) + [0..7]. These eight contiguous columns
// are the projection A operands (h0 = [0..3], h1 = [4..7]) and the update's
// delta8 order, so the state never leaves VGPRs inside the chunk loop.
template <bool UseFP32Accumulator>
struct StateRegs {
    uint32x4_t words;  // packed compute-type state (the MMAC mirror)
    float fp32[UseFP32Accumulator ? 8 : 1];
};

template <typename DTypeCompute>
__device__ __forceinline__ uint32_t pack_elements(float lo, float hi) {
    return static_cast<uint32_t>(element_bits(float_to_element<DTypeCompute>(lo))) |
           (static_cast<uint32_t>(element_bits(float_to_element<DTypeCompute>(hi))) << 16);
}

__device__ __forceinline__ size_t state_lane_offset(
    int64_t slot, int head_idx, int H, int d_v_block_base) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % kWave;
    const int row = d_v_block_base + (lane & 15);
    const int col = (tid / kWave) * 32 + (lane >> 4) * 8;
    return (static_cast<size_t>(slot) * H + head_idx) * kDim * kDim +
           static_cast<size_t>(row) * kDim + col;
}

template <typename DTypeCompute = bf16_t, typename DTypeSSM = bf16_t,
          bool HasStateIn, bool UseFP32Accumulator, bool CopyInitialSnapshot = false>
__device__ __forceinline__ StateRegs<UseFP32Accumulator> initialize_state(
    const void* initial_state_ptr, int state_idx, int head_idx, int H,
    int d_v_block_base, void* initial_snapshot_ptr = nullptr, int64_t snapshot_idx = 0) {
    static_assert(!CopyInitialSnapshot || (HasStateIn && std::is_same_v<DTypeSSM, fp16_t>));
    StateRegs<UseFP32Accumulator> st;
    st.words = uint32x4_t{0u, 0u, 0u, 0u};
    if constexpr (UseFP32Accumulator) {
#pragma unroll
        for (int i = 0; i < 8; ++i) st.fp32[i] = 0.0f;
    }
    if constexpr (HasStateIn) {
        const DTypeSSM* src = reinterpret_cast<const DTypeSSM*>(initial_state_ptr) +
            state_lane_offset(state_idx, head_idx, H, d_v_block_base);
        if constexpr (!UseFP32Accumulator) {
            st.words = *reinterpret_cast<const uint32x4_t*>(src);
        } else {
            if constexpr (std::is_same_v<DTypeSSM, float>) {
                const floatx4 lo = *reinterpret_cast<const floatx4*>(src);
                const floatx4 hi = *reinterpret_cast<const floatx4*>(src + 4);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    st.fp32[i] = lo[i];
                    st.fp32[i + 4] = hi[i];
                }
            } else {
                const uint32x4_t raw = *reinterpret_cast<const uint32x4_t*>(src);
                if constexpr (CopyInitialSnapshot) {
                    // Preserve the original bits, including NaN payloads and
                    // signed zero; widening and narrowing can change them.
                    if (initial_snapshot_ptr != nullptr) {
                        auto* dst = static_cast<DTypeSSM*>(initial_snapshot_ptr) +
                            state_lane_offset(snapshot_idx, head_idx, H, d_v_block_base);
                        *reinterpret_cast<uint32x4_t*>(dst) = raw;
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    st.fp32[i] = element_to_float(element_from_bits<DTypeSSM>(
                        static_cast<uint16_t>(raw[i / 2] >> ((i & 1) * 16))));
                }
            }
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                st.words[w] = pack_elements<DTypeCompute>(st.fp32[2 * w], st.fp32[2 * w + 1]);
            }
        }
    }
    return st;
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ void issue_project_panels_async(
    Storage& smem,
    const ConstWorkspaceView<kDim, kChunk, DTypeCompute>& workspace,
    int record, int slot) {
    memory::kmajor::prefetch_panel_async<
        memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
            p_k_panel<DTypeCompute>(smem, slot),
            const_cast<DTypeCompute*>(workspace.k_decayed(record)),
            128, 0);
    memory::kmajor::prefetch_panel_async<
        memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
            p_q_panel<DTypeCompute>(smem, slot),
            const_cast<DTypeCompute*>(workspace.q_decayed(record)),
            128, 0);
}

template <typename DTypeCompute = bf16_t, typename Storage>
__device__ __forceinline__ void issue_update_panels_async(
    Storage& smem,
    const ConstWorkspaceView<kDim, kChunk, DTypeCompute>& workspace,
    int record, int slot) {
    memory::mn_major::prefetch_panel_async<
        memory::mn_major::MajorN128, DTypeCompute, 128, 16, 16, 4>(
            mu_k_panel<DTypeCompute>(smem, slot),
            const_cast<DTypeCompute*>(workspace.k_restored(record)),
            128, 0);

    const int tid = static_cast<int>(threadIdx.x);
    const float* ws_g_total_exp =
        workspace.g_total_exp(record);
    const auto srd = memory::arch::make_raw_buffer_srd(ws_g_total_exp);
    if (tid < kDim) {
        int* const lds_target =
            reinterpret_cast<int*>(g_panel<DTypeCompute>(smem, slot) + tid);
        __builtin_amdgcn_raw_buffer_load_async_lds(
            srd,
            (__attribute__((address_space(3))) int*)lds_target,
            static_cast<int>(sizeof(float)),
            tid * static_cast<int>(sizeof(float)),
            0, 0, 0);
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ float* peer_fragment(
    float* base, int peer_slot, int lane) {
    return base + peer_slot * kBV16WaveFragmentElems + lane * 4;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void project_state_partials(
    SharedStorageK2BV16T<DTypeCompute>& smem, int p_slot, const uint32x4_t& hv,
    floatx4& pk, floatx4& pq) {
    const int wave = wave_id();
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int k_global = wave * 32;
    pk = zero4();
    pq = zero4();

    const auto kv = memory::kmajor::ds_read_mmac_tile<
        memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
            p_k_panel<DTypeCompute>(smem, p_slot), 0, k_global);
    const auto qv = memory::kmajor::ds_read_mmac_tile<
        memory::kmajor::WideK, DTypeCompute, 16, 128, 128, 4>(
            p_q_panel<DTypeCompute>(smem, p_slot), 0, k_global);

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

    if (wave != 0) {
        *reinterpret_cast<floatx4*>(
            peer_fragment<DTypeCompute>(smem.pk_peer, wave - 1, lane)) = pk;
    }
    if (wave != kBV16PqLeaderWave) {
        const int peer_slot =
            wave < kBV16PqLeaderWave ? wave : wave - 1;
        *reinterpret_cast<floatx4*>(
            peer_fragment<DTypeCompute>(smem.pq_peer, peer_slot, lane)) = pq;
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ floatx4 reduce_pk_leader(
    SharedStorageK2BV16T<DTypeCompute>& smem, const floatx4& own) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const floatx4 p1 = *reinterpret_cast<const floatx4*>(
        peer_fragment<DTypeCompute>(smem.pk_peer, 0, lane));
    const floatx4 p2 = *reinterpret_cast<const floatx4*>(
        peer_fragment<DTypeCompute>(smem.pk_peer, 1, lane));
    const floatx4 p3 = *reinterpret_cast<const floatx4*>(
        peer_fragment<DTypeCompute>(smem.pk_peer, 2, lane));
    wait_lds();
    return pk_add4(pk_add4(pk_add4(own, p1), p2), p3);
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ floatx4 reduce_pq_leader(
    SharedStorageK2BV16T<DTypeCompute>& smem, const floatx4& own) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    floatx4 partials[4];
#pragma unroll
    for (int source_wave = 0; source_wave < 4; ++source_wave) {
        if (source_wave == kBV16PqLeaderWave) {
            partials[source_wave] = own;
        } else {
            const int peer_slot =
                source_wave < kBV16PqLeaderWave
                    ? source_wave : source_wave - 1;
            partials[source_wave] = *reinterpret_cast<const floatx4*>(
                peer_fragment<DTypeCompute>(smem.pq_peer, peer_slot, lane));
        }
    }
    wait_lds();
    return pk_add4(
        pk_add4(pk_add4(partials[0], partials[1]), partials[2]),
        partials[3]);
}

// The Pq scratch is dead after reduction. Keep the FP32 result through
// the handoff so output rounds only after adding the current-block term.
// The handoff lives in the output wave's own peer slot (kBV16HandoffSlot).
template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ floatx4* pq_handoff(
    SharedStorageK2BV16T<DTypeCompute>& smem, int lane) {
    return reinterpret_cast<floatx4*>(
               peer_fragment<DTypeCompute>(smem.pq_peer, kBV16HandoffSlot, 0)) +
           lane;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void store_pq_handoff(
    SharedStorageK2BV16T<DTypeCompute>& smem, int lane, const floatx4& value) {
    *pq_handoff<DTypeCompute>(smem, lane) = value;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ floatx4 load_pq_handoff(
    SharedStorageK2BV16T<DTypeCompute>& smem, int lane) {
    const floatx4 value = *pq_handoff<DTypeCompute>(smem, lane);
    wait_lds();
    return value;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ DTypeCompute packed_compute_elem(
    const Packed16x4<DTypeCompute>& value, int elem) {
    const uint32_t word = elem < 2 ? value.lo : value.hi;
    return element_from_bits<DTypeCompute>(
        static_cast<uint16_t>(word >> ((elem & 1) * 16)));
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ Packed16x4<DTypeCompute> build_residual_a(
    const Wave0ChunkLoadsT<DTypeCompute>& loads, const Packed16x4<DTypeCompute>& beta_c,
    const floatx4& pk, const c_repack::PackCtx& pack_ctx) {
    // Scale in C layout, then fuse BF16 pack + C→A through the pair-word
    // network (same as compute_u).  The old c_to_a_f32 path moved BF16-exact
    // values through four FP32 registers.
    uint32_t pair01 = 0;
    uint32_t pair23 = 0;
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const DTypeCompute v = element_from_bits<DTypeCompute>(
            static_cast<uint16_t>(loads.v_raw_bits[elem]));
        const DTypeCompute scaled = float_to_element<DTypeCompute>(
            (element_to_float(v) - pk[elem]) *
            element_to_float(packed_compute_elem<DTypeCompute>(beta_c, elem)));
        const uint32_t bits = static_cast<uint32_t>(element_bits(scaled));
        if (elem < 2) {
            pair01 |= bits << (elem * 16);
        } else {
            pair23 |= bits << ((elem - 2) * 16);
        }
    }
    const c_repack::Packed2i words =
        common_detail::pack_words_to_a<kMainCDLayout>(
            pack_ctx, pair01, pair23);
    return {
        static_cast<uint32_t>(words.x),
        static_cast<uint32_t>(words.y)};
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
    const Packed16x4<DTypeCompute> mqk_b, const floatx4 pq_c,
    const Packed16x4<DTypeCompute> u_a, DTypeCompute* out_ptr,
    int global_t0, int actual_len, int head_idx, int H,
    int d_v_block_base) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    floatx4 corr = zero4();
    mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(u_a, mqk_b, corr);
    const int d_v = d_v_block_base + (lane & 15);
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        const int t = arch::main_cd_column(lane, elem);
        if (t < actual_len) {
            const DTypeCompute out_value = float_to_element<DTypeCompute>(pq_c[elem] + corr[elem]);
            out_ptr[(static_cast<size_t>(global_t0 + t) * H + head_idx) *
                        kDim +
                    d_v] = out_value;
        }
    }
}

template <typename DTypeCompute = bf16_t, bool UseFP32Accumulator, typename Storage>
__device__ __forceinline__ void update_state_delta(
    Storage& smem, int mu_slot,
    const Packed16x4<DTypeCompute> u_a, StateRegs<UseFP32Accumulator>& st) {
    const int wave = wave_id();
    const int d_k_cmd = wave * 32;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    // Gather the update B operands with column n of the two K16 tiles holding
    // d_k = d_k_cmd + 8 * (n % 4) + n / 4 (+4 for tile 1). With the normal C
    // layout (lane group a, element e -> column a + 4e) the delta tiles then
    // are the lane's eight contiguous state columns: no cross-lane shuffle.
    const unsigned short* kr_panel = reinterpret_cast<const unsigned short*>(
        mu_k_panel<DTypeCompute>(smem, mu_slot));
    const int n = lane & 15;
    const int kr_col = d_k_cmd + 8 * (n & 3) + (n >> 2);
    const int t0 = (lane >> 4) * 4;
    uint32_t kv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        kv[i] = kr_panel[memory::mn_major::element_index<
            memory::mn_major::MajorN128, DTypeCompute, 128, 16, 16, 4>(
                kr_col + (i >> 2) * 4, t0 + (i & 3))];
    }
    const Packed16x4<DTypeCompute> b0 = {kv[0] | (kv[1] << 16), kv[2] | (kv[3] << 16)};
    const Packed16x4<DTypeCompute> b1 = {kv[4] | (kv[5] << 16), kv[6] | (kv[7] << 16)};
    const int g_base = d_k_cmd + (lane >> 4) * 8;
    const floatx4 g_lo = *reinterpret_cast<const floatx4*>(
        g_panel<DTypeCompute>(smem, mu_slot) + g_base);
    const floatx4 g_hi = *reinterpret_cast<const floatx4*>(
        g_panel<DTypeCompute>(smem, mu_slot) + g_base + 4);

    floatx4 c0 = zero4();
    floatx4 c1 = zero4();
    mmac_f32_16x16x16(u_a, b0, c0);
    mmac_f32_16x16x16(u_a, b1, c1);
    float delta8[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        delta8[i] = c0[i];
        delta8[i + 4] = c1[i];
    }
    if constexpr (UseFP32Accumulator) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float decay = i < 4 ? g_lo[i] : g_hi[i - 4];
            st.fp32[i] = fmaf(st.fp32[i], decay, delta8[i]);
        }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            st.words[w] = pack_elements<DTypeCompute>(st.fp32[2 * w], st.fp32[2 * w + 1]);
        }
    } else {
        uint32x4_t new_words;
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            const uint32_t old_word = st.words[word];
            const int i0 = word * 2;
            const int i1 = i0 + 1;
            const float scale0 = word < 2 ? g_lo[i0] : g_hi[i0 - 4];
            const float scale1 = word < 2 ? g_lo[i1] : g_hi[i1 - 4];
            new_words[word] = pack_compute_pair<DTypeCompute>(
                fmaf(element_to_float(element_from_bits<DTypeCompute>(
                         static_cast<uint16_t>(old_word))), scale0, delta8[i0]),
                fmaf(element_to_float(element_from_bits<DTypeCompute>(
                         static_cast<uint16_t>(old_word >> 16))), scale1, delta8[i1]));
        }
        st.words = new_words;
    }
}

// One 128-bit store per lane for 16-bit state, two for FP32 state.
template <typename DTypeCompute = bf16_t, typename DTypeSSM = bf16_t,
          bool UseFP32Accumulator, Rounding R = Rounding::RNE>
__device__ __forceinline__ void store_state(
    const StateRegs<UseFP32Accumulator>& st, void* state_ptr,
    int64_t outer_idx, int head_idx, int H, int d_v_block_base,
    const sr::Key& key, const sr::RoundKeys<philox_rounds(R)>& round_keys,
    sr::Domain domain, int64_t ident) {
    DTypeSSM* dst = reinterpret_cast<DTypeSSM*>(state_ptr) +
        state_lane_offset(outer_idx, head_idx, H, d_v_block_base);
    if constexpr (is_stochastic(R)) {
        static_assert(UseFP32Accumulator && std::is_same_v<DTypeCompute, bf16_t> &&
                      std::is_same_v<DTypeSSM, fp16_t>);
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid % kWave;
        const int wave = tid / kWave;
        const int g = lane >> 4;
        const int row = d_v_block_base + (lane & 15);
        const uint64_t group = ((static_cast<uint64_t>(ident) * H + head_idx) *
            kDim + row) * kDim;
        const uint64_t sub = sr::subsequence(domain, group);
        uint32_t words[4];
        if constexpr (arch::kUseMmacLit) {
            (void)round_keys;
            // gfx938 layout v1: one block for eight consecutive columns.
            const auto block = sr::philox<philox_rounds(R)>(key, sub | (32 * wave + 8 * g));
#pragma unroll
            for (int w = 0; w < 4; ++w) words[w] = block.w[w];
        } else {
            (void)key;
            // gfx936 layout v1 groups [c,c+4) with [c+16,c+20).
            // This lane's eight contiguous values take half of block(col) and
            // half of block(col + 4). Lane l^32 has the same row and col and
            // takes the other halves, so each lane computes one of the two
            // blocks and the pair exchanges the two words the other needs.
            const int col = 32 * wave + 8 * (g & 1);
            const bool low_half = g < 2;
            const auto block = sr::philox<philox_rounds(R)>(
                round_keys, sub | (low_half ? col : col + 4));
            // Constant indices keep the Philox block in registers; dynamic
            // indexing would materialize the array in private scratch.
            const uint32_t keep0 = low_half ? block.w[0] : block.w[2];
            const uint32_t keep1 = low_half ? block.w[1] : block.w[3];
            const uint32_t send0 = low_half ? block.w[2] : block.w[0];
            const uint32_t send1 = low_half ? block.w[3] : block.w[1];
            const int peer = (lane ^ 32) << 2;
            const uint32_t recv0 = static_cast<uint32_t>(
                __builtin_amdgcn_ds_bpermute(peer, static_cast<int>(send0)));
            const uint32_t recv1 = static_cast<uint32_t>(
                __builtin_amdgcn_ds_bpermute(peer, static_cast<int>(send1)));
            words[0] = low_half ? keep0 : recv0;
            words[1] = low_half ? keep1 : recv1;
            words[2] = low_half ? recv0 : keep0;
            words[3] = low_half ? recv1 : keep1;
        }
        uint32_t packed[4];
        numeric::StochasticArrayConverter<fp16_t, float, 8>::convert(st.fp32, words, packed);
        __builtin_nontemporal_store(uint32x4_t{packed[0], packed[1], packed[2], packed[3]},
                                   reinterpret_cast<uint32x4_t*>(dst));
    } else if constexpr (!UseFP32Accumulator) {
        *reinterpret_cast<uint32x4_t*>(dst) = st.words;
    } else if constexpr (std::is_same_v<DTypeSSM, float>) {
        *reinterpret_cast<floatx4*>(dst) =
            floatx4{st.fp32[0], st.fp32[1], st.fp32[2], st.fp32[3]};
        *reinterpret_cast<floatx4*>(dst + 4) =
            floatx4{st.fp32[4], st.fp32[5], st.fp32[6], st.fp32[7]};
    } else {
        uint32x4_t out;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            out[w] = pack_elements<DTypeSSM>(st.fp32[2 * w], st.fp32[2 * w + 1]);
        }
        *reinterpret_cast<uint32x4_t*>(dst) = out;
    }
}

using Wave0ChunkLoads = Wave0ChunkLoadsT<bf16_t>;
}  // namespace bv16_detail

template <int D, typename DTypeCompute, typename DTypeSSM,
          bool HasStateIn, bool HasStateOut, bool IsVarlen, bool HasIntermediateState,
          Rounding R = Rounding::RNE>
__global__ __launch_bounds__(kThreads)
void _flash_kda_fwd_recurrence_bv16(
    const DTypeCompute* v_ptr, const DTypeCompute* beta_ptr,
    const void* initial_state_ptr, void* final_state_ptr,
    DTypeCompute* out_ptr, void* workspace_ptr,
    int workspace_record_stride, int T_total, int H, int N,
    const int64_t* cu_seqlens_ptr,
    const int32_t* state_indices_ptr,
    void* intermediate_states_ptr, SrRngArgs rng = {}) {
    constexpr bool UseFP32Accumulator = kUseFP32Accumulator<DTypeCompute, DTypeSSM>;
    static_assert(D == kDim, "gfx936 K2 BV16 currently requires D=128");
    static_assert(!is_stochastic(R) || HasStateOut,
                  "stochastic state writeback requires final state");
    const int linear_block = static_cast<int>(blockIdx.x);
    const int d_v_block = linear_block % kBV16Splits;
    const int seq_idx = linear_block / kBV16Splits;
    const int head_idx = static_cast<int>(blockIdx.y);
    if (seq_idx >= N || head_idx >= H) return;
    const int d_v_block_base = d_v_block * kBV16;
    const int wave = wave_id();
    const int lane = static_cast<int>(threadIdx.x) % kWave;

    int64_t bos = 0;
    int64_t eos = 0;
    int tile_base = 0;
    int64_t dump_base = 0;
    if constexpr (IsVarlen) {
        bos = cu_seqlens_ptr[seq_idx];
        eos = cu_seqlens_ptr[seq_idx + 1];
        for (int s = 0; s < seq_idx; ++s) {
            const int len = static_cast<int>(
                cu_seqlens_ptr[s + 1] - cu_seqlens_ptr[s]);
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
        SharedStorageK2BV16FP32T<DTypeCompute>, SharedStorageK2BV16T<DTypeCompute>>::type;
    __shared__ Storage smem;
    auto st = bv16_detail::initialize_state<DTypeCompute, DTypeSSM, HasStateIn,
        UseFP32Accumulator, is_stochastic(R) && HasIntermediateState>(
        initial_state_ptr, state_idx, head_idx, H, d_v_block_base,
        t_tiles > 0 ? intermediate_states_ptr : nullptr, dump_base);
    sr::Key rng_key{};
    if constexpr (is_stochastic(R)) rng_key = sr::unpack(rng);
    // gfx936 keeps the Philox key schedule in VGPRs (+15 for 7 rounds, +21 for
    // 10); occupancy stays LDS-bound at two blocks per CU.
    sr::RoundKeys<philox_rounds(R)> round_keys{};
    if constexpr (is_stochastic(R) && !arch::kUseMmacLit) {
        round_keys = sr::make_round_keys<philox_rounds(R)>(rng_key);
    }
    const auto store_state = [&](void* ptr, int64_t slot, sr::Domain domain, int64_t ident)
        __attribute__((always_inline)) {
        bv16_detail::store_state<DTypeCompute, DTypeSSM, UseFP32Accumulator, R>(
            st, ptr, slot, head_idx, H, d_v_block_base, rng_key, round_keys, domain, ident);
    };
    const auto store_final = [&]() __attribute__((always_inline)) {
        if constexpr (HasStateOut) {
            store_state(final_state_ptr, state_idx, sr::kFinal, seq_idx);
        }
    };

    if (t_tiles == 0) {
        store_final();
        return;
    }

    if constexpr (HasIntermediateState && !is_stochastic(R)) {
        store_state(intermediate_states_ptr, dump_base, sr::kSnapshot, bos);
    }

    const auto workspace = make_workspace_view<D, kChunk, DTypeCompute>(
        static_cast<const void*>(workspace_ptr), H, workspace_record_stride);
    const c_repack::PackCtx pack_ctx = c_repack::make_pack_ctx(lane);
    const int record_base = workspace.record_index(head_idx, tile_base);

    // Prologue: P_0 is older than MU_0 so it can be published while MU_0
    // remains in flight.  After that wait, the steady VMEM age order is
    // MU_0 -> packet_0 -> P_1.
    bv16_detail::issue_project_panels_async<DTypeCompute>(
        smem, workspace, record_base, 0);
    async_mark();
    bv16_detail::issue_update_panels_async<DTypeCompute>(
        smem, workspace, record_base, 0);
    async_mark();
    wait_async_mark<1>();
    block_barrier();

    const int first_actual_len = min(kChunk, seq_len);
    uint32_t first_beta_raw = 0;
    if (wave == kBV16BetaWave) {
        first_beta_raw = common_detail::issue_beta_raw_load<DTypeCompute>(
            beta_ptr, static_cast<int>(bos), first_actual_len,
            head_idx, H);
    }
    bv16_detail::Wave0ChunkLoadsT<DTypeCompute> first_loads;
    if (wave == 0) {
        first_loads = bv16_detail::issue_wave0_chunk_loads<DTypeCompute>(
            v_ptr, workspace, record_base,
            static_cast<int>(bos), first_actual_len,
            head_idx, H, d_v_block_base);
    }
    Packed16x4<DTypeCompute> single_mqk;
    if (t_tiles == 1 && wave == kBV16OutputWave) {
        single_mqk = bv16_detail::issue_mqk_load<DTypeCompute>(workspace, record_base);
    }
    if (t_tiles > 1) {
        bv16_detail::issue_project_panels_async<DTypeCompute>(
            smem, workspace, record_base + 1, 1);
        async_mark();
    }

    floatx4 first_pk;
    floatx4 first_pq;
    bv16_detail::project_state_partials<DTypeCompute>(smem, 0, st.words, first_pk, first_pq);
    if (wave == kBV16BetaWave) {
        bv16_detail::store_beta_c<DTypeCompute>(
            smem, lane,
            bv16_detail::prepare_beta_c<DTypeCompute>(
                first_beta_raw, first_actual_len));
    }
    if (t_tiles > 1) {
        wait_async_mark<1>();
    } else {
        wait_async_mark<0>();
    }
    block_barrier();

    // The steady beta pipeline starts in the prologue A->B window: beta_1 is
    // ready in registers before the first loop iteration publishes it.
    uint32_t prefetched_beta_raw = 0;
    const int second_actual_len =
        t_tiles > 1 ? min(kChunk, seq_len - kChunk) : 0;
    if (t_tiles > 1 && wave == kBV16BetaWave) {
        prefetched_beta_raw = common_detail::issue_beta_raw_load<DTypeCompute>(
            beta_ptr, static_cast<int>(bos) + kChunk,
            second_actual_len, head_idx, H);
    }

    floatx4 first_pq_c = zero4();
    if (wave == 0) {
        // beta_c was published by kBV16BetaWave; issue the read before
        // reduce_pk's peer loads so one wait_lds covers both.
        const Packed16x4<DTypeCompute> beta_c = smem.beta_c[lane];
        const floatx4 pk = bv16_detail::reduce_pk_leader<DTypeCompute>(smem, first_pk);
        const Packed16x4<DTypeCompute> residual_a = bv16_detail::build_residual_a<DTypeCompute>(
            first_loads, beta_c, pk, pack_ctx);
        smem.u_a[lane] =
            bv16_detail::compute_u<DTypeCompute>(first_loads.inv_b, residual_a, pack_ctx);
    }
    if (wave == kBV16PqLeaderWave) {
        first_pq_c = bv16_detail::reduce_pq_leader<DTypeCompute>(smem, first_pq);
        bv16_detail::store_pq_handoff<DTypeCompute>(smem, lane, first_pq_c);
    }

    Packed16x4<DTypeCompute> prefetched_beta_c = {0, 0};
    if (t_tiles > 1 && wave == kBV16BetaWave) {
        prefetched_beta_c = bv16_detail::prepare_beta_c<DTypeCompute>(
            prefetched_beta_raw, second_actual_len);
    }

    if (t_tiles > 1) {
        wait_async_mark<0>();
    }
    block_barrier();
    Packed16x4<DTypeCompute> retained_u = smem.u_a[lane];
    floatx4 retained_pq_c = zero4();
    if (wave == kBV16OutputWave) {
        retained_pq_c = bv16_detail::load_pq_handoff<DTypeCompute>(smem, lane);
    }

    if (t_tiles == 1) {
        bv16_detail::update_state_delta<DTypeCompute>(smem, 0, retained_u, st);
        if (wave == kBV16OutputWave) {
            bv16_detail::compute_and_store_output<DTypeCompute>(
                single_mqk, retained_pq_c, retained_u,
                out_ptr, static_cast<int>(bos), first_actual_len,
                head_idx, H, d_v_block_base);
        }
        store_final();
        return;
    }

    // Steady iterations always have a successor; the final chunk is peeled
    // below so has_next branches and the guarded async wait disappear here.
    for (int chunk_idx = 1; chunk_idx < t_tiles - 1; ++chunk_idx) {
        const int record = record_base + chunk_idx;
        const int global_t0 =
            static_cast<int>(bos) + chunk_idx * kChunk;
        const int actual_len = kChunk;
        const int p_slot = chunk_idx & 1;
        const int mu_slot = chunk_idx & 1;

        bv16_detail::issue_update_panels_async<DTypeCompute>(
            smem, workspace, record, mu_slot);
        async_mark();

        bv16_detail::Wave0ChunkLoadsT<DTypeCompute> current_loads;
        if (wave == 0) {
            current_loads = bv16_detail::issue_wave0_chunk_loads<DTypeCompute>(
                v_ptr, workspace, record, global_t0, actual_len,
                head_idx, H, d_v_block_base);
        }
        Packed16x4<DTypeCompute> previous_mqk;
        if (wave == kBV16OutputWave) {
            previous_mqk =
                bv16_detail::issue_mqk_load<DTypeCompute>(workspace, record - 1);
        }
        bv16_detail::issue_project_panels_async<DTypeCompute>(
            smem, workspace, record + 1, p_slot ^ 1);
        async_mark();

        bv16_detail::update_state_delta<DTypeCompute>(
            smem, mu_slot ^ 1, retained_u, st);

        floatx4 current_pk;
        floatx4 current_pq;
        bv16_detail::project_state_partials<DTypeCompute>(
            smem, p_slot, st.words, current_pk, current_pq);
        if (wave == kBV16BetaWave) {
            bv16_detail::store_beta_c<DTypeCompute>(
                smem, lane, prefetched_beta_c);
        }
        wait_async_mark<1>();
        // Match the other BV kernels here: let the compiler place the LDS
        // wait required to publish projection/beta writes at barrier A.
        __syncthreads();

        if constexpr (HasIntermediateState) {
            constexpr int kDumpTiles = 4;
            if (chunk_idx % kDumpTiles == 0) {
                store_state(intermediate_states_ptr, dump_base + chunk_idx / kDumpTiles,
                            sr::kSnapshot, bos + chunk_idx * kChunk);
            }
        }

        // Every steady iteration has a successor.  Issue its beta load as
        // soon as barrier A releases wave3, then consume it after the other
        // waves' U/output/Pq work has aged the VMEM request.
        const int next_global_t0 = global_t0 + kChunk;
        const int next_actual_len = min(
            kChunk, seq_len - (chunk_idx + 1) * kChunk);
        uint32_t next_beta_raw = 0;
        if (wave == kBV16BetaWave) {
            next_beta_raw = common_detail::issue_beta_raw_load<DTypeCompute>(
                beta_ptr, next_global_t0, next_actual_len,
                head_idx, H);
        }

        if (wave == 0) {
            const Packed16x4<DTypeCompute> beta_c = smem.beta_c[lane];
            const floatx4 pk =
                bv16_detail::reduce_pk_leader<DTypeCompute>(smem, current_pk);
            const Packed16x4<DTypeCompute> residual_a =
                bv16_detail::build_residual_a<DTypeCompute>(
                    current_loads, beta_c, pk, pack_ctx);
            smem.u_a[lane] = bv16_detail::compute_u<DTypeCompute>(
                current_loads.inv_b, residual_a, pack_ctx);
        }
        if (wave == kBV16OutputWave) {
            bv16_detail::compute_and_store_output<DTypeCompute>(
                previous_mqk, retained_pq_c, retained_u,
                out_ptr, global_t0 - kChunk, kChunk,
                head_idx, H, d_v_block_base);
        }
        if (wave == kBV16PqLeaderWave) {
            const floatx4 current_pq_c =
                bv16_detail::reduce_pq_leader<DTypeCompute>(smem, current_pq);
            bv16_detail::store_pq_handoff<DTypeCompute>(
                smem, lane, current_pq_c);
        }
        if (wave == kBV16BetaWave) {
            prefetched_beta_c = bv16_detail::prepare_beta_c<DTypeCompute>(
                next_beta_raw, next_actual_len);
        }
        wait_async_mark<0>();
        // All async panels are complete; let the compiler fuse the remaining
        // VMEM/LDS waits with the workgroup fence at barrier B.
        __syncthreads();
        retained_u = smem.u_a[lane];
        if (wave == kBV16OutputWave) {
            retained_pq_c = bv16_detail::load_pq_handoff<DTypeCompute>(smem, lane);
        }
    }

    // Final chunk: no successor panel prefetch; drain state after update.
    {
        const int chunk_idx = t_tiles - 1;
        const int record = record_base + chunk_idx;
        const int global_t0 =
            static_cast<int>(bos) + chunk_idx * kChunk;
        const int actual_len = min(
            kChunk, seq_len - chunk_idx * kChunk);
        const int p_slot = chunk_idx & 1;
        const int mu_slot = chunk_idx & 1;

        bv16_detail::issue_update_panels_async<DTypeCompute>(
            smem, workspace, record, mu_slot);
        async_mark();

        bv16_detail::Wave0ChunkLoadsT<DTypeCompute> current_loads;
        if (wave == 0) {
            current_loads = bv16_detail::issue_wave0_chunk_loads<DTypeCompute>(
                v_ptr, workspace, record, global_t0, actual_len,
                head_idx, H, d_v_block_base);
        }
        Packed16x4<DTypeCompute> previous_mqk;
        Packed16x4<DTypeCompute> final_mqk;
        if (wave == kBV16OutputWave) {
            previous_mqk =
                bv16_detail::issue_mqk_load<DTypeCompute>(workspace, record - 1);
        }

        bv16_detail::update_state_delta<DTypeCompute>(
            smem, mu_slot ^ 1, retained_u, st);

        floatx4 current_pk;
        floatx4 current_pq;
        bv16_detail::project_state_partials<DTypeCompute>(
            smem, p_slot, st.words, current_pk, current_pq);
        if (wave == kBV16BetaWave) {
            bv16_detail::store_beta_c<DTypeCompute>(
                smem, lane, prefetched_beta_c);
        }
        wait_async_mark<0>();
        block_barrier();

        if constexpr (HasIntermediateState) {
            constexpr int kDumpTiles = 4;
            if (chunk_idx % kDumpTiles == 0) {
                store_state(intermediate_states_ptr, dump_base + chunk_idx / kDumpTiles,
                            sr::kSnapshot, bos + chunk_idx * kChunk);
            }
        }

        if (wave == 0) {
            const Packed16x4<DTypeCompute> beta_c = smem.beta_c[lane];
            const floatx4 pk =
                bv16_detail::reduce_pk_leader<DTypeCompute>(smem, current_pk);
            const Packed16x4<DTypeCompute> residual_a =
                bv16_detail::build_residual_a<DTypeCompute>(
                    current_loads, beta_c, pk, pack_ctx);
            smem.u_a[lane] = bv16_detail::compute_u<DTypeCompute>(
                current_loads.inv_b, residual_a, pack_ctx);
        }
        if (wave == kBV16OutputWave) {
            bv16_detail::compute_and_store_output<DTypeCompute>(
                previous_mqk, retained_pq_c, retained_u,
                out_ptr, global_t0 - kChunk, kChunk,
                head_idx, H, d_v_block_base);
            final_mqk = bv16_detail::issue_mqk_load<DTypeCompute>(workspace, record);
        }
        if (wave == kBV16PqLeaderWave) {
            const floatx4 current_pq_c =
                bv16_detail::reduce_pq_leader<DTypeCompute>(smem, current_pq);
            bv16_detail::store_pq_handoff<DTypeCompute>(
                smem, lane, current_pq_c);
        }

        block_barrier();
        const Packed16x4<DTypeCompute> current_u = smem.u_a[lane];
        floatx4 current_retained_pq_c = zero4();
        if (wave == kBV16OutputWave) {
            current_retained_pq_c =
                bv16_detail::load_pq_handoff<DTypeCompute>(smem, lane);
        }

        bv16_detail::update_state_delta<DTypeCompute>(
            smem, mu_slot, current_u, st);
        if (wave == kBV16OutputWave) {
            bv16_detail::compute_and_store_output<DTypeCompute>(
                final_mqk, current_retained_pq_c, current_u,
                out_ptr, global_t0, actual_len,
                head_idx, H, d_v_block_base);
        }
        store_final();
    }
}

}  // namespace k2
}  // namespace gfx936
