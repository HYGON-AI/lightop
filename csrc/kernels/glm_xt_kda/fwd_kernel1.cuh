// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/fwd_kernel1.cuh
// Original SHA256: 89502f8e49206e144787bc97c14c1513ec86982f5435260ea15be8d5dd4198a4
#pragma once

#include "utils.cuh"
#include "memory/kmajor_io.cuh"

namespace lightop::glm_xt_kda_detail {
namespace k1 {

using Traits = FwdTraits<128>;
inline constexpr int kChunk = Traits::kChunk;
inline constexpr int kDim = Traits::kDim;
inline constexpr int kThreads = Traits::kThreads;
inline constexpr int kWave = kWaveSize;
inline constexpr int kPerTile = Traits::kTileElements;

// Row stride of the FP32 seed. Rows stay 16-byte aligned for the vector
// row-scale loads; for the C-fragment stores only rows eight apart share a
// bank (a stride of 16 would alias every other row).
inline constexpr int kInverseSeedStride = 20;

// This arena is live only after the normalized-key GEMMs have finished.
template <typename DTypeCompute>
struct PostStorageK1T {
    alignas(128) DTypeCompute INV[16 * 16];
    // tril(L, -1) * beta in FP32, row-major.
    alignas(128) float seed[16 * kInverseSeedStride];
    // FP32 A^-1, reloaded transposed as the second merge product's B operand.
    alignas(128) float a_inv[8 * 8];
};

static_assert(sizeof(PostStorageK1T<bf16_t>) == 2048);
static_assert(sizeof(PostStorageK1T<fp16_t>) == 2048);

template <typename DTypeCompute>
union alignas(1024) GateTailStorageK1T {
    DTypeCompute g_staging[kPerTile];
    float g_total_log2[kDim];
};

template <typename DTypeCompute>
struct GateStorageK1T {
    alignas(1024) float g_cumsum[kPerTile];
    GateTailStorageK1T<DTypeCompute> tail;
};

template <typename DTypeCompute>
struct NormalizedStorageK1T {
    alignas(1024) DTypeCompute q_decayed[kPerTile];
    alignas(1024) DTypeCompute k_decayed[kPerTile];
    alignas(1024) DTypeCompute k_inv[kPerTile];
};

template <typename DTypeCompute>
union alignas(1024) PhaseStorageK1T {
    GateStorageK1T<DTypeCompute> gate;
    NormalizedStorageK1T<DTypeCompute> normalized;
    PostStorageK1T<DTypeCompute> post;
};

template <typename DTypeCompute>
struct SharedStorageK1T {
    PhaseStorageK1T<DTypeCompute> phase;
};

static_assert(
    sizeof(SharedStorageK1T<bf16_t>) == 12 * 1024,
    "K1 LDS must stay at 12 KiB");


using SharedStorageK1 = SharedStorageK1T<bf16_t>;
static_assert(sizeof(SharedStorageK1T<fp16_t>) == 12 * 1024);

namespace detail {

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ int wide_index(int row, int column) {
    return memory::kmajor::element_index<
        memory::kmajor::WideK, DTypeCompute, kChunk, kDim, kDim, 4>(
            row, column);
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ DTypeCompute unpack_compute(
    const uint32x4_t& words, int element) {
    const uint32_t word = words[element >> 1];
    return element_from_bits<DTypeCompute>(static_cast<uint16_t>(
        word >> ((element & 1) * 16)));
}

template <typename DTypeCompute = bf16_t, typename Words>
__device__ __forceinline__ void pack_compute_element(
    Words& words, int element, DTypeCompute value) {
    const int word = element >> 1;
    const uint32_t bits = static_cast<uint32_t>(element_bits(value));
    if ((element & 1) == 0) {
        words[word] = bits;
    } else {
        words[word] |= bits << 16;
    }
}

__device__ __forceinline__ float wave_read_lane(
    float value, int source_lane) {
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    bits = __builtin_amdgcn_ds_bpermute(source_lane << 2, bits);
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

template <int Offset>
__device__ __forceinline__ float wave_row_shift_left(float value) {
    static_assert(Offset == 1 || Offset == 2 || Offset == 4 || Offset == 8);
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    bits = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
        0, static_cast<int32_t>(bits), 0x100 + Offset,
        0xF, 0xF, false));
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

__device__ __forceinline__ floatx2 gate_sigmoid_pair(
    float raw0, float raw1, float a_log_exp,
    float dt_bias, float gate_scale) {
    const floatx2 biased = __builtin_hcu_pk_add_f32(
        floatx2{raw0, raw1}, floatx2{dt_bias, dt_bias});
    const floatx2 scaled = __builtin_hcu_pk_mul_f32(
        biased, floatx2{a_log_exp, a_log_exp});
    const floatx2 exp_neg = {
        exp2_f32(kNegLog2E * scaled[0]),
        exp2_f32(kNegLog2E * scaled[1])};
    const floatx2 denominator = __builtin_hcu_pk_add_f32(
        floatx2{1.0f, 1.0f}, exp_neg);
    const floatx2 sigmoid = {
        1.0f / denominator[0],
        1.0f / denominator[1]};
    return __builtin_hcu_pk_mul_f32(
        sigmoid, floatx2{gate_scale, gate_scale});
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void issue_gate_staging_async(
    DTypeCompute* staging, const DTypeCompute* source, int row_stride,
    int actual_length) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid / kWave;
    const int row = tid / 16;
    const int segment = tid % 16;
    const int row_effective = min(row, actual_length - 1);
    const int byte_offset =
        (row_effective * row_stride + segment * 8) *
        static_cast<int>(sizeof(DTypeCompute));
    const auto srd = memory::arch::make_raw_buffer_srd(source);
    const int lds_byte_offset = __builtin_amdgcn_readfirstlane(
        wave * kWave * memory::kmajor::kAccessBytes);
    char* const lds_bytes = reinterpret_cast<char*>(staging);
    int* const lds_target =
        reinterpret_cast<int*>(lds_bytes + lds_byte_offset);
    memory::arch::buffer_load_b128_to_lds_async(
        byte_offset, lds_target, srd);
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void compute_gate_cumsum(
    SharedStorageK1T<DTypeCompute>& smem, float a_log_exp, float dt_bias,
    float gate_scale, int actual_length,
    float* ws_g_total_exp) {
    const int d = static_cast<int>(threadIdx.x);
    float total_exp = 0.0f;
    float total_log2 = 0.0f;
    if (d < kDim) {
        float sum = 0.0f;
        if (actual_length == kChunk) {
            #pragma unroll
            for (int row = 0; row < kChunk; row += 4) {
                const float raw0 = element_to_float(
                    smem.phase.gate.tail.g_staging[
                        row * kDim + d]);
                const float raw1 = element_to_float(
                    smem.phase.gate.tail.g_staging[
                        (row + 1) * kDim + d]);
                const float raw2 = element_to_float(
                    smem.phase.gate.tail.g_staging[
                        (row + 2) * kDim + d]);
                const float raw3 = element_to_float(
                    smem.phase.gate.tail.g_staging[
                        (row + 3) * kDim + d]);
                const floatx2 gates01 = gate_sigmoid_pair(
                    raw0, raw1, a_log_exp, dt_bias, gate_scale);
                const floatx2 gates23 = gate_sigmoid_pair(
                    raw2, raw3, a_log_exp, dt_bias, gate_scale);
                sum += gates01[0];
                smem.phase.gate.g_cumsum[row * kDim + d] = sum;
                sum += gates01[1];
                smem.phase.gate.g_cumsum[(row + 1) * kDim + d] = sum;
                sum += gates23[0];
                smem.phase.gate.g_cumsum[(row + 2) * kDim + d] = sum;
                sum += gates23[1];
                smem.phase.gate.g_cumsum[(row + 3) * kDim + d] = sum;
            }
        } else {
            #pragma unroll
            for (int row = 0; row < kChunk; row += 2) {
                float gate0 = 0.0f;
                float gate1 = 0.0f;
                if (row + 1 < actual_length) {
                    const float raw0 = element_to_float(
                        smem.phase.gate.tail.g_staging[
                            row * kDim + d]);
                    const float raw1 = element_to_float(
                        smem.phase.gate.tail.g_staging[
                            (row + 1) * kDim + d]);
                    const floatx2 gates = gate_sigmoid_pair(
                        raw0, raw1, a_log_exp, dt_bias, gate_scale);
                    gate0 = gates[0];
                    gate1 = gates[1];
                } else if (row < actual_length) {
                    const float raw0 = element_to_float(
                        smem.phase.gate.tail.g_staging[
                            row * kDim + d]);
                    gate0 = gate_scale *
                            sigmoid_exp2(a_log_exp * (raw0 + dt_bias));
                }
                sum += gate0;
                smem.phase.gate.g_cumsum[row * kDim + d] = sum;
                sum += gate1;
                smem.phase.gate.g_cumsum[(row + 1) * kDim + d] = sum;
            }
        }
        total_log2 = sum;
        total_exp = exp2_f32(sum);
        ws_g_total_exp[d] = total_exp;
    }

    // FP32 totals alias BF16 staging columns still read by other waves.
    // Finish every staging read before any thread reuses the union storage.
    block_barrier();
    if (d < kDim) {
        smem.phase.gate.tail.g_total_log2[d] = total_log2;
    }
    // Publish every total before all four waves start normalization.
    block_barrier();
}

struct NormalizedPairWords {
    uint32_t q_decayed;
    uint32_t k_decayed;
    uint32_t k_inv;
    uint32_t k_restored;
};

// Round normalized Q/K to their public BF16 representation once, then
// combine scaling and gate factors in FP32 before the MMAC operand store.
// In particular, exp(total - prefix) avoids separately rounding two reciprocal
// exponentials when constructing the state-update key.
template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ NormalizedPairWords normalize_pair(
    DTypeCompute q_raw0, DTypeCompute q_raw1, DTypeCompute k_raw0, DTypeCompute k_raw1,
    float cumsum0, float cumsum1, float total0, float total1,
    float q_inv_norm, float k_inv_norm, float scale) {
    const DTypeCompute q_raw[2] = {q_raw0, q_raw1};
    const DTypeCompute k_raw[2] = {k_raw0, k_raw1};
    const float cumsum[2] = {cumsum0, cumsum1};
    const float total[2] = {total0, total1};
    NormalizedPairWords output = {0, 0, 0, 0};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float q = element_to_float(float_to_element<DTypeCompute>(
            element_to_float(q_raw[i]) * q_inv_norm));
        const float k = element_to_float(float_to_element<DTypeCompute>(
            element_to_float(k_raw[i]) * k_inv_norm));
        const float decay = exp2_f32(cumsum[i]);
        const DTypeCompute qd = float_to_element<DTypeCompute>(q * decay * scale);
        const DTypeCompute kd = float_to_element<DTypeCompute>(k * decay);
        const DTypeCompute ki = float_to_element<DTypeCompute>(k * exp2_f32(-cumsum[i]));
        const DTypeCompute kr = float_to_element<DTypeCompute>(k * exp2_f32(total[i] - cumsum[i]));
        const int shift = i * 16;
        output.q_decayed |= static_cast<uint32_t>(element_bits(qd)) << shift;
        output.k_decayed |= static_cast<uint32_t>(element_bits(kd)) << shift;
        output.k_inv |= static_cast<uint32_t>(element_bits(ki)) << shift;
        output.k_restored |= static_cast<uint32_t>(element_bits(kr)) << shift;
    }
    return output;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void normalize_and_decay(
    SharedStorageK1T<DTypeCompute>& smem, const uint32x4_t& q_words,
    const uint32x4_t& k_words, float scale, int actual_length,
    DTypeCompute* ws_kd, DTypeCompute* ws_qd, DTypeCompute* ws_kr) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % kWave;
    const int row = tid / 16;
    const int group = tid % 16;
    const int column0 = group * 8;

    float q_sum = 0.0f;
    float k_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const DTypeCompute q_raw = unpack_compute<DTypeCompute>(q_words, i);
        const DTypeCompute k_raw = unpack_compute<DTypeCompute>(k_words, i);
        const float q = element_to_float(q_raw);
        const float k = element_to_float(k_raw);
        q_sum = fmaf(q, q, q_sum);
        k_sum = fmaf(k, k, k_sum);
    }

    q_sum += wave_row_shift_left<8>(q_sum);
    k_sum += wave_row_shift_left<8>(k_sum);
    q_sum += wave_row_shift_left<4>(q_sum);
    k_sum += wave_row_shift_left<4>(k_sum);
    q_sum += wave_row_shift_left<2>(q_sum);
    k_sum += wave_row_shift_left<2>(k_sum);
    q_sum += wave_row_shift_left<1>(q_sum);
    k_sum += wave_row_shift_left<1>(k_sum);

    float q_inv_norm =
        group == 0 ? rsqrtf(q_sum + 1e-6f) : 0.0f;
    float k_inv_norm =
        group == 0 ? rsqrtf(k_sum + 1e-6f) : 0.0f;
    q_inv_norm = wave_read_lane(q_inv_norm, lane - group);
    k_inv_norm = wave_read_lane(k_inv_norm, lane - group);

    const int logical = row * kDim + column0;
    const floatx4 cumsum0 =
        *reinterpret_cast<const floatx4*>(
            smem.phase.gate.g_cumsum + logical);
    const floatx4 cumsum1 =
        *reinterpret_cast<const floatx4*>(
            smem.phase.gate.g_cumsum + logical + 4);
    const floatx4 total_lo =
        *reinterpret_cast<const floatx4*>(smem.phase.gate.tail.g_total_log2 + column0);
    const floatx4 total_hi =
        *reinterpret_cast<const floatx4*>(smem.phase.gate.tail.g_total_log2 + column0 + 4);

    // All threads must capture both gate outputs before normalized data
    // overwrites the shared phase arena.
    block_barrier();

    uint32x4_t q_decayed_words = {0, 0, 0, 0};
    uint32x4_t k_decayed_words = {0, 0, 0, 0};
    uint32x4_t k_inv_words = {0, 0, 0, 0};
    uint32x4_t k_restored_words = {0, 0, 0, 0};

    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int i0 = pair * 2;
        const int i1 = i0 + 1;
        const float cumsum_a =
            i0 < 4 ? cumsum0[i0] : cumsum1[i0 - 4];
        const float cumsum_b =
            i1 < 4 ? cumsum0[i1] : cumsum1[i1 - 4];
        const float total_a = i0 < 4 ? total_lo[i0] : total_hi[i0 - 4];
        const float total_b = i1 < 4 ? total_lo[i1] : total_hi[i1 - 4];
        const NormalizedPairWords pair_words = normalize_pair<DTypeCompute>(
            unpack_compute<DTypeCompute>(q_words, i0), unpack_compute<DTypeCompute>(q_words, i1),
            unpack_compute<DTypeCompute>(k_words, i0), unpack_compute<DTypeCompute>(k_words, i1),
            cumsum_a, cumsum_b, total_a, total_b,
            q_inv_norm, k_inv_norm, scale);
        q_decayed_words[pair] = pair_words.q_decayed;
        k_decayed_words[pair] = pair_words.k_decayed;
        k_inv_words[pair] = pair_words.k_inv;
        k_restored_words[pair] = pair_words.k_restored;
    }

    *reinterpret_cast<uint32x4_t*>(
        smem.phase.normalized.q_decayed +
            wide_index<DTypeCompute>(row, column0)) =
        q_decayed_words;
    *reinterpret_cast<uint32x4_t*>(
        smem.phase.normalized.k_decayed +
            wide_index<DTypeCompute>(row, column0)) =
        k_decayed_words;
    *reinterpret_cast<uint32x4_t*>(
        smem.phase.normalized.k_inv +
            wide_index<DTypeCompute>(row, column0)) =
        k_inv_words;
    const int workspace_element = row * kDim + column0;
    *reinterpret_cast<uint32x4_t*>(ws_qd + workspace_element) =
        q_decayed_words;
    *reinterpret_cast<uint32x4_t*>(ws_kd + workspace_element) =
        k_decayed_words;
    *reinterpret_cast<uint32x4_t*>(ws_kr + workspace_element) =
        k_restored_words;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void store_inv_output(
    const SharedStorageK1T<DTypeCompute>& smem, DTypeCompute* ws_inv) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kChunk * kChunk / 8) {
        const uint32x4_t values =
            *reinterpret_cast<const uint32x4_t*>(
                smem.phase.post.INV + tid * 8);
        *reinterpret_cast<uint32x4_t*>(ws_inv + tid * 8) = values;
    }
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ void store_mqk_output_wave1(
    const floatx4& mqk_c, DTypeCompute* ws_mqk) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid / kWave;
    if (wave != 1) {
        return;
    }
    const int lane = tid % kWave;
    const int row = lane & 15;
    const int lane_group = lane >> 4;

    uint32x2_t packed;
    if constexpr (arch::kUseMmacLit) {
        const int column0 = lane_group * 4;
        floatx4 values = mqk_c;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (column0 + j > row) {
                values[j] = 0.0f;
            }
        }
        packed = {
            pack_compute_pair<DTypeCompute>(values[0], values[1]),
            pack_compute_pair<DTypeCompute>(values[2], values[3])};
    } else {
        memory::fragment::CFragF32 values;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int column = lane_group + j * 4;
            values.v[j] = column > row ? 0.0f : mqk_c[j];
        }
        const auto pack_ctx = memory::fragment::make_pack_ctx(lane);
        const auto words =
            pack_c_to_compute_words<DTypeCompute>(pack_ctx, values);
        packed = {
            static_cast<uint32_t>(words.x),
            static_cast<uint32_t>(words.y)};
    }

    const int output_column0 = lane_group * 4;
    *reinterpret_cast<uint32x2_t*>(
        ws_mqk + row * kChunk + output_column0) = packed;
}

template <typename DTypeCompute = bf16_t>
__device__ __forceinline__ floatx4 gemm_stage_a(
    SharedStorageK1T<DTypeCompute>& smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid / kWave;

    floatx4 accumulator = zero4();
    if (wave < 2) {
        for (int k_unit = 0; k_unit < 4; ++k_unit) {
            const int k_base = k_unit * 32;
            const auto a = memory::kmajor::ds_read_mmac_tile<
                memory::kmajor::WideK, DTypeCompute,
                kChunk, kDim, kDim, 1>(
                    wave == 0
                        ? smem.phase.normalized.k_decayed
                        : smem.phase.normalized.q_decayed,
                0, k_base);
            const auto b = memory::kmajor::ds_read_mmac_tile<
                memory::kmajor::WideK, DTypeCompute,
                kChunk, kDim, kDim, 1>(
                    smem.phase.normalized.k_inv, 0, k_base);
            const Packed16x4<DTypeCompute> a0 = {a[0], a[1]};
            const Packed16x4<DTypeCompute> a1 = {a[2], a[3]};
            const Packed16x4<DTypeCompute> b0 = {b[0], b[1]};
            const Packed16x4<DTypeCompute> b1 = {b[2], b[3]};
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(
                a0, b0, accumulator);
            mmac_f32_16x16x16<kMainCDLayout, Transpose::No>(
                a1, b1, accumulator);
        }
    }

    // All normalized LDS reads must finish before post overwrites the same
    // phase arena. Every wave must participate in this barrier.
    block_barrier();
    return accumulator;
}

// ds_swizzle bit mode keeps lane bits 3/4 (and the 32-lane half), so every
// aligned 8-lane group reads its own lane Source.
template <int Source>
__device__ __forceinline__ float broadcast_in_group8(float value) {
    static_assert(Source >= 0 && Source < 8);
    constexpr int kPattern = (Source << 5) | 0x18;
    return arch::bit_cast<float>(__builtin_amdgcn_ds_swizzle(
        arch::bit_cast<int>(value), kPattern));
}

// One pivot of the 8x8 FP32 forward substitution. Lane (row, group) owns
// local columns group and group + 4 of block row i. Pivot row Step is final
// after the earlier pivots, so its owner in the same 8-lane group broadcasts
// it; rows below update columns left of the pivot with the same FMA order as
// upstream 7afb9f4, then take the negated seed as the pivot column.
template <int Step>
__device__ __forceinline__ void forward_substitution_step(
    float& y0, float& y1, int i, int group, float row_scale) {
    const bool below = i > Step;
    if constexpr (Step >= 1) {
        const float pivot = broadcast_in_group8<Step>(y0);
        if (below && group < Step) y0 = fmaf(row_scale, pivot, y0);
    }
    if constexpr (Step >= 5) {
        const float pivot = broadcast_in_group8<Step>(y1);
        if (below && group + 4 < Step) y1 = fmaf(row_scale, pivot, y1);
    }
    if (below && group == Step) y0 = row_scale;
    if (below && group + 4 == Step) y1 = row_scale;
}

// (I + L)^-1 = [A^-1, 0; -(B^-1 C) A^-1, B^-1] with every intermediate in
// FP32; INV is converted to Compute exactly once. Rows 0-7 of wave0 invert A
// and rows 8-15 invert B, each lane holding two columns of the normal C
// layout, and two FP32 MMACs form the off-diagonal block. Other waves return,
// so only wave-local LDS waits are legal inside this function.
template <typename Compute>
__device__ __forceinline__ void inverse_fwd_subst(
    PostStorageK1T<Compute>& scratch, const floatx4& l_values,
    float beta_value) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= kWaveSize) return;
    const int row = lane & 15;
    const int group = lane >> 4;

    // The GEMM accumulator uses the architecture's main C layout. Publishing
    // the seed row-major lets both targets continue in the normal layout.
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int column = arch::main_cd_column(lane, j);
        scratch.seed[row * kInverseSeedStride + column] =
            column < row ? l_values[j] * beta_value : 0.0f;
    }
    wait_lds();

    const int i = row & 7;
    const float* const seed_row =
        scratch.seed + row * kInverseSeedStride + (row & 8);
    const floatx4 seed_lo = *reinterpret_cast<const floatx4*>(seed_row);
    const floatx4 seed_hi = *reinterpret_cast<const floatx4*>(seed_row + 4);
    // B operand of C = seed[8:16, 0:8]: lane (n, group) holds C[group][n] and
    // C[group + 4][n]. Lanes n >= 8 only feed dc columns that are discarded.
    const floatx2 c_b = {
        scratch.seed[(8 + group) * kInverseSeedStride + row],
        scratch.seed[(12 + group) * kInverseSeedStride + row]};

    float y0 = group == i ? 1.0f : 0.0f;
    float y1 = group + 4 == i ? 1.0f : 0.0f;
    forward_substitution_step<0>(y0, y1, i, group, -seed_lo[0]);
    forward_substitution_step<1>(y0, y1, i, group, -seed_lo[1]);
    forward_substitution_step<2>(y0, y1, i, group, -seed_lo[2]);
    forward_substitution_step<3>(y0, y1, i, group, -seed_lo[3]);
    forward_substitution_step<4>(y0, y1, i, group, -seed_hi[0]);
    forward_substitution_step<5>(y0, y1, i, group, -seed_hi[1]);
    forward_substitution_step<6>(y0, y1, i, group, -seed_hi[2]);

    if (row < 8) {
        scratch.a_inv[i * 8 + group] = y0;
        scratch.a_inv[i * 8 + group + 4] = y1;
    }

    // dc = B^-1 C in rows 8-15. {y0, y1} already sit in the operand slots of
    // K = group and group + 4, so no fragment shuffle is needed; rows 0-7
    // multiply A^-1 and are discarded.
    floatx4 dc = zero4();
    arch::mmac_f32_16x16x8_f32(floatx2{y0, y1}, c_b, dc);

    wait_lds();
    const floatx2 a_inv_b = {
        scratch.a_inv[group * 8 + i],
        scratch.a_inv[(group + 4) * 8 + i]};
    floatx4 off_diagonal = zero4();
    arch::mmac_f32_16x16x8_f32(
        floatx2{-dc[0], -dc[1]}, a_inv_b, off_diagonal);

    // Columns group + 4j: rows 0-7 are [A^-1, 0], rows 8-15 are
    // [-(B^-1 C) A^-1, B^-1].
    const bool lower = row >= 8;
    const float inverse[4] = {
        lower ? off_diagonal[0] : y0,
        lower ? off_diagonal[1] : y1,
        lower ? y0 : 0.0f,
        lower ? y1 : 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        scratch.INV[row * 16 + group + 4 * j] =
            float_to_element<Compute>(inverse[j]);
    }
}

template <bool IsVarlen>
__device__ __forceinline__ bool decode_tile(
    int tile_id, int total_tokens, int sequences,
    const int64_t* cu_seqlens, int& sequence, int& chunk,
    int& sequence_begin, int& actual_length) {
    if constexpr (!IsVarlen) {
        const int sequence_length = total_tokens / sequences;
        const int chunks =
            (sequence_length + kChunk - 1) / kChunk;
        sequence = tile_id / chunks;
        chunk = tile_id % chunks;
        if (sequence >= sequences) {
            return false;
        }
        sequence_begin = sequence * sequence_length;
        actual_length =
            min(kChunk, sequence_length - chunk * kChunk);
        return actual_length > 0;
    } else {
        int remaining = tile_id;
        for (int s = 0; s < sequences; ++s) {
            const int begin = static_cast<int>(cu_seqlens[s]);
            const int end = static_cast<int>(cu_seqlens[s + 1]);
            const int length = end - begin;
            const int chunks = (length + kChunk - 1) / kChunk;
            if (remaining < chunks) {
                sequence = s;
                chunk = remaining;
                sequence_begin = begin;
                actual_length =
                    min(kChunk, length - chunk * kChunk);
                return actual_length > 0;
            }
            remaining -= chunks;
        }
        return false;
    }
}

}  // namespace detail

template <typename DTypeCompute, bool IsVarlen>
__global__ void _flash_kda_fwd_prepare(
    const DTypeCompute* q_ptr, const DTypeCompute* k_ptr, const DTypeCompute* g_ptr,
    const DTypeCompute* beta_ptr, const float* A_log_ptr,
    const float* dt_bias_ptr, float scale, void* workspace_ptr,
    int workspace_record_stride, int total_tokens, int heads, int sequences,
    int fixed_sequence_length, int fixed_chunks,
    const int64_t* cu_seqlens_ptr, float gate_scale) {
    int tile_id = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (head >= heads) {
        return;
    }

    int sequence = 0;
    int chunk = 0;
    int sequence_begin = 0;
    int actual_length = 0;
    if constexpr (!IsVarlen) {
        sequence = static_cast<int>(blockIdx.z);
        chunk = tile_id;
        tile_id = sequence * fixed_chunks + chunk;
        sequence_begin = sequence * fixed_sequence_length;
        actual_length = min(
            kChunk, fixed_sequence_length - chunk * kChunk);
    } else {
        if (!detail::decode_tile<true>(
                tile_id, total_tokens, sequences, cu_seqlens_ptr,
                sequence, chunk, sequence_begin, actual_length)) {
            return;
        }
    }
    (void)sequence;

    __shared__ SharedStorageK1T<DTypeCompute> smem;
    const int t0 = sequence_begin + chunk * kChunk;
    const int row_stride = heads * kDim;
    const DTypeCompute* q_tile =
        q_ptr + static_cast<size_t>(t0) * row_stride + head * kDim;
    const DTypeCompute* k_tile =
        k_ptr + static_cast<size_t>(t0) * row_stride + head * kDim;
    const DTypeCompute* g_tile =
        g_ptr + static_cast<size_t>(t0) * row_stride + head * kDim;

    const int tid = static_cast<int>(threadIdx.x);
    const int row = tid / 16;
    const int group = tid % 16;
    const int row_effective = min(row, actual_length - 1);
    const int column0 = group * 8;

    const auto workspace =
        make_workspace_view<kDim, kChunk, DTypeCompute>(workspace_ptr, heads, workspace_record_stride);
    const size_t record =
        workspace.record_index(static_cast<size_t>(head), static_cast<size_t>(tile_id));
    DTypeCompute* ws_kd = workspace.k_decayed(record);
    DTypeCompute* ws_qd = workspace.q_decayed(record);
    DTypeCompute* ws_kr = workspace.k_restored(record);
    float* ws_g_total_exp =
        workspace.g_total_exp(record);
    DTypeCompute* ws_inv =
        workspace.inv(record);
    DTypeCompute* ws_mqk =
        workspace.mqk(record);

    float a_log_raw = 0.0f;
    float dt_bias = 0.0f;
    if (tid < kDim) {
        a_log_raw = A_log_ptr[head];
        dt_bias = dt_bias_ptr[head * kDim + tid];
    }

    // Start the gmem -> LDS transfer first.  Q/K and beta stay in registers,
    // and the A_log exponential fills part of the asynchronous transfer gap.
    detail::issue_gate_staging_async<DTypeCompute>(
        smem.phase.gate.tail.g_staging,
        g_tile, row_stride, actual_length);
    async_mark();
    // Keep Q/K as regular vector loads. Deferring their vmcnt waits with raw
    // buffer_load increases wavefront arrival skew at the following barriers,
    // which outweighs the hidden VMEM latency and regresses performance.
    const uint32x4_t loaded_q_words =
        *reinterpret_cast<const uint32x4_t*>(
            q_tile + row_effective * row_stride + column0);
    const uint32x4_t loaded_k_words =
        *reinterpret_cast<const uint32x4_t*>(
            k_tile + row_effective * row_stride + column0);
    uint32x4_t q_words = loaded_q_words;
    uint32x4_t k_words = loaded_k_words;
    if (actual_length < kChunk && row >= actual_length) {
        q_words = {0, 0, 0, 0};
        k_words = {0, 0, 0, 0};
    }
    uint16_t beta_raw_bits = 0;
    if (tid < kWave) {
        const int beta_row = tid & (kChunk - 1);
        const int global_beta =
            beta_row < actual_length ? t0 + beta_row : t0;
        beta_raw_bits = element_bits(
            beta_ptr[global_beta * heads + head]);
    }
    float a_log_exp = 0.0f;
    if (tid < kDim) {
        a_log_exp =
            exp2_f32(a_log_raw * kLog2E);
    }

    wait_async_mark<0>();
    block_barrier();
    detail::compute_gate_cumsum<DTypeCompute>(
        smem, a_log_exp, dt_bias, gate_scale, actual_length,
        ws_g_total_exp);

    detail::normalize_and_decay<DTypeCompute>(
        smem, q_words, k_words, scale, actual_length,
        ws_kd, ws_qd, ws_kr);

    // Publish normalized LDS before GEMM begins reading it.
    block_barrier();
    const floatx4 l_values = detail::gemm_stage_a<DTypeCompute>(smem);

    float beta_value = 0.0f;
    if (tid < kWave) {
        beta_value = sigmoid_exp2(
            element_to_float(element_from_bits<DTypeCompute>(beta_raw_bits)));
    }
    detail::inverse_fwd_subst<DTypeCompute>(
        smem.phase.post, l_values, beta_value);
    // Wave0 computes INV while wave1 exports Mqk directly to workspace.
    // The final CTA barrier publishes INV before its vectorized drain.
    detail::store_mqk_output_wave1<DTypeCompute>(l_values, ws_mqk);
    block_barrier();
    detail::store_inv_output<DTypeCompute>(smem, ws_inv);
}

}  // namespace k1
}  // namespace gfx936
