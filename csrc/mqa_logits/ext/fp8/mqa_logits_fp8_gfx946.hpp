// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// gfx946 variant of the compact xT prefill-score kernel.
// gfx946 executes matrix_load_128x16_b8 as a NOP. The K/V and Q tiles are
// loaded with the official __builtin_hcu_tensor_load (TLS) path instead of
// matrix_load_* assembly. The 16x64-byte FP8 tile layout matches
// ds_read_matrix_trans_format_i8(row=3, col=1, alt=0).

#pragma once
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx946__)
#include "../../beta/fp8/utils/compute.hpp"
#include "../../beta/fp8/utils/load.hpp"
#include "../../beta/fp8/utils/window.hpp"

namespace lightop::mqa_fp8 {
namespace {
// One wave scores 16 keys for a single query. Each lane supplies eight
// bytes per MMAC. The four lane groups cover the full 128-byte row.
__device__ __forceinline__ I4 load_half_row(const uint8_t *row, int group) {
    const auto *words = reinterpret_cast<const int *>(row) + group * 2;
    return I4{words[0], words[1], words[8], words[9]};
}

__global__ __launch_bounds__(256) void score_small(MqaFp8Params p) {
    const int lane = threadIdx.x % 64, group = lane / 16, index = lane % 16;
    const int64_t row = blockIdx.x;
    const int64_t first = (int64_t(blockIdx.y) * 4 + threadIdx.x / 64) * 16;
    if (first >= p.n) return;
    const int64_t col = first + index;
    const Window window = load_window(p.ks, p.ke, p.n, row);
    if (first >= window.end || first + 16 <= window.start || window.start >= window.end) {
        if (p.clean_logits && group == 0 && col < p.n)
            p.out[row * p.out_stride_m + col] = -__builtin_inff();
        return;
    }
    const auto *k = p.kv + (col < p.n ? col : first) * 128;
    const I4 k0 = load_half_row(k, group), k1 = load_half_row(k + 64, group);
    float sum = 0;
    for (int h = 0; h < p.h; h += 16) {
        const auto *q = p.q + row * p.q_stride_m + (h + index < p.h ? h + index : h) * 128;
        const F4 dots = dot128(k0, k1, load_half_row(q, group), load_half_row(q + 64, group), F4{});
        // MMAC LIT assigns four adjacent heads to each lane group.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int head = h + group * 4 + j;
            if (head < p.h) sum += relu(dots[j]) * p.weights[row * p.weights_stride_m + head];
        }
    }
    sum += __shfl_xor(sum, 16, 64);
    sum += __shfl_xor(sum, 32, 64);
    if (group == 0 && col < p.n) {
        if (p.kv_scale) sum *= p.kv_scale[col];
        if (p.clean_logits && (col < window.start || col >= window.end)) sum = -__builtin_inff();
        p.out[row * p.out_stride_m + col] = sum;
    }
}

// A 16x128 FP8 tile occupies two consecutive 1 KiB LDS regions.
// The TLS resource has W=16, H=N=1 and C equal to the source row stride.
__device__ __forceinline__ void load_tile(const uint8_t *src, int stride, uint32_t dest) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    constexpr unsigned flags = (1u << 25) | (1u << 26) | (3u << 28);
    const I4 resource = {int(addr), int(((addr >> 32) & 0xffffu) | flags),
                         int(stride | (16u << 16)), int(1u | (1u << 16))};
    using LdsByte = uint8_t __attribute__((address_space(3)));
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const I4 sampler = {0, (half << 16) | (2 << 27), 1 << 10, 0};
        auto *lds = reinterpret_cast<LdsByte *>(uintptr_t(dest + half * 1024));
        __builtin_hcu_tensor_load(resource, sampler, lds, 0, 0, 0, 0, false, false);
    }
}

// Two waves cooperate per 128 keys in the general kernel, four in the packed kernel.
template <int Waves>
__device__ __forceinline__ void load_keys(const uint8_t *keys, uint32_t lds, int wave,
                                          I4 (&kv)[8][2]) {
    static_assert(Waves == 2 || Waves == 4);
    const int group = wave / Waves;
    const uint32_t base = lds + group * 16384;
#pragma unroll
    for (int i = 0; i < 8 / Waves; ++i) {
        const int tile = (wave % Waves) * (8 / Waves) + i;
        load_tile(keys + (group * 8 + tile) * 2048, 128, base + tile * 2048);
    }
    barrier<0, -1, true>();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        kv[i][0] = MLS128x16B8::ds_read_format<0>(base + i * 2048);
        kv[i][1] = MLS128x16B8::ds_read_format<1024>(base + i * 2048);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2)
        finish_kv_half(kv[i][0], kv[i][1], kv[i+1][0], kv[i+1][1]);
    barrier();
}

__device__ __forceinline__ int2 reordered_tile() {
    constexpr unsigned group = 4;
    const unsigned flat = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned base = (flat / (group * gridDim.x)) * group;
    const unsigned count = min(group, gridDim.y - base);
    const unsigned within = flat - base * gridDim.x;
    // Successive query strips visit KV tiles in opposite directions.
    const unsigned key_tile = within / count;
    const bool reverse_keys = ((base / group) & 1u) != 0;
    return make_int2(reverse_keys ? gridDim.x - 1 - key_tile : key_tile, base + within % count);
}

// Each 64-row block has H contiguous 64-element vectors followed by a
// fast-path flag. Keep them outside the result so its stride stays N.
__global__ void prepare_weights(MqaFp8Params p, float *dst) {
    const int64_t first = int64_t(blockIdx.x) * 64;
    const int heads = p.h;
    dst += blockIdx.x * (64 * p.h + 1);
    __shared__ float tile[64][65];
    unsigned largest = 0;
    for (int j = threadIdx.x; j < 64 * heads; j += blockDim.x) {
        const int row = j / heads;
        const int head = j % heads;
        const float w = first + row < p.m ? p.weights[(first + row) * p.weights_stride_m + head] : 0.f;
        tile[row][head] = w;
        largest = max(largest, __float_as_uint(w) & 0x7fffffffu);
    }
    // The fast MMAC loop downscales dots by 2^-25 before clamping to [0,1].
    const int extreme = __syncthreads_or(largest > __float_as_uint(0x1.fffffep102f));
    for (int j = threadIdx.x; j < 64 * heads; j += blockDim.x) {
        const float w = tile[j % 64][j / 64];
        dst[j] = extreme ? w : w * 0x1p25f;
    }
    if (!threadIdx.x) dst[64 * heads] = float(extreme);
}

__device__ __forceinline__ const float *block_weights(const MqaFp8Params &p, int64_t m0) {
    return p.weights + (m0 / 64) * (64 * p.h + 1);
}

// Use the actual GPU-resident row bounds instead of assuming one prefix
// for the whole batch. All four waves must agree before any LDS handoff.
__device__ __forceinline__ bool visible(const MqaFp8Params &p, int64_t m0, int64_t n0, int width) {
    return classify_window<false>(p, m0, n0, tail_rows<64>(p.m - m0), width, threadIdx.x % 64).any;
}

// Accumulate one head for 16 query rows and 128 keys. Both input layouts
// provide the same register fragments after loading Q.
template <bool Fast>
__device__ __forceinline__ void accumulate_head(const I4 (&queries)[2], const I4 (&kv)[8][2],
                                                F2 weight_pair, F4 (&sums)[8]) {
    constexpr int key_tiles_per_wave = 8;
    if constexpr (Fast) {
        const F2 down = {0x1p-25f, 0x1p-25f};
        const F4 zreg = {};
        // Delay the last packed FMA until the next pair's MMAC results
        // are pending. The final pair drains the pipeline below.
        // The first iteration ignores prior/prev. Reuse W as its dummy
        // input. The read-write W constraint keeps W distinct from pending.
        F2 pending = weight_pair;
#pragma unroll
        for (int n16 = 0; n16 < key_tiles_per_wave; n16 += 2) {
            const int prev = n16 == 0 ? key_tiles_per_wave - 1 : n16 - 1;
            asm volatile(
                "; MQA_MMAC_PAIR ;\n\t"
                "v_mmac_f32_16x16x32_fp8_fp8 v[128:131],%[q0],%[b0h0],%[z] lit\n\t"
                "v_mmac_f32_16x16x32_fp8_fp8 v[132:135],%[q0],%[b1h0],%[z] lit\n\t"
                "v_mmac_f32_16x16x32_fp8_fp8 v[128:131],%[q1],%[b0h1],v[128:131] lit\n\t"
                "v_mmac_f32_16x16x32_fp8_fp8 v[132:135],%[q1],%[b1h1],v[132:135] lit\n\t"
                "v_mmac_f32_16x16x32_fp8_fp8 v[128:131],%[q2],%[b0h2],v[128:131] lit\n\t"
                "v_mmac_f32_16x16x32_fp8_fp8 v[132:135],%[q2],%[b1h2],v[132:135] lit\n\t"
                "v_mmac_f32_16x16x32_fp8_fp8 v[128:131],%[q3],%[b0h3],v[128:131] lit\n\t"
                "v_mmac_f32_16x16x32_fp8_fp8 v[132:135],%[q3],%[b1h3],v[132:135] lit\n\t"
                ".if %c[has_prev]\n\t"
                "v_pk_fma_f32 %[prev],%[prior],%[w],%[prev]\n\t"
                ".endif\n\t"
                "v_pk_mul_f32 v[128:129],v[128:129],%[s] clamp\n\t"
                "v_pk_mul_f32 v[130:131],v[130:131],%[s] clamp\n\t"
                "v_pk_mul_f32 v[132:133],v[132:133],%[s] clamp\n\t"
                "v_pk_mul_f32 %[pending],v[134:135],%[s] clamp\n\t"
                "v_pk_fma_f32 %[a0xy],v[128:129],%[w],%[a0xy]\n\t"
                "v_pk_fma_f32 %[a0zw],v[130:131],%[w],%[a0zw]\n\t"
                "v_pk_fma_f32 %[a1xy],v[132:133],%[w],%[a1xy]\n\t"
                : [w] "+v"(weight_pair), [a0xy] "+&v"(sums[n16 + 0].xy),
                  [a0zw] "+&v"(sums[n16 + 0].zw), [a1xy] "+&v"(sums[n16 + 1].xy),
                  [pending] "=v"(pending), [prev] "+&v"(sums[prev].zw)
                : [q0] "v"(queries[0].xy), [b0h0] "v"(kv[n16 + 0][0].xy),
                  [b1h0] "v"(kv[n16 + 1][0].xy), [q1] "v"(queries[0].zw),
                  [b0h1] "v"(kv[n16 + 0][0].zw), [b1h1] "v"(kv[n16 + 1][0].zw),
                  [q2] "v"(queries[1].xy), [b0h2] "v"(kv[n16 + 0][1].xy),
                  [b1h2] "v"(kv[n16 + 1][1].xy), [q3] "v"(queries[1].zw),
                  [b0h3] "v"(kv[n16 + 0][1].zw), [b1h3] "v"(kv[n16 + 1][1].zw),
                  [prior] "v"(pending), [has_prev] "n"(int(n16 != 0)), [z] "v"(zreg),
                  [s] "v"(down)
                : "v128", "v129", "v130", "v131", "v132", "v133", "v134", "v135");
        }
        asm volatile("v_pk_fma_f32 %0,%1,%2,%0"
                     : "+v"(sums[key_tiles_per_wave - 1].zw)
                     : "v"(pending), "v"(weight_pair));
    } else {
#pragma unroll
        for (int i = 0; i < key_tiles_per_wave; ++i) {
            const F4 dot = dot128(queries[0], queries[1], kv[i][0], kv[i][1], F4{});
            sums[i] = accumulate_relu_ready(sums[i], dot, weight_pair);
        }
    }
}

template <int Stages, int Unroll, class Compute>
__device__ __forceinline__ void for_each_head(int heads, Compute compute) {
    for (int base = 0; base < heads; base += Unroll) {
#pragma unroll
        for (int i = 0; i < Unroll; ++i) compute(base + i, i % Stages);
    }
}

template <bool Fast>
__device__ __forceinline__ void score_tile(MqaFp8Params p, uint8_t *shared, int64_t m0, int64_t n0) {
    constexpr int keys_per_wave = 128, key_tiles_per_wave = 8;
    const int heads = p.h;
    const uint32_t shared_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const int row_wave = wave % 2, col_wave = wave / 2;
    I4 kv[key_tiles_per_wave][2];
    const I4 scale_descriptor = ScalarBufferLoad::make_descriptor(p.kv_scale + n0);
    load_keys<2>(p.kv + n0 * 128, shared_base, wave, kv);
    const I4 weight_descriptor = WeightBufferLoad::make_descriptor(block_weights(p, m0));
    const uint32_t weight_offset = (row_wave * 32 + lane % 32) * 4;
    auto load_query = [&](int head, int stage) {
        const uint32_t dest = shared_base + stage * 8192 + wave * 2048;
        const auto *q = p.q + ((m0 + wave * 16) * heads + head) * 128;
        load_tile(q, heads * 128, dest);
    };
    float current_weight, pending_weight = 0;
    load_query(0, 0);
    current_weight = WeightBufferLoad::load(weight_descriptor, weight_offset, 0);
    finish_weight(current_weight);
    barrier();

    F4 sums[2][key_tiles_per_wave] = {};
    auto compute_head = [&](int head, int stage) {
        // The preceding WG barrier published this head's Q. Read its first
        // M16 and shuffle the ready W before next-head GMEM address work.
        // Matrix DS and shuffle retain compiler-managed waits. MMAC uses
        // independent inline outputs with independent C/D; Q stays double buffered.
        I4 queries[2][2];
        float weights[2];
        const float source_weight = current_weight;
        const int first_m = row_wave * 2;
        const uint32_t q_stage = shared_base + stage * 8192 + first_m * 2048;
        queries[0][0] = MLS128x16B8::ds_read_format<0>(q_stage);
        queries[0][1] = MLS128x16B8::ds_read_format<1024>(q_stage);
        queries[1][0] = MLS128x16B8::ds_read_format<2048>(q_stage);
        queries[1][1] = MLS128x16B8::ds_read_format<3072>(q_stage);
        weights[0] = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(source_weight), 15));
        __builtin_hcu_sched_barrier(0);

        // Prefetch the next head's Q into the other LDS stage and its
        // per-row W into a pending VGPR. The current head uses current_weight;
        // the VM drain below completes pending_weight before it is rotated.
        const int next_head = (head + 1) & (heads - 1);
        const bool needs_next = head + 1 < heads;
        if (needs_next) {
            const uint32_t next_woff = next_head * 64 * sizeof(float);
            pending_weight = WeightBufferLoad::load(weight_descriptor, weight_offset, next_woff);
            load_query(next_head, stage ^ 1);
        }

        weights[1] = __int_as_float(
            __builtin_amdgcn_ds_swizzle(__float_as_int(source_weight), 15 | (16 << 5)));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            accumulate_head<Fast>(queries[i], kv, F2{weights[i], weights[i]}, sums[i]);
            __builtin_hcu_sched_barrier(0);
        }

        if (needs_next) {
            finish_weight(pending_weight);
            barrier();
            current_weight = pending_weight;
        }
    };
    for_each_head<2, 8>(heads, compute_head);
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    barrier();

    F4 consumer_scale[2];
#pragma unroll
    for (int panel = 0; panel < 2; ++panel) {
        const int col = col_wave * keys_per_wave + panel * 64 + (lane % 16) * 4;
        consumer_scale[panel] = load_scale_buffer<4, true>(scale_descriptor, col, 256);
    }
    const bool vector_out = output_vector_aligned<4>(p.out, p.out_stride_m);
    // Reuse 16 KiB only after the final Q/W handoff. Each wave owns 4 KiB.
    // F4-aligned XOR swizzle redistributes the MMAC ownership into consecutive
    // lane stores. Four M16 stages cover the full 64 KiB CTA output.
    using LdsF4 = F4 __attribute__((address_space(3)));
    auto *output_lds =
        reinterpret_cast<LdsF4 *>(uintptr_t(uint32_t(reinterpret_cast<uintptr_t>(shared))));
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        for (int panel = 0; panel < 2; ++panel) {
            const int producer_row = lane % 16;
#pragma unroll
            for (int n16 = 0; n16 < 4; ++n16) {
                const int producer_col = n16 * 16 + 4 * (lane / 16);
                const int swizzled_col = producer_col ^ (producer_row << 2);
                F4 result = sums[m16][panel * 4 + n16];
                output_lds[wave * 256 + producer_row * 16 + swizzled_col / 4] = result;
            }
            // This wave owns its 4 KiB region. Drain writes before cross-lane reads.
            __builtin_hcu_sched_barrier(0);
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int consumer_row = 4 * r + lane / 16;
                const int consumer_col = 4 * (lane % 16);
                const int swizzled_col = consumer_col ^ (consumer_row << 2);
                const F4 result = output_lds[wave * 256 + consumer_row * 16 + swizzled_col / 4];
                const int64_t row = m0 + (row_wave * 2 + m16) * 16 + consumer_row;
                const int64_t col = n0 + col_wave * keys_per_wave + panel * 64 + consumer_col;

                if (row >= p.m || col >= p.n) continue;
                float *out = p.out + row * p.out_stride_m + col;
                const F4 scaled = result * consumer_scale[panel];
                if (col + 4 <= p.n)
                    store_logits4(out, scaled, vector_out);
                else {
                    for (int j = 0; j < p.n - col; ++j)
                        out[j] = scaled[j];
                }
            }
            // Complete all reads before the next M16 overwrites this scratch.
            __builtin_hcu_sched_barrier(0);
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_hcu_sched_barrier(0);
        }
    }
    wait_vm(); // Explicit completion of this wave's output stores.
}

__global__ __launch_bounds__(256) void xt_mqa(MqaFp8Params p) {
    __shared__ __align__(256) uint8_t tile[32768];
    const int2 index = reordered_tile();
    const int64_t m0 = int64_t(index.y) * 64, n0 = int64_t(index.x) * 256;
    if (!visible(p, m0, n0, 256)) return;
    if (block_weights(p, m0)[64 * p.h] != 0.f)
        score_tile<false>(p, tile, m0, n0);
    else
        score_tile<true>(p, tile, m0, n0);
}

// One wave packs one head for 16 rows in MMAC operand order.
// 136 vectors = 128 x I4 for Q followed by 16 duplicated F2 weights.
__global__ void pack_q(const uint8_t *q, I4 *dst, const float *weights) {
    __shared__ __align__(256) uint8_t lds[8192];
    const unsigned w = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const unsigned i = blockIdx.x * 4 + w;
    const uint32_t a = uint32_t(uintptr_t(lds)) + 2048 * w;
    load_tile(q + int64_t(i / 64) * 131072 + (i % 64) * 128, 8192, a);
    wait_vm();
    const int64_t block = i / 256;
    const unsigned h = i % 64;
    const float weight = weights[block * (64 * 64 + 1) + h * 64 + (i / 64 % 4) * 16 + lane % 16];
    if (lane < 16) reinterpret_cast<F2 *>(dst + int64_t(i) * 136 + 128)[lane] = F2{weight, weight};
    dst[int64_t(i) * 136 + lane] = MLS128x16B8::ds_read_format<0>(a);
    dst[int64_t(i) * 136 + 64 + lane] = MLS128x16B8::ds_read_format<1024>(a);
}
template <bool Fast> __device__ __forceinline__ void score_packed(MqaFp8Params p, uint8_t *shared) {
    constexpr int heads = 64, key_tiles_per_wave = 8;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const int2 tile = reordered_tile();
    const int64_t m0 = int64_t(tile.y) * 64;
    const uint32_t shared_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    // Each wave owns 16 rows across the full CTA width. Reuse LDS and VGPRs every 128 keys.
#pragma unroll 1
    for (int panel = 0; panel < 512 / 128; ++panel) {
        const int64_t n0 = tile.x * 512 + panel * 128;
        if (!visible(p, m0, n0, 128)) continue;
        const I4 scale_descriptor = ScalarBufferLoad::make_descriptor(p.kv_scale + n0);
        I4 kv[key_tiles_per_wave][2];
        load_keys<4>(p.kv + n0 * 128, shared_base, wave, kv);
        // Tail waves 2 and 3 still load K and participate in all CTA barriers.
        if (m0 + wave * 16 < p.m) {
            const I4 qr = WeightBufferLoad::make_descriptor(p.q + (m0 + wave * 16) * 64 * 136);
            // Prefetch two heads. Three outstanding loads belong to the next head.
            // Wrap the two unused prefetches to avoid reading past the packed allocation.
            I4 ring[4][2];
            F2 ws[4];
            auto fetch = [&](int h, int j) {
                const uint32_t off = h * 136 * 16;
                asm volatile("buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
                             "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024"
                             : "=&v"(ring[j][0]), "=&v"(ring[j][1])
                             : "v"(lane * 16), "s"(qr), "s"(off)
                             : "memory");
                asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen offset:2048"
                             : "=&v"(ws[j])
                             : "v"((lane % 16) * 8), "s"(qr), "s"(off)
                             : "memory");
            };
#pragma unroll
            for (int i = 0; i < 2; ++i)
                fetch(i, i);
            F4 sums[key_tiles_per_wave] = {};
            auto compute_head = [&](int head, int stage) {
                F2 current_weight = ws[stage];
                I4 queries[2] = {ring[stage][0], ring[stage][1]};
                asm volatile("s_waitcnt vmcnt(%3)"
                             : "+v"(queries[0]), "+v"(queries[1]), "+v"(current_weight)
                             : "n"(3)
                             : "memory");
                fetch((head + 2) % heads, (stage + 2) % 4);

                accumulate_head<Fast>(queries, kv, current_weight, sums);
            };
            for_each_head<4, 32>(heads, compute_head);
            wait_vm();

            const int EpilogueStride = p.out_stride_m;
            uint32_t post_zero;
            asm volatile("s_mov_b32 %0, 0" : "=s"(post_zero) : : "memory");
            const int lane_epi = int((threadIdx.x + post_zero) & 63);
            using LdsF4 = F4 __attribute__((address_space(3)));
            using LdsF = float __attribute__((address_space(3)));
            const uint32_t epi_lds = shared_base + wave * 8192;
            const int epi_r = lane_epi & 15;
            const int epi_g = lane_epi >> 4;
            const int epi_gsw = epi_g ^ (epi_r >> 2);
            LdsF4 *lds_f4 = reinterpret_cast<LdsF4 *>(uintptr_t(epi_lds));
            auto make_store_rsrc = [&](const float *ptr) {
                const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
                return I4{int(a), int(a >> 32), int(EpilogueStride), 0x00010000};
            };

            constexpr int num_chunks = 2;
            auto store_tile = [&](const I4 &rs, int tile, auto offc) {
                constexpr int off = decltype(offc)::value;
                LdsF *lp = reinterpret_cast<LdsF *>(uintptr_t(epi_lds + tile * 1024));
                __builtin_hcu_matrix_store_16x16_b32_lds(rs, lp, off, false, false, true, false);
            };
#pragma unroll
            for (int chunk = 0; chunk < num_chunks; ++chunk) {
                const int block_base = chunk * 4;
                const int64_t base_col = block_base * 16;
                const float *dst0 =
                    p.out + m0 * EpilogueStride + n0 + wave * 16 * EpilogueStride + base_col;
                const I4 rsrc0 = make_store_rsrc(dst0);
#pragma unroll
                for (int bl = 0; bl < 4; ++bl) {
                    const int block = block_base + bl;
                    const int col = block * 16 + 4 * epi_g;
                    const F4 scale = load_scale_buffer<4, true>(scale_descriptor, col, 512);
                    {
                        const int tile = bl;
                        const int rr = epi_r ^ bl;
                        const uint32_t lds_idx = uint32_t((rr << 2) + epi_gsw);
                        const F4 scaled = sums[block] * scale;
                        lds_f4[tile * 64 + lds_idx] = scaled;
                    }
                }
                __builtin_hcu_sched_barrier(0);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_hcu_sched_barrier(0);
                store_tile(rsrc0, 0, std::integral_constant<int, 0>{});
                store_tile(rsrc0, 1, std::integral_constant<int, 16>{});
                store_tile(rsrc0, 2, std::integral_constant<int, 32>{});
                store_tile(rsrc0, 3, std::integral_constant<int, 48>{});
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt vmcnt(0)" ::: "memory");
            }

            wait_vm();
        }
        barrier();
    }
}
__global__ __launch_bounds__(256)
    __attribute__((amdgpu_num_vgpr(168))) void xt_mqa_causal_opt(MqaFp8Params p) {
    __shared__ __align__(256) uint8_t tile[32768];
    const int64_t row = int64_t(reordered_tile().y) * 64;
    if (block_weights(p, row)[64 * 64] != 0.f)
        score_packed<false>(p, tile);
    else
        score_packed<true>(p, tile);
}

// Apply the mask after scaling, including skipped tiles and zero/negative scales.
__global__ void clean_windows(MqaFp8Params p) {
    const int64_t row = blockIdx.x;
    const Window w = load_window(p.ks, p.ke, p.n, row);
    float *out = p.out + row * p.out_stride_m;
    for (int64_t i = threadIdx.x; i < w.start; i += blockDim.x)
        out[i] = -__builtin_inff();
    for (int64_t i = max(w.start, w.end) + threadIdx.x; i < p.n; i += blockDim.x)
        out[i] = -__builtin_inff();
}

hipError_t launch_causal(MqaFp8Params p, float *weights, uint8_t *packed, hipStream_t stream) {
    const unsigned blocks = (p.m + 63) / 64;
    prepare_weights<<<blocks, 256, 0, stream>>>(p, weights);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    p.weights = weights;
    if (packed) {
        pack_q<<<blocks * 64, 256, 0, stream>>>(p.q, reinterpret_cast<I4 *>(packed), weights);
        status = hipGetLastError();
        if (status != hipSuccess) return status;
        p.q = packed;
        xt_mqa_causal_opt<<<dim3(p.n / 512, blocks), 256, 0, stream>>>(p);
    } else {
        xt_mqa<<<dim3((p.n + 255) / 256, blocks), 256, 0, stream>>>(p);
    }
    status = hipGetLastError();
    if (status != hipSuccess || !p.clean_logits) return status;
    clean_windows<<<p.m, 256, 0, stream>>>(p);
    return hipGetLastError();
}
} // namespace
} // namespace lightop::mqa_fp8
#endif
