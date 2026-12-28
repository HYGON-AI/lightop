// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// gfx946 variant of the compact xT prefill-score kernel.
// gfx946 executes matrix_load_128x16_b8 as a NOP. The K/V and Q tiles are
// loaded with the official __builtin_hcu_tensor_load (TLS) path instead of
// matrix_load_* assembly. The 16x64-byte FP8 tile layout matches
// ds_read_matrix_trans_format_i8(row=3, col=1, alt=0).

#include "ext/fp8/mqa_logits_ext_fp8_interface.h"
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx946__)
#include "beta/fp8/utils/compute.hpp"
#include "beta/fp8/utils/load.hpp"
#include "beta/fp8/utils/window.hpp"
#include <type_traits>

namespace lightop::mqa_fp8 {
namespace {
// TLS (tensor_load) resource/sampler descriptors and builtin wrapper.
// Resource is a 4xSGPR T# descriptor for a rank-1 4D NHWGC tensor:
// N=1, H, W, C. Data is FP8/raw bytes so data_type=3 (int8).
struct TlsWord4 {
    uint32_t x, y, z, w;
};

__device__ __forceinline__ I4 make_tls_resource(const void *base, uint32_t C, uint32_t W, uint32_t H,
                                                uint32_t N) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
    TlsWord4 r;
    r.x = uint32_t(addr);
    r.y = uint32_t((addr >> 32) & 0xffffu) | (1u << 25) // cache_swizzle = 1
          | (1u << 26)                                  // rank = 1 (4D)
          | (3u << 28);                                 // data_type = 3 (1-byte / int8)
    r.z = (C & 0xffffu) | ((W & 0xffffu) << 16);
    r.w = (H & 0xffffu) | ((N & 0xffffu) << 16);
    I4 v = __builtin_bit_cast(I4, r);
    v.x = __builtin_amdgcn_readfirstlane(v.x);
    v.y = __builtin_amdgcn_readfirstlane(v.y);
    v.z = __builtin_amdgcn_readfirstlane(v.z);
    v.w = __builtin_amdgcn_readfirstlane(v.w);
    return v;
}

__device__ __forceinline__ I4 make_tls_sampler(uint32_t on, uint32_t oy, uint32_t ox, uint32_t coffset,
                                               uint32_t channels_per_pixel = 2) {
    TlsWord4 s;
    s.x = (ox & 0xffffu) | ((oy & 0xffffu) << 16);
    s.y = (on & 0xffffu) | ((coffset & 0x7ffu) << 16) | ((channels_per_pixel & 0x1fu) << 27);
    s.z = (1u << 10); // load_mode = 1; 16 pixels/column, stride 1, 1x1 filter
    s.w = 0;          // NHWGC interleave, no oob fill, no LDS swizzle
    I4 v = __builtin_bit_cast(I4, s);
    v.x = __builtin_amdgcn_readfirstlane(v.x);
    v.y = __builtin_amdgcn_readfirstlane(v.y);
    v.z = __builtin_amdgcn_readfirstlane(v.z);
    v.w = __builtin_amdgcn_readfirstlane(v.w);
    return v;
}

using LdsByte = uint8_t __attribute__((address_space(3)));
__device__ __forceinline__ LdsByte *tls_lds(uint32_t addr) {
    return reinterpret_cast<LdsByte *>(uintptr_t(addr));
}

__device__ __forceinline__ void tls_load(const I4 &resource, const I4 &sampler, uint32_t dest) {
    __builtin_hcu_tensor_load(resource, sampler, tls_lds(dest), 0, 0, 0, 0, false, false);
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
    const I4 kv_tls_sampler0 = make_tls_sampler(0, 0, 0, 0);
    const I4 kv_tls_sampler1 = make_tls_sampler(0, 0, 0, 1);
    // gfx946 has 128 KiB LDS per CU. Use 32 KiB: each column-wave group
    // owns 16 KiB holding all 128 keys. Its two row waves each load 64 keys,
    // issuing all TLS reads together, then every wave reads all 8 N16 tiles.
    const uint32_t kv_col_base = shared_base + col_wave * 16384;
    const uint32_t kv_load_base = kv_col_base + row_wave * 8192;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int64_t row = n0 + col_wave * keys_per_wave + row_wave * 64 + t * 16;
        const uintptr_t ka = reinterpret_cast<uintptr_t>(p.kv + row * 128);
        const I4 kv_tls_resource = {int(ka),
                                    int(((ka >> 32) & 0xffffu) | (1u << 25) | (1u << 26) | (3u << 28)),
                                    int(128u | (16u << 16)), int(1u | (1u << 16))};
        const uint32_t dest = kv_load_base + t * 2048;
        tls_load(kv_tls_resource, kv_tls_sampler0, dest);
        tls_load(kv_tls_resource, kv_tls_sampler1, dest + 1024);
    }
    barrier<0, -1, true>();
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
        for (int d = 0; d < 2; ++d)
            kv[t][d] = MLS128x16B8::ds_read_format<>(kv_col_base + t * 2048 + d * 1024);
    }
    finish_kv_half(kv[0][0], kv[0][1], kv[1][0], kv[1][1]);
    finish_kv_half(kv[2][0], kv[2][1], kv[3][0], kv[3][1]);
    finish_kv_half(kv[4][0], kv[4][1], kv[5][0], kv[5][1]);
    finish_kv_half(kv[6][0], kv[6][1], kv[7][0], kv[7][1]);

    barrier();
    const I4 weight_descriptor = WeightBufferLoad::make_descriptor(block_weights(p, m0));
    const uint32_t weight_offset = (row_wave * 32 + lane % 32) * 4;
    auto load_query = [&](int head, int stage) {
        const uint32_t dest = shared_base + stage * 8192 + wave * 2048;
        const auto *q = p.q + ((m0 + wave * 16) * heads + head) * 128;
        const auto resource = make_tls_resource(q, heads * 128, 16, 1, 1);
        tls_load(resource, kv_tls_sampler0, dest);
        tls_load(resource, kv_tls_sampler1, dest + 1024);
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

        // Immediate DS offsets let all four M16 reads share the stage's M0.
        auto compute_m16 = [&](auto m_tag) {
            constexpr int m16 = decltype(m_tag)::value;
            const int current = m16 & 1;
            F2 weight_pair = {weights[current], weights[current]};

            if constexpr (Fast) {
                const F2 down = {0x1p-25f, 0x1p-25f};
                const F4 zreg = {};
                if (m16 < 1) {
                    weights[current ^ 1] = __int_as_float(
                        __builtin_amdgcn_ds_swizzle(__float_as_int(source_weight), 15 | (16 << 5)));
                    __builtin_hcu_sched_barrier(0);
                }
                // Delay the last packed FMA until the next pair's MMAC results
                // are pending. The final pair drains the pipeline below.
                // The first iteration ignores prior/prev. Reuse W as its dummy
                // input. The read-write W constraint keeps W distinct from pending.
                F2 pending = weight_pair;
#pragma unroll
                for (int n16 = 0; n16 < key_tiles_per_wave; n16 += 2) {
                    const int prev = n16 == 0 ? key_tiles_per_wave - 1 : n16 - 1;
                    asm volatile(
                        "; MQA_MMAC_PAIR ;\n\t" // 64 x 64 x 128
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
                        : [w] "+v"(weight_pair), [a0xy] "+&v"(sums[m16][n16 + 0].xy),
                          [a0zw] "+&v"(sums[m16][n16 + 0].zw), [a1xy] "+&v"(sums[m16][n16 + 1].xy),
                          [pending] "=v"(pending), [prev] "+&v"(sums[m16][prev].zw)
                        : [q0] "v"(queries[current][0].xy), [b0h0] "v"(kv[n16 + 0][0].xy),
                          [b1h0] "v"(kv[n16 + 1][0].xy), [q1] "v"(queries[current][0].zw),
                          [b0h1] "v"(kv[n16 + 0][0].zw), [b1h1] "v"(kv[n16 + 1][0].zw),
                          [q2] "v"(queries[current][1].xy), [b0h2] "v"(kv[n16 + 0][1].xy),
                          [b1h2] "v"(kv[n16 + 1][1].xy), [q3] "v"(queries[current][1].zw),
                          [b0h3] "v"(kv[n16 + 0][1].zw), [b1h3] "v"(kv[n16 + 1][1].zw),
                          [prior] "v"(pending), [has_prev] "n"(int(n16 != 0)), [z] "v"(zreg),
                          [s] "v"(down)
                        : "v128", "v129", "v130", "v131", "v132", "v133", "v134", "v135");
                }
                asm volatile("v_pk_fma_f32 %0,%1,%2,%0"
                             : "+v"(sums[m16][key_tiles_per_wave - 1].zw)
                             : "v"(pending), "v"(weight_pair));
            } else {
#pragma unroll
                for (int n16 = 0; n16 < key_tiles_per_wave; ++n16) {
                    F4 dot = {};
                    dot = mmac<0>(queries[current][0], kv[n16][0], dot);
                    dot = mmac<1>(queries[current][0], kv[n16][0], dot);
                    if (m16 < 1 && n16 == 0) {
                        weights[current ^ 1] = __int_as_float(
                            __builtin_amdgcn_ds_swizzle(__float_as_int(source_weight), 15 | (16 << 5)));
                        __builtin_hcu_sched_barrier(0);
                    }
                    dot = mmac<0>(queries[current][1], kv[n16][1], dot);
                    dot = mmac<1>(queries[current][1], kv[n16][1], dot);
                    sums[m16][n16] = accumulate_relu_ready(sums[m16][n16], dot, weight_pair);
                }
            }
            __builtin_hcu_sched_barrier(0);
        };
        compute_m16(std::integral_constant<int, 0>{});
        compute_m16(std::integral_constant<int, 1>{});

        if (needs_next) {
            finish_weight(pending_weight);
            barrier();
            current_weight = pending_weight;
        }
    };
    auto compute_eight_heads = [&](int base) {
        compute_head(base + 0, 0);
        compute_head(base + 1, 1);
        compute_head(base + 2, 0);
        compute_head(base + 3, 1);
        compute_head(base + 4, 0);
        compute_head(base + 5, 1);
        compute_head(base + 6, 0);
        compute_head(base + 7, 1);
    };

    for (int base = 0; base < heads; base += 8)
        compute_eight_heads(base);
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

#include "ext/fp8/score_packed.hpp"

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
} // namespace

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
} // namespace lightop::mqa_fp8
#endif
