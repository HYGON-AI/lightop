// SPDX-License-Identifier: Apache-2.0
#pragma once
// One wave packs one head for 16 rows in MMAC operand order.
// 136 vectors = 128 x I4 for Q followed by 16 duplicated F2 weights.
__global__ void pack_q(const uint8_t *q, I4 *dst, const float *weights) {
    __shared__ __align__(256) uint8_t lds[8192];
    const unsigned w = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const unsigned i = blockIdx.x * 4 + w;
    auto r = make_tls_resource(q + int64_t(i / 64) * 131072 + (i % 64) * 128, 8192, 16, 1, 1);
    const uint32_t a = uint32_t(uintptr_t(lds)) + 2048 * w;
    tls_load(r, make_tls_sampler(0, 0, 0, 0), a);
    tls_load(r, make_tls_sampler(0, 0, 0, 1), a + 1024);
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
    const auto kv_tls_sampler0 = make_tls_sampler(0, 0, 0, 0);
    const auto kv_tls_sampler1 = make_tls_sampler(0, 0, 0, 1);
    // Each wave owns 16 rows across the full CTA width. Reuse LDS and VGPRs every 128 keys.
#pragma unroll 1
    for (int panel = 0; panel < 512 / 128; ++panel) {
        const int64_t n0 = tile.x * 512 + panel * 128;
        if (!visible(p, m0, n0, 128)) continue;
        const I4 scale_descriptor = ScalarBufferLoad::make_descriptor(p.kv_scale + n0);
        I4 kv[key_tiles_per_wave][2];
        const uint32_t kv_col_base = shared_base;
        const uint32_t kv_load_base = shared_base + wave * 4096;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int64_t row = n0 + wave * 32 + t * 16;
            const uintptr_t ka = reinterpret_cast<uintptr_t>(p.kv + row * 128);
            const I4 kv_tls_resource = {
                int(ka), int(((ka >> 32) & 0xffffu) | (1u << 25) | (1u << 26) | (3u << 28)),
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

                F2 weight_pair = current_weight;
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
                    for (int n16 = 0; n16 < key_tiles_per_wave; ++n16) {
                        F4 dot = {};
                        dot = mmac<0>(queries[0], kv[n16][0], dot);
                        dot = mmac<1>(queries[0], kv[n16][0], dot);
                        dot = mmac<0>(queries[1], kv[n16][1], dot);
                        dot = mmac<1>(queries[1], kv[n16][1], dot);
                        sums[n16] = accumulate_relu_ready(sums[n16], dot, weight_pair);
                    }
                }
            };
            auto compute_eight_heads = [&](int base) {
                compute_head(base + 0, 0);
                compute_head(base + 1, 1);
                compute_head(base + 2, 2);
                compute_head(base + 3, 3);
                compute_head(base + 4, 0);
                compute_head(base + 5, 1);
                compute_head(base + 6, 2);
                compute_head(base + 7, 3);
            };

            for (int base = 0; base < heads; base += 32) {
                compute_eight_heads(base + 0);
                compute_eight_heads(base + 8);
                compute_eight_heads(base + 16);
                compute_eight_heads(base + 24);
            }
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
