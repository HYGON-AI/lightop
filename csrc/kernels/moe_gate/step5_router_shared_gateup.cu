// SPDX-License-Identifier: Apache-2.0
// Step5 replicated shared expert, gfx938. Each wave handles 16 owner rows
// and two 16-column tiles. The following TopK reads four ordered router partials
// and four INT32 gate/up results, all contiguous by row.
#include "kernels/step5.h"
#include <hip/hip_runtime.h>

namespace {
using I4 = int __attribute__((ext_vector_type(4)));
using I2 = int __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using B4 = short __attribute__((ext_vector_type(4)));
union Tile { I4 v; I2 i[2]; B4 b[2]; };

constexpr int experts = 352;
constexpr int width = 1536;
// One wave reuses a 16-row activation fragment across two router tiles
// or two Gate+Up pairs. Keep the four ordered BF16 router partials.
// The four INT32 shared partials are reduced exactly in the epilogue.
constexpr int router_waves = 4 * (experts / 32);
constexpr int shared_waves = 4 * (width / 32);
constexpr int router_stages = 6;
constexpr int shared_stages = 2;

__global__ void step5_router_shared_gateup_kernel(
    const short* __restrict__ x, const signed char* __restrict__ xq,
    const I4* __restrict__ router, const I4* __restrict__ shared,
    int* __restrict__ parts, int rows) {
#if defined(__gfx938__)
    int lane = threadIdx.x, h = lane % 16, group = lane / 16;
    int tile = blockIdx.y, padded = gridDim.y * 16;
    int dst = tile * 16 + h, row = min(dst, rows - 1);
    // 17 and 236 are coprime, interleaving both branches without collisions.
    int wave = (blockIdx.x * 17) % (router_waves + shared_waves);
    if (wave < router_waves) {
        int n = wave / 4 * 2, split = wave % 4;
        const short* input = x + row * 4096 + split * 1024 + group * 4;
        Tile w[router_stages][2];
        B4 a[router_stages][2];
        F4 acc[2] = {};
        auto load = [&](int i, int k) __attribute__((always_inline)) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                w[i][j].v = router[((split * 32 + k) * 22 + n + j) * 64 + lane];
            a[i][0] = *reinterpret_cast<const B4*>(input + k * 32);
            a[i][1] = *reinterpret_cast<const B4*>(input + k * 32 + 16);
            __builtin_amdgcn_sched_barrier(0);
        };
        #pragma unroll
        for (int i = 0; i < router_stages; ++i) load(i, i);
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int i = k % router_stages;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[j] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
                        a[i][p], w[i][j].b[p], acc[j], false, false);
            }
            if (k + router_stages < 32) load(i, k + router_stages);
        }
        int offset = (split * padded + dst) * experts + n * 16 + group * 4;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            *reinterpret_cast<F4*>(parts + offset + j * 16) = acc[j];
    } else {
        int id = wave - router_waves, n = id / 4 * 2, split = id % 4;
        const signed char* input = xq + row * 4096 + group * 16;
        Tile a[shared_stages], b[shared_stages][2], c[shared_stages][2];
        I4 gate[2] = {}, up[2] = {};
        auto load = [&](int i, int k) __attribute__((always_inline)) {
            int pos = split * 16 + k;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int offset = (pos * 96 + n + j) * 128 + lane;
                b[i][j].v = shared[offset];
                c[i][j].v = shared[offset + 64];
            }
            a[i].v = *reinterpret_cast<const I4*>(input + pos * 64);
            __builtin_amdgcn_sched_barrier(0);
        };
        #pragma unroll
        for (int i = 0; i < shared_stages; ++i) load(i, i);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int i = k % shared_stages;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    gate[j] = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
                        a[i].i[p], b[i][j].i[p], gate[j], false, false, false);
                    up[j] = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
                        a[i].i[p], c[i][j].i[p], up[j], false, false, false);
                }
            }
            if (k + shared_stages < 16) load(i, k + shared_stages);
        }
        int offset = 4 * padded * experts + (split * padded + dst) * 2 * width
                     + n * 16 + group * 4;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            *reinterpret_cast<I4*>(parts + offset + j * 16) = gate[j];
            *reinterpret_cast<I4*>(parts + offset + width + j * 16) = up[j];
        }
    }
#endif
}
}  // namespace

extern "C" int step5_router_shared_gateup(const short* x, const signed char* xq,
                           const void* router, const void* shared, int* parts,
                           int rows, hipStream_t stream) {
    if (rows < 1 || rows > 64) return int(hipErrorInvalidValue);
    dim3 grid(router_waves + shared_waves, (rows + 15) / 16);
    step5_router_shared_gateup_kernel<<<grid, 64, 0, stream>>>(x, xq, static_cast<const I4*>(router), static_cast<const I4*>(shared), parts, rows);
    return int(hipGetLastError());
}
