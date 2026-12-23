// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Adapted from Humming w8a8_n32.cu (341e9fc). gfx938 dense INT8 only.
#include "router_mm.cuh"
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace {
using I32x2 = int __attribute__((ext_vector_type(2)));
using I32x4 = int __attribute__((ext_vector_type(4)));
using N32Word = unsigned __attribute__((ext_vector_type(4)));
using U16x8 = unsigned short __attribute__((ext_vector_type(8)));

union W8Reg16 {
  N32Word u4;
  I32x2 half[2];
};

__device__ __forceinline__ N32Word w8_rsrc_a(const void *ptr, int stride,
                                             uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uint32_t hi = uint32_t(addr >> 32);
  if ((stride & 128) == 0) {
    hi |= (1u << 30) | ((uint32_t(stride) & 0x3fffu) << 16);
  }
  return {uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
          uint32_t(__builtin_amdgcn_readfirstlane(hi)), size_bytes,
          0x00020000u};
}

template <uint32_t B_FLAGS>
__device__ __forceinline__ N32Word w8_rsrc_b(const void *ptr) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
          uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))) |
              B_FLAGS,
          0x80000000u, 0x00020000u};
}

// Row-major operands share the same 16-byte load.
__device__ __forceinline__ void load_nt(W8Reg16 &dst, uint32_t offset,
                                        N32Word desc, uint32_t soff) {
  asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
               : "=v"(dst.u4)
               : "v"(offset), "s"(desc), "s"(soff)
               : "memory");
}

template <int N_PER_WAVE>
__device__ __forceinline__ void w8_load_b(W8Reg16 *dst, uint32_t b_lane,
                                          N32Word br, uint32_t soff) {
  if constexpr (N_PER_WAVE == 1) {
    asm volatile("buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
                 "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
                 : "=&v"(dst[0].u4), "=&v"(dst[1].u4)
                 : "v"(b_lane), "s"(br), "s"(soff)
                 : "memory");
  } else {
    asm volatile("buffer_load_dwordx4 %0, %4, %5, %6 offen offset:0\n\t"
                 "buffer_load_dwordx4 %1, %4, %5, %6 offen offset:1024\n\t"
                 "buffer_load_dwordx4 %2, %4, %5, %6 offen offset:2048\n\t"
                 "buffer_load_dwordx4 %3, %4, %5, %6 offen offset:3072\n"
                 : "=&v"(dst[0].u4), "=&v"(dst[1].u4), "=&v"(dst[2].u4),
                   "=&v"(dst[3].u4)
                 : "v"(b_lane), "s"(br), "s"(soff)
                 : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void wait_loads() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ I32x4 mmac_i8(I32x2 a, I32x2 b, I32x4 acc) {
#if defined(__gfx938__)
  return __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(a, b, acc, false,
                                                          false, false);
#else
  __builtin_unreachable();
#endif
}

// Each lane writes eight BF16 values.
__device__ __forceinline__ void store(I32x4 even, I32x4 odd, float sx,
                                      const float *sw, hip_bfloat16 *dst) {
  N32Word packed;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    // Match NT. Rounding acc*sx before multiplying by sw can change BF16.
    const float lo = float(even[j]) * (sx * sw[2 * j]);
    const float hi = float(odd[j]) * (sx * sw[2 * j + 1]);
#if defined(__gfx938__)
    packed[j] = __builtin_bit_cast(
        uint32_t, __builtin_hcu_cvt_pk_bf16_f32(0, lo, 0, hi, false));
#endif
  }
  *reinterpret_cast<U16x8 *>(dst) = __builtin_bit_cast(U16x8, packed);
}

// Specialize the final odd panel outside the loop. Every stage then issues
// exactly 2*P B vectors and T A vectors without a branch on outstanding loads.
template <int P, int W, int T, int C>
__device__ __forceinline__ void
accumulate_dense_gfx938_w8(const uint32_t (&a_offsets)[T], N32Word ar,
                           N32Word br, uint32_t b_base, uint32_t b_stride,
                           int lane, int h, int end, I32x4 (&acc)[T][C]) {
  static_assert(C >= 2 * P);
  if (h >= end)
    return;
  auto load = [&](W8Reg16(&av)[T], W8Reg16(&bv)[2 *P], int h)
                  __attribute__((always_inline)) {
                    const uint32_t soff = b_base + uint32_t(h) * b_stride;
                    w8_load_b<P>(bv, lane * 16, br, soff);
#pragma unroll
                    for (int mi = 0; mi < T; ++mi) {
                      load_nt(av[mi], a_offsets[mi], ar, uint32_t(h) * 64);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                  };

  auto mma = [&](W8Reg16(&av)[T],
                 W8Reg16(&bv)[2 *P]) __attribute__((always_inline)) {
  // Only pin fragments already covered by a wait. This keeps their MMACs
  // after the next VMEM issue.
#pragma unroll
    for (int mi = 0; mi < T; ++mi)
      asm volatile("" : "+v"(av[mi].u4)::"memory");
#pragma unroll
    for (int i = 0; i < 2 * P; ++i)
      asm volatile("" : "+v"(bv[i].u4)::"memory");
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int panel = 0; panel < P; ++panel) {
#pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
          const int index = 2 * panel + parity;
          const I32x2 weight = bv[2 * panel + half].half[parity];
#pragma unroll
          for (int mi = 0; mi < T; ++mi) {
            acc[mi][index] = mmac_i8(av[mi].half[half], weight, acc[mi][index]);
          }
        }
      }
    }
    // Anchor the computed results before the next wait even if the compiler
    // treats MMAC as a pure expression that could otherwise sink past it.
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
#pragma unroll
      for (int i = 0; i < 2 * P; ++i)
        asm volatile("" ::"v"(acc[mi][i]));
    }
  };

  // Complete outstanding loads before each loop back edge. Overlap the
  // next stage with the current MMACs and drain one or two chunks.
  W8Reg16 a0[T], a1[T], b0[2 * P], b1[2 * P];
  load(a0, b0, h);
  wait_loads();
#pragma clang loop unroll(disable)
  for (; h + 2 * W < end; h += 2 * W) {
    load(a1, b1, h + W);
    mma(a0, b0);
    wait_loads();
    load(a0, b0, h + 2 * W);
    mma(a1, b1);
    wait_loads();
  }
  if (h + W < end) {
    load(a1, b1, h + W);
    mma(a0, b0);
    wait_loads();
    mma(a1, b1);
  } else {
    mma(a0, b0);
  }
}

template <int T, int P, int W>
__device__ __forceinline__ void
project_panel(const uint8_t *__restrict__ a, const N32Word *head,
              const float *__restrict__ sa, const float *__restrict__ sb,
              hip_bfloat16 *output, int rows, int n, int k) {
  static_assert(T >= 1 && T <= 3 && (P == 1 || P == 2));
  static_assert(W == 1 || W == 2 || W == 4 || W == 8);
  const int tile = int(blockIdx.x) * P;
  const int nt = tile, width = n;
  const int n32 = (width + 31) >> 5;
  const int end = k >> 6;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 6);
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const uint32_t b_stride = uint32_t(n32) * 2048u;
  const uint32_t b_base = uint32_t(nt) * 2048u;
  const N32Word br = w8_rsrc_b<0x00800000u>(head);
  const N32Word ar = w8_rsrc_a(a, min(k & -k, 8192), uint32_t(rows) * k);
  uint32_t a_offsets[T];
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    a_offsets[mi] = uint32_t(min(mi * 16 + r, rows - 1)) * k + g * 16;
  }

  I32x4 acc[T][2 * P] = {};
  accumulate_dense_gfx938_w8<P, W>(a_offsets, ar, br, b_base, b_stride, lane,
                                   wave, end, acc);

  extern __shared__ I32x4 dense_partials[];
  if constexpr (W > 1) {
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
      const int peer = (wave - mi) & (W - 1);
      if (peer != 0) {
        const int slot = mi * (W - 1) + peer - 1;
#pragma unroll
        for (int i = 0; i < 2 * P; ++i) {
          dense_partials[(slot * 2 * P + i) * 64 + lane] = acc[mi][i];
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    const int row = mi * 16 + r;
    if (wave != mi % W || row >= rows)
      continue;
#pragma unroll
    for (int panel = 0; panel < P; ++panel) {
      const int col = (tile + panel) * 32 + g * 8;
      if (col >= n)
        continue;
      I32x4 even = acc[mi][2 * panel];
      I32x4 odd = acc[mi][2 * panel + 1];
      if constexpr (W > 1) {
#pragma unroll
        for (int q = 0; q < W - 1; ++q) {
          const int slot = mi * (W - 1) + q;
          const int base = (slot * 2 * P + 2 * panel) * 64 + lane;
          even += dense_partials[base];
          odd += dense_partials[base + 64];
        }
      }
      store(even, odd, sa[row], sb + col, output + row * n + col);
    }
  }
}

// iHC has already published both views. The first 192 CTAs consume INT8
// and the other 126 consume BF16. Neither branch reads the other's output.
constexpr int GatePanels = 6144 / 32;
constexpr int RouterTiles = 14 * 9;
__global__ __launch_bounds__(256) void router_gate_up(
    const router::B8 *x, const router::B8 *w, float *partials, const uint8_t *q,
    const N32Word *gate, const float *sx, const float *sw, hip_bfloat16 *out,
    int rows) {
  // Each grid-Y tile consumes a disjoint set of tokens. Router partials
  // keep the full row stride between K splits, including a short last tile.
  const int first = blockIdx.y * 16;
  if (blockIdx.x < GatePanels) {
    project_panel<1, 1, 4>(q + first * 7168, gate, sx + first, sw,
                           out + first * 6144, min(16, rows - first), 6144, 7168);
  } else {
    extern __shared__ I32x4 dense_partials[];
    auto *a = reinterpret_cast<router::B8 *>(dense_partials);
    const int tile = int(blockIdx.x) - GatePanels;
    router::project_tile<1>(x, w, partials, rows, (tile % 9) * 64, tile / 9, a,
                            a + 16 * 16, -1, nullptr, first);
  }
}

} // namespace
extern "C" int lightop_router_gate_up(const router::B8 *x, const router::B8 *w,
                                     float *partials, const uint8_t *q,
                                     const N32Word *gate, const float *sx,
                                     const float *sw, hip_bfloat16 *out,
                                     int rows, hipStream_t stream) {
  if (rows < 1 || rows > INT32_MAX / (14 * 576))
    return hipErrorInvalidValue;
  // Reuse the same dynamic LDS: 6 KiB for GateUp or 20 KiB for the router.
  constexpr int bytes = (16 + 64) * 16 * sizeof(router::B8);
  dim3 grid(GatePanels + RouterTiles, (rows + 15) / 16);
  router_gate_up<<<grid, 256, bytes, stream>>>(
      x, w, partials, q, gate, sx, sw, out, rows);
  return hipGetLastError();
}
