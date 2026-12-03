// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(__gfx938__)
namespace mega_gate_mls {
using u4 = unsigned __attribute__((ext_vector_type(4)));
using i4 = int __attribute__((ext_vector_type(4)));

// Layout and B16 encodings follow deepgemm/csrc/include/intrinsic.h.
// Keep this small wrapper local rather than introducing a DeepGEMM dependency.
// The 32x16 B16 instruction with T=1 loads 16 rows of 32 elements.
// Stride is in elements. Bit 31 selects the matching transposed DS layout.
__device__ __forceinline__ void load_xw(const BFloat16* src_x,
                                        const BFloat16* src_w, short* dst,
                                        int stride) {
  const auto x_address = reinterpret_cast<uintptr_t>(src_x);
  const auto w_address = reinterpret_cast<uintptr_t>(src_w);
  const u4 x_desc = {
      unsigned(__builtin_amdgcn_readfirstlane(unsigned(x_address))),
      unsigned(__builtin_amdgcn_readfirstlane(unsigned(x_address >> 32) & 0xffffu)),
      unsigned(stride), 0};
  const u4 w_desc = {
      unsigned(__builtin_amdgcn_readfirstlane(unsigned(w_address))),
      unsigned(__builtin_amdgcn_readfirstlane(unsigned(w_address >> 32) & 0xffffu)),
      unsigned(stride), 0};
  const unsigned x_offset = __builtin_amdgcn_readfirstlane(
      unsigned(reinterpret_cast<uintptr_t>(dst))) | 0x80000000u;
  const unsigned w_offset = __builtin_amdgcn_readfirstlane(
      unsigned(reinterpret_cast<uintptr_t>(dst + 512))) | 0x80000000u;
  // The X and W matrix loads share one descriptor hazard barrier. Keeping
  // both instructions in one asm block prevents the compiler from inserting
  // a second s_nop between the paired wave-private LDS loads.
  asm volatile(
      "s_nop 4\n\t"
      "matrix_load_32x16_b16 %0, %1, moffset:0 t lds\n\t"
      "matrix_load_32x32_b16 %2, %3, moffset:0 t lds"
      :: "s"(x_desc), "s"(x_offset), "s"(w_desc), "s"(w_offset)
      : "memory");
}
// MLS transpose layout rotates each row's four 16-byte groups by row/2.
// Validated on gfx938 (0/512 mismatches) for both 16x32 X and 32x32 W tiles:
// preserves the original contiguous-eight BF16 fragment with zero cross-lane
// shuffles and zero LDS bank conflicts across every 8-lane ds_read_b128 group.
__device__ __forceinline__ i4 read_direct(short* src) {
  const int lane = threadIdx.x % 64, row = lane % 16;
  const int group = (lane / 16 + row / 2) % 4;
  const unsigned offset = unsigned(reinterpret_cast<uintptr_t>(
      src + row * 32 + group * 8));
  i4 result;
  // DTK's ds_read_v4i builtin adds global cache fences around each read.
  // This is wave-private LDS: wait_load()/wait_read() delimit its lifetime.
  asm volatile("ds_read_b128 %0, %1"
               : "=v"(result) : "v"(offset) : "memory");
  return result;
}
__device__ __forceinline__ half4x2 fragment_direct(i4 v, int) {
  return __builtin_bit_cast(half4x2, v);
}
__device__ __forceinline__ void wait_load() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ void wait_read() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}
} // namespace mega_gate_mls
#endif
