// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/memory/arch_io.cuh
// Original SHA256: 1bee0932f0e461ca0c10d21cd38a53c140e443d457fb35a4a724f95b59b82c49
#pragma once

#include "../arch/mmac.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && \
    !defined(__gfx936__) && !defined(__gfx938__)
#error "gfx936 memory helpers require a gfx936/gfx938 device target"
#endif

namespace lightop::glm_xt_kda_detail {
namespace memory {
namespace arch {

inline constexpr int kAccessBytes = 16;

using uint32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using int32x4_t = int32_t __attribute__((ext_vector_type(4)));
using shortx8_t = short __attribute__((ext_vector_type(8)));
using halfx8_t = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int32x4_t make_raw_buffer_srd(const void* ptr) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    const uint64_t address = reinterpret_cast<uint64_t>(ptr);
    __builtin_memcpy(&lo, &address, 4);
    __builtin_memcpy(&hi, reinterpret_cast<const char*>(&address) + 4, 4);
    int32x4_t srd = {0, 0, 0, 0};
    srd[0] = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(lo));
    srd[1] = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(hi));
    srd[2] = static_cast<int32_t>(0x80000000u);
    srd[3] = static_cast<int32_t>(0x00020000u);
    return srd;
}

__device__ __forceinline__ void buffer_load_b128_to_lds(
    int byte_offset, int* lds_target, int32x4_t srd) {
    __builtin_hcu_raw_buffer_load_lds(
        srd, lds_target, kAccessBytes, byte_offset, 0, 0, 0);
}

__device__ __forceinline__ void buffer_load_b128_to_lds_async(
    int byte_offset, int* lds_target, int32x4_t srd) {
    __builtin_amdgcn_raw_buffer_load_async_lds(
        srd,
        (__attribute__((address_space(3))) int*)lds_target,
        kAccessBytes, byte_offset, 0, 0, 0);
}

__device__ __forceinline__ void wait_vmcnt_zero() {
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
}

__device__ __forceinline__ uint32x4_t ds_read_b128(const void* address) {
    return *reinterpret_cast<const uint32x4_t*>(address);
}

__device__ __forceinline__ shortx8_t ds_read_m32x16_bf16(
    const bf16_t* address) {
    return __builtin_hcu_ds_read_m32x16_bf16(
        reinterpret_cast<short*>(const_cast<bf16_t*>(address)));
}

__device__ __forceinline__ shortx8_t ds_read_m32x16_f16(
    const fp16_t* address) {
    const halfx8_t values = __builtin_hcu_ds_read_m32x16_f16(
        reinterpret_cast<_Float16*>(const_cast<fp16_t*>(address)));
    return lightop::glm_xt_kda_detail::arch::bit_cast<shortx8_t>(values);
}

}  // namespace arch
}  // namespace memory
}  // namespace gfx936
