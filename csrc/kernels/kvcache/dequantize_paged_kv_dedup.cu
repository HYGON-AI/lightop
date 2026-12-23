// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "dequantize_paged_kv_dedup.h"

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

namespace at::native {
namespace {

constexpr unsigned kLanes = 32;
constexpr unsigned kPageBytes = 149760;
constexpr unsigned kSlotBytes = 576;

// Every referenced slot is overwritten in this launch. A following kernel on
// the same stream can only see a current owner, even after a graph input change.
// No clearing, prefix lengths, epoching, or host-side count is needed.
__global__ void dequantize_paged_kv_dedup_mark_kernel(const int* ids, int* table, unsigned count,
                                                      unsigned capacity) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned slot = ids[i];
        if (slot < capacity) atomicExch(table + slot, static_cast<int>(i));
    }
}

__device__ __forceinline__ unsigned convert_scalar(unsigned v, unsigned e) {
    // In this range every nonzero finite product is exactly representable in
    // BF16, including E4M3 subnormals. Retain signed zero and signed NaNs.
    const unsigned sign = (v & 128u) << 8;
    const unsigned mag = v & 127u;
    if (e >= 10 && e <= 246) {
        unsigned r = (mag << 4) + ((e - 7u) << 7);
        unsigned tiny = (__float_as_uint(float(mag)) >> 16) + ((e - 136u) << 7);
        if (mag < 8) r = mag == 0 ? 0 : tiny;
        return sign | (mag == 127 ? 0x7fc0u : r);
    }
    // Match the reference conversion at underflow, overflow and UE8M0=255.
    const unsigned normal = (mag << 20) + (120u << 23);
    const unsigned value =
        mag < 8 ? __float_as_uint(float(mag) * 0x1p-9f) : (mag == 127 ? 0x7fc00000u : normal);
    unsigned bits =
        __float_as_uint(__uint_as_float((sign << 16) | value) * __uint_as_float(e << 23));
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

#if defined(__HIP_PLATFORM_AMD__)
// Even and odd bytes occupy separate 16-bit lanes until the final permutation.
__device__ __forceinline__ uint2 interleave(unsigned even, unsigned odd) {
    return make_uint2(__builtin_amdgcn_perm(odd, even, 0x05040100u),
                      __builtin_amdgcn_perm(odd, even, 0x07060302u));
}

__device__ __forceinline__ uint2 expand_four(unsigned codes, unsigned e) {
    const unsigned top = codes & 0x7f7f7f7fu;
    if (!top && e != 255) {
        return interleave((codes & 0x00800080u) << 8, codes & 0x80008000u);
    }
    if (e < 10 || e > 246) {
        return make_uint2(
            convert_scalar(codes & 255u, e) | (convert_scalar((codes >> 8) & 255u, e) << 16),
            convert_scalar((codes >> 16) & 255u, e) | (convert_scalar(codes >> 24, e) << 16));
    }

    // Set each high bit before subtracting 8 to prevent cross-byte borrows.
    // Magnitudes 8..126 are normal finite E4M3FN. Adding one flags NaNs.
    const unsigned ge8 = ((top | 0x80808080u) - 0x08080808u) & 0x80808080u;
    const unsigned nan_bits = (top + 0x01010101u) & 0x80808080u;
    const unsigned sign0 = (codes & 0x00800080u) << 8;
    const unsigned sign1 = codes & 0x80008000u;
    if (ge8 == 0x80808080u && !nan_bits) {
        const unsigned bias = ((e - 7u) << 7) * 0x00010001u;
        return interleave((((codes & 0x007f007fu) << 4) + bias) | sign0,
                          (((codes & 0x7f007f00u) >> 4) + bias) | sign1);
    }

    // Normalize subnormals using a byte lookup, then restore signed zeros and NaNs.
    const unsigned small = __builtin_amdgcn_perm(0x16141210u, 0x0c080000u, top & 0x07070707u);
    const unsigned choose = (ge8 >> 7) * 255u;
    const unsigned v = ((top + 0x10101010u) & choose) | (small & ~choose);
    const unsigned bias = ((e - 9u) << 7) * 0x00010001u;
    unsigned p0 = ((v & 0x00ff00ffu) << 4) + bias;
    unsigned p1 = (((v >> 8) & 0x00ff00ffu) << 4) + bias;
    const unsigned nz = ((top | 0x80808080u) - 0x01010101u) & 0x80808080u;
    p0 &= ((nz & 0x00800080u) >> 7) * 65535u;
    p1 &= ((nz & 0x80008000u) >> 15) * 65535u;
    const unsigned n0 = ((nan_bits & 0x00800080u) >> 7) * 65535u;
    const unsigned n1 = ((nan_bits & 0x80008000u) >> 15) * 65535u;
    return interleave((p0 & ~n0) | (0x7fc07fc0u & n0) | sign0,
                      (p1 & ~n1) | (0x7fc07fc0u & n1) | sign1);
}
#endif

template <bool Packed, bool Direct>
__device__ __forceinline__ void expand(const uint8_t* pages, uint4* out, unsigned slot,
                                       unsigned dst, unsigned lane) {
    const auto* page = pages + size_t(slot >> 8) * kPageBytes;
    const unsigned offset = slot & 255u;
    const auto* data = page + offset * kSlotBytes;
    // Each lane stores eight BF16 values per chunk, aligned to 16 bytes.
    constexpr int chunks = 64 / kLanes;
    uint4 payload[chunks];
    if (lane < 56 / chunks) {
        const auto* scales = page + 256 * kSlotBytes + offset * 8;
        const unsigned e = scales[(lane * chunks) >> 3];
        union {
            uint4 wide;
            uint2 half[2];
        } data_pair;
        if constexpr (Packed) data_pair.wide = reinterpret_cast<const uint4*>(data)[lane];
#pragma unroll
        for (int j = 0; j < chunks; ++j) {
            union {
                uint2 packed;
                uint8_t v[8];
            } x;
            if constexpr (Packed)
                x.packed = data_pair.half[j];
            else
                x.packed = reinterpret_cast<const uint2*>(data)[lane * chunks + j];
            union {
                uint4 packed;
                unsigned pair[4];
            } y;
#if defined(__HIP_PLATFORM_AMD__)
            if constexpr (Direct) {
                const auto lo = expand_four(x.packed.x, e);
                const auto hi = expand_four(x.packed.y, e);
                y.packed = make_uint4(lo.x, lo.y, hi.x, hi.y);
            } else
#endif
            {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    unsigned lo = x.v[2 * k], hi = x.v[2 * k + 1];
                    if constexpr (Packed) {
                        unsigned packed = lo | (hi << 16);
                        unsigned mag = packed & 0x007f007fu;
                        unsigned bias = ((e - 7u) << 7) * 0x00010001u;
                        unsigned aligned = ((packed & 0x00800080u) << 8) | ((mag << 4) + bias);
                        // Special values retain the original per-element conversion.
                        if (e >= 10 && e <= 246) {
                            if (((lo & 127u) - 8u) >= 119u)
                                aligned = (aligned & 0xffff0000u) | convert_scalar(lo, e);
                            if (((hi & 127u) - 8u) >= 119u)
                                aligned = (aligned & 0xffffu) | (convert_scalar(hi, e) << 16);
                            y.pair[k] = aligned;
                            continue;
                        }
                    }
                    y.pair[k] = convert_scalar(lo, e) | (convert_scalar(hi, e) << 16);
                }
            }
            payload[j] = y.packed;
        }
    } else {
#pragma unroll
        for (int j = 0; j < chunks; ++j)
            payload[j] = reinterpret_cast<const uint4*>(data + 448)[lane * chunks + j - 56];
    }
#pragma unroll
    for (int j = 0; j < chunks; ++j) out[static_cast<size_t>(dst) * 64u + lane * chunks + j] = payload[j];
}

template <bool Packed, bool Direct = false>
__global__ void dequantize_paged_kv_dedup_remap_kernel(const uint8_t* pages, const int* ids,
                                                       const int* table, int* compact, uint4* out,
                                                       unsigned count, unsigned capacity) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = tid / kLanes;
    if (i >= count) return;
    unsigned lane = tid % kLanes;
    unsigned slot = ids[i];
    int owner = slot < capacity ? table[slot] : -1;
    if (lane == 0) compact[i] = owner;
    if (owner == static_cast<int>(i)) expand<Packed, Direct>(pages, out, slot, i, lane);
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(256) void dequantize_paged_kv_dedup_mark_vec4_reset_kernel(
    const int* __restrict__ ids, int* __restrict__ table, unsigned* __restrict__ unique_cnt,
    unsigned count, unsigned capacity) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *unique_cnt = 0u;
    }
    const unsigned base = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (base + 3u < count) {
        const int4 v = *reinterpret_cast<const int4*>(ids + base);
        if (static_cast<unsigned>(v.x) < capacity) atomicExch(table + v.x, static_cast<int>(base + 0u));
        if (static_cast<unsigned>(v.y) < capacity) atomicExch(table + v.y, static_cast<int>(base + 1u));
        if (static_cast<unsigned>(v.z) < capacity) atomicExch(table + v.z, static_cast<int>(base + 2u));
        if (static_cast<unsigned>(v.w) < capacity) atomicExch(table + v.w, static_cast<int>(base + 3u));
    } else {
        for (unsigned i = base; i < count; ++i) {
            const unsigned slot = static_cast<unsigned>(ids[i]);
            if (slot < capacity) atomicExch(table + slot, static_cast<int>(i));
        }
    }
}

__global__ __launch_bounds__(256) void dequantize_paged_kv_dedup_mark_col_dedup_reset_kernel(
    const int* __restrict__ ids, int* __restrict__ table, unsigned* __restrict__ unique_cnt,
    unsigned rows, unsigned width, unsigned capacity) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        *unique_cnt = 0u;
    }
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const unsigned r_begin = blockIdx.y * 10u;
    const unsigned r_end = (r_begin + 10u < rows) ? (r_begin + 10u) : rows;

    unsigned prev0 = 0xffffffffu, prev1 = 0xffffffffu;
    for (unsigned r = r_begin; r < r_end; ++r) {
        const unsigned idx = r * width + col;
        const unsigned slot = static_cast<unsigned>(ids[idx]);
        if (slot < capacity && slot != prev0 && slot != prev1) {
            atomicExch(table + slot, static_cast<int>(idx));
            prev1 = prev0;
            prev0 = slot;
        }
    }
}

__global__ __launch_bounds__(256) void dequantize_paged_kv_dedup_remap_ballot_kernel(
    const int* __restrict__ ids, const int* __restrict__ table, int* __restrict__ compact,
    unsigned* __restrict__ unique_cnt, uint2* __restrict__ unique_pairs, unsigned count,
    unsigned capacity) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned slot = 0u;
    bool is_owner = false;
    if (i < count) {
        const int raw_id = ids[i];
        slot = static_cast<unsigned>(raw_id);
        const int owner = (raw_id >= 0 && slot < capacity) ? table[slot] : -1;
        compact[i] = owner;
        is_owner = (owner == static_cast<int>(i));
    }
    const uint64_t mask = __ballot(is_owner);
    if (mask == 0ULL) return;

    const unsigned lane64 = threadIdx.x & 63u;
    const unsigned first_lane = __ffsll(static_cast<long long>(mask)) - 1u;
    unsigned wave_base = 0u;
    if (lane64 == first_lane) {
        wave_base = atomicAdd(unique_cnt, static_cast<unsigned>(__popcll(mask)));
    }
    wave_base = __shfl(wave_base, first_lane, 64);
    if (is_owner) {
        const uint64_t lower = (lane64 == 0u) ? 0ULL : ((1ULL << lane64) - 1ULL);
        const unsigned pos = wave_base + static_cast<unsigned>(__popcll(mask & lower));
        unique_pairs[pos] = make_uint2(slot, i);
    }
}

template <bool Packed, bool Direct>
__global__ __launch_bounds__(256) void dequantize_paged_kv_dedup_expand_unique_kernel(
    const uint8_t* __restrict__ pages, const unsigned* __restrict__ unique_cnt_ptr,
    const uint2* __restrict__ unique_pairs, uint4* __restrict__ out) {
    const unsigned total = *unique_cnt_ptr;
    const unsigned subwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned num_subwarps = (gridDim.x * blockDim.x) >> 5;
    const unsigned lane32 = threadIdx.x & 31u;

    for (unsigned u = subwarp; u < total; u += num_subwarps) {
        const uint2 pair = unique_pairs[u];
        expand<Packed, Direct>(pages, out, pair.x, pair.y, lane32);
    }
}
#endif

}  // namespace

void dequantize_paged_kv_dedup_out(const Tensor& pages, const Tensor& indices, const Tensor& owners,
                                   const Tensor& out, const Tensor& compact, int64_t variant) {
    TORCH_CHECK(pages.is_cuda() && pages.scalar_type() == kByte && pages.dim() == 2 &&
                    pages.size(0) > 0 && pages.size(0) < (1LL << 23) && pages.size(1) == kPageBytes,
                "expected uint8 pages of 149760 bytes");
    const c10::cuda::CUDAGuard guard(pages.device());
    const unsigned capacity = pages.size(0) * 256;
    TORCH_CHECK(indices.scalar_type() == kInt && indices.dim() == 3 && indices.size(1) == 1 &&
                    indices.size(0) > 0 && indices.size(0) <= 80,
                "expected int32 indices [Q,1,K] with 1 <= Q <= 80");
    const auto width = indices.size(2);
    TORCH_CHECK(width == 128 || width == 640 || width == 1152 || width == 2176,
                "expected K in {128, 640, 1152, 2176}");
    TORCH_CHECK(compact.scalar_type() == kInt && compact.sizes() == indices.sizes(),
                "compact must match the indices shape and dtype");
    TORCH_CHECK(owners.scalar_type() == kInt && owners.dim() == 1 && owners.numel() == capacity,
                "expected int32 owners with one element per physical slot");
    TORCH_CHECK(out.scalar_type() == kBFloat16 && out.dim() == 4 &&
                    out.size(0) == indices.numel() / 128 && out.size(1) == 128 &&
                    out.size(2) == 1 && out.size(3) == 512,
                "expected BF16 out [Q*K/128,128,1,512]");
    TORCH_CHECK(uintptr_t(out.data_ptr()) % 16 == 0 && uintptr_t(pages.data_ptr()) % 16 == 0,
                "pages and out require 16-byte alignment");
    const Tensor* all[] = {&pages, &indices, &owners, &out, &compact};
    for (int i = 0; i < 5; ++i) {
        TORCH_CHECK(all[i]->device() == pages.device() && all[i]->is_contiguous(),
                    "expected contiguous tensors on the same device");
        if (i >= 2) {
            for (int j = 0; j < i; ++j) at::assert_no_overlap(*all[i], *all[j]);
        }
    }

    TORCH_CHECK(variant >= 0 && variant <= 9, "expected variant in [0, 9]");
    const unsigned n = indices.numel();
    const int rows = static_cast<int>(indices.size(0));
    const bool direct = width == 640 && rows % 5 == 0;
    const unsigned block = direct && rows != 40 && rows != 60 && rows != 80 ? 64u : 256u;
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* ids = indices.data_ptr<int>();
    auto* table = owners.data_ptr<int>();
    auto* dst = reinterpret_cast<uint4*>(out.data_ptr());
    auto* remapped = compact.data_ptr<int>();
    const auto* src = pages.data_ptr<uint8_t>();
#if defined(__HIP_PLATFORM_AMD__)
    if (variant > 0 && at::cuda::getDeviceProperties(pages.get_device())->warpSize == 64) {
        auto scratch = at::empty({static_cast<int64_t>(2) * n + 4}, indices.options());
        auto* unique_cnt = reinterpret_cast<unsigned*>(scratch.data_ptr<int>());
        auto* unique_pairs = reinterpret_cast<uint2*>(unique_cnt + 2);
        const bool packed_only = (!direct) && (width == 640) && (rows >= 40);
        if ((variant & 1) == 0 && (reinterpret_cast<uintptr_t>(ids) & 15u) == 0) {
            dequantize_paged_kv_dedup_mark_vec4_reset_kernel<<<(n + 1023u) / 1024u, 256, 0, stream>>>(
                ids, table, unique_cnt, n, capacity);
        } else {
            const dim3 mgrid((static_cast<unsigned>(width) + 255u) / 256u,
                             (static_cast<unsigned>(rows) + 9u) / 10u);
            dequantize_paged_kv_dedup_mark_col_dedup_reset_kernel<<<mgrid, 256, 0, stream>>>(
                ids, table, unique_cnt, static_cast<unsigned>(rows), static_cast<unsigned>(width),
                capacity);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dequantize_paged_kv_dedup_remap_ballot_kernel<<<(n + 255u) / 256u, 256, 0, stream>>>(
            ids, table, remapped, unique_cnt, unique_pairs, n, capacity);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const int64_t v_base = variant & ~1LL;
        unsigned egrid = 160u;
        if (variant == 5) {
            egrid = (width >= 2048) ? 480u : 160u;
        } else {
            egrid = (v_base == 4) ? 320u : (v_base == 6) ? 480u : (v_base == 8) ? 640u : (v_base >= 2) ? 160u : 80u;
        }
        if (direct) {
            dequantize_paged_kv_dedup_expand_unique_kernel<true, true>
                <<<egrid, 256, 0, stream>>>(src, unique_cnt, unique_pairs, dst);
        } else if (packed_only) {
            dequantize_paged_kv_dedup_expand_unique_kernel<true, false>
                <<<egrid, 256, 0, stream>>>(src, unique_cnt, unique_pairs, dst);
        } else {
            dequantize_paged_kv_dedup_expand_unique_kernel<false, false>
                <<<egrid, 256, 0, stream>>>(src, unique_cnt, unique_pairs, dst);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
#endif
    dequantize_paged_kv_dedup_mark_kernel<<<(n + block - 1) / block, block, 0, stream>>>(
        ids, table, n, capacity);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const unsigned grid = (n + 7) / 8;
    if (direct) {
        dequantize_paged_kv_dedup_remap_kernel<true, true>
            <<<grid, 256, 0, stream>>>(src, ids, table, remapped, dst, n, capacity);
    } else if (width == 640 && rows >= 40) {
        dequantize_paged_kv_dedup_remap_kernel<true>
            <<<grid, 256, 0, stream>>>(src, ids, table, remapped, dst, n, capacity);
    } else {
        dequantize_paged_kv_dedup_remap_kernel<false>
            <<<grid, 256, 0, stream>>>(src, ids, table, remapped, dst, n, capacity);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace at::native
