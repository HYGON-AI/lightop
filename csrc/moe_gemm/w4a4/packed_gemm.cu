// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "packed_gemm.h"

#include <cstdint>
#include <limits>
#include <string>

#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr int kM = 16;
constexpr int kN = 16;
constexpr int kPackedK = 32;
constexpr int kWave = 64;
constexpr int kWaves = 4;
constexpr int kRowFragments = 2;
constexpr int kColumnFragments = 2;
constexpr int kColumns = kN * kWaves * kColumnFragments;
using Int2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));

// [E, K, N/2] -> [E, N, K/2]. Values stay packed throughout.
__global__ void transpose_packed_weight(
    const uint8_t* input, uint8_t* output, int k, int n
) {
    constexpr int kTile = 32;
    __shared__ uint8_t tile[kTile][kTile + 1];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int k_start = blockIdx.x * kTile;
    const int n_byte_start = blockIdx.y * kTile;
    const int64_t expert_offset = int64_t(blockIdx.z) * k * (n / 2);

    for (int r = y; r < kTile; r += blockDim.y) {
        const int row = k_start + r;
        const int col = n_byte_start + x;
        tile[r][x] = row < k && col < n / 2
            ? input[expert_offset + int64_t(row) * (n / 2) + col] : 0;
    }
    __syncthreads();

    const int k_pair_in_tile = x % (kTile / 2);
    const int nibble_shift = (x / (kTile / 2)) * 4;
    const int k_pair = k_start / 2 + k_pair_in_tile;
    for (int c = y; c < kTile; c += blockDim.y) {
        const int col = (n_byte_start + c) * 2 + nibble_shift / 4;
        if (k_pair < k / 2 && col < n) {
            const uint8_t lo = (tile[2 * k_pair_in_tile][c] >> nibble_shift) & 0xf;
            const uint8_t hi = (tile[2 * k_pair_in_tile + 1][c] >> nibble_shift) & 0xf;
            output[expert_offset + int64_t(col) * (k / 2) + k_pair] = lo | (hi << 4);
        }
    }
}

template <bool FullTile>
__device__ __forceinline__ Int2 load_packed(const uint8_t* data, int start, int packed_k) {
    Int2 words{0, 0};
    if constexpr (FullTile) {
        __builtin_memcpy(&words, data + start, sizeof(words));
    } else {
        for (int i = 0; i < 8; ++i) {
            if (start + i < packed_k) {
                words[i / 4] |= uint32_t(data[start + i]) << (8 * (i % 4));
            }
        }
    }
    return words;
}

template <bool RawAccumulator, bool FullTile>
__global__ void native_grouped_i4_mmac(
    const uint8_t* activation, const uint8_t* weight, const float* x_scale,
    const float* w_scale, const int32_t* tile_expert, const int64_t* row_start,
    const int64_t* row_end, void* out, int packed_k, int n, int expert_count, int64_t rows
) {
#if defined(__gfx938__)
    const int expert = tile_expert[blockIdx.x];
    if (expert < 0 || expert >= expert_count || row_start[blockIdx.x] < 0 ||
        row_start[blockIdx.x] >= rows || row_end[blockIdx.x] > rows) {
        return;
    }
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int col_start = blockIdx.y * kColumns + wave * kN * kColumnFragments;
    const int lane_row = lane % kM;
    const int lane_part = lane / kM;
    const int64_t first_row = row_start[blockIdx.x] + lane_row;
    const int64_t expert_end = row_end[blockIdx.x];

    // Keep two row and two column fragments in flight per wave. Each loaded
    // fragment feeds two native MMAC instructions before the next K tile.
    Int4 accum[kRowFragments][kColumnFragments]{};
    for (int k = 0; k < packed_k; k += kPackedK) {
        const int part = k + lane_part * 8;
        Int2 a[kRowFragments]{};
        Int2 b[kColumnFragments]{};
        #pragma unroll
        for (int r = 0; r < kRowFragments; ++r) {
            const int64_t row = first_row + r * kM;
            if (row < expert_end) {
                a[r] = load_packed<FullTile>(activation + row * packed_k, part, packed_k);
            }
        }
        #pragma unroll
        for (int c = 0; c < kColumnFragments; ++c) {
            const int col = col_start + c * kN + lane_row;
            if (col < n) {
                b[c] = load_packed<FullTile>(
                    weight + (int64_t(expert) * n + col) * packed_k, part, packed_k);
            }
        }
        #pragma unroll
        for (int r = 0; r < kRowFragments; ++r) {
            #pragma unroll
            for (int c = 0; c < kColumnFragments; ++c) {
                accum[r][c] = __builtin_hcu_mmac_i32_16x16x64_i4_lit_clamp_lts(
                    a[r], b[c], accum[r][c], false, false, false);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < kRowFragments; ++r) {
        const int64_t row = first_row + r * kM;
        if (row < expert_end) {
            float row_scale = 0.f;
            if constexpr (!RawAccumulator) {
                row_scale = x_scale[row];
            }
            #pragma unroll
            for (int c = 0; c < kColumnFragments; ++c) {
                for (int i = 0; i < 4; ++i) {
                    const int col = col_start + c * kN + i * 4 + lane_part;
                    if (col < n) {
                        const int64_t index = row * n + col;
                        if constexpr (RawAccumulator) {
                            static_cast<int32_t*>(out)[index] = accum[r][c][i];
                        } else {
                            const float col_scale = w_scale[int64_t(expert) * n + col];
                            static_cast<hip_bfloat16*>(out)[index] =
                                hip_bfloat16(float(accum[r][c][i]) * row_scale * col_scale);
                        }
                    }
                }
            }
        }
    }
#endif
}

template <bool RawAccumulator>
void launch_matmul(
    const uint8_t* x, const uint8_t* w, const float* xs, const float* ws,
    const int32_t* experts, const int64_t* starts, const int64_t* ends, void* out,
    int k_bytes, int n, int tile_count, int expert_count, int64_t rows, hipStream_t stream
) {
    const dim3 grid(tile_count, (n + kColumns - 1) / kColumns);
    if (k_bytes % kPackedK == 0 && (reinterpret_cast<uintptr_t>(x) % 8) == 0) {
        hipLaunchKernelGGL((native_grouped_i4_mmac<RawAccumulator, true>), grid,
            dim3(kWave * kWaves), 0, stream, x, w, xs, ws, experts, starts,
            ends, out, k_bytes, n, expert_count, rows);
    } else {
        hipLaunchKernelGGL((native_grouped_i4_mmac<RawAccumulator, false>), grid,
            dim3(kWave * kWaves), 0, stream, x, w, xs, ws, experts, starts,
            ends, out, k_bytes, n, expert_count, rows);
    }
}

}  // namespace

namespace lightop::moe {
at::Tensor group_matmul_w4a4(
    const at::Tensor& x, const at::Tensor& weight,
    const at::Tensor& x_scale, const at::Tensor& weight_scale,
    const at::Tensor& experts, const at::Tensor& starts, const at::Tensor& ends,
    bool raw) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kByte,
                "expected contiguous packed byte activations [M,K/2]");
    for (const auto* t : {&weight, &x_scale, &weight_scale, &experts, &starts, &ends}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(),
                    "packed GEMM tensors must be contiguous and on the same GPU");
    }
    TORCH_CHECK(weight.dim() == 3 && weight.scalar_type() == at::kByte &&
                weight.size(1) == 2 * x.size(1), "expected packed byte weights [E,K,N/2]");
    const int64_t m = x.size(0), k = weight.size(1), n = 2 * weight.size(2), e = weight.size(0);
    const int64_t max_dim = std::numeric_limits<int>::max() - kColumns;
    TORCH_CHECK(k > 0 && k <= max_dim && n > 0 && n <= max_dim && e > 0 && e <= 65535,
                "unsupported W4A4 matrix dimensions");
    TORCH_CHECK(x_scale.scalar_type() == at::kFloat && x_scale.dim() == 1 &&
                x_scale.numel() == m &&
                weight_scale.scalar_type() == at::kFloat && weight_scale.dim() == 2 &&
                weight_scale.size(0) == e && weight_scale.size(1) == n, "invalid W4A4 scales");
    TORCH_CHECK(experts.dim() == 1 && experts.scalar_type() == at::kInt &&
                starts.sizes() == experts.sizes() && ends.sizes() == experts.sizes() &&
                starts.scalar_type() == at::kLong && ends.scalar_type() == at::kLong &&
                experts.numel() > 0 && experts.numel() <= max_dim, "invalid W4A4 tile table");
    c10::DeviceGuard guard(x.device());
    hipDeviceProp_t prop;
    C10_HIP_CHECK(hipGetDeviceProperties(&prop, x.get_device()));
    TORCH_CHECK(std::string(prop.gcnArchName).substr(0, 6) == "gfx938", "W4A4 requires gfx938");
    auto output = at::empty({m, n}, x.options().dtype(raw ? at::kInt : at::kBFloat16));
    if (m == 0) return output;
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    auto packed = at::empty({e, n, k / 2}, weight.options());
    hipLaunchKernelGGL(transpose_packed_weight, dim3((k + 31) / 32, (n / 2 + 31) / 32, e),
        dim3(32, 8), 0, stream, weight.data_ptr<uint8_t>(), packed.data_ptr<uint8_t>(), k, n);
    C10_HIP_CHECK(hipGetLastError());
    const auto matmul = raw ? launch_matmul<true> : launch_matmul<false>;
    matmul(x.data_ptr<uint8_t>(), packed.data_ptr<uint8_t>(), x_scale.data_ptr<float>(),
           weight_scale.data_ptr<float>(), experts.data_ptr<int32_t>(), starts.data_ptr<int64_t>(),
           ends.data_ptr<int64_t>(), output.data_ptr(), k / 2, n, experts.numel(), e, m, stream);
    C10_HIP_CHECK(hipGetLastError());
    return output;
}
}  // namespace lightop::moe
