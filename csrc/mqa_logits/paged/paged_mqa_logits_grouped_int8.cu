// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "paged_mqa_logits.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace lightop::deep_gemm {
namespace {

constexpr int kPageSize = 16;
constexpr int kHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kPackedPageBytes = kPageSize * (kHeadDim + sizeof(float));
constexpr int kMaxRowsPerGroup = 6;

using Int8x8 = int8_t __attribute__((ext_vector_type(8)));
using Int8x16 = int8_t __attribute__((ext_vector_type(16)));
using Int32x4 = int32_t __attribute__((ext_vector_type(4)));

union Int8Operand {
    Int8x16 data;
    struct {
        Int8x8 front;
        Int8x8 rear;
    };
};

__device__ __forceinline__ void mmac_int8(
    const Int8x8& a, const Int8x8& b, Int32x4& accumulator) {
#if defined(__gfx936__)
    accumulator = __builtin_amdgcn_mmac_i32_16x16x32i8(
        *reinterpret_cast<const long*>(&a),
        *reinterpret_cast<const long*>(&b), accumulator);
#endif
}

// Reuses one physical KV page across adjacent queries. Each query retains its
// own Q, weights and causal length. The FP32 head-reduction order differs from
// the independent-row kernel; this path does not promise bitwise equality.
__device__ __forceinline__ float weighted_logits(
    const Int8Operand (&q)[2][2], const Int8Operand (&kv)[2],
    const float (&weights)[8], float scale) {
    Int32x4 accumulators[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
    for (int block = 0; block < 2; ++block) {
#pragma unroll
        for (int head = 0; head < 2; ++head) {
            mmac_int8(kv[block].front, q[head][block].front,
                      accumulators[head]);
            mmac_int8(kv[block].rear, q[head][block].rear,
                      accumulators[head]);
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int head = 0; head < 2; ++head) {
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            sum += fmaxf(static_cast<float>(accumulators[head][item]), 0.0f)
                   * weights[head * 4 + item];
        }
    }
    sum *= scale;
    sum += __shfl_down(sum, 16, 64);
    sum += __shfl_down(sum, 32, 64);
    return sum;
}

__device__ __forceinline__ void store_logits_tail_vector(
    float* output, int64_t column, int first_unwritten) {
    if (column >= first_unwritten) {
        *reinterpret_cast<uint4*>(output) =
            make_uint4(0xff800000u, 0xff800000u, 0xff800000u, 0xff800000u);
    } else if (column + 3 >= first_unwritten) {
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            if (column + item >= first_unwritten) {
                output[item] = -INFINITY;
            }
        }
    }
}

__global__ void clear_grouped_logits_tail(
    float* output, const int32_t* lengths, int64_t rows,
    int64_t output_stride, int max_context_len) {
    const int64_t vectors = rows * output_stride / 4;
    for (int64_t vector = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         vector < vectors; vector += int64_t(gridDim.x) * blockDim.x) {
        const int64_t index = vector * 4;
        const int row = index / output_stride;
        const int column = index % output_stride;
        const int length = max(0, min(max_context_len, lengths[row]));
        store_logits_tail_vector(output + index, column, length);
    }
}

template <int Waves, int Tiles, int RowsPerGroup, bool SplitRequests = false,
          bool FuseTailClear = false>
__attribute__((amdgpu_flat_work_group_size(Waves * 64, Waves * 64)))
__global__ void grouped_int8_paged_mqa_logits_kernel(
    const uint8_t* q, const uint8_t* kv, int64_t kv_stride,
    const float* weights, const int32_t* lengths, const int32_t* block_table,
    int64_t table_stride, float* output, int64_t output_stride,
    int rows, int rows_per_request, int max_context_len) {
    int first_row = blockIdx.y * RowsPerGroup;
    int valid_rows = min(RowsPerGroup, rows - first_row);
    if constexpr (SplitRequests) {
        const int groups_per_request = (rows_per_request - 1) / RowsPerGroup + 1;
        const int request = blockIdx.y / groups_per_request;
        const int group = blockIdx.y % groups_per_request;
        first_row = request * rows_per_request + group * RowsPerGroup;
        valid_rows = min(RowsPerGroup, rows_per_request - group * RowsPerGroup);
    }
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    int row_lengths[RowsPerGroup];
    int longest = 0;
#pragma unroll
    for (int row = 0; row < RowsPerGroup; ++row) {
        row_lengths[row] = row < valid_rows
            ? max(0, min(max_context_len, lengths[first_row + row])) : 0;
        longest = max(longest, row_lengths[row]);
    }

    constexpr int kChunkSize = Waves * kPageSize * Tiles;
    if constexpr (FuseTailClear) {
        // The logits loop writes every column below this boundary, including
        // each shorter row's causal mask. Only the remaining suffix needs
        // initialization; row groups have disjoint outputs and need no barrier.
        const int first_unwritten = min(
            (longest + kChunkSize - 1) / kChunkSize * kChunkSize,
            max_context_len);
        for (int row = 0; row < valid_rows; ++row) {
            float* row_output = output + int64_t(first_row + row) * output_stride;
            for (int64_t vector = first_unwritten / 4
                                     + int64_t(blockIdx.x) * blockDim.x
                                     + threadIdx.x;
                 vector < output_stride / 4;
                 vector += int64_t(gridDim.x) * blockDim.x) {
                const int64_t column = vector * 4;
                store_logits_tail_vector(
                    row_output + column, column, first_unwritten);
            }
        }
    }

    Int8Operand queries[RowsPerGroup][2][2];
    float head_weights[RowsPerGroup][8];
#pragma unroll
    for (int row = 0; row < RowsPerGroup; ++row) {
        const int query_row = first_row + min(row, valid_rows - 1);
        const uint8_t* query = q + int64_t(query_row) * kHeads * kHeadDim;
#pragma unroll
        for (int head = 0; head < 2; ++head) {
#pragma unroll
            for (int block = 0; block < 2; ++block) {
                queries[row][head][block] = *reinterpret_cast<const Int8Operand*>(
                    query + (lane & 15) * kHeadDim + (lane >> 4) * 16
                    + head * 2048 + block * 64);
            }
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                head_weights[row][head * 4 + item] = weights[
                    int64_t(query_row) * kHeads + head * 16 + item * 4
                    + (lane >> 4)];
            }
        }
    }

    const int chunks = (longest + kChunkSize - 1) / kChunkSize;
    for (int chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
        const int start = chunk * kChunkSize;
        int pages[Tiles][RowsPerGroup];
        bool shared_page[Tiles];
        Int8Operand values[Tiles][2];
        float scales[Tiles];
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int token_base = start + (tile * Waves + wave) * kPageSize;
            shared_page[tile] = true;
#pragma unroll
            for (int row = 0; row < RowsPerGroup; ++row) {
                pages[tile][row] = row < valid_rows && token_base < row_lengths[row]
                    ? block_table[int64_t(first_row + row) * table_stride
                                  + token_base / kPageSize] : -1;
                if (row < valid_rows && pages[tile][row] != pages[tile][0]) {
                    shared_page[tile] = false;
                }
            }
            scales[tile] = 0.0f;
            if (pages[tile][0] >= 0) {
                const uint8_t* page = kv + int64_t(pages[tile][0]) * kv_stride;
#pragma unroll
                for (int block = 0; block < 2; ++block) {
                    values[tile][block] = *reinterpret_cast<const Int8Operand*>(
                        page + (lane & 15) * kHeadDim + (lane >> 4) * 16
                        + block * 64);
                }
                scales[tile] = reinterpret_cast<const float*>(page + 2048)[lane & 15];
            }
        }
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int token = start + (tile * Waves + wave) * kPageSize + (lane & 15);
            int cached_page = pages[tile][0];
#pragma unroll
            for (int row = 0; row < RowsPerGroup; ++row) {
                if (row >= valid_rows) {
                    continue;
                }
                const int page_id = pages[tile][row];
                if (!shared_page[tile] && page_id != cached_page) {
                    cached_page = page_id;
                    scales[tile] = 0.0f;
                    if (page_id >= 0) {
                        const uint8_t* page = kv + int64_t(page_id) * kv_stride;
#pragma unroll
                        for (int block = 0; block < 2; ++block) {
                            values[tile][block] = *reinterpret_cast<const Int8Operand*>(
                                page + (lane & 15) * kHeadDim + (lane >> 4) * 16
                                + block * 64);
                        }
                        scales[tile] = reinterpret_cast<const float*>(page + 2048)[lane & 15];
                    }
                }
                const float value = page_id >= 0
                    ? weighted_logits(queries[row], values[tile],
                                      head_weights[row], scales[tile]) : 0.0f;
                if (lane < kPageSize && token < max_context_len) {
                    output[int64_t(first_row + row) * output_stride + token] =
                        page_id >= 0 && token < row_lengths[row] ? value : -INFINITY;
                }
            }
        }
    }
}

template <int Waves, int Tiles, int RowsPerGroup, bool SplitRequests = false,
          bool FuseTailClear = false>
void launch_grouped_logits(
    const torch::Tensor& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& lengths,
    const torch::Tensor& block_table, torch::Tensor& output,
    int rows_per_request, int max_context_len, int persistent_ctas,
    cudaStream_t stream) {
    const int chunks = (max_context_len + Waves * kPageSize * Tiles - 1)
                       / (Waves * kPageSize * Tiles);
    const int groups_per_request = SplitRequests
        ? (rows_per_request - 1) / RowsPerGroup + 1 : 1;
    const int64_t requests = q.size(0) / rows_per_request;
    const dim3 grid(std::min(persistent_ctas, chunks), requests * groups_per_request);
    grouped_int8_paged_mqa_logits_kernel<Waves, Tiles, RowsPerGroup,
                                         SplitRequests, FuseTailClear>
        <<<grid, Waves * 64, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q.data_ptr()),
            reinterpret_cast<const uint8_t*>(kv.data_ptr()), kv.stride(0),
            weights.data_ptr<float>(), lengths.data_ptr<int32_t>(),
            block_table.data_ptr<int32_t>(), block_table.stride(0),
            output.data_ptr<float>(), output.size(1), q.size(0),
            rows_per_request, max_context_len);
}

template <int Waves, int Tiles, bool FuseTailClear = false>
void dispatch_grouped_logits(
    const torch::Tensor& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& lengths,
    const torch::Tensor& block_table, torch::Tensor& output,
    int rows_per_request, int max_context_len, int persistent_ctas,
    cudaStream_t stream) {
    // Specialize common widths so the five-row measured path retains its
    // compile-time loop bounds and launch geometry. Longer requests are split
    // into bounded groups; a final partial group never crosses a request.
    switch (rows_per_request) {
        case 1:
            launch_grouped_logits<Waves, Tiles, 1, false, FuseTailClear>(q, kv, weights, lengths,
                block_table, output, rows_per_request, max_context_len,
                persistent_ctas, stream);
            break;
        case 2:
            launch_grouped_logits<Waves, Tiles, 2, false, FuseTailClear>(q, kv, weights, lengths,
                block_table, output, rows_per_request, max_context_len,
                persistent_ctas, stream);
            break;
        case 3:
            launch_grouped_logits<Waves, Tiles, 3, false, FuseTailClear>(q, kv, weights, lengths,
                block_table, output, rows_per_request, max_context_len,
                persistent_ctas, stream);
            break;
        case 4:
            launch_grouped_logits<Waves, Tiles, 4, false, FuseTailClear>(q, kv, weights, lengths,
                block_table, output, rows_per_request, max_context_len,
                persistent_ctas, stream);
            break;
        case 5:
            launch_grouped_logits<Waves, Tiles, 5, false, FuseTailClear>(q, kv, weights, lengths,
                block_table, output, rows_per_request, max_context_len,
                persistent_ctas, stream);
            break;
        case 6:
            launch_grouped_logits<Waves, Tiles, 6, false, FuseTailClear>(q, kv, weights, lengths,
                block_table, output, rows_per_request, max_context_len,
                persistent_ctas, stream);
            break;
        default:
            launch_grouped_logits<Waves, Tiles, kMaxRowsPerGroup, true, FuseTailClear>(
                q, kv, weights, lengths, block_table, output, rows_per_request,
                max_context_len, persistent_ctas, stream);
    }
}

bool supports_grouped_int8_layout(
    const torch::Tensor& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& lengths,
    const torch::Tensor& block_table, int64_t max_context_len) {
    const int64_t rows = q.size(0);
    return q.sizes() == at::IntArrayRef({rows, 1, kHeads, kHeadDim})
        && q.is_contiguous()
        && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0
        && kv.scalar_type() == at::kChar && kv.dim() == 4
        && kv.size(1) == kPageSize && kv.size(2) == 1
        && kv.size(3) == kHeadDim + 4
        && kv.stride(1) == kHeadDim + 4 && kv.stride(3) == 1
        && kv.stride(0) >= kPackedPageBytes && kv.stride(0) % 16 == 0
        && reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0
        && weights.scalar_type() == at::kFloat
        && weights.sizes() == at::IntArrayRef({rows, kHeads})
        && weights.is_contiguous()
        && lengths.scalar_type() == at::kInt
        && lengths.sizes() == at::IntArrayRef({rows}) && lengths.is_contiguous()
        && block_table.scalar_type() == at::kInt && block_table.dim() == 2
        && block_table.size(0) == rows && block_table.stride(1) == 1
        && block_table.stride(0) >= block_table.size(1)
        && max_context_len <= 1048576
        && max_context_len <= block_table.size(1) * kPageSize;
}

}  // namespace

template <bool FuseTailClear>
static torch::Tensor grouped_int8_logits_impl(
    const torch::Tensor& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& lengths,
    const torch::Tensor& block_table, int64_t max_context_len,
    int64_t persistent_ctas, int64_t waves, int64_t tiles,
    int64_t rows_per_request) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kChar && q.dim() == 4,
                "grouped INT8 dispatch requires GPU INT8 queries with four dimensions");
    TORCH_CHECK(kv.device() == q.device() && weights.device() == q.device()
                && lengths.device() == q.device() && block_table.device() == q.device(),
                "all paged MQA inputs must be on the query device");
    TORCH_CHECK(rows_per_request > 0 && q.size(0) > 0
                && q.size(0) <= std::numeric_limits<int32_t>::max()
                && rows_per_request <= q.size(0)
                && q.size(0) % rows_per_request == 0,
                "grouped INT8 requires complete groups and positive rows_per_request");
    TORCH_CHECK(max_context_len > 0
                && max_context_len <= std::numeric_limits<int32_t>::max(),
                "max_context_len must be a positive int32 value");
    TORCH_CHECK(persistent_ctas > 0 && persistent_ctas <= 1024
                && (waves == 2 || waves == 4) && (tiles == 1 || tiles == 2),
                "unsupported grouped INT8 launch configuration");

    const c10::cuda::CUDAGuard guard(q.device());
    const auto* properties = at::cuda::getDeviceProperties(q.get_device());
    const int64_t groups_per_request =
        (rows_per_request - 1) / kMaxRowsPerGroup + 1;
    const bool use_grouped =
        std::strncmp(properties->gcnArchName, "gfx936", 6) == 0
        && properties->multiProcessorCount == 80
        && q.size(0) / rows_per_request * groups_per_request <= 65535
        && supports_grouped_int8_layout(q, kv, weights, lengths, block_table,
                                       max_context_len);
    if (!use_grouped) {
        std::optional<torch::Tensor> schedule_meta = std::nullopt;
        return paged_mqa_logits(q, kv, weights, lengths, block_table, schedule_meta,
                               static_cast<int>(max_context_len), true, false);
    }
    auto storage = torch::empty(
        {q.size(0), (max_context_len + 63) / 64 * 64}, q.options().dtype(at::kFloat));
    const auto stream = at::cuda::getCurrentCUDAStream(q.get_device());
    if constexpr (!FuseTailClear) {
        const int64_t vectors = storage.numel() / 4;
        clear_grouped_logits_tail<<<std::min<int64_t>(640, (vectors + 255) / 256),
                                    256, 0, stream>>>(
            storage.data_ptr<float>(), lengths.data_ptr<int32_t>(), q.size(0),
            storage.size(1), max_context_len);
    }

    if (waves == 2 && tiles == 1) {
        dispatch_grouped_logits<2, 1, FuseTailClear>(q, kv, weights, lengths, block_table,
            storage, rows_per_request, max_context_len, persistent_ctas, stream);
    } else if (waves == 2 && tiles == 2) {
        dispatch_grouped_logits<2, 2, FuseTailClear>(q, kv, weights, lengths, block_table,
            storage, rows_per_request, max_context_len, persistent_ctas, stream);
    } else if (waves == 4 && tiles == 1) {
        dispatch_grouped_logits<4, 1, FuseTailClear>(q, kv, weights, lengths, block_table,
            storage, rows_per_request, max_context_len, persistent_ctas, stream);
    } else {
        dispatch_grouped_logits<4, 2, FuseTailClear>(q, kv, weights, lengths, block_table,
            storage, rows_per_request, max_context_len, persistent_ctas, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return storage.slice(1, 0, max_context_len);
}

torch::Tensor paged_mqa_logits_grouped_int8(
    const torch::Tensor& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& lengths,
    const torch::Tensor& block_table, int64_t max_context_len,
    int64_t persistent_ctas, int64_t waves, int64_t tiles,
    int64_t rows_per_request) {
    return grouped_int8_logits_impl<false>(
        q, kv, weights, lengths, block_table, max_context_len,
        persistent_ctas, waves, tiles, rows_per_request);
}

torch::Tensor paged_mqa_logits_grouped_int8_fused_tail(
    const torch::Tensor& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& lengths,
    const torch::Tensor& block_table, int64_t max_context_len,
    int64_t persistent_ctas, int64_t waves, int64_t tiles,
    int64_t rows_per_request) {
    return grouped_int8_logits_impl<true>(
        q, kv, weights, lengths, block_table, max_context_len,
        persistent_ctas, waves, tiles, rows_per_request);
}

}  // namespace lightop::deep_gemm
