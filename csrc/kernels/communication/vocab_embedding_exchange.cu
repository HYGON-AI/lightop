// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "communication.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <limits>

namespace lightop::communication {
namespace {

constexpr int kEmbeddingWords = 5120 / 2;
constexpr int kWave = 64;
using Words4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t normalize_zero(uint32_t words) {
    // The shard-and-reduce path adds positive zeros from the other ranks.
    words = (words & 0xffffu) == 0x8000u ? words & 0xffff0000u : words;
    return (words >> 16) == 0x8000u ? words & 0x0000ffffu : words;
}

template <typename Id, typename Word>
__global__ void vocab_embedding_scatter_kernel(const Id* ids, const Word* weight,
                                               const int64_t* peers, int64_t vocab_start,
                                               int64_t vocab_end, int64_t vocab_size, int rank,
                                               int world) {
    constexpr int width = kEmbeddingWords / (sizeof(Word) / sizeof(uint32_t));
    const int64_t row = blockIdx.x;
    const int destination_rank = (blockIdx.y + rank) & (world - 1);
    const int64_t token = ids[row * world + destination_rank];
    const bool local = token >= vocab_start && token < vocab_end;
    const bool invalid = token < 0 || token >= vocab_size;
    if (!local && !(rank == 0 && invalid)) {
        return;
    }
    auto* target = reinterpret_cast<Word*>(peers[destination_rank]) + row * width;
    const auto* source = local ? weight + (token - vocab_start) * width : nullptr;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        Word value = local ? source[col] : Word{};
        if constexpr (sizeof(Word) == sizeof(Words4)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                value[i] = normalize_zero(value[i]);
            }
        } else {
            value = normalize_zero(value);
        }
        target[col] = value;
    }
}

template <typename Id>
void launch_vocab_embedding_scatter(const at::Tensor& ids, const at::Tensor& weight,
                                    const int64_t* peers, dim3 grid, int threads,
                                    hipStream_t stream, int64_t vocab_start, int64_t vocab_end,
                                    int64_t vocab_size, int rank, int world) {
    const auto* source = weight.data_ptr<int32_t>();
    if (reinterpret_cast<uintptr_t>(source) % alignof(Words4) == 0) {
        vocab_embedding_scatter_kernel<Id, Words4><<<grid, threads, 0, stream>>>(
            ids.data_ptr<Id>(), reinterpret_cast<const Words4*>(source), peers, vocab_start,
            vocab_end, vocab_size, rank, world);
    } else {
        vocab_embedding_scatter_kernel<Id, uint32_t><<<grid, threads, 0, stream>>>(
            ids.data_ptr<Id>(), reinterpret_cast<const uint32_t*>(source), peers, vocab_start,
            vocab_end, vocab_size, rank, world);
    }
}

}  // namespace

void vocab_embedding_scatter(const at::Tensor& ids, const at::Tensor& weight,
                             const at::Tensor& peers, int64_t vocab_start, int64_t vocab_end,
                             int64_t vocab_size, int64_t rank, int64_t waves) {
    const auto world = peers.numel();
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dim() == 1 &&
                    (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) &&
                    weight.device() == ids.device() && weight.is_contiguous() &&
                    weight.dim() == 2 && weight.scalar_type() == at::kInt &&
                    weight.size(1) == kEmbeddingWords && peers.device() == ids.device() &&
                    peers.is_contiguous() && peers.dim() == 1 && peers.scalar_type() == at::kLong,
                "Invalid Prefill vocabulary buffers");
    TORCH_CHECK((world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world &&
                    ids.numel() > 0 && ids.numel() % world == 0 &&
                    ids.numel() / world <= std::numeric_limits<int>::max() && vocab_start >= 0 &&
                    vocab_end >= vocab_start && vocab_end <= vocab_size &&
                    vocab_end - vocab_start <= weight.size(0) &&
                    (waves == 1 || waves == 2 || waves == 4 || waves == 8 || waves == 16),
                "Invalid Prefill vocabulary layout or launch size");
    const c10::cuda::CUDAGuard guard(ids.device());
    const auto stream = at::cuda::getCurrentCUDAStream(ids.get_device());
    const dim3 grid(ids.numel() / world, world);
    const auto* destinations = peers.data_ptr<int64_t>();
    if (ids.scalar_type() == at::kInt) {
        launch_vocab_embedding_scatter<int32_t>(ids, weight, destinations, grid, kWave * waves,
                                                stream.stream(), vocab_start, vocab_end, vocab_size,
                                                rank, world);
    } else {
        launch_vocab_embedding_scatter<int64_t>(ids, weight, destinations, grid, kWave * waves,
                                                stream.stream(), vocab_start, vocab_end, vocab_size,
                                                rank, world);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace lightop::communication
