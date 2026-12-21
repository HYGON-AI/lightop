// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "communication.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <limits>

extern "C" int lightop_ipc_pull_rank_major(
    void* output, const void* input, void* local_slot_buf, const uint64_t* peers,
    int32_t* signal, int rank, int64_t slot_offset, int64_t bytes,
    int blocks_per_peer, void* stream_ptr);

namespace lightop::communication {
namespace {

constexpr int kThreads = 256;
using Words4 = uint32_t __attribute__((ext_vector_type(4)));

template <typename T, bool non_temporal>
__global__ void ipc_copy_kernel(const T* source, T* output, int64_t count, int tile) {
    const int64_t begin = static_cast<int64_t>(blockIdx.x) * tile;
    const int64_t end = count < begin + tile ? count : begin + tile;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        if constexpr (non_temporal) {
            output[i] = __builtin_nontemporal_load(source + i);
        } else {
            output[i] = source[i];
        }
    }
}

__device__ __forceinline__ uint64_t expand_pair(uint32_t pair) {
    return (static_cast<uint64_t>(pair & 0xffff0000u) << 32) | (pair << 16);
}

template <typename T, bool expand_bf16>
__global__ void ipc_all_gather_pull_kernel(const int64_t* peers, uint32_t* output, int64_t slot,
                                           int64_t words, int64_t row_words, int local_rank,
                                           int ranks, int tile) {
    const int rank = (blockIdx.x + local_rank) & (ranks - 1);
    const auto* source = reinterpret_cast<const T*>(peers[rank]) + slot;
    const int64_t begin = static_cast<int64_t>(blockIdx.y) * tile;
    const int64_t end = words < begin + tile ? words : begin + tile;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const int64_t index = row_words ? (i / row_words * ranks + rank) * row_words + i % row_words
                                        : rank * words + i;
        const T value = source[i];
        if constexpr (expand_bf16) {
            if constexpr (sizeof(T) == sizeof(Words4)) {
                using Output = uint64_t __attribute__((ext_vector_type(4)));
                Output expanded{};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    expanded[j] = expand_pair(value[j]);
                }
                // Split the 256-bit result into naturally aligned stores.
                auto* dst = reinterpret_cast<uint64_t*>(output) + index * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dst[j] = expanded[j];
                }
            } else {
                output[index * 2] = value << 16;
                output[index * 2 + 1] = value & 0xffff0000u;
            }
        } else {
            reinterpret_cast<T*>(output)[index] = value;
        }
    }
}

void check_words(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() && tensor.scalar_type() == at::kInt &&
                    tensor.numel() > 0,
                "IPC requires a nonempty contiguous device int32 tensor");
}

bool aligned4(const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % alignof(Words4) == 0; }

int num_tiles(int64_t count, int64_t block) {
    TORCH_CHECK(block > 0 && block <= std::numeric_limits<int>::max() &&
                    (count - 1) / block < std::numeric_limits<int>::max(),
                "Invalid IPC tile size or grid");
    return (count - 1) / block + 1;
}

}  // namespace

void ipc_all_gather_stage(const at::Tensor& input, int64_t local_address, int64_t slot_words,
                          int64_t block) {
    check_words(input);
    TORCH_CHECK(local_address > 0 && local_address % 4 == 0 && slot_words >= 0,
                "Invalid IPC staging address or slot");
    const auto* source = reinterpret_cast<const uint32_t*>(input.data_ptr<int32_t>());
    auto* target = reinterpret_cast<uint32_t*>(local_address) + slot_words;
    const auto count = input.numel();
    const auto tiles = num_tiles(count, block);
    const c10::cuda::CUDAGuard guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    if (aligned4(source) && aligned4(target) && count % 4 == 0 && block % 4 == 0) {
        ipc_copy_kernel<Words4, false><<<tiles, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const Words4*>(source), reinterpret_cast<Words4*>(target), count / 4,
            block / 4);
    } else {
        ipc_copy_kernel<uint32_t, false>
            <<<tiles, kThreads, 0, stream.stream()>>>(source, target, count, block);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ipc_all_gather_pull(const at::Tensor& peers, const at::Tensor& output, int64_t slot_words,
                         int64_t words, int64_t block, int64_t local_rank, int64_t row_words,
                         bool expand_bf16) {
    check_words(output);
    const auto ranks = peers.numel();
    TORCH_CHECK(peers.device() == output.device() && peers.is_contiguous() && peers.dim() == 1 &&
                    peers.scalar_type() == at::kLong && (ranks == 2 || ranks == 4 || ranks == 8) &&
                    local_rank >= 0 && local_rank < ranks,
                "Invalid IPC peer addresses or rank");
    TORCH_CHECK(slot_words >= 0 && words > 0 && row_words >= 0 &&
                    output.numel() / (ranks * (expand_bf16 ? 2 : 1)) == words &&
                    output.numel() % (ranks * (expand_bf16 ? 2 : 1)) == 0 &&
                    (!expand_bf16 || row_words > 0) && (!row_words || words % row_words == 0),
                "Invalid IPC output layout");
    const auto tiles = num_tiles(words, block);
    const c10::cuda::CUDAGuard guard(output.device());
    const auto stream = at::cuda::getCurrentCUDAStream(output.get_device());
    auto* target = reinterpret_cast<uint32_t*>(output.data_ptr<int32_t>());
    const auto* sources = peers.data_ptr<int64_t>();
    const dim3 grid(ranks, tiles);
    const bool vector = aligned4(target) && slot_words % 4 == 0 && words % 4 == 0 &&
                        row_words % 4 == 0 && block % 4 == 0;
    if (vector && expand_bf16) {
        ipc_all_gather_pull_kernel<Words4, true>
            <<<grid, kThreads, 0, stream.stream()>>>(sources, target, slot_words / 4, words / 4,
                                                     row_words / 4, local_rank, ranks, block / 4);
    } else if (vector) {
        ipc_all_gather_pull_kernel<Words4, false>
            <<<grid, kThreads, 0, stream.stream()>>>(sources, target, slot_words / 4, words / 4,
                                                     row_words / 4, local_rank, ranks, block / 4);
    } else if (expand_bf16) {
        ipc_all_gather_pull_kernel<uint32_t, true><<<grid, kThreads, 0, stream.stream()>>>(
            sources, target, slot_words, words, row_words, local_rank, ranks, block);
    } else {
        ipc_all_gather_pull_kernel<uint32_t, false><<<grid, kThreads, 0, stream.stream()>>>(
            sources, target, slot_words, words, row_words, local_rank, ranks, block);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ipc_copy_local(int64_t local_address, const at::Tensor& output) {
    check_words(output);
    TORCH_CHECK(local_address > 0 && local_address % 4 == 0, "Invalid IPC local address");
    constexpr int block = 2048;
    const auto count = output.numel();
    const auto tiles = num_tiles(count, block);
    const auto* source = reinterpret_cast<const uint32_t*>(local_address);
    auto* target = reinterpret_cast<uint32_t*>(output.data_ptr<int32_t>());
    const c10::cuda::CUDAGuard guard(output.device());
    const auto stream = at::cuda::getCurrentCUDAStream(output.get_device());
    if (aligned4(source) && aligned4(target) && count % 4 == 0) {
        ipc_copy_kernel<Words4, true><<<tiles, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const Words4*>(source), reinterpret_cast<Words4*>(target), count / 4,
            block / 4);
    } else {
        ipc_copy_kernel<uint32_t, true>
            <<<tiles, kThreads, 0, stream.stream()>>>(source, target, count, block);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ipc_pull_rank_major(const at::Tensor& output, const at::Tensor& input,
                         int64_t local_slot_address, const at::Tensor& peers,
                         int64_t signal_address, int64_t rank, int64_t slot_offset,
                         int64_t blocks_per_peer) {
    TORCH_CHECK(output.is_cuda() && input.is_cuda() && output.device() == input.device() &&
                    output.is_contiguous() && input.is_contiguous(),
                "ipc_pull_rank_major requires contiguous device output and input tensors");
    TORCH_CHECK(peers.device() == input.device() && peers.is_contiguous() && peers.dim() == 1 &&
                    peers.numel() == 8 && peers.scalar_type() == at::kLong,
                "ipc_pull_rank_major requires contiguous int64[8] peer addresses on input device");
    const int64_t bytes = input.nbytes();
    TORCH_CHECK(bytes > 0 && bytes <= (4LL << 20) && output.nbytes() == 8 * bytes,
                "ipc_pull_rank_major requires 0 < input.nbytes() <= 4MiB and output.nbytes() == 8 * input.nbytes()");
    TORCH_CHECK(local_slot_address > 0 && signal_address > 0 && (signal_address & 3) == 0 &&
                    rank >= 0 && rank < 8 && slot_offset >= 0 && slot_offset <= (4LL << 20) &&
                    blocks_per_peer >= 1 && blocks_per_peer <= 64,
                "ipc_pull_rank_major invalid address, rank, slot_offset, or blocks_per_peer");
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(output.data_ptr()) |
                  reinterpret_cast<uintptr_t>(input.data_ptr()) |
                  static_cast<uintptr_t>(local_slot_address) |
                  static_cast<uint64_t>(slot_offset) |
                  static_cast<uint64_t>(bytes)) & 15) == 0,
                "ipc_pull_rank_major requires 16-byte aligned pointers, slot_offset, and byte count");
    const c10::cuda::CUDAGuard guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const int rc = lightop_ipc_pull_rank_major(
        output.data_ptr(),
        input.data_ptr(),
        reinterpret_cast<void*>(local_slot_address),
        reinterpret_cast<const uint64_t*>(peers.data_ptr<int64_t>()),
        reinterpret_cast<int32_t*>(signal_address),
        static_cast<int>(rank),
        slot_offset,
        bytes,
        static_cast<int>(blocks_per_peer),
        stream.stream());
    TORCH_CHECK(rc == 0, "ipc_pull_rank_major launch failed with HIP status ", rc);
}

}  // namespace lightop::communication
