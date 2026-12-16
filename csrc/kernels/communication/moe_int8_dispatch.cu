// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "communication.h"
#include "moe_int8_ipc.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#include <cstddef>

namespace lightop::communication {
namespace {
using namespace moe_ipc;

constexpr int kWords = kCapacity / 32;
static_assert(kRanks * kWords == 32);

struct alignas(16) Slot {
    uint32_t routing[kExperts][kWords];
    float scales[kCapacity];
    uint4 payload[kCapacity][kHidden / 16];
};

struct alignas(16) PeerPage {
    uint32_t flags[32];
    Slot slots[2];
};

__device__ __forceinline__ void stage_row(Slot* page, int row, const hip_bfloat16* input) {
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    constexpr int threads = 256, per_thread = kHidden / threads;
    __shared__ float maxima[threads / 64];
    float values[per_thread];
    float maximum = 0.0f;
#pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        values[j] = static_cast<float>(input[row * kHidden + j * threads + threadIdx.x]);
        maximum = fmaxf(maximum, fabsf(values[j]));
    }
    for (int step = 32; step; step /= 2) maximum = fmaxf(maximum, __shfl_down(maximum, step, 64));
    if (!lane) maxima[wave] = maximum;
    __syncthreads();
    maximum = fmaxf(1e-6f, fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])));
    const float multiplier = 127.0f / maximum;
    if (!threadIdx.x) page->scales[row] = maximum * (1.0f / 127.0f);
    auto* bytes = reinterpret_cast<int8_t*>(page->payload[row]);
#pragma unroll
    for (int j = 0; j < per_thread; ++j)
        bytes[j * threads + threadIdx.x] = static_cast<int8_t>(nearbyintf(values[j] * multiplier));
}

// Each CTA owns a disjoint 32-token word. Width is fixed even for an empty rank.
__device__ __forceinline__ void stage_routes(Slot* page, const int64_t* ids, int rows) {
    __shared__ uint32_t selected[kExperts];
    const int word = blockIdx.x;
    for (int e = threadIdx.x; e < kExperts; e += blockDim.x) selected[e] = 0;
    __syncthreads();
    const int token = word * 32 + threadIdx.x / kTopK;
    if (threadIdx.x < 32 * kTopK && token < rows) {
        const int64_t expert = ids[token * kTopK + threadIdx.x % kTopK];
        if (expert >= 0 && expert < kExperts) atomicOr(selected + expert, 1u << (token % 32));
    }
    __syncthreads();
    for (int e = threadIdx.x; e < kExperts; e += blockDim.x) page->routing[e][word] = selected[e];
}

// Quantization and route publication use independent CTAs in one launch.
__global__ void moe_int8_dispatch_stage_kernel(PeerPage* local, const hip_bfloat16* input,
                                               const int64_t* ids, int rows, Route* meta,
                                               const float* weights, int capacity) {
    // In paired mode publish before the system-scope IPC barrier.
    // The previous Combine has already finished all metadata reads at its send barrier.
    if (meta && blockIdx.x < kWords) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (!i) meta[capacity * kTopK] = {rows, 0.f};
        if (i < rows * kTopK) {
            const int64_t id = ids[i];
            meta[i] = {id >= 0 && id < kExperts ? static_cast<int>(id) : -1, weights[i]};
        }
    }
    // Slot n can be reused after barrier n-1: each rank enters only after
    // consuming slot n-2. The device epoch advances on graph replay as well.
    auto* slot = &local->slots[local->flags[kRanks] & 1u];
    if (blockIdx.x < kWords)
        stage_routes(slot, ids, rows);
    else
        stage_row(slot, blockIdx.x - kWords, input);
}

static_assert(offsetof(PeerPage, flags) == 0, "IPC barrier uses the page base");

template <int Waves>
__device__ __forceinline__ void copy_segment(const Slot* page, const uint32_t* masks, int dst,
                                             uint4* output, float* scales, int* source) {
    // Keep increasing source-token order even when several waves copy one segment.
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    int ordinal = 0;
    for (int w = 0; w < kWords; ++w) {
        for (uint32_t mask = masks[w]; mask; mask &= mask - 1, ++dst, ++ordinal) {
            if (ordinal % Waves != wave) continue;
            const int token = w * 32 + __ffs(mask) - 1;
            if (!lane) {
                source[dst] = token;
                scales[dst] = page->scales[token];
            }
#pragma unroll
            for (int v = lane; v < kHidden / 16; v += kWave)
                output[dst * (kHidden / 16) + v] = page->payload[token][v];
        }
    }
}

__global__ void moe_int8_dispatch_receive_kernel(const int64_t* addresses, const PeerPage* local,
                                                 int rank, int capacity, uint4* output,
                                                 float* scales, int* counts, int* source,
                                                 int64_t* layout) {
    const int expert = blockIdx.x, origin = blockIdx.y, tid = threadIdx.x;
    const int global = rank * kLocalExperts + expert;
    const auto slot = (local->flags[kRanks] - 1u) & 1u;
    __shared__ uint32_t masks[kRanks][kWords];
    __shared__ int origin_counts[kRanks], offset;
    if (tid < kRanks * kWords) {
        const int owner = tid / kWords, word = tid % kWords;
        masks[owner][word] =
            reinterpret_cast<const PeerPage*>(addresses[owner])->slots[slot].routing[global][word];
    }
    __syncthreads();
    if (tid < kRanks) {
        int n = 0;
        for (int w = 0; w < kWords; ++w) n += __popc(masks[tid][w]);
        origin_counts[tid] = n;
    }
    __syncthreads();
    if (!tid) {
        int begin = 0, total = 0;
        for (int r = 0; r < kRanks; ++r) {
            if (r < origin) begin += origin_counts[r];
            total += origin_counts[r];
        }
        offset = begin;
        layout[expert * kRanks + origin] =
            (static_cast<int64_t>(begin) << 32) | origin_counts[origin];
        if (!origin) counts[expert] = total;
    }
    __syncthreads();
    const auto* page = &reinterpret_cast<const PeerPage*>(addresses[origin])->slots[slot];
    copy_segment<8>(page, masks[origin], expert * kRanks * capacity + offset, output, scales,
                    source);
}

template <int Waves>
__global__ void moe_int8_dispatch_receive_mask_kernel(const int64_t* addresses,
                                                      const PeerPage* local, int rank, int capacity,
                                                      uint4* output, float* scales, int* counts,
                                                      int* source, int64_t* layout) {
    const int expert = blockIdx.x, origin = blockIdx.y, tid = threadIdx.x;
    const int global = rank * kLocalExperts + expert;
    const auto slot = (local->flags[kRanks] - 1u) & 1u;
    __shared__ uint32_t selected[kWords];
    __shared__ int offset;
    if (tid < 64) {
        const int owner = (tid / kWords) & 7;
        const int w = tid % kWords;
        const auto* peer = reinterpret_cast<const PeerPage*>(addresses[owner]);
        const uint32_t mask = tid < 32 ? peer->slots[slot].routing[global][w] : 0;
        if (tid < 32 && owner == origin) selected[w] = mask;
        int v = __popc(mask);
#pragma unroll
        for (int shift = 1; shift < 32; shift *= 2) {
            int left = __shfl_up(v, shift, 64);
            if (tid >= shift) v += left;
        }
        int end = __shfl(v, origin * 4 + 3, 64);
        int prev = __shfl(v, (origin * 4 + 63) & 63, 64);
        if (!tid) {
            const int begin = origin ? prev : 0;
            offset = begin;
            layout[expert * kRanks + origin] = (int64_t(begin) << 32) | (end - begin);
        }
        if (tid == 31 && !origin) counts[expert] = v;
    }
    __syncthreads();
    const auto* page = &reinterpret_cast<const PeerPage*>(addresses[origin])->slots[slot];
    copy_segment<Waves>(page, selected, expert * kRanks * capacity + offset, output, scales,
                        source);
}

// For a short batch, one CTA owns an expert and one wave owns an origin.
// Read the expert's 8 x 128 routing bits once even with unequal source lengths.
__global__ void moe_int8_dispatch_receive_short_kernel(const int64_t* addresses,
                                                       const PeerPage* local, int rank,
                                                       int capacity, uint4* output, float* scales,
                                                       int* counts, int* source, int64_t* layout) {
    const int expert = blockIdx.x, tid = threadIdx.x, origin = tid / 64, lane = tid % 64;
    const int global = rank * kLocalExperts + expert;
    const auto slot = (local->flags[kRanks] - 1u) & 1u;
    __shared__ uint32_t masks[kRanks][kWords];
    __shared__ int sizes[kRanks], offsets[kRanks];
    if (tid < kRanks * kWords) {
        const int owner = tid / kWords, word = tid % kWords;
        masks[owner][word] =
            reinterpret_cast<const PeerPage*>(addresses[owner])->slots[slot].routing[global][word];
    }
    __syncthreads();
    if (tid < kRanks) {
        int rows = 0;
        for (int w = 0; w < kWords; ++w) rows += __popc(masks[tid][w]);
        sizes[tid] = rows;
    }
    __syncthreads();
    if (tid < kRanks) {
        int begin = 0;
        for (int i = 0; i < tid; ++i) begin += sizes[i];
        offsets[tid] = begin;
        layout[expert * kRanks + tid] = (static_cast<int64_t>(begin) << 32) | sizes[tid];
        if (tid == kRanks - 1) counts[expert] = begin + sizes[tid];
    }
    __syncthreads();
    const auto& remote = reinterpret_cast<const PeerPage*>(addresses[origin])->slots[slot];
    int dst = expert * kRanks * capacity + offsets[origin];
    for (int w = 0; w < kWords; ++w) {
        for (uint32_t mask = masks[origin][w]; mask; mask &= mask - 1, ++dst) {
            const int token = w * 32 + __ffs(mask) - 1;
            if (!lane) {
                source[dst] = token;
                scales[dst] = remote.scales[token];
            }
            for (int v = lane; v < kHidden / 16; v += 64)
                output[dst * (kHidden / 16) + v] = remote.payload[token][v];
        }
    }
}

}  // namespace

int64_t moe_int8_dispatch_workspace_bytes() {
    return sizeof(PeerPage);
}

void moe_int8_dispatch(const at::Tensor& peers, int64_t address, int64_t rank, const at::Tensor& x,
                       const at::Tensor& ids, const at::Tensor& y, const at::Tensor& scales,
                       const at::Tensor& counts, const at::Tensor& src, const at::Tensor& ranges,
                       const std::optional<at::Tensor>& weights, int64_t meta, int64_t meta_bytes,
                       int64_t workspace_bytes, bool wave_prefix) {
    using namespace moe_ipc;
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && y.dim() == 3 && y.size(1) % kRanks == 0,
                "Expected BF16 [N,H] and INT8 [experts_per_rank, EP*capacity, H]");
    const auto device = x.device();
    const auto capacity = y.size(1) / kRanks;
    const auto n = x.size(0);
    TORCH_CHECK(rank >= 0 && rank < kRanks && capacity > 0 && capacity <= kCapacity &&
                    n <= capacity,
                "Invalid EP8 dispatch rank, token count or capacity");

    check_tensor(peers, device, at::kLong, {kRanks}, "peers");
    check_tensor(x, device, at::kBFloat16, {n, kHidden}, "x");
    check_tensor(ids, device, at::kLong, {n, kTopK}, "ids");
    check_tensor(y, device, at::kChar, {kLocalExperts, kRanks * capacity, kHidden}, "y");
    check_tensor(scales, device, at::kFloat, {kLocalExperts, kRanks * capacity, 1}, "scales");
    check_tensor(counts, device, at::kInt, {kLocalExperts}, "counts");
    check_tensor(src, device, at::kInt, {kLocalExperts, kRanks * capacity}, "src");
    check_tensor(ranges, device, at::kLong, {kLocalExperts, kRanks}, "ranges");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(y.data_ptr()) % alignof(uint4) == 0,
                "INT8 dispatch output must be 16-byte aligned");
    const Region page(address, workspace_bytes, sizeof(PeerPage), alignof(PeerPage));
    if (weights) {
        check_tensor(*weights, device, at::kFloat, {n, kTopK}, "weights");
    } else {
        TORCH_CHECK(!meta && !meta_bytes, "Publishing routes requires weights");
    }
    check_disjoint({peers, x, ids, y, scales, counts, src, ranges, page,
                    weights ? Region(*weights) : Region(),
                    weights ? Region::metadata(meta, meta_bytes, capacity) : Region()});

    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    auto* local = reinterpret_cast<PeerPage*>(address);
    moe_int8_dispatch_stage_kernel<<<kWords + n, 256, 0, stream>>>(
        local, reinterpret_cast<const hip_bfloat16*>(x.data_ptr()), ids.data_ptr<int64_t>(), n,
        reinterpret_cast<Route*>(meta), weights ? weights->data_ptr<float>() : nullptr, capacity);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    ipc_barrier(peers, address, rank);

    // Each path reads the full masks of all origins. The local row count only
    // determines work distribution, so different ranks may take different paths.
    auto* output = reinterpret_cast<uint4*>(y.data_ptr());
    const auto* addresses = peers.data_ptr<int64_t>();
    auto* scale = scales.data_ptr<float>();
    auto* count = counts.data_ptr<int32_t>();
    auto* source = src.data_ptr<int32_t>();
    auto* layout = ranges.data_ptr<int64_t>();
    const dim3 grid(kLocalExperts, kRanks);
    if (n <= 12) {
        moe_int8_dispatch_receive_short_kernel<<<kLocalExperts, 512, 0, stream>>>(
            addresses, local, rank, capacity, output, scale, count, source, layout);
    } else if (n <= 16) {
        moe_int8_dispatch_receive_mask_kernel<4><<<grid, 256, 0, stream>>>(
            addresses, local, rank, capacity, output, scale, count, source, layout);
    } else if (n < 40 || wave_prefix) {
        // For larger batches this is opt-in: one wave computes all eight
        // prefixes, with one block barrier instead of three. Copy order and
        // the system-scope publication barrier are unchanged.
        moe_int8_dispatch_receive_mask_kernel<8><<<grid, 512, 0, stream>>>(
            addresses, local, rank, capacity, output, scale, count, source, layout);
    } else {
        moe_int8_dispatch_receive_kernel<<<grid, 512, 0, stream>>>(
            addresses, local, rank, capacity, output, scale, count, source, layout);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace lightop::communication
