// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "communication.h"
#include "moe_int8_ipc.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <limits>
#include <type_traits>

namespace lightop::communication {
namespace {

using moe_ipc::kRanks;
using moe_ipc::kTopK;
using moe_ipc::kWave;
using moe_ipc::Route;

constexpr int kGroup = 256;
constexpr int kItems = kGroup / kWave;
constexpr int kRowHidden = 5120;
constexpr int kRowWaves = 4;
constexpr int kRowThreads = kRowWaves * kWave;
using Bf16x4 = uint16_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0x7fc0;
    }
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float bf16_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

template <bool aligned>
__global__ void moe_int8_combine_send_groupwise_kernel(const int64_t* peers, const int32_t* inverse,
                                                       const float* weights, const uint16_t* down,
                                                       int cap, int hidden, int rank, int topk,
                                                       int groups_per_cta) {
    const int origin = (blockIdx.x + rank) & (kRanks - 1);
    const int token = blockIdx.y;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int tile_begin = blockIdx.z * groups_per_cta;
    const int tiles = hidden / kGroup;
    const int tile_end = min(tile_begin + groups_per_cta, tiles);
    const int64_t entry = (static_cast<int64_t>(origin) * cap + token) * topk;
    const int local_row = lane < topk ? inverse[entry + lane] : -1;
    if (__ballot(local_row >= 0) == 0) {
        return;
    }
    const float local_weight = local_row >= 0 ? weights[entry + lane] : 0.0f;
    auto* bytes = reinterpret_cast<uint8_t*>(peers[origin]);
    auto* scales = reinterpret_cast<float*>(bytes + static_cast<int64_t>(kRanks) * cap * hidden);
    const int64_t destination = static_cast<int64_t>(rank) * cap + token;

    for (int tile = tile_begin + wave; tile < tile_end; tile += blockDim.x / kWave) {
        const int h = tile * kGroup + lane * kItems;
        float partial[kItems] = {};
        for (int slot = 0; slot < topk; ++slot) {
            const int row = __shfl(local_row, slot, kWave);
            if (row >= 0) {
                const float weight = __shfl(local_weight, slot, kWave);
                const auto* source = down + static_cast<int64_t>(row) * hidden + h;
                if constexpr (aligned) {
                    const Bf16x4 values = *reinterpret_cast<const Bf16x4*>(source);
#pragma unroll
                    for (int i = 0; i < kItems; ++i) {
                        partial[i] = fmaf(bf16_float(values[i]), weight, partial[i]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < kItems; ++i) {
                        partial[i] = fmaf(bf16_float(source[i]), weight, partial[i]);
                    }
                }
            }
        }
        float maximum = 0.0f;
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            partial[i] = bf16_float(bf16_bits(partial[i]));
            maximum = fmaxf(maximum, fabsf(partial[i]));
        }
        for (int offset = kWave / 2; offset > 0; offset /= 2) {
            maximum = fmaxf(maximum, __shfl_xor(maximum, offset, kWave));
        }
        const float scale = fmaxf(maximum / 127.0f, 1.0e-20f);
        const float inverse_scale = 1.0f / scale;
        uint32_t packed = 0;
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const float absolute = fabsf(partial[i]);
            float shifted = fmaf(absolute, inverse_scale, 0.5f);
            // Only values close to an integer can move across a quantization
            // boundary when replacing the division with the group reciprocal.
            // This margin exceeds the FP32 error throughout [0, 127.5].
            if (fabsf(shifted - nearbyintf(shifted)) <= 0x1p-14f) {
                shifted = absolute / scale + 0.5f;
            }
            const int magnitude = static_cast<int>(fminf(floorf(shifted), 127.0f));
            const auto quantized = static_cast<uint8_t>(partial[i] < 0 ? -magnitude : magnitude);
            packed |= static_cast<uint32_t>(quantized) << (i * 8);
        }
        *reinterpret_cast<uint32_t*>(bytes + destination * hidden + h) = packed;
        if (lane == 0) {
            scales[destination * tiles + tile] = scale;
        }
    }
}

// Dense and compact routes differ only in how they locate the local rows.
// Each wave must see the same nonempty set of rows before the block reduction.
template <bool aligned, int Hidden>
__device__ __forceinline__ void send_quantized_row(const int64_t* peers, const uint16_t* down,
                                                   int cap, int rank, int origin, int token,
                                                   int local_row, float local_weight, int topk) {
    constexpr int kRowPacks = Hidden / (kRowThreads * kItems);
    static_assert(kRowThreads * kItems * kRowPacks == Hidden);
    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int wave = tid / kWave;
    float partial[kRowPacks][kItems] = {};
    for (int slot = 0; slot < topk; ++slot) {
        const int row = __shfl(local_row, slot, kWave);
        if (row >= 0) {
            const float weight = __shfl(local_weight, slot, kWave);
            const uint16_t* row_data = down + static_cast<int64_t>(row) * Hidden;
#pragma unroll
            for (int pack = 0; pack < kRowPacks; ++pack) {
                const int h = (tid + pack * kRowThreads) * kItems;
                Bf16x4 values;
                if constexpr (aligned) {
                    values = *reinterpret_cast<const Bf16x4*>(row_data + h);
                } else {
#pragma unroll
                    for (int i = 0; i < kItems; ++i) {
                        values[i] = row_data[h + i];
                    }
                }
#pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    partial[pack][i] = fmaf(bf16_float(values[i]), weight, partial[pack][i]);
                }
            }
        }
    }

    // Round the FP32 weighted partial to BF16 before selecting the row scale.
    float maximum = 0.0f;
#pragma unroll
    for (int pack = 0; pack < kRowPacks; ++pack) {
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            partial[pack][i] = bf16_float(bf16_bits(partial[pack][i]));
            maximum = fmaxf(maximum, fabsf(partial[pack][i]));
        }
    }
    for (int offset = kWave / 2; offset > 0; offset /= 2) {
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, kWave));
    }
    __shared__ float wave_max[kRowWaves];
    if (lane == 0) {
        wave_max[wave] = maximum;
    }
    __syncthreads();
    maximum = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
    const float scale = fmaxf(maximum / 127.0f, 1.0e-20f);
    const float inverse_scale = 1.0f / scale;

    auto* bytes = reinterpret_cast<uint8_t*>(peers[origin]);
    auto* scales = reinterpret_cast<float*>(bytes + static_cast<int64_t>(kRanks) * cap * Hidden);
    const int64_t destination = static_cast<int64_t>(rank) * cap + token;
#pragma unroll
    for (int pack = 0; pack < kRowPacks; ++pack) {
        uint32_t packed = 0;
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const float value = partial[pack][i];
            const float absolute = fabsf(value);
            float shifted = fmaf(absolute, inverse_scale, 0.5f);
            // Recheck half-way cases against the division-based rounding rule.
            if (fabsf(shifted - nearbyintf(shifted)) <= 0x1p-14f) {
                shifted = absolute / scale + 0.5f;
            }
            const int magnitude = static_cast<int>(fminf(floorf(shifted), 127.0f));
            const auto quantized = static_cast<uint8_t>(value < 0 ? -magnitude : magnitude);
            packed |= static_cast<uint32_t>(quantized) << (i * 8);
        }
        const int h = (tid + pack * kRowThreads) * kItems;
        *reinterpret_cast<uint32_t*>(bytes + destination * Hidden + h) = packed;
    }
    if (tid == 0) {
        scales[destination] = scale;
    }
}

template <bool aligned>
__global__ void moe_int8_combine_send_per_token_kernel(const int64_t* peers, const int32_t* inverse,
                                                       const float* weights, const uint16_t* down,
                                                       int cap, int rank, int topk) {
    const int origin = (blockIdx.x + rank) & (kRanks - 1);
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int64_t entry = (static_cast<int64_t>(origin) * cap + token) * topk;
    const int local_row = lane < topk ? inverse[entry + lane] : -1;
    // All waves read the same route slots before any wave can enter the block reduction.
    if (__ballot(local_row >= 0) == 0) {
        return;
    }
    const float local_weight = local_row >= 0 ? weights[entry + lane] : 0.0f;
    send_quantized_row<aligned, kRowHidden>(peers, down, cap, rank, origin, token, local_row,
                                            local_weight, topk);
}

template <typename Shape>
__global__ void moe_int8_combine_publish_routes_kernel(Route* meta, const int64_t* ids,
                                                       const float* weights, int tokens,
                                                       int capacity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) meta[capacity * kTopK] = {tokens, 0.f};
    if (i < tokens * kTopK) {
        const int64_t id = ids[i];
        meta[i] = {id >= 0 && id < Shape::experts ? static_cast<int>(id) : -1, weights[i]};
    }
}

// Each physical expert has a source-ordered list of (offset, count) pairs.
// Only the matching origin's segment is searched. A zero weight is a valid route.
template <int Lanes, typename Shape>
__device__ __forceinline__ int find_row(const int32_t* source, const int64_t* ranges, int capacity,
                                        int rank, int origin, int token, int physical, int lane) {
    const unsigned expert = static_cast<unsigned>(physical) - rank * Shape::local_experts;
    if (expert >= Shape::local_experts) return -1;
    const uint64_t segment = ranges[expert * kRanks + origin];
    const uint32_t count = static_cast<uint32_t>(segment);
    const uint32_t begin = segment >> 32;
    const unsigned stride = kRanks * capacity;
    if (count > static_cast<unsigned>(capacity) || begin > stride - count) return -1;

    const int first = expert * stride + begin;
    for (int j = lane; j < static_cast<int>(count); j += Lanes) {
        if (source[first + j] == token) return first + j;
    }
    return -1;
}

template <bool aligned, bool parallel, typename Shape>
__global__ void moe_int8_combine_send_compact_kernel(const int64_t* metadata, const int64_t* peers,
                                                     const uint16_t* down, const int32_t* source,
                                                     const int64_t* ranges, int cap, int rank) {
    const int origin = (blockIdx.x + rank) & (kRanks - 1);
    const auto* routes = reinterpret_cast<const Route*>(metadata[origin]);
    const int rows = min(cap, routes[cap * kTopK].expert);
    const int tid = threadIdx.x, lane = tid % kWave;
    __shared__ int matched[kTopK];
    __shared__ float weights[kTopK];
    // A rank with no local tokens may still have expert rows for other ranks.
    for (int token = blockIdx.y; token < rows; token += gridDim.y) {
        if constexpr (parallel) {
            // Eight lanes search a segment, then share its row with all four waves.
            if (tid < kWave) {
                const int s = lane / 8, sub = lane % 8;
                const auto route = routes[token * kTopK + (s < kTopK ? s : 0)];
                int row = s < kTopK ? find_row<8, Shape>(source, ranges, cap, rank, origin, token,
                                                  route.expert, sub)
                                    : -1;
#pragma unroll
                for (int d = 4; d; d /= 2) row = max(row, __shfl_down(row, d, 8));
                if (!sub && s < kTopK) {
                    matched[s] = row;
                    weights[s] = route.weight;
                }
            }
        } else if (tid < kTopK) {
            const auto route = routes[token * kTopK + tid];
            matched[tid] = find_row<1, Shape>(source, ranges, cap, rank, origin, token, route.expert, 0);
            weights[tid] = route.weight;
        }
        __syncthreads();
        const int local_row = lane < kTopK ? matched[lane] : -1;
        const float local_weight = lane < kTopK ? weights[lane] : 0.0f;
        if (__ballot(local_row >= 0) != 0) {
            send_quantized_row<aligned, Shape::hidden>(peers, down, cap, rank, origin, token, local_row,
                                                 local_weight, kTopK);
        }
        if (token + gridDim.y < rows) __syncthreads();
    }
}

template <typename Id, bool aligned, bool fuse_epilogue, bool per_token>
__global__ void moe_int8_combine_receive_kernel(const uint8_t* bytes, const Id* ids,
                                                uint16_t* output, const uint16_t* shared,
                                                float routed_scaling_factor, int cap, int hidden,
                                                int experts_per_rank, int topk,
                                                int groups_per_cta) {
    const int token = blockIdx.x;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int tiles = hidden / kGroup;
    const int tile_begin = blockIdx.y * groups_per_cta;
    const int tile_end = min(tile_begin + groups_per_cta, tiles);
    const auto* scales =
        reinterpret_cast<const float*>(bytes + static_cast<int64_t>(kRanks) * cap * hidden);
    const int64_t entry = static_cast<int64_t>(token) * topk;
    unsigned mask = 0;
    if (lane == 0) {
        for (int slot = 0; slot < topk; ++slot) {
            const Id expert = ids[entry + slot];
            if (expert >= 0 && expert < static_cast<int64_t>(kRanks) * experts_per_rank) {
                const int rank = expert / experts_per_rank;
                mask |= 1u << rank;
            }
        }
    }
    mask = __shfl(mask, 0, kWave);

    float rank_scale = 0.0f;
    if constexpr (per_token) {
        if (lane < kRanks && (mask & (1u << lane))) {
            rank_scale = scales[static_cast<int64_t>(lane) * cap + token];
        }
    }

    for (int tile = tile_begin + wave; tile < tile_end; tile += blockDim.x / kWave) {
        const int h = tile * kGroup + lane * kItems;
        float result[kItems] = {};
#pragma unroll
        for (int rank = 0; rank < kRanks; ++rank) {
            if (mask & (1u << rank)) {
                const int64_t source = static_cast<int64_t>(rank) * cap + token;
                const uint32_t packed =
                    *reinterpret_cast<const uint32_t*>(bytes + source * hidden + h);
                float scale;
                if constexpr (per_token) {
                    scale = __shfl(rank_scale, rank, kWave);
                } else {
                    const float local_scale = lane == 0 ? scales[source * tiles + tile] : 0.0f;
                    scale = __shfl(local_scale, 0, kWave);
                }
#pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    const int8_t q = static_cast<int8_t>(packed >> (i * 8));
                    result[i] = fmaf(static_cast<float>(q), scale, result[i]);
                }
            }
        }
        const int64_t out = static_cast<int64_t>(token) * hidden + h;
        Bf16x4 stored{};
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            stored[i] = bf16_bits(result[i]);
        }
        if constexpr (fuse_epilogue) {
            // Preserve BF16 rounding at each boundary of the unfused epilogue.
            Bf16x4 shared_values{};
            if constexpr (aligned) {
                shared_values = *reinterpret_cast<const Bf16x4*>(shared + out);
            } else {
#pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    shared_values[i] = shared[out + i];
                }
            }
#pragma unroll
            for (int i = 0; i < kItems; ++i) {
                const uint16_t scaled = bf16_bits(bf16_float(stored[i]) * routed_scaling_factor);
                stored[i] = bf16_bits(bf16_float(scaled) + bf16_float(shared_values[i]));
            }
        }
        if constexpr (aligned) {
            *reinterpret_cast<Bf16x4*>(output + out) = stored;
        } else {
#pragma unroll
            for (int i = 0; i < kItems; ++i) {
                output[out + i] = stored[i];
            }
        }
    }
}

bool contiguous_on(const at::Tensor& tensor, c10::Device device, at::ScalarType dtype) {
    return tensor.device() == device && tensor.scalar_type() == dtype && tensor.is_contiguous();
}

bool aligned_bf16(const void* ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % alignof(Bf16x4) == 0;
}

const uint16_t* bf16_data(const at::Tensor& tensor) {
    return reinterpret_cast<const uint16_t*>(tensor.data_ptr<at::BFloat16>());
}

template <typename Id, bool aligned, bool per_token>
void launch_receive(const uint8_t* bytes, const at::Tensor& ids, uint16_t* output,
                    const uint16_t* shared, float factor, int cap, int hidden, int experts_per_rank,
                    int topk, int groups, dim3 grid, hipStream_t stream) {
    constexpr int threads = 4 * kWave;
    if (shared) {
        moe_int8_combine_receive_kernel<Id, aligned, true, per_token>
            <<<grid, threads, 0, stream>>>(bytes, ids.data_ptr<Id>(), output, shared, factor, cap,
                                           hidden, experts_per_rank, topk, groups);
    } else {
        moe_int8_combine_receive_kernel<Id, aligned, false, per_token>
            <<<grid, threads, 0, stream>>>(bytes, ids.data_ptr<Id>(), output, nullptr, factor, cap,
                                           hidden, experts_per_rank, topk, groups);
    }
}

}  // namespace

void moe_int8_combine_send(const at::Tensor& peers, const at::Tensor& inverse,
                           const at::Tensor& weights, const at::Tensor& down, int64_t cap,
                           int64_t hidden, int64_t rank, int64_t topk, int64_t groups_per_cta,
                           int64_t waves, bool per_token) {
    const auto device = peers.device();
    TORCH_CHECK(peers.is_cuda() && peers.is_contiguous() && peers.dim() == 1 &&
                    peers.scalar_type() == at::kLong && peers.numel() == kRanks &&
                    contiguous_on(inverse, device, at::kInt) &&
                    contiguous_on(weights, device, at::kFloat) &&
                    contiguous_on(down, device, at::kBFloat16) && down.dim() == 2 &&
                    down.size(1) == hidden,
                "Invalid INT8 combine send buffers");
    TORCH_CHECK(cap > 0 && cap <= 65535 && hidden > 0 && hidden % kGroup == 0 &&
                    (!per_token || hidden == kRowHidden) &&
                    hidden <= std::numeric_limits<int>::max() && rank >= 0 && rank < kRanks &&
                    topk > 0 && topk <= kWave && inverse.numel() >= kRanks * cap * topk &&
                    weights.numel() >= kRanks * cap * topk &&
                    (waves == 1 || waves == 2 || waves == 4 || waves == 8 || waves == 16) &&
                    groups_per_cta > 0 && groups_per_cta <= std::numeric_limits<int>::max(),
                "Invalid INT8 combine send layout or launch size");
    const auto groups = per_token ? 1 : (hidden / kGroup - 1) / groups_per_cta + 1;
    TORCH_CHECK(groups <= 65535, "INT8 combine send grid exceeds HIP limits");
    const dim3 grid(kRanks, cap, groups);
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream(peers.get_device());
    const auto* values = bf16_data(down);
    if (per_token) {
        if (aligned_bf16(values)) {
            moe_int8_combine_send_per_token_kernel<true><<<grid, kRowThreads, 0, stream.stream()>>>(
                peers.data_ptr<int64_t>(), inverse.data_ptr<int32_t>(), weights.data_ptr<float>(),
                values, cap, rank, topk);
        } else {
            moe_int8_combine_send_per_token_kernel<false>
                <<<grid, kRowThreads, 0, stream.stream()>>>(
                    peers.data_ptr<int64_t>(), inverse.data_ptr<int32_t>(),
                    weights.data_ptr<float>(), values, cap, rank, topk);
        }
    } else if (aligned_bf16(values)) {
        moe_int8_combine_send_groupwise_kernel<true><<<grid, waves * kWave, 0, stream.stream()>>>(
            peers.data_ptr<int64_t>(), inverse.data_ptr<int32_t>(), weights.data_ptr<float>(),
            values, cap, hidden, rank, topk, groups_per_cta);
    } else {
        moe_int8_combine_send_groupwise_kernel<false><<<grid, waves * kWave, 0, stream.stream()>>>(
            peers.data_ptr<int64_t>(), inverse.data_ptr<int32_t>(), weights.data_ptr<float>(),
            values, cap, hidden, rank, topk, groups_per_cta);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_int8_combine_receive(int64_t local_address, const at::Tensor& ids,
                              const at::Tensor& output,
                              const std::optional<at::Tensor>& shared_output,
                              double routed_scaling_factor, int64_t cap, int64_t experts_per_rank,
                              int64_t topk, int64_t receive_block, bool per_token) {
    const auto device = output.device();
    TORCH_CHECK(output.is_cuda() && contiguous_on(output, device, at::kBFloat16) &&
                    output.dim() == 2 && ids.device() == device && ids.is_contiguous() &&
                    (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) &&
                    (!shared_output || (contiguous_on(*shared_output, device, at::kBFloat16) &&
                                        shared_output->sizes() == output.sizes())),
                "Invalid INT8 combine receive buffers");
    const auto tokens = output.size(0);
    const auto hidden = output.size(1);
    // Compact EP8 sends one scale per row. The generic sender
    // retains its original per-token width and its groupwise fallback.
    TORCH_CHECK(local_address > 0 && local_address % 4 == 0 && cap > 0 && cap <= 65535 &&
                    tokens <= cap && hidden > 0 && hidden % kGroup == 0 &&
                    (!per_token || hidden == kRowHidden || hidden == moe_ipc::Exchange4096::hidden) &&
                    hidden <= std::numeric_limits<int>::max() && experts_per_rank > 0 &&
                    experts_per_rank <= std::numeric_limits<int>::max() && topk > 0 &&
                    topk <= kWave && ids.numel() >= tokens * topk && receive_block > 0 &&
                    receive_block <= std::numeric_limits<int>::max(),
                "Invalid INT8 combine receive layout or launch size");
    if (tokens == 0) {
        return;
    }
    const int groups = (receive_block - 1) / kGroup + 1;
    const auto tiles = (hidden / kGroup - 1) / groups + 1;
    TORCH_CHECK(tiles <= 65535, "INT8 combine receive grid exceeds HIP limits");
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream(output.get_device());
    const auto* bytes = reinterpret_cast<const uint8_t*>(local_address);
    auto* target = reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>());
    const auto* shared = shared_output ? bf16_data(*shared_output) : nullptr;
    const bool aligned = aligned_bf16(target) && aligned_bf16(shared);
    const dim3 grid(tokens, tiles);
    auto launch = [&](auto id, auto is_aligned) {
        auto launch_layout = [&](auto layout) {
            launch_receive<decltype(id), decltype(is_aligned)::value, decltype(layout)::value>(
                bytes, ids, target, shared, static_cast<float>(routed_scaling_factor), cap, hidden,
                experts_per_rank, topk, groups, grid, stream.stream());
        };
        if (per_token) {
            launch_layout(std::true_type{});
        } else {
            launch_layout(std::false_type{});
        }
    };
    if (ids.scalar_type() == at::kInt) {
        if (aligned) {
            launch(int32_t{}, std::true_type{});
        } else {
            launch(int32_t{}, std::false_type{});
        }
    } else if (aligned) {
        launch(int64_t{}, std::true_type{});
    } else {
        launch(int64_t{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename Shape>
static void moe_int8_combine_compact_impl(const at::Tensor& peer_meta, const at::Tensor& peer_data,
                                          const at::Tensor& peer_epoch, int64_t meta, int64_t data,
                                          int64_t epoch, const at::Tensor& down, const at::Tensor& src,
                                          const at::Tensor& ranges, const at::Tensor& ids,
                                          const at::Tensor& weights, const at::Tensor& out, int64_t rank,
                                          int64_t capacity, int64_t meta_bytes, int64_t data_bytes,
                                          int64_t epoch_bytes, bool published) {
    using namespace moe_ipc;
    TORCH_CHECK(rank >= 0 && rank < kRanks && capacity > 0 && capacity <= kCapacity &&
                    down.is_cuda() && ids.dim() == 2 && ids.size(0) <= capacity,
                "Invalid EP8 compact combine rank, device, token count or capacity");
    const auto device = down.device();
    const auto tokens = ids.size(0);
    check_tensor(peer_meta, device, at::kLong, {kRanks}, "peer_meta");
    check_tensor(peer_data, device, at::kLong, {kRanks}, "peer_data");
    check_tensor(peer_epoch, device, at::kLong, {kRanks}, "peer_epoch");
    check_tensor(down, device, at::kBFloat16, {Shape::experts * capacity, Shape::hidden}, "down");
    check_tensor(src, device, at::kInt, {Shape::local_experts, kRanks * capacity}, "src");
    check_tensor(ranges, device, at::kLong, {Shape::local_experts, kRanks}, "ranges");
    check_tensor(ids, device, at::kLong, {tokens, kTopK}, "ids");
    check_tensor(weights, device, at::kFloat, {tokens, kTopK}, "weights");
    check_tensor(out, device, at::kBFloat16, {tokens, Shape::hidden}, "out");
    const auto required = kRanks * capacity * (Shape::hidden + static_cast<int64_t>(sizeof(float)));
    check_disjoint({peer_meta, peer_data, peer_epoch, down, src, ranges, ids, weights, out,
                    Region::metadata(meta, meta_bytes, capacity),
                    Region(data, data_bytes, required, alignof(uint32_t)),
                    Region(epoch, epoch_bytes, 128, alignof(uint32_t))});

    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream(down.get_device()).stream();
    // When paired, dispatch's system-scope barrier published the same immutable
    // routes and ordered the preceding receive before reuse of the INT8 buffer.
    if (!published) {
        const auto blocks = tokens ? (tokens * kTopK + 127) / 128 : 1;
        moe_int8_combine_publish_routes_kernel<Shape><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<Route*>(meta), ids.data_ptr<int64_t>(), weights.data_ptr<float>(),
            tokens, capacity);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        ipc_barrier(peer_epoch, epoch, rank);
    }

    const auto* values = bf16_data(down);
    const auto* metadata = peer_meta.data_ptr<int64_t>();
    const auto* peers = peer_data.data_ptr<int64_t>();
    const auto* source = src.data_ptr<int32_t>();
    const auto* layout = ranges.data_ptr<int64_t>();
    const dim3 grid(kRanks, tokens ? tokens : 1);
    if (!aligned_bf16(values)) {
        moe_int8_combine_send_compact_kernel<false, false, Shape><<<grid, kRowThreads, 0, stream>>>(
            metadata, peers, values, source, layout, capacity, rank);
    } else if (tokens >= 13 && tokens != 70) {
        moe_int8_combine_send_compact_kernel<true, true, Shape><<<grid, kRowThreads, 0, stream>>>(
            metadata, peers, values, source, layout, capacity, rank);
    } else {
        moe_int8_combine_send_compact_kernel<true, false, Shape><<<grid, kRowThreads, 0, stream>>>(
            metadata, peers, values, source, layout, capacity, rank);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // Never elide this barrier. All peers must finish reading route metadata
    // and writing their rank partials before any rank consumes its contributions.
    ipc_barrier(peer_epoch, epoch, rank);
    moe_int8_combine_receive(data, ids, out, std::nullopt, 1.0, capacity, Shape::local_experts, kTopK,
                             1024, true);
}

void moe_int8_combine_compact(const at::Tensor& peer_meta, const at::Tensor& peer_data,
                              const at::Tensor& peer_epoch, int64_t meta, int64_t data,
                              int64_t epoch, const at::Tensor& down, const at::Tensor& src,
                              const at::Tensor& ranges, const at::Tensor& ids,
                              const at::Tensor& weights, const at::Tensor& out, int64_t rank,
                              int64_t capacity, int64_t meta_bytes, int64_t data_bytes,
                              int64_t epoch_bytes, bool published) {
    TORCH_CHECK(down.dim() == 2, "Expected a matrix of expert exchange rows");
    moe_ipc::with_exchange_shape(down.size(1), [&](auto shape) {
        moe_int8_combine_compact_impl<decltype(shape)>(
            peer_meta, peer_data, peer_epoch, meta, data, epoch, down, src, ranges, ids,
            weights, out, rank, capacity, meta_bytes, data_bytes, epoch_bytes, published);
    });
}

}  // namespace lightop::communication
