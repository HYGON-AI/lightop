// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "communication.h"

#include <hip/hip_runtime.h>
#include <stdexcept>
#include <type_traits>

#ifdef LIGHTOP_TP_AITER_FABRIC
#define AITER_ENABLE_SUPERNODE_AR
#ifndef USE_ROCM
#define USE_ROCM 1
#endif
#ifndef DTK_ENV
#define DTK_ENV 1
#endif
// DTK 26.10 hipcc uses the four-argument builtin. The installed AITER
// opus header uses aicc's two-argument spelling, including in unused helpers.
#pragma push_macro("__builtin_hcu_cvt_pk_f32_fp8")
#define __builtin_hcu_cvt_pk_f32_fp8(x, high)                                                     \
    __builtin_hcu_cvt_pk_f32_fp8((unsigned(x) >> (16 * (high))), 0, 0, 0)
#include <custom_all_reduce.cuh>
#pragma pop_macro("__builtin_hcu_cvt_pk_f32_fp8")
#endif
#pragma clang fp contract(off)

namespace lightop::communication::tp {

static __device__ __forceinline__ float from_bf16(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}

// Round to nearest even and canonicalize NaNs for all TP norm kernels.
static __device__ __forceinline__ uint16_t to_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    return isnan(x) ? uint16_t(0x7fc0)
                    : uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

// IpcPeerBuffer owns 16 MiB of payload followed by 4 KiB of zeroed flags.
// All TP ranks issue the same sequence on one stream. Each CTA exchanges
// only its own rows, so it needs a separate, monotonically advancing epoch.
enum class Phase { Start, Publish, Finish };

template <int N, Phase>
__device__ __forceinline__ void sync_peers(const uintptr_t* peers, int rank) {
    constexpr int payload = 16 << 20;
    const int lane = threadIdx.x;
    const int index = blockIdx.x * 9;
    auto* local = reinterpret_cast<uint32_t*>(peers[rank] + payload) + index;
    __threadfence_system();
    __syncthreads();
    if (lane < N) {
        const uint32_t epoch = local[8] + 1;
        auto* remote = reinterpret_cast<uint32_t*>(peers[lane] + payload) + index;
        __hip_atomic_store(remote + rank, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        uint32_t seen;
        do {
            seen = __hip_atomic_load(local + lane, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        } while (static_cast<int32_t>(seen - epoch) < 0);
    }
    __syncthreads();
    if (lane == 0) local[8] += 1;
    __syncthreads();
}

#ifdef LIGHTOP_TP_AITER_FABRIC
struct FabricPeers {
    const aiter::RankData* data;
    aiter::RankSignals signals;
    aiter::Signal* self;

    __device__ __forceinline__ uintptr_t operator[](int i) const {
        return reinterpret_cast<uintptr_t>(data->ptrs[i]);
    }
};

template <int N, Phase phase>
__device__ __forceinline__ void sync_peers(const FabricPeers& peers, int rank) {
    if constexpr (phase == Phase::Start)
        aiter::start_sync<N>(peers.signals, peers.self, rank);
    else
        aiter::end_sync<N, phase == Phase::Finish>(peers.signals, peers.self, rank);
}
#endif

template <class Launch>
inline void dispatch_peers(PeerGroup group, int rank, Launch launch) {
    if (group.ipc) {
        launch(group.ipc);
        return;
    }
#ifdef LIGHTOP_TP_AITER_FABRIC
    auto* ar = reinterpret_cast<aiter::CustomAllreduce*>(group.handle);
    if (!ar || ar->rank_ != rank || ar->world_size_ != group.world ||
        ar->transport_ != aiter::ARTransport::Fabric || !ar->self_sg_ ||
        ar->sg_.signals[rank] != ar->self_sg_)
        throw std::invalid_argument("Invalid TP Fabric group");
    auto it = ar->input_buffer.find(reinterpret_cast<void*>(group.input));
    if (it == ar->input_buffer.end() || !it->second)
        throw std::invalid_argument("TP Fabric input has not been registered");
    launch(FabricPeers{it->second, ar->sg_, ar->self_sg_});
#else
    throw std::invalid_argument("LightOp was built without TP Fabric");
#endif
}
}  // namespace lightop::communication::tp
