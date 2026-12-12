// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "communication.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

namespace lightop::communication {
namespace {

__global__ void ipc_barrier_kernel(const uintptr_t* peers, uint32_t* local, int rank, int ranks) {
    const int peer = threadIdx.x;
    const uint32_t epoch = local[ranks] + 1;
    __syncthreads();
    if (peer < ranks) {
        auto* remote = reinterpret_cast<uint32_t*>(peers[peer]);
        __hip_atomic_store(remote + rank, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        uint32_t observed;
        do {
            observed = __hip_atomic_load(local + peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        } while (static_cast<int32_t>(observed - epoch) < 0);
    }
    __syncthreads();
    if (peer == 0) {
        local[ranks] = epoch;
    }
}

}  // namespace

void ipc_barrier(const at::Tensor& peers, int64_t local_address, int64_t rank) {
    const auto ranks = peers.numel();
    TORCH_CHECK(peers.is_cuda() && peers.scalar_type() == at::kLong && peers.dim() == 1 &&
                    peers.is_contiguous(),
                "peer addresses must be a contiguous device int64 vector");
    TORCH_CHECK((ranks == 2 || ranks == 4 || ranks == 8) && rank >= 0 && rank < ranks &&
                    local_address != 0 && local_address % alignof(uint32_t) == 0,
                "invalid Prefill IPC barrier rank or local address");
    const c10::cuda::CUDAGuard guard(peers.device());
    auto stream = at::cuda::getCurrentCUDAStream(peers.get_device());
    hipLaunchKernelGGL(ipc_barrier_kernel, dim3(1), dim3(64), 0, stream.stream(),
                       reinterpret_cast<const uintptr_t*>(peers.data_ptr<int64_t>()),
                       reinterpret_cast<uint32_t*>(local_address), static_cast<int>(rank),
                       static_cast<int>(ranks));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace lightop::communication
