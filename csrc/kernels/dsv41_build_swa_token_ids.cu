// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/all.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace lightop::dsv41 {
namespace {
constexpr int kThreads = 256;

__global__ void build_swa_token_ids_kernel(
    const int32_t* seq, const int32_t* extend, const int32_t* req,
    const int32_t* table, const int64_t* full_to_swa,
    int32_t* ids, int32_t* first, int32_t* lens, int32_t* offsets,
    int64_t batch, int64_t window, int64_t seq_stride, int64_t extend_stride,
    int64_t req_stride, int64_t table_row_stride, int64_t table_col_stride,
    int64_t mapping_stride) {
    const int r = blockIdx.x;
    __shared__ int start, length, offset;
    if (threadIdx.x == 0) {
        int prefix = 0;
        for (int i = 0; i < r; ++i) {
            const int s = seq[i * seq_stride];
            const int64_t n = static_cast<int64_t>(extend[i * extend_stride]) + window - 1;
            prefix += s < n ? s : static_cast<int>(n);
        }
        offset = prefix;
        if (batch) {
            const int s = seq[r * seq_stride];
            const int64_t n = static_cast<int64_t>(extend[r * extend_stride]) + window - 1;
            length = s < n ? s : static_cast<int>(n);
            start = s - length;
            if (blockIdx.y == 0) {
                first[r] = start;
                lens[r] = length;
                offsets[r] = prefix;
                if (r + 1 == batch) offsets[batch] = prefix + length;
            }
        } else {
            length = 0;
            start = 0;
            offsets[0] = 0;
        }
    }
    __syncthreads();
    if (!length) return;
    const int64_t row = static_cast<int64_t>(req[r * req_stride]) * table_row_stride;
    for (int64_t i = static_cast<int64_t>(blockIdx.y) * kThreads + threadIdx.x;
         i < length; i += static_cast<int64_t>(gridDim.y) * kThreads) {
        const int64_t full_id = table[row + (start + i) * table_col_stride];
        ids[offset + i] = static_cast<int32_t>(full_to_swa[full_id * mapping_stride]);
    }
}
}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
build_swa_token_ids(const torch::Tensor& seq, const torch::Tensor& extend,
                    const torch::Tensor& req, const torch::Tensor& table,
                    const torch::Tensor& full_to_swa, int64_t window, int64_t total) {
    TORCH_CHECK(seq.is_cuda() && seq.dim() == 1 && seq.scalar_type() == torch::kInt32,
                "build_swa_token_ids: seq must be a device int32 vector");
    const int64_t batch = seq.numel();
    for (const auto& input : {extend, req}) {
        TORCH_CHECK(input.device() == seq.device() && input.dim() == 1 &&
                    input.scalar_type() == torch::kInt32 && input.numel() == batch,
                    "build_swa_token_ids: request metadata must match seq");
    }
    TORCH_CHECK(table.device() == seq.device() && table.dim() == 2 &&
                table.scalar_type() == torch::kInt32,
                "build_swa_token_ids: table must be a device int32 matrix");
    TORCH_CHECK(full_to_swa.device() == seq.device() && full_to_swa.dim() == 1 &&
                full_to_swa.scalar_type() == torch::kInt64,
                "build_swa_token_ids: mapping must be a device int64 vector");
    TORCH_CHECK(window > 0 && total >= 0 && total <= INT32_MAX && batch <= INT32_MAX,
                "build_swa_token_ids: invalid window or output size");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(seq.device());
    auto ids = torch::empty({total}, seq.options());
    auto first = torch::empty({batch}, seq.options());
    auto lens = torch::empty({batch}, seq.options());
    auto offsets = torch::empty({batch + 1}, seq.options());
    // Each CTA computes its own prefix: no cross-CTA publication race.
    const int workers = std::max<int64_t>(1, std::min<int64_t>(128,
        (total + std::max<int64_t>(1, batch) * kThreads - 1) /
        (std::max<int64_t>(1, batch) * kThreads)));
    build_swa_token_ids_kernel<<<dim3(std::max<int64_t>(1, batch), workers), kThreads,
        0, at::hip::getCurrentHIPStream()>>>(seq.data_ptr<int32_t>(),
        extend.data_ptr<int32_t>(), req.data_ptr<int32_t>(), table.data_ptr<int32_t>(),
        full_to_swa.data_ptr<int64_t>(), ids.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
        lens.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), batch, window,
        seq.stride(0), extend.stride(0), req.stride(0), table.stride(0), table.stride(1),
        full_to_swa.stride(0));
    TORCH_CHECK(hipGetLastError() == hipSuccess, "build_swa_token_ids: kernel launch failed");
    return {ids, first, lens, offsets};
}
}  // namespace lightop::dsv41


#include <cassert>

namespace lightop::dsv41 {
namespace {
template <typename req_t, typename prefix_t>
__global__ void fill_swa_ring_mapping_kernel(
    int64_t* mapping, const req_t* requests, const prefix_t* prefixes,
    const int32_t* table, const int64_t* positions, const void* locations,
    int64_t batch, int64_t window, int64_t ring, int64_t block,
    int64_t mapping_size, int64_t request_rows, int64_t table_cols,
    int64_t req_stride, int64_t prefix_stride, int64_t table_row_stride,
    int64_t table_col_stride, int64_t position_stride, int64_t location_stride,
    bool location_i64) {
    for (int64_t r = 0; r < batch; ++r) {
        const int64_t req = requests[r * req_stride];
        const int64_t prefix = prefixes[r * prefix_stride];
        assert(req >= 0 && req < request_rows);
        assert(prefix >= 0 && prefix + block <= table_cols);
        for (int64_t i = threadIdx.x; i < block; i += blockDim.x) {
            const int64_t index = r * block + i;
            const int64_t pos = positions ? positions[index * position_stride] : prefix + i;
            int64_t full = locations
                ? (location_i64 ? static_cast<const int64_t*>(locations)[index * location_stride]
                                : static_cast<const int32_t*>(locations)[index * location_stride])
                : table[req * table_row_stride + pos * table_col_stride];
            assert(pos >= 0);
            if (full < 0) full += mapping_size;
            assert(full >= 0 && full < mapping_size);
            mapping[full] = req * ring + pos % ring;
        }
        __syncthreads();
    }
    for (int64_t r = 0; r < batch; ++r) {
        const int64_t req = requests[r * req_stride];
        const int64_t prefix = prefixes[r * prefix_stride];
        const int64_t start = prefix > window ? prefix - window : 0;
        for (int64_t pos = start + threadIdx.x; pos < prefix; pos += blockDim.x) {
            int64_t full = table[req * table_row_stride + pos * table_col_stride];
            if (full < 0) full += mapping_size;
            assert(full >= 0 && full < mapping_size);
            mapping[full] = req * ring + pos % ring;
        }
        __syncthreads();
    }
}
}

void fill_swa_ring_mapping(
    torch::Tensor mapping, const torch::Tensor& requests,
    const torch::Tensor& prefixes, const torch::Tensor& table,
    const c10::optional<torch::Tensor>& positions,
    const c10::optional<torch::Tensor>& locations,
    int64_t window, int64_t ring, int64_t block) {
    TORCH_CHECK(mapping.is_cuda() && mapping.dim() == 1 && mapping.is_contiguous() &&
        mapping.scalar_type() == torch::kInt64, "fill_swa_ring_mapping: invalid mapping");
    for (const auto& tensor : {requests, prefixes}) {
        TORCH_CHECK(tensor.device() == mapping.device() && tensor.dim() == 1 &&
            (tensor.scalar_type() == torch::kInt32 || tensor.scalar_type() == torch::kInt64),
            "fill_swa_ring_mapping: invalid request metadata");
    }
    TORCH_CHECK(prefixes.numel() >= requests.numel() && table.device() == mapping.device() &&
        table.dim() == 2 && table.scalar_type() == torch::kInt32 &&
        window > 0 && ring > 0 && block > 0 && requests.numel() <= 32,
        "fill_swa_ring_mapping: unsupported geometry");
    TORCH_CHECK(positions.has_value() == locations.has_value(),
        "fill_swa_ring_mapping: positions and locations must be provided together");
    if (positions.has_value()) {
        TORCH_CHECK(positions->device() == mapping.device() && positions->dim() == 1 &&
            positions->scalar_type() == torch::kInt64 &&
            positions->numel() == requests.numel() * block &&
            locations->device() == mapping.device() && locations->dim() == 1 &&
            locations->numel() == positions->numel() &&
            (locations->scalar_type() == torch::kInt32 || locations->scalar_type() == torch::kInt64),
            "fill_swa_ring_mapping: invalid explicit block");
    }
    if (!requests.numel()) return;
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(mapping.device());
    const int64_t* pos = positions.has_value() ? positions->data_ptr<int64_t>() : nullptr;
    const void* loc = locations.has_value() ? locations->data_ptr() : nullptr;
    AT_DISPATCH_INDEX_TYPES(requests.scalar_type(), "fill_swa_ring_mapping_requests", [&] {
        using req_t = index_t;
        AT_DISPATCH_INDEX_TYPES(prefixes.scalar_type(), "fill_swa_ring_mapping_prefixes", [&] {
            fill_swa_ring_mapping_kernel<req_t, index_t><<<1, 256, 0,
                at::hip::getCurrentHIPStream()>>>(mapping.data_ptr<int64_t>(),
                requests.data_ptr<req_t>(), prefixes.data_ptr<index_t>(),
                table.data_ptr<int32_t>(), pos, loc, requests.numel(), window, ring, block,
                mapping.numel(), table.size(0), table.size(1), requests.stride(0),
                prefixes.stride(0), table.stride(0), table.stride(1),
                positions.has_value() ? positions->stride(0) : 0,
                locations.has_value() ? locations->stride(0) : 0,
                locations.has_value() && locations->scalar_type() == torch::kInt64);
        });
    });
    TORCH_CHECK(hipGetLastError() == hipSuccess, "fill_swa_ring_mapping: kernel launch failed");
}
}

namespace lightop::dsv41 {
namespace {
template <typename Index>
__global__ void swa_ring_slots_kernel(const Index* requests, const Index* positions,
                                      Index* output, int64_t count, int64_t request_stride,
                                      int64_t position_stride, uint64_t window) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        // A power-of-two window gives the same nonnegative remainder for idle (-1) positions.
        const uint64_t request = static_cast<uint64_t>(requests[i * request_stride]);
        const uint64_t pos = static_cast<uint64_t>(positions[i * position_stride]);
        output[i] = static_cast<Index>(request * window + (pos & (window - 1)));
    }
}
} // namespace

torch::Tensor swa_ring_slots(const torch::Tensor& requests, const torch::Tensor& positions,
                             int64_t window) {
    TORCH_CHECK(requests.is_cuda() && requests.device() == positions.device() &&
                requests.dim() == 1 && requests.sizes() == positions.sizes() &&
                requests.scalar_type() == positions.scalar_type() &&
                (requests.scalar_type() == torch::kInt32 || requests.scalar_type() == torch::kInt64),
                "swa_ring_slots expects matching 1-D int32 or int64 request and position vectors");
    TORCH_CHECK(window > 0 && (window & (window - 1)) == 0,
                "swa_ring_slots expects a positive power-of-two window");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(requests.device());
    auto output = torch::empty(requests.sizes(), requests.options());
    const int64_t count = requests.numel();
    if (count == 0) return output;
    constexpr int threads = 128;
    AT_DISPATCH_INDEX_TYPES(requests.scalar_type(), "swa_ring_slots", [&] {
        swa_ring_slots_kernel<<<(count + threads - 1) / threads, threads, 0, at::hip::getCurrentHIPStream()>>>(
            requests.data_ptr<index_t>(), positions.data_ptr<index_t>(), output.data_ptr<index_t>(),
            count, requests.stride(0), positions.stride(0), window);
    });
    TORCH_CHECK(hipGetLastError() == hipSuccess, "swa_ring_slots launch failed");
    return output;
}
} // namespace lightop::dsv41
