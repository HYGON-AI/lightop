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

__global__ void cp_sparse_query_metadata_bs2(
    const int* starts, const int* lengths, const int* pos, int* physical,
    int* real, int* sanitized, int rows, int cp_size, int rank) {
    __shared__ int local[2];
    int lane = threadIdx.x;
    if (lane < 2) {
        int64_t start = starts[lane];
        int64_t end = start + lengths[lane];
        int64_t shift = cp_size - 1 - rank;
        local[lane] = (end + shift) / cp_size - (start + shift) / cp_size;
    }
    __syncthreads();
    if (blockIdx.x == 0 && lane < 2) {
        real[lane] = local[lane];
        physical[lane] = lane == 0 ? local[0] : rows - local[0];
    }
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + lane;
    if (row < rows) sanitized[row] = row < local[0] + local[1] ? pos[row] : -1;
}

template <typename Page>
__global__ void pack_compact_pages_bs2(
    const Page* table, const int* seq, const int* swa, int* ids, int* bases,
    int* swa_bases, int64_t row_stride, int64_t col_stride, int64_t cols,
    int total, int ratio, unsigned page_shift) {
    const int request = blockIdx.y;
    const int first = max(1, seq[0] / ratio);
    const int base = request == 0 ? 0 : first;
    const int len = request == 0 ? first : max(1, seq[1] / ratio);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        bases[request] = base;
        swa_bases[request] = static_cast<int>(static_cast<int64_t>(total) + swa[request]);
    }
    const int64_t page_size = int64_t{1} << page_shift;
    for (int64_t token = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         token < len && token + base < total;
         token += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t col = token >> page_shift;
        const int64_t page = col < cols ? table[request * row_stride + col * col_stride] : -1;
        ids[base + token] = page < 0 ? 0 : static_cast<int>(page * page_size + (token & (page_size - 1)));
    }
}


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

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cp_sparse_query_bs2(
    const torch::Tensor& starts, const torch::Tensor& lengths, const torch::Tensor& pos,
    int64_t cp_size, int64_t rank) {
    TORCH_CHECK(pos.is_cuda() && pos.dim() == 1 && pos.is_contiguous() &&
                pos.scalar_type() == torch::kInt32 && pos.numel() > 0 && pos.numel() <= INT32_MAX);
    for (const auto& t : {starts, lengths})
        TORCH_CHECK(t.device() == pos.device() && t.dim() == 1 && t.numel() == 2 &&
                    t.scalar_type() == torch::kInt32 && t.is_contiguous());
    TORCH_CHECK(cp_size > 1 && cp_size <= INT32_MAX && rank >= 0 && rank < cp_size);
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(pos.device());
    auto real = torch::empty_like(lengths), physical = torch::empty_like(lengths);
    auto sanitized = torch::empty_like(pos);
    cp_sparse_query_metadata_bs2<<<(pos.numel() + 255) / 256, 256, 0, at::hip::getCurrentHIPStream()>>>(
        starts.data_ptr<int>(), lengths.data_ptr<int>(), pos.data_ptr<int>(),
        physical.data_ptr<int>(), real.data_ptr<int>(), sanitized.data_ptr<int>(),
        pos.numel(), cp_size, rank);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "cp_sparse_query_metadata_bs2 launch failed");
    return {physical, real, sanitized};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compact_sparse_pages_bs2(
    const torch::Tensor& table, const torch::Tensor& seq, const torch::Tensor& swa,
    int64_t total, int64_t ratio, int64_t page_size) {
    TORCH_CHECK(table.is_cuda() && table.dim() == 2 && table.size(0) == 2 &&
                (table.scalar_type() == torch::kInt32 || table.scalar_type() == torch::kInt64));
    TORCH_CHECK(seq.device() == table.device() && seq.dim() == 1 && seq.numel() == 2 &&
                seq.scalar_type() == torch::kInt32 && seq.is_contiguous());
    TORCH_CHECK(swa.device() == table.device() && swa.dim() == 1 && swa.numel() >= 2 &&
                swa.scalar_type() == torch::kInt32 && swa.is_contiguous());
    TORCH_CHECK(total >= 2 && total <= INT32_MAX && (ratio == 1 || ratio == 2) &&
                page_size > 0 && page_size <= INT32_MAX && !(page_size & (page_size - 1)));
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(table.device());
    auto ids = torch::empty({total}, seq.options());
    auto bases = torch::empty_like(seq), swa_bases = torch::empty_like(seq);
    const dim3 grid(std::min<int64_t>((total + 255) / 256, 1024), 2);
    auto launch = [&](auto* pages) {
        pack_compact_pages_bs2<<<grid, 256, 0, at::hip::getCurrentHIPStream()>>>(
            pages, seq.data_ptr<int>(), swa.data_ptr<int>(), ids.data_ptr<int>(),
            bases.data_ptr<int>(), swa_bases.data_ptr<int>(), table.stride(0), table.stride(1),
            table.size(1), total, ratio, __builtin_ctz(static_cast<unsigned>(page_size)));
    };
    if (table.scalar_type() == torch::kInt32) launch(table.data_ptr<int>());
    else launch(table.data_ptr<int64_t>());
    TORCH_CHECK(hipGetLastError() == hipSuccess, "pack_compact_pages_bs2 launch failed");
    return {ids, bases, swa_bases};
}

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
