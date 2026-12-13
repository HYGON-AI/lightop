// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "decode_overlap_history.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>

namespace lightop {
namespace {

struct Index {
    void* data;
    bool wide;
    explicit Index(const at::Tensor& t) : data(t.data_ptr()), wide(t.scalar_type() == at::kLong) {}
    __device__ int64_t get(int64_t i) const {
        return wide ? static_cast<int64_t*>(data)[i] : static_cast<int*>(data)[i];
    }
    __device__ void set(int64_t i, int64_t v) const {
        if (wide) static_cast<int64_t*>(data)[i] = v;
        else static_cast<int*>(data)[i] = static_cast<int>(v);
    }
};

__device__ int clamp_last(int64_t last, int rows) {
    return last < 0 ? 0 : last >= rows ? rows - 1 : static_cast<int>(last);
}

struct Overlap {
    const float *projected, *gates;
    Index pos, slots, req, prefix, last, table;
    const bool *valid, *writes;
    float *state_v, *state_g, *page_v, *page_g, *out_v, *out_g;
    bool* mask;
    int64_t nreq, npages, table_rows, table_cols, table_stride, padding;
    int rows, ends, width;
};

__device__ void gather(const Overlap& x, int row, int pair, int col, float& value, float& gate) {
    int64_t logical = x.pos.get(row) + pair - 1, first = x.prefix.get(row);
    bool live = x.valid[row] && logical >= 0;
    if (col == 0) x.mask[row * 2 + pair] = live;
    const float *v = nullptr, *g = nullptr;
    int64_t source = 0;
    if (live && logical >= first) {
        source = row + pair == 0 ? 0 : row + pair - 1;
        v = x.projected; g = x.gates;
    } else if (live && first != 0 && logical < first) {
        if (first > 0 && first % 256 == 0) {
            int64_t request = x.req.get(row);
            int64_t slot = request >= 0 && request < x.table_rows && first <= x.table_cols
                         ? x.table.get(request * x.table_stride + first - 1) : 0;
            source = slot >> 8;
            if (source < 0) source += x.npages;
            if (source >= 0 && source < x.npages) { v = x.page_v; g = x.page_g; }
        } else {
            int group = 0;
            for (int j = 0; j < x.ends; ++j)
                group += clamp_last(x.last.get(j), x.rows) < row;
            int end = clamp_last(x.last.get(group < x.ends ? group : x.ends - 1), x.rows);
            source = x.valid[end] ? x.req.get(end) : x.padding;
            if (source >= 0 && source < x.nreq) { v = x.state_v; g = x.state_g; }
        }
    }
    int dest = (row * 2 + pair) * x.width + col;
    value = v ? v[source * x.width + col] : 0.0f;
    gate = g ? g[source * x.width + col] : 0.0f;
    x.out_v[dest] = value;
    x.out_g[dest] = gate;
}

__device__ void commit(const Overlap& x, int row, int col, float value, float gate) {
    if (!x.valid[row]) return;
    bool last = false;
    for (int j = 0; j < x.ends; ++j) last |= clamp_last(x.last.get(j), x.rows) == row;
    int64_t req = x.req.get(row), page = x.slots.get(row) >> 8;
    if (last && req >= 0 && req < x.nreq) {
        x.state_v[req * x.width + col] = value;
        x.state_g[req * x.width + col] = gate;
    }
    if (x.writes[row] && (x.pos.get(row) + 1) % 256 == 0 && page >= 0 && page < x.npages) {
        x.page_v[page * x.width + col] = value;
        x.page_g[page * x.width + col] = gate;
    }
}

// A CTA owns these 64 feature columns for every row and causal lane.
// The block barrier snapshots every cross-request/page source before any write.
__global__ void decode_overlap_history_kernel(Overlap x) {
    int row = threadIdx.z, pair = threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float value, gate;
    gather(x, row, pair, col, value, gate);
    __syncthreads();
    if (pair == 1) commit(x, row, col, value, gate);
}

// Large batches span CTAs per request; their snapshot is ordered by the stream.
__global__ void decode_overlap_gather_kernel(Overlap x) {
    int row = blockIdx.z, pair = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    float value, gate;
    gather(x, row, pair, col, value, gate);
}

__global__ void decode_overlap_commit_kernel(Overlap x) {
    int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    int src = (row * 2 + 1) * x.width + col;
    commit(x, row, col, x.out_v[src], x.out_g[src]);
}

__global__ void decode_index_state_kernel(
    const uint16_t* projected, Index pos, Index requests, const bool* valid, Index slots,
    uint16_t* state, Index state_pos, uint16_t* tails, uint16_t* blocks, Index compact,
    bool* complete, Index starts, int64_t padding, int64_t nreq, int64_t pages, int64_t page_size) {
    int row = blockIdx.x, dim = threadIdx.x;
    int64_t position = pos.get(row), slot = slots.get(row);
    bool active = valid[row];
    int64_t req = active ? requests.get(row) : padding;
    bool usable = req >= 0 && req < nreq;
    int phase = static_cast<int>(position & 3);
    bool done = active && phase == 3;
    int64_t page = slot / page_size;
    uint16_t fresh = projected[row * 128 + dim];
    // Each thread owns this column in all four rows, including mutable BF16 state.
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        int offset = lane * 128 + dim;
        uint16_t value = lane == phase ? fresh : lane < 3 && usable ? state[req * 384 + offset] : 0;
        blocks[row * 512 + offset] = value;
        if (lane < 3 && active) {
            uint16_t next = done ? 0 : value;
            if (usable) state[req * 384 + offset] = next;
            if (slot >= 0 && page < pages) tails[page * 384 + offset] = next;
        }
    }
    if (dim == 0) {
        if (active && usable) state_pos.set(req, position + 1);
        compact.set(row, slot >> 2);
        complete[row] = done;
        starts.set(row, position > phase ? position - phase : 0);
    }
}

void check_index(const at::Tensor& t, const at::Tensor& x, int64_t size) {
    TORCH_CHECK(t.device() == x.device() && t.dim() == 1 && t.numel() == size &&
                t.is_contiguous() && (t.scalar_type() == at::kInt || t.scalar_type() == at::kLong),
                "expected a contiguous int32/int64 vector on the input device");
}
void check_bool(const at::Tensor& t, const at::Tensor& x, int64_t size) {
    TORCH_CHECK(t.device() == x.device() && t.dim() == 1 && t.numel() == size &&
                t.is_contiguous() && t.scalar_type() == at::kBool, "invalid boolean row mask");
}
void check_cache(const at::Tensor& t, const at::Tensor& x, int lanes, int width) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == x.scalar_type() && t.dim() == 3 &&
                t.size(1) == lanes && t.size(2) == width && t.is_contiguous(), "invalid decode state layout");
}
} // namespace

std::vector<at::Tensor> decode_overlap_history(
    const at::Tensor& x, const at::Tensor& gates, const at::Tensor& pos, const at::Tensor& slots,
    const at::Tensor& req, const at::Tensor& prefix, const at::Tensor& valid, const at::Tensor& last,
    const at::Tensor& writes, const at::Tensor& table, const at::Tensor& state_v, const at::Tensor& state_g,
    const at::Tensor& page_v, const at::Tensor& page_g, int64_t page_size, int64_t padding) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2 && x.size(1) == 1024 &&
                x.is_contiguous() && page_size == 256, "decode overlap requires contiguous FP32 rows and 256-token pages");
    int64_t n = x.size(0);
    TORCH_CHECK(n > 0 && n <= 65535 && last.numel() > 0 && last.numel() <= n &&
                gates.device() == x.device() && gates.scalar_type() == at::kFloat && gates.sizes() == x.sizes() &&
                gates.is_contiguous(), "invalid decode overlap inputs");
    for (auto t : {&pos, &slots, &req, &prefix}) check_index(*t, x, n);
    check_index(last, x, last.numel()); check_bool(valid, x, n); check_bool(writes, x, n);
    for (auto t : {&state_v, &state_g, &page_v, &page_g}) check_cache(*t, x, 1, 1024);
    TORCH_CHECK(state_v.sizes() == state_g.sizes() && page_v.sizes() == page_g.sizes() &&
                table.dim() == 2 && table.stride(1) == 1 && table.device() == x.device() &&
                (table.scalar_type() == at::kInt || table.scalar_type() == at::kLong), "invalid decode page table or caches");
    c10::DeviceGuard guard(x.device());
    auto pairs = at::empty({n, 2, 1024}, x.options()), scores = at::empty_like(pairs);
    auto mask = at::empty({n, 2}, valid.options());
    Overlap args{x.data_ptr<float>(), gates.data_ptr<float>(), Index(pos), Index(slots), Index(req), Index(prefix),
                 Index(last), Index(table), valid.data_ptr<bool>(), writes.data_ptr<bool>(), state_v.data_ptr<float>(),
                 state_g.data_ptr<float>(), page_v.data_ptr<float>(), page_g.data_ptr<float>(), pairs.data_ptr<float>(),
                 scores.data_ptr<float>(), mask.data_ptr<bool>(), state_v.size(0), page_v.size(0), table.size(0),
                 table.size(1), table.stride(0), padding, int(n), int(last.numel()), 1024};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (n <= 8) {
        decode_overlap_history_kernel<<<16, dim3(64, 2, n), 0, stream>>>(args);
    } else {
        decode_overlap_gather_kernel<<<dim3(4, 2, n), 256, 0, stream>>>(args);
        decode_overlap_commit_kernel<<<dim3(4, n), 256, 0, stream>>>(args);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "decode overlap launch failed");
    return {pairs, scores, mask};
}

std::vector<at::Tensor> decode_index_state(
    const at::Tensor& x, const at::Tensor& pos, const at::Tensor& req, const at::Tensor& valid,
    const at::Tensor& slots, const at::Tensor& keys, const at::Tensor& state_pos, const at::Tensor& tails,
    int64_t padding, int64_t page_size) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == 128 &&
                x.is_contiguous() && x.size(0) > 0 && x.size(0) <= 65535 && page_size > 0, "invalid decode index input");
    int64_t n = x.size(0);
    for (auto t : {&pos, &req, &slots}) check_index(*t, x, n);
    check_bool(valid, x, n); check_cache(keys, x, 3, 128); check_cache(tails, x, 3, 128);
    check_index(state_pos, x, keys.size(0));
    c10::DeviceGuard guard(x.device());
    auto blocks = at::empty({n,4,128}, x.options()), compact = at::empty_like(slots);
    auto complete = at::empty_like(valid), starts = at::empty_like(pos);
    decode_index_state_kernel<<<n,128,0,at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const uint16_t*>(x.data_ptr()), Index(pos), Index(req), valid.data_ptr<bool>(), Index(slots),
        static_cast<uint16_t*>(keys.data_ptr()), Index(state_pos), static_cast<uint16_t*>(tails.data_ptr()),
        static_cast<uint16_t*>(blocks.data_ptr()), Index(compact), complete.data_ptr<bool>(), Index(starts),
        padding, keys.size(0), tails.size(0), page_size);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "decode index state launch failed");
    return {blocks, compact, complete, starts};
}
} // namespace lightop
