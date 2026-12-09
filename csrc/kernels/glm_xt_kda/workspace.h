// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/workspace.h
// Original SHA256: e00b93af6bcea63cac4ed1f043853d9e982d8b713e87c2c10abf30bb36c42800
#pragma once

#include "types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace lightop::glm_xt_kda_detail {

enum class WorkspacePadding { None, Odd };

// Padding is a host layout choice. All producers and consumers receive the
// same physical record stride; neither the tile shape nor the K2 BV affects it.
inline constexpr int64_t workspace_record_stride(
    int64_t tiles, WorkspacePadding padding = WorkspacePadding::Odd) {
    return padding == WorkspacePadding::Odd ? (tiles | 1) : tiles;
}

// Six contiguous sections: KD, QD, KR, FP32 G, INV, Mqk. A record contains a
// Chunk x D compute tile, a D-element gate, or a Chunk x Chunk compute matrix.
// State dtype is independent of this layout. No kernel/LDS geometry lives here.
template <int D, int Chunk = 16, typename Compute = bf16_t>
struct WorkspaceLayout {
    static_assert(std::is_same_v<Compute, bf16_t> ||
                  std::is_same_v<Compute, fp16_t>);
    static constexpr size_t kTileElements = D * Chunk;
    static constexpr size_t kSmallMatrixElements = Chunk * Chunk;
    static constexpr size_t kBytesPerRecord =
        (3 * kTileElements + 2 * kSmallMatrixElements) * sizeof(Compute) +
        D * sizeof(float);

    size_t record_stride;
    size_t records;

    __host__ __device__ static constexpr WorkspaceLayout from_stride(
        size_t heads, size_t stride) {
        return {stride, heads * stride};
    }

    static constexpr int64_t fixed_tile_capacity(int64_t length, int64_t sequences) {
        return sequences * ((length + Chunk - 1) / Chunk);
    }

    // This preserves the allocation/launch upper bound without reading the
    // device cu_seqlens. Sequence-local tile bases are supplied by the caller.
    static constexpr int64_t varlen_tile_capacity(int64_t tokens, int64_t sequences) {
        return (tokens + Chunk - 1) / Chunk + sequences;
    }

    static constexpr WorkspaceLayout fixed(
        int64_t heads, int64_t length, int64_t sequences,
        WorkspacePadding padding = WorkspacePadding::Odd) {
        return from_stride(heads, workspace_record_stride(
            fixed_tile_capacity(length, sequences), padding));
    }

    static constexpr WorkspaceLayout varlen(
        int64_t heads, int64_t tokens, int64_t sequences,
        WorkspacePadding padding = WorkspacePadding::Odd) {
        return from_stride(heads, workspace_record_stride(
            varlen_tile_capacity(tokens, sequences), padding));
    }

    __host__ __device__ static constexpr size_t vector_elements(size_t count) {
        return count * kTileElements;
    }
    __host__ __device__ static constexpr size_t gate_elements(size_t count) {
        return count * D;
    }
    __host__ __device__ static constexpr size_t matrix_elements(size_t count) {
        return count * kSmallMatrixElements;
    }
    __host__ __device__ static constexpr size_t gate_byte_offset(size_t count) {
        return 3 * vector_elements(count) * sizeof(Compute);
    }
    __host__ __device__ static constexpr size_t inv_byte_offset(size_t count) {
        return gate_byte_offset(count) + gate_elements(count) * sizeof(float);
    }
    __host__ __device__ static constexpr size_t mqk_byte_offset(size_t count) {
        return inv_byte_offset(count) + matrix_elements(count) * sizeof(Compute);
    }
    __host__ __device__ static constexpr size_t total_bytes(size_t count) {
        return mqk_byte_offset(count) + matrix_elements(count) * sizeof(Compute);
    }
    __host__ __device__ constexpr size_t required_bytes() const {
        return total_bytes(records);
    }

    static_assert(kTileElements * sizeof(Compute) % 128 == 0);
    static_assert(D * sizeof(float) % 128 == 0);
    static_assert(kSmallMatrixElements * sizeof(Compute) % 128 == 0);
};

// Non-owning view. Section bases are computed once. Accessors only calculate
// addresses: vector width, lane mapping, prefetch, and waits remain in kernels.
template <int D, int Chunk, typename Compute, bool IsConst>
class BasicWorkspaceView {
    using Layout = WorkspaceLayout<D, Chunk, Compute>;
    using Element = std::conditional_t<IsConst, const Compute, Compute>;
    using Gate = std::conditional_t<IsConst, const float, float>;
    using Byte = std::conditional_t<IsConst, const char, char>;
    using Storage = std::conditional_t<IsConst, const void, void>;

    Element* k_decayed_;
    Element* q_decayed_;
    Element* k_restored_;
    Gate* g_total_exp_;
    Element* inv_;
    Element* mqk_;
    size_t record_stride_;

public:
    __host__ __device__ BasicWorkspaceView(Storage* storage, Layout layout) {
        Byte* base = reinterpret_cast<Byte*>(storage);
        k_decayed_ = reinterpret_cast<Element*>(base);
        q_decayed_ = k_decayed_ + Layout::vector_elements(layout.records);
        k_restored_ = k_decayed_ + 2 * Layout::vector_elements(layout.records);
        g_total_exp_ = reinterpret_cast<Gate*>(base + Layout::gate_byte_offset(layout.records));
        inv_ = reinterpret_cast<Element*>(base + Layout::inv_byte_offset(layout.records));
        mqk_ = reinterpret_cast<Element*>(base + Layout::mqk_byte_offset(layout.records));
        record_stride_ = layout.record_stride;
    }

    // Retain the caller's index width; byte/element offsets below use size_t.
    template <typename Index>
    __host__ __device__ __forceinline__ Index record_index(Index head, Index tile) const {
        return head * static_cast<Index>(record_stride_) + tile;
    }

    __host__ __device__ __forceinline__ Element* k_decayed(
        size_t record, size_t row = 0, size_t column = 0) const {
        return k_decayed_ + record * Layout::kTileElements + row * D + column;
    }
    __host__ __device__ __forceinline__ Element* q_decayed(
        size_t record, size_t row = 0, size_t column = 0) const {
        return q_decayed_ + record * Layout::kTileElements + row * D + column;
    }
    __host__ __device__ __forceinline__ Element* k_restored(
        size_t record, size_t row = 0, size_t column = 0) const {
        return k_restored_ + record * Layout::kTileElements + row * D + column;
    }
    __host__ __device__ __forceinline__ Gate* g_total_exp(size_t record, size_t key = 0) const {
        return g_total_exp_ + record * D + key;
    }
    __host__ __device__ __forceinline__ Element* inv(
        size_t record, size_t row = 0, size_t column = 0) const {
        return inv_ + record * Layout::kSmallMatrixElements + row * Chunk + column;
    }
    // Select the section base before applying the record offset. On aicc,
    // selecting between inv(record) and mqk(record) calls can dynamically
    // index the view object and prevent its scalarization into registers.
    __host__ __device__ __forceinline__ Element* small_matrix(
        size_t record, bool use_mqk) const {
        return (use_mqk ? mqk_ : inv_) + record * Layout::kSmallMatrixElements;
    }
    __host__ __device__ __forceinline__ Element* mqk(
        size_t record, size_t row = 0, size_t column = 0) const {
        return mqk_ + record * Layout::kSmallMatrixElements + row * Chunk + column;
    }
};

template <int D, int Chunk = 16, typename Compute = bf16_t>
using MutableWorkspaceView = BasicWorkspaceView<D, Chunk, Compute, false>;
template <int D, int Chunk = 16, typename Compute = bf16_t>
using ConstWorkspaceView = BasicWorkspaceView<D, Chunk, Compute, true>;

template <int D, int Chunk = 16, typename Compute = bf16_t>
__host__ __device__ inline MutableWorkspaceView<D, Chunk, Compute>
make_workspace_view(void* workspace, size_t heads, size_t record_stride) {
    return {workspace, WorkspaceLayout<D, Chunk, Compute>::from_stride(heads, record_stride)};
}

template <int D, int Chunk = 16, typename Compute = bf16_t>
__host__ __device__ inline ConstWorkspaceView<D, Chunk, Compute>
make_workspace_view(const void* workspace, size_t heads, size_t record_stride) {
    return {workspace, WorkspaceLayout<D, Chunk, Compute>::from_stride(heads, record_stride)};
}

}  // namespace gfx936
