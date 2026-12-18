// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <initializer_list>
#include <limits>

namespace lightop::communication::moe_ipc {

constexpr int kRanks = 8;
constexpr int kTopK = 6;
constexpr int kCapacity = 192;
constexpr int kWave = 64;

// Routing masks, row strides and the IPC allocation must agree on every rank.
template <int Width, int LocalExperts>
struct ExchangeShape {
    static constexpr int hidden = Width;
    static constexpr int local_experts = LocalExperts;
    static constexpr int experts = kRanks * LocalExperts;
    static_assert(Width % 1024 == 0);
};

using Exchange4096 = ExchangeShape<4096, 64>;
using Exchange5120 = ExchangeShape<5120, 48>;

template <typename Fn>
inline decltype(auto) with_exchange_shape(int64_t hidden, Fn fn) {
    if (hidden == Exchange4096::hidden) return fn(Exchange4096{});
    TORCH_CHECK(hidden == Exchange5120::hidden, "Expected EP8 exchange width 4096 or 5120");
    return fn(Exchange5120{});
}

// Physical expert and original FP32 weight in slot order. One trailing record
// carries the source rank's row count, including when that rank has no tokens.
struct alignas(8) Route {
    int32_t expert;
    float weight;
};
static_assert(sizeof(Route) == 8);

inline void check_tensor(const at::Tensor& t, c10::Device device, at::ScalarType dtype,
                         at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.layout() == at::kStrided &&
                    t.is_contiguous() && t.sizes() == shape,
                "Invalid contiguous MoE IPC tensor ", name, ", expected ", shape, " ", dtype,
                " on ", device);
}

// Peer mapping, lifetime and equal partition sizes are established collectively
// by the workspace owner before capture. Never read device pointer arrays on CPU.
struct Region {
    uintptr_t begin;
    uintptr_t end;

    Region() : begin(0), end(0) {}

    Region(const at::Tensor& t)
        : begin(reinterpret_cast<uintptr_t>(t.data_ptr())),
          end(begin + t.numel() * t.element_size()) {}

    Region(int64_t address, int64_t bytes, int64_t required, int alignment)
        : begin(static_cast<uintptr_t>(address)), end(begin + bytes) {
        TORCH_CHECK(address > 0 && address % alignment == 0 && bytes >= required &&
                        bytes <= std::numeric_limits<int64_t>::max() - address,
                    "Invalid MoE IPC partition: need ", required, " bytes, alignment ", alignment);
    }

    static Region metadata(int64_t address, int64_t bytes, int64_t capacity) {
        return {address, bytes, static_cast<int64_t>(sizeof(Route)) * (capacity * kTopK + 1),
                alignof(Route)};
    }
};

inline void check_disjoint(std::initializer_list<Region> spans) {
    for (auto a = spans.begin(); a != spans.end(); ++a) {
        if (a->begin == a->end) continue;
        for (auto b = spans.begin(); b != a; ++b) {
            TORCH_CHECK(b->begin == b->end || a->end <= b->begin || b->end <= a->begin,
                        "Overlapping MoE IPC tensors or workspace partitions");
        }
    }
}

}  // namespace lightop::communication::moe_ipc
