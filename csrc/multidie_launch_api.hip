// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "multidie_launch.cuh"
#include <c10/util/Exception.h>

#include <array>
#include <cstring>
#include <memory>
#include <unordered_map>

namespace lightop::multidie {
namespace {

void check(hipError_t status, const char* operation) {
    TORCH_CHECK(status == hipSuccess, operation, ": ", hipGetErrorString(status));
}

unsigned query_dies(int device) {
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, device), "hipGetDeviceProperties");
    const auto is_arch = [&](const char* arch) {
        return std::strncmp(props.gcnArchName, arch, 6) == 0 &&
            (props.gcnArchName[6] == '\0' || props.gcnArchName[6] == ':');
    };
    if (!is_arch("gfx938") && !is_arch("gfx946")) return 0;

    int dies = 0;
    const auto status = hipDeviceGetAttribute(&dies, hipDeviceAttributeNumberOfXccs, device);
    if (status == hipErrorInvalidValue || status == hipErrorNotSupported) return 0;
    check(status, "hipDeviceGetAttribute(NumberOfXccs)");
    return dies > 0 ? static_cast<unsigned>(dies) : 0u;
}

hipLaunchMultiDieConfig make_config(BlockGrouping grouping) {
    hipLaunchMultiDieConfig cfg{};
    cfg.blockMode.mode = hipDispatchBlockMode;
    cfg.blockMode.dieMask = hipDieAll;
    cfg.blockMode.numMcmBlockX = grouping.x;
    cfg.blockMode.numMcmBlockY = grouping.y;
    return cfg;
}

// A row has only kMaxMcmBlock possible widths. Keep stable, read-only
// descriptors for graph replay without attaching an object to every node.
hipLaunchMultiDieConfig* row_config(unsigned width) {
    static auto rows = [] {
        std::array<hipLaunchMultiDieConfig, kMaxMcmBlock> table{};
        for (unsigned x = 1; x <= kMaxMcmBlock; ++x) table[x - 1] = make_config({x, 1});
        return table;
    }();
    return &rows[width - 1];
}

hipLaunchMultiDieConfig* graph_config(hipStream_t stream,
                                            const hipLaunchMultiDieConfig& config) {
    if (stream == nullptr) return nullptr;
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    hipGraph_t graph = nullptr;
    check(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph), "hipStreamGetCaptureInfo_v2");
    if (status != hipStreamCaptureStatusActive) return nullptr;

    auto owned = std::make_unique<hipLaunchMultiDieConfig>(config);
    hipUserObject_t object = nullptr;
    check(hipUserObjectCreate(&object, owned.get(),
        [](void* ptr) { delete static_cast<hipLaunchMultiDieConfig*>(ptr); },
        1, hipUserObjectNoDestructorSync), "hipUserObjectCreate");
    auto* ptr = owned.release();
    const auto retained = hipGraphRetainUserObject(graph, object, 1, hipGraphUserObjectMove);
    if (retained != hipSuccess) (void)hipUserObjectRelease(object, 1);
    check(retained, "hipGraphRetainUserObject");
    return ptr;
}

}  // namespace

unsigned enabled_dies() {
    int device = 0;
    check(hipGetDevice(&device), "hipGetDevice");
    static thread_local std::unordered_map<int, unsigned> devices;
    auto entry = devices.find(device);
    if (entry == devices.end()) entry = devices.emplace(device, query_dies(device)).first;
    return entry->second;
}

bool detail::try_launch(const void* kernel, dim3 grid, dim3 block, std::size_t shared,
                        hipStream_t stream, void** args, BlockGrouping grouping) {
    if (grid.z != 1 || !grouping.x || !grouping.y ||
        grouping.x > grid.x || grouping.y > grid.y ||
        grouping.x > kMaxMcmBlock || grouping.y > kMaxMcmBlock) return false;

    auto cfg = make_config(grouping);
    auto* retained = grouping.y == 1 ? row_config(grouping.x) : graph_config(stream, cfg);
    check(hipLaunchKernelMultiDie(kernel, grid, block, args, shared, stream,
                                 retained ? retained : &cfg),
          "hipLaunchKernelMultiDie");
    return true;
}

}  // namespace lightop::multidie
