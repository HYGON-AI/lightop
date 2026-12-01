// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <string_view>

namespace lightop::mqa_fp8_h32 {
inline void require_gfx938(const at::Tensor& q) {
    TORCH_CHECK(q.is_cuda(), "FP8 H32 MQA requires a gfx938 query device");
    const auto& props = *at::cuda::getDeviceProperties(q.get_device());
    const std::string_view arch(props.gcnArchName);
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx938" && props.warpSize == 64,
                "FP8 H32 MQA requires gfx938/wave64, got ", props.gcnArchName);
}
} // namespace lightop::mqa_fp8_h32
