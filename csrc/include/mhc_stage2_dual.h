// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Optional.h>

#include <cstdint>
#include <tuple>

namespace lightop::mhc {

std::tuple<at::Tensor, at::Tensor, at::Tensor,
           c10::optional<at::Tensor>, c10::optional<at::Tensor>,
           c10::optional<at::Tensor>>
mhc_stage2_dual(
    const at::Tensor& part_mix,
    const at::Tensor& part_sq,
    const at::Tensor& scale,
    const at::Tensor& base,
    const c10::optional<at::Tensor>& layer_in,
    const c10::optional<at::Tensor>& norm_w,
    double rms_eps,
    double hc_eps,
    double post_mult,
    double norm_eps,
    int64_t iters,
    bool emit_int8);

bool supports_mhc_stage2_dual(int64_t device_index = -1);

}  // namespace lightop::mhc
