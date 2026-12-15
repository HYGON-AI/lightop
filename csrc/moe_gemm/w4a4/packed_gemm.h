// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>

namespace lightop::moe {
at::Tensor group_matmul_w4a4(
    const at::Tensor& x, const at::Tensor& weight,
    const at::Tensor& x_scale, const at::Tensor& weight_scale,
    const at::Tensor& experts, const at::Tensor& starts, const at::Tensor& ends,
    bool raw);
}  // namespace lightop::moe
