// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <vector>

namespace lightop::mhc {
std::vector<at::Tensor>
fuse_mhc(const at::Tensor &x, const at::Tensor &residual, const at::Tensor &pre,
         const at::Tensor &post, const at::Tensor &comb, const at::Tensor &fn,
         const at::Tensor &scales, const at::Tensor &bases,
         const at::Tensor &weight, int64_t iters, double gate_eps,
         double pre_eps, double post_scale, double sink_eps, double norm_eps,
         double norm_scale, int64_t solution, bool combine_fma,
         bool return_int8 = false);

at::Tensor mhc_combine_rmsnorm(const at::Tensor &x_flat, const at::Tensor &pre,
                               const at::Tensor &weight,
                               double rmsnorm_eps = 1e-6);
}
