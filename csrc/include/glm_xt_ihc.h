// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <vector>

namespace lightop::glm_xt_ihc {
std::vector<at::Tensor> pre(const at::Tensor&, const at::Tensor&,
                          const at::Tensor&, const at::Tensor&,
                          double, double, double);
at::Tensor post(const at::Tensor&, const at::Tensor&, const at::Tensor&, double);
}
