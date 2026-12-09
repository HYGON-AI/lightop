// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <torch/extension.h>

namespace lightop::glm_xt_topk {
at::Tensor select(const at::Tensor& scores, const at::Tensor& lengths);
}
