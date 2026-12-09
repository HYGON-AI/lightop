// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
namespace lightop::glm_xt_sparse {
at::Tensor forward(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&);
}
