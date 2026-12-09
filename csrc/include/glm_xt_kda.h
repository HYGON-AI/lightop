// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <vector>
namespace lightop::glm_xt_kda {
std::vector<at::Tensor> forward(const at::Tensor&,const at::Tensor&,const at::Tensor&,
 const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,double,double);
}
