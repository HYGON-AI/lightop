// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>

namespace lightop::moe {

void router_shared_gateup(const at::Tensor& x, const at::Tensor& xq, const at::Tensor& router,
                          const at::Tensor& shared, const at::Tensor& partials);

}  // namespace lightop::moe
