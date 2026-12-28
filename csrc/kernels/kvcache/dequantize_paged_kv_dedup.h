// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>

namespace at::native {
void dequantize_paged_kv_dedup_out(const Tensor& pages, const Tensor& indices, const Tensor& owners,
                                   const Tensor& out, const Tensor& compact, int64_t variant = 0);
}  // namespace at::native
