// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>

namespace lightop::attention {

void dsa_sparse_attention(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& ids,
    const at::Tensor& counts, const at::Tensor& lens, const at::Tensor& parts,
    const at::Tensor& scores, const at::Tensor& out, const at::Tensor& lse, float scale);

void swa_window_ranges(const at::Tensor& cu, const at::Tensor& lens,
                       const at::Tensor& table, const at::Tensor& plan);

void swa_attention_gate_quant(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& cu,
    const at::Tensor& lens, const at::Tensor& table, const at::Tensor& gate,
    const at::Tensor& out, const at::Tensor& scales, const at::Tensor& plan, double scale);

void swa_qk_norm_rope_cache(
    const at::Tensor& qkv, const at::Tensor& pos, const at::Tensor& qw, const at::Tensor& kw,
    const at::Tensor& cos_sin, float eps, const at::Tensor& slots,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v);

}  // namespace lightop::attention
