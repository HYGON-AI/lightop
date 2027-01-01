# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Sparse-attention index transformation APIs."""

from .. import op as lightop_native
from ..fuse_topk_transform import (
    fast_topk_transform_fused,
    fast_topk_transform_sparse_mask_fused,
    fast_topk_transform_sparse_mask_fused_v2,
    sparse_mask_topk_triton_enabled,
    fast_topk_transform_ragged_fused,
    topk_transform_512,
    topk_transform_1024,
    topk_transform_ragged_v2,
    fast_kpool_topk_transform_fused,
)

convert_req_index_to_global_index = (
    lightop_native.convert_req_index_to_global_index
)
top_k_per_row_decode = lightop_native.top_k_per_row_decode
top_k_per_row_prefill = lightop_native.top_k_per_row_prefill

__all__ = [
    "topk_transform_1024",
    "topk_transform_ragged_v2",
    "fast_kpool_topk_transform_fused",
    "convert_req_index_to_global_index",
    "fast_topk_transform_fused",
    "fast_topk_transform_sparse_mask_fused",
    "fast_topk_transform_sparse_mask_fused_v2",
    "sparse_mask_topk_triton_enabled",
    "fast_topk_transform_ragged_fused",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
    "topk_transform_512",
]


cp_sparse_query_bs2 = getattr(lightop_native, "dsv41_cp_sparse_query_bs2", None)
compact_sparse_pages_bs2 = getattr(lightop_native, "dsv41_compact_sparse_pages_bs2", None)


import torch
import triton
import triton.language as tl


@triton.jit
def _valid_physical_ids(indices, output, total: tl.constexpr, limit: tl.constexpr, width: tl.constexpr):
    ix = tl.program_id(0) * width + tl.arange(0, width)
    value = tl.load(indices + ix, mask=ix < total, other=-1)
    value = tl.where((value >= 0) & (value < limit), value, -1)
    tl.store(output + ix, value.to(tl.int32), mask=ix < total)


def physical_ids(indices, limit):
    if not indices.is_contiguous() or indices.dtype not in (torch.int32, torch.int64):
        return torch.where((indices >= 0) & (indices < limit), indices, -1).int().contiguous()
    out = torch.empty_like(indices, dtype=torch.int32)
    total = indices.numel()
    if total:
        _valid_physical_ids[(triton.cdiv(total, 256),)](indices, out, total, limit, 256)
    return out
