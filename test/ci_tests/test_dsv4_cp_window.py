# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from lightop.kvcache.dequantize_k_cache_paged import (
    dsv4_commit_cp_kv_out,
    dsv4_dequantize_k_cache_paged_out,
    dsv4_pack_cp_kv_out,
    dsv4_store_masked_fp8_rows,
)


@pytest.mark.parametrize("ranks,rows,start", [(1, 2, 255), (2, 256, 137), (8, 512, 0)])
def test_packed_cp_window(ranks, rows, start):
    device = torch.device("cuda")
    x = torch.randn((ranks, rows, 528), dtype=torch.bfloat16, device=device)[:, :, 8:520]
    x[:, ::11, :4] = torch.tensor([0.0, -0.0, 0.5, -1.0], device=device, dtype=x.dtype)
    x[:, ::13, 448:] = float("nan")
    n = ranks * rows
    wire = torch.empty((ranks, rows * 584), dtype=torch.uint8, device=device)
    for rank in range(ranks):
        dsv4_pack_cp_kv_out(x[rank], wire[rank])
    slots = torch.arange(start, start + n, dtype=torch.int32, device=device)
    reference = torch.full(((start+n+255)//256 + 1, 149760), 167, dtype=torch.uint8, device=device)
    actual = reference.clone()
    out = torch.empty((n, 512), dtype=x.dtype, device=device)
    expected = torch.empty_like(out)
    ordered = x.transpose(0, 1).reshape(n, 512).contiguous()
    dsv4_store_masked_fp8_rows(ordered, reference, slots, torch.ones_like(slots, dtype=torch.bool))
    dsv4_dequantize_k_cache_paged_out(reference, slots, expected[:, None], 256)
    dsv4_commit_cp_kv_out(wire, actual, start, out)
    assert torch.equal(expected.view(torch.int16), out.view(torch.int16))
    assert torch.equal(reference, actual)
