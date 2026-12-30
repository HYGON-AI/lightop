# SPDX-License-Identifier: Apache-2.0
"""A contiguous slice can start between aligned gate vectors."""

import pytest
import torch

from lightop.activation import gelu_and_mul_opt, gelu_tanh_and_mul_opt, silu_and_mul_opt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("op", [silu_and_mul_opt, gelu_and_mul_opt, gelu_tanh_and_mul_opt])
@pytest.mark.parametrize("rows,width", [(4, 512), (4, 1024), (4, 8192), (1025, 8192)])
def test_gate_storage_offset(op, rows, width):
    x = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16)
    ref = x.new_empty(rows, width)
    op(ref, x)

    # Offset each pointer separately by one BF16 element.
    src = x.new_empty(x.numel() + 1)[1:].view_as(x)
    src.copy_(x)
    out = torch.empty_like(ref)
    op(out, src)
    assert torch.equal(out, ref)

    buf = x.new_full((ref.numel() + 2,), 3)
    dst = buf[1:-1].view_as(ref)
    op(dst, x)
    assert torch.equal(dst, ref)
    assert buf[0] == buf[-1] == 3
