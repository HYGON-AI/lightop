# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GPU CI tests for lightop.attention.exact_logical_topk on gfx938."""

import pytest
import torch

from lightop.attention import (
    can_use_exact_logical_topk,
    exact_logical_topk,
    is_exact_logical_topk_prepared,
    prepare_exact_logical_topk,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _ref_exact_logical_topk(logits: torch.Tensor, ends: torch.Tensor, k: int) -> torch.Tensor:
    """Exact CPU reference using IEEE-754 total bit order + smallest-ID tie break."""
    rows, width = logits.shape
    raw = logits.detach().cpu().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    # Map float32 bits to unsigned monotone order matching kernel's ordered()
    ordered = torch.where((raw & 0x80000000) != 0, (~raw) & 0xFFFFFFFF, raw ^ 0x80000000)
    ends_c = ends.detach().cpu().tolist()
    out = torch.full((rows, k), -1, dtype=torch.int32)
    for r in range(rows):
        n = min(max(0, ends_c[r]), width)
        if n <= k:
            out[r, :n] = torch.arange(n, dtype=torch.int32)
            continue
        # Composite key: (-ordered, col) -> sort ascending by (-ordered, col)
        vals = ordered[r, :n].tolist()
        picked = sorted(range(n), key=lambda c: (-vals[c], c))[:k]
        picked.sort()
        out[r] = torch.tensor(picked, dtype=torch.int32)
    return out


def _assert_set_exact(got: torch.Tensor, ref_sorted: torch.Tensor) -> None:
    got_sorted = torch.where(got >= 0, got, 2147483647).sort(dim=-1).values
    got_sorted = torch.where(got_sorted < 2147483647, got_sorted, -1)
    torch.testing.assert_close(got_sorted.cpu(), ref_sorted.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,width,stride,k",
    [
        (0, 64, 64, 16),
        (8, 128, 128, 32),        # n <= Capacity
        (8, 3584, 3584, 512),     # n == Capacity
        (8, 3800, 3800, 512),     # Capacity < n < Samples -> fallback
        (8, 8192, 8224, 1024),    # padded stride, aligned
        (8, 8193, 8195, 1024),    # unaligned odd stride -> scalar fallback
        (16, 32768, 33280, 1024), # large N typical prefill
        (4, 8192, 8192, 4096),    # k > Capacity -> full radix fallback
    ],
)
def test_exact_logical_topk_shapes_and_distributions(
    rows: int, width: int, stride: int, k: int
) -> None:
    _require_gfx938()
    torch.manual_seed(8100 + width + k)
    buf = torch.randn((rows, stride), device="cuda", dtype=torch.float32)
    if rows >= 8:
        buf[0].zero_()                              # all +0.0
        buf[1] = torch.relu(buf[1] - 2.3)           # ~99% zero plateau (Fast Path 2!)
        buf[2] = torch.relu(buf[2])                 # ~50% zero
        buf[3].fill_(-0.0)                          # -0.0 vs +0.0
        buf[3, 17] = 0.0
        buf[4, 5] = float("inf")
        buf[4, 9] = float("-inf")
        buf[4, 11] = float("nan")
        buf[5].fill_(1.5)                           # all equal non-zero
        buf[6, : min(2000, width)] = 10.0           # skewed sink/local ties
    logits = buf[:, :width]
    ends = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    if rows >= 8:
        ends[0] = 0
        ends[7] = min(k // 2, width)  # n < k -> -1 padding

    assert can_use_exact_logical_topk(logits, ends, k)
    got = exact_logical_topk(logits, ends, k)
    torch.cuda.synchronize()
    assert got.shape == (rows, k) and got.dtype == torch.int32
    if rows > 0:
        ref = _ref_exact_logical_topk(logits, ends, k)
        _assert_set_exact(got, ref)


def test_exact_logical_topk_validation_and_graph() -> None:
    _require_gfx938()
    prepare_exact_logical_topk()
    assert is_exact_logical_topk_prepared()

    logits = torch.randn((16, 8192), device="cuda", dtype=torch.float32)
    ends = torch.full((16,), 8192, device="cuda", dtype=torch.int32)
    out = torch.empty((16, 1024), device="cuda", dtype=torch.int32)
    assert can_use_exact_logical_topk(logits, ends, 1024, out=out)
    # Invalid dtypes, shapes, overlap, requires_grad
    assert not can_use_exact_logical_topk(logits.bfloat16(), ends, 1024)
    assert not can_use_exact_logical_topk(logits, ends.long(), 1024)
    assert not can_use_exact_logical_topk(logits, ends, 0)
    assert not can_use_exact_logical_topk(logits, ends, True)
    assert not can_use_exact_logical_topk(logits.clone().requires_grad_(True), ends, 1024)
    assert not can_use_exact_logical_topk(logits, ends, 1024, out=logits[:, :1024].view(torch.int32))

    # CUDA Graph capture & replay
    ref = exact_logical_topk(logits, ends, 1024)
    out_g = torch.empty((16, 1024), device="cuda", dtype=torch.int32)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        exact_logical_topk(logits, ends, 1024, out=out_g)
    g.replay()
    torch.cuda.synchronize()
    _assert_set_exact(out_g, torch.where(ref >= 0, ref, 2147483647).sort(dim=-1).values)
