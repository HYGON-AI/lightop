#!/usr/bin/env python3
"""Accuracy: lightop.index_select vs torch.index_select."""
from __future__ import annotations

import torch
from lightop import index_select, index_select_out


def _tol(dtype: torch.dtype):
    if dtype == torch.float32:
        return 1e-4, 1e-4
    return 1e-2, 1e-2


def test_index_select() -> None:
    assert torch.cuda.is_available()
    torch.manual_seed(5)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        src = torch.randn(256, 1024, device="cuda", dtype=dtype)
        index = torch.randint(0, 256, (64,), device="cuda", dtype=torch.int64)
        got = index_select(src, 0, index)
        ref = torch.index_select(src, 0, index)
        atol, rtol = _tol(dtype)
        max_abs = float((got.float() - ref.float()).abs().max())
        ok = torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol)
        print(
            f"[{'PASS' if ok else 'FAIL'}] index_select dtype={dtype} "
            f"max_abs={max_abs:.6g} (atol={atol}, rtol={rtol})"
        )
        assert ok, f"index_select dtype={dtype} max_abs={max_abs}"


def test_index_select_nmz_shape() -> None:
    # xpu-perf NMZ e2892de: 1024 source/destination rows with narrow widths.
    torch.manual_seed(2026)
    index = torch.randint(0, 1024, (1024,), device="cuda")
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for width in (128, 256, 512):
            src = torch.randn(1024, width, device="cuda", dtype=dtype)
            expected = src.index_select(0, index)
            out = torch.empty_like(expected)
            index_select_out(src, 0, index, out)
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            torch.testing.assert_close(index_select(src, 0, index), expected, atol=0, rtol=0)


def test_index_select_invalid_row_does_not_skip_valid_rows() -> None:
    src = torch.arange(16 * 128, device="cuda", dtype=torch.float32).view(16, 128)
    index = torch.tensor([-1, 1, 2, 3, 4, 5, 6, 7], device=src.device)
    out = torch.full((index.numel(), src.size(1)), -1.0, device=src.device)

    index_select_out(src, 0, index, out)

    torch.testing.assert_close(out[0], torch.full_like(out[0], -1.0))
    torch.testing.assert_close(out[1:], torch.index_select(src, 0, index[1:]))
    assert index_select(src, 0, index[:0]).shape == (0, src.size(1))


if __name__ == "__main__":
    test_index_select()
    print("All index_select checks passed.")
