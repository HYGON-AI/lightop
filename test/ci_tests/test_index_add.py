#!/usr/bin/env python3
"""Accuracy: lightop.index_add vs torch.index_add.

Duplicate indices use atomics; GPU fp16/bf16 accumulation order is
non-deterministic (see pytorch#91184). Align with community tests:
atol=rtol=1e-1 for half/bfloat16 on CUDA.
"""
from __future__ import annotations

import pytest
import torch
from lightop import index_add


def _tol(dtype: torch.dtype, device: str = "cuda"):
    # Low-precision types on GPU have non-deterministic accumulation order,
    # leading to larger rounding differences vs torch.index_add.
    # Community / PyTorch practice: atol=rtol=1e-1 for half/bf16 on CUDA.
    # See: https://github.com/pytorch/pytorch/issues/91184
    if device == "cuda" and dtype in (torch.float16, torch.bfloat16, torch.half):
        return 1e-1, 1e-1
    if dtype == torch.float32:
        return 1e-4, 1e-4
    return 1e-2, 1e-2


def test_index_add() -> None:
    assert torch.cuda.is_available()
    torch.manual_seed(6)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        dst = torch.randn(128, 512, device="cuda", dtype=dtype)
        src = torch.randn(64, 512, device="cuda", dtype=dtype)
        # unique
        idx_u = torch.randperm(128, device="cuda")[:64]
        got_u = index_add(dst, 0, idx_u, src, assume_unique=True)
        ref_u = dst.index_add(0, idx_u, src)
        max_abs_u = float((got_u.float() - ref_u.float()).abs().max())

        # duplicates (atomic add)
        idx_d = torch.randint(0, 128, (64,), device="cuda", dtype=torch.int64)
        got_d = index_add(dst, 0, idx_d, src, assume_unique=False)
        ref_d = dst.index_add(0, idx_d, src)
        atol, rtol = _tol(dtype, device="cuda")
        max_abs_d = float((got_d.float() - ref_d.float()).abs().max())
        ok_u = torch.allclose(got_u.float(), ref_u.float(), atol=atol, rtol=rtol)
        ok_d = torch.allclose(got_d.float(), ref_d.float(), atol=atol, rtol=rtol)
        ok = ok_u and ok_d
        print(
            f"[{'PASS' if ok else 'FAIL'}] index_add dtype={dtype} "
            f"unique_max_abs={max_abs_u:.6g} dup_max_abs={max_abs_d:.6g} "
            f"(atol={atol}, rtol={rtol})"
        )
        assert ok, (
            f"index_add dtype={dtype} unique={max_abs_u} dup={max_abs_d}"
        )


def test_index_add_nmz_shape() -> None:
    # xpu-perf NMZ e2892de: 1024 source/destination rows, width 128.
    torch.manual_seed(2026)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        src = torch.randn(1024, 128, device="cuda", dtype=dtype)
        dst = torch.randn_like(src)
        index = torch.randperm(1024, device="cuda")
        expected = dst.index_add(0, index, src)
        actual = index_add(dst, 0, index, src, assume_unique=True)
        atol, rtol = _tol(dtype, device="cuda")
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 HCUs")
def test_index_add_rejects_cross_device() -> None:
    dst = torch.zeros(16, 64, device="cuda:0", dtype=torch.float32)
    src = torch.ones(8, 64, device="cuda:1", dtype=torch.float32)
    idx = torch.arange(8, device="cuda:0", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="same device"):
        index_add(dst, 0, idx, src, assume_unique=False)


def test_index_add_probe_rejects_oob_index() -> None:
    """Uniqueness probe must bounds-check indices before writing to the bitset."""
    dst = torch.zeros(2048, 2048, device="cuda", dtype=torch.float32)
    src = torch.ones(1024, 2048, device="cuda", dtype=torch.float32)
    idx = torch.arange(1024, device="cuda", dtype=torch.int64)
    idx[7] = 2048  # OOB (>= dst_batch)
    with pytest.raises(RuntimeError, match="out of range"):
        index_add(dst, 0, idx, src, assume_unique=False)
    idx[7] = -1  # OOB (< 0)
    with pytest.raises(RuntimeError, match="out of range"):
        index_add(dst, 0, idx, src, assume_unique=False)


if __name__ == "__main__":
    test_index_add()
    print("All index_add checks passed.")
