#!/usr/bin/env python3
"""Accuracy: lightop.reduce_max vs torch.max(dim=-1)."""
from __future__ import annotations

import pytest
import torch
from lightop import reduce_max


def _tol(dtype: torch.dtype):
    if dtype == torch.float32:
        return 1e-4, 1e-4
    return 1e-2, 1e-2


def test_reduce_max() -> None:
    assert torch.cuda.is_available()
    torch.manual_seed(3)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        # The 1024-row cases come from xpu-perf NMZ e2892de.
        for rows, cols in ((64, 8192), (128, 4096), (1, 1024), (1024, 128), (1024, 4096)):
            x = torch.randn(rows, cols, device="cuda", dtype=dtype)
            values, indices = reduce_max(x)
            ref_v, ref_i = torch.max(x, dim=-1)
            atol, rtol = _tol(dtype)
            max_abs = float((values.float() - ref_v.float()).abs().max())
            v_ok = torch.allclose(values.float(), ref_v.float(), atol=atol, rtol=rtol)
            i_ok = torch.equal(indices, ref_i)
            ok = v_ok and i_ok
            print(
                f"[{'PASS' if ok else 'FAIL'}] reduce_max dtype={dtype} "
                f"shape=({rows},{cols}) max_abs={max_abs:.6g} idx_match={i_ok} "
                f"(atol={atol}, rtol={rtol})"
            )
            assert ok, f"reduce_max dtype={dtype} max_abs={max_abs} idx_match={i_ok}"


def test_reduce_max_nan_propagation() -> None:
    """NaN must win over finite values across both vector and scalar reduction paths."""
    assert torch.cuda.is_available()
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        # 131 exercises vector + scalar tail; 128 exercises pure vector.
        for cols in (128, 131):
            x = torch.randn(4, cols, device="cuda", dtype=dtype)
            x[0, 0] = float("nan")
            x[1, cols // 2] = float("nan")
            x[2, cols - 1] = float("nan")
            x[3, :] = float("nan")
            values, indices = reduce_max(x)
            ref_v, ref_i = torch.max(x, dim=-1)
            assert torch.isnan(values).all(), f"expected all NaN for dtype={dtype}, cols={cols}"
            assert torch.isnan(ref_v).all()
            assert torch.equal(indices, ref_i), (
                f"reduce_max NaN index mismatch dtype={dtype} cols={cols}: "
                f"got={indices.tolist()} ref={ref_i.tolist()}"
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
