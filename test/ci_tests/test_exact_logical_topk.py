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
        # Stable descending sort on monotone keys preserves ascending col order on ties
        picked = torch.sort(ordered[r, :n], descending=True, stable=True).indices[:k]
        out[r] = picked.sort().values.to(torch.int32)
    return out


def _assert_set_exact(
    got: torch.Tensor,
    ref_sorted: torch.Tensor,
    ends: torch.Tensor,
    width: int,
) -> None:
    got_c = got.detach().cpu()
    ref_c = ref_sorted.detach().cpu()
    ends_c = ends.detach().cpu()
    # Strictly reject bogus negative values (e.g. -2); only -1 is valid padding.
    assert not bool((got_c < -1).any()), f"Unexpected negative ID < -1: min={got_c.min().item()}"
    k = got_c.shape[1]
    for r in range(got_c.shape[0]):
        n = min(max(0, int(ends_c[r].item())), width)
        valid_cnt = min(n, k)
        row = got_c[r]
        pad_mask = row == -1
        assert int(pad_mask.sum().item()) == k - valid_cnt
        if valid_cnt > 0:
            valid = row[~pad_mask]
            assert int(valid.min().item()) >= 0 and int(valid.max().item()) < n
    got_sorted = torch.where(got_c >= 0, got_c, 2147483647).sort(dim=-1).values
    got_sorted = torch.where(got_sorted < 2147483647, got_sorted, -1)
    torch.testing.assert_close(got_sorted, ref_c, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,width,stride,k",
    [
        (0, 64, 64, 16),
        (10, 128, 128, 32),          # n <= Capacity
        (10, 3584, 3584, 512),       # n == Capacity
        (10, 3800, 3800, 512),       # Capacity < n < Samples -> fallback
        (10, 8192, 8224, 1024),      # padded stride, aligned
        (10, 8193, 8195, 1024),      # unaligned odd stride -> scalar fallback
        (16, 32768, 33280, 1024),    # large N typical prefill
        (10, 131072, 131584, 1024),  # 256K production key width
        (4, 8192, 8192, 4096),       # k > Capacity -> full radix fallback
    ],
)
def test_exact_logical_topk_shapes_and_distributions(
    rows: int, width: int, stride: int, k: int
) -> None:
    _require_gfx938()
    torch.manual_seed(8100 + width + k)
    buf = torch.randn((rows, stride), device="cuda", dtype=torch.float32)
    if rows >= 10:
        buf[0].zero_()                              # non-empty all +0.0 long row!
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
    if rows >= 10:
        # Row 0 stays full width (ends[0] == width) so all-zero long row is tested!
        ends[7] = min(k // 2, width)  # n < k -> -1 padding
        ends[8] = 0                   # empty row -> all -1 padding
        ends[9] = -5                  # negative end clamped to 0 -> all -1 padding

    assert can_use_exact_logical_topk(logits, ends, k)
    got = exact_logical_topk(logits, ends, k)
    torch.cuda.synchronize()
    assert got.shape == (rows, k) and got.dtype == torch.int32
    if rows > 0:
        ref = _ref_exact_logical_topk(logits, ends, k)
        _assert_set_exact(got, ref, ends, width)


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

    # Strided overlap detection: logits = buf[:, :512] has numel = 8192 floats,
    # while physical span covers [0, 15 * 1024 + 512) = [0, 15872) floats.
    # Placing out at buf[10:11, :] (offset 10240..11264) sits past numel*4 yet overlaps physically!
    strided_buf = torch.randn((16, 1024), device="cuda", dtype=torch.float32)
    strided_logits = strided_buf[:, :512]
    strided_out = strided_buf[10:11, :].view(torch.int32).reshape(16, 64)
    assert not can_use_exact_logical_topk(strided_logits, ends, 64, out=strided_out)

    # CUDA Graph capture, replay #1, then in-place mutate logits + ends and replay #2
    ref1 = exact_logical_topk(logits, ends, 1024)
    out_g = torch.full((16, 1024), -2, device="cuda", dtype=torch.int32)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        exact_logical_topk(logits, ends, 1024, out=out_g)
    g.replay()
    torch.cuda.synchronize()
    ref1_sorted = torch.where(ref1 >= 0, ref1, 2147483647).sort(dim=-1).values
    ref1_sorted = torch.where(ref1_sorted < 2147483647, ref1_sorted, -1)
    _assert_set_exact(out_g, ref1_sorted, ends, 8192)

    # Mutate logits & ends in-place (include ReLU 99% zero plateau and ends < k)
    new_logits = torch.randn_like(logits)
    new_logits[0].zero_()
    new_logits[1] = torch.relu(new_logits[1] - 2.3)
    logits.copy_(new_logits)
    ends.copy_(torch.tensor([8192, 8192, 500, 0] + [8192] * 12, device="cuda", dtype=torch.int32))
    out_g.fill_(-2)
    g.replay()
    ref2 = _ref_exact_logical_topk(logits, ends, 1024)
    torch.cuda.synchronize()
    _assert_set_exact(out_g, ref2, ends, 8192)
    assert not torch.equal(ref1_sorted.cpu(), ref2.cpu())
