# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CI tests for gfx938 soft-clamp SwiGLU+INT8 and bit-exact stable sigmoid TopK."""

import pytest
import torch

import lightop.moe
import lightop.moe.soft_clamp_swiglu_quant as swiglu_mod
import lightop.moe.stable_routing as topk_mod
from lightop.moe import (
    can_use_soft_clamp_swiglu_quant_int8,
    can_use_stable_sigmoid_topk,
    is_soft_clamp_swiglu_quant_int8_prepared,
    is_stable_sigmoid_topk_prepared,
    prepare_soft_clamp_swiglu_quant_int8,
    prepare_stable_sigmoid_topk,
    soft_clamp_swiglu_quant_int8,
    stable_sigmoid_topk,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def test_public_exports() -> None:
    for name in (
        "can_use_soft_clamp_swiglu_quant_int8",
        "is_soft_clamp_swiglu_quant_int8_prepared",
        "prepare_soft_clamp_swiglu_quant_int8",
        "soft_clamp_swiglu_quant_int8",
        "can_use_stable_sigmoid_topk",
        "is_stable_sigmoid_topk_prepared",
        "prepare_stable_sigmoid_topk",
        "stable_sigmoid_topk",
    ):
        assert name in lightop.moe.__all__
        assert hasattr(lightop.moe, name)


@pytest.mark.parametrize(
    "out_width",
    sorted(swiglu_mod.SUPPORTED_SOFT_CLAMP_SWIGLU_OUTPUT_WIDTHS),
)
def test_soft_swiglu_quant_all_supported_widths(out_width: int) -> None:
    _require_gfx938()
    rows = 17
    in_width = 2 * out_width
    torch.manual_seed(100 + out_width)
    x = torch.randn((rows, in_width), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].fill_(1e-4)
    x[2].fill_(50.0)
    x[3].fill_(-50.0)
    x[4, 0] = 5.0
    x[4, out_width] = 5.0
    # NaN mixed row: finite elements must still determine row scale
    x[5].zero_()
    x[5, 0] = 5.0
    x[5, out_width] = 5.0
    x[5, 8] = float("nan")

    assert can_use_soft_clamp_swiglu_quant_int8(x, 10.0)
    q, scales = soft_clamp_swiglu_quant_int8(x, 10.0)
    torch.cuda.synchronize()
    assert q.shape == (rows, out_width) and q.dtype == torch.int8
    assert scales.shape == (rows, 1) and scales.dtype == torch.float32

    gate = 10.0 * torch.tanh(x[:, :out_width].float() / 10.0)
    up = 10.0 * torch.tanh(x[:, out_width:].float() / 10.0)
    y = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float()
    y_fin = torch.where(torch.isnan(y), torch.zeros_like(y), y)
    mx = y_fin.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    s_ref = mx / 127.0
    q_ref = torch.round(y_fin * (127.0 / mx)).clamp(-127, 127).to(torch.int8)

    assert torch.isfinite(scales).all()
    assert (q[0] == 0).all()
    # Row 5 finite positions must match reference scale & quant
    s5_rel = ((scales[5] - s_ref[5]).abs() / s_ref[5].abs().clamp_min(1e-12)).item()
    assert s5_rel <= 1e-3
    assert abs(int(q[5, 0].item()) - int(q_ref[5, 0].item())) <= 1

    # Compare all non-NaN rows
    non_nan_rows = [r for r in range(rows) if r != 5]
    s_rel = (
        (scales[non_nan_rows] - s_ref[non_nan_rows]).abs()
        / s_ref[non_nan_rows].abs().clamp_min(1e-12)
    ).max().item()
    q_diff = (q[non_nan_rows].int() - q_ref[non_nan_rows].int()).abs()
    assert s_rel <= 1e-3, f"out_width={out_width} s_rel={s_rel}"
    assert q_diff.max().item() <= 1, f"out_width={out_width} q_max={q_diff.max().item()}"
    assert (q_diff == 0).float().mean().item() >= 0.999


@pytest.mark.parametrize("rows,out_width,limit", [(0, 3072, 10.0), (0, 2688, 10.0), (256, 2688, 7.5), (256, 3072, 20.0), (2048, 2688, 10.0)])
def test_soft_swiglu_quant_edges_and_custom_limits(
    rows: int, out_width: int, limit: float
) -> None:
    _require_gfx938()
    torch.manual_seed(42 + rows + out_width)
    x = torch.randn((rows, 2 * out_width), device="cuda", dtype=torch.bfloat16)
    assert can_use_soft_clamp_swiglu_quant_int8(x, limit)
    q, scales = soft_clamp_swiglu_quant_int8(x, limit)
    torch.cuda.synchronize()
    assert q.shape == (rows, out_width) and q.dtype == torch.int8
    assert scales.shape == (rows, 1) and scales.dtype == torch.float32
    if rows == 0:
        return

    gate = limit * torch.tanh(x[:, :out_width].float() / limit)
    up = limit * torch.tanh(x[:, out_width:].float() / limit)
    y = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float()
    mx = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    s_ref = mx / 127.0
    q_ref = torch.round(y * (127.0 / mx)).clamp(-127, 127).to(torch.int8)

    s_rel = ((scales - s_ref).abs() / s_ref.abs().clamp_min(1e-12)).max().item()
    q_diff = (q.int() - q_ref.int()).abs()
    assert s_rel <= 1e-3
    assert q_diff.max().item() <= 1
    assert (q_diff == 0).float().mean().item() >= 0.999


def test_soft_swiglu_quant_rejects_invalid_and_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()
    valid = torch.randn((8, 6144), device="cuda", dtype=torch.bfloat16)
    buf = torch.randn((8 * 6144 + 8,), device="cuda", dtype=torch.bfloat16)
    unaligned = buf[1 : 1 + 8 * 6144].view(8, 6144)

    for bad, lim in [
        (valid.cpu(), 10.0),
        (valid.half(), 10.0),
        (valid.float(), 10.0),
        (valid[:, :3000].contiguous(), 10.0),  # unsupported width
        (valid.t(), 10.0),
        (valid.view(2, 4, 6144), 10.0),
        (unaligned, 10.0),
        (valid, 0.0),
        (valid, -10.0),
        (valid, float("nan")),
        (valid, float("inf")),
        (valid, True),
    ]:
        assert not can_use_soft_clamp_swiglu_quant_int8(bad, lim)
        with pytest.raises(ValueError):
            soft_clamp_swiglu_quant_int8(bad, lim)

    swiglu_mod._launch_fn.cache_clear()
    assert not is_soft_clamp_swiglu_quant_int8_prepared()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_soft_clamp_swiglu_quant_int8"):
        swiglu_mod._launch_fn()
    monkeypatch.undo()

    prepare_soft_clamp_swiglu_quant_int8()
    assert is_soft_clamp_swiglu_quant_int8_prepared()
    for in_w in (5376, 6144, 10752):
        x_buf = torch.randn((33, in_w), device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            q_out, s_out = soft_clamp_swiglu_quant_int8(x_buf, 10.0)
        nx = torch.randn_like(x_buf)
        x_buf.copy_(nx)
        g.replay()
        q_ref, s_ref = soft_clamp_swiglu_quant_int8(nx, 10.0)
        torch.cuda.synchronize()
        torch.testing.assert_close(q_out, q_ref, rtol=0, atol=0)
        torch.testing.assert_close(s_out, s_ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("renormalize", [False, True])
def test_stable_sigmoid_topk_bit_exact_ties_and_nan(
    dtype: torch.dtype, renormalize: bool
) -> None:
    _require_gfx938()
    M, E, K = 64, 576, 8

    # Empty batch check
    q0, i0 = stable_sigmoid_topk(
        torch.empty((0, E), device="cuda", dtype=dtype),
        torch.zeros((E,), device="cuda", dtype=torch.float32),
        K,
        renormalize=renormalize,
    )
    assert q0.shape == (0, K) and i0.shape == (0, K)

    # Tie at positions 7 & 8 (1.0625 repro)
    logits_tie = torch.zeros((M, E), device="cuda", dtype=dtype)
    logits_tie[:, 8] = 1.0625
    bias_tie = torch.full((E,), -2.0, device="cuda", dtype=torch.float32)
    bias_tie[:7] = 1.0
    bias_tie[7:9] = -logits_tie[0, 7:9].float().sigmoid()

    # Random + NaN + +/-Inf rows
    torch.manual_seed(9)
    logits_mix = torch.randn((M, E), device="cuda", dtype=dtype)
    bias_mix = torch.randn((E,), device="cuda", dtype=torch.float32) * 0.1
    logits_mix[0, 17] = float("nan")
    logits_mix[0, 3] = float("nan")
    logits_mix[1, 500] = float("inf")
    logits_mix[1, 501] = float("-inf")
    logits_mix[2, 10] = float("nan")
    logits_mix[2, 2] = float("inf")

    for name, logits, bias in [("tie", logits_tie, bias_tie), ("mix", logits_mix, bias_mix)]:
        scores = logits.float().sigmoid()
        _, sorted_ids = torch.sort(scores + bias.view(1, -1), dim=-1, descending=True, stable=True)
        ref_ids = sorted_ids[:, :K]
        ref_w = scores.gather(1, ref_ids)
        if renormalize:
            ref_w = ref_w / (ref_w.sum(-1, keepdim=True) + 1e-20)

        w, ids = stable_sigmoid_topk(logits, bias, K, renormalize=renormalize)
        torch.cuda.synchronize()
        torch.testing.assert_close(ids, ref_ids.to(torch.int32), rtol=0, atol=0)
        assert (torch.isnan(w) == torch.isnan(ref_w)).all()
        fin = ~torch.isnan(ref_w)
        if renormalize:
            torch.testing.assert_close(w[fin], ref_w[fin], rtol=1e-6, atol=1e-7)
        else:
            torch.testing.assert_close(w[fin], ref_w[fin], rtol=0, atol=0)
        if name == "tie":
            assert ids[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
            if renormalize:
                assert abs(w[0, 7].item() - 0.125) < 1e-6


def test_stable_sigmoid_topk_rejects_invalid_and_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()
    logits = torch.randn((16, 576), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((576,), device="cuda", dtype=torch.float32)

    for bl, bb, bk in [
        (logits.cpu(), bias.cpu(), 8),
        (logits.double(), bias, 8),
        (logits, bias.bfloat16(), 8),
        (logits[:, :512].contiguous(), bias[:512].contiguous(), 8),
        (logits.t(), bias, 8),
        (logits, bias[:256].contiguous(), 8),
        (logits, bias, 4),
        (logits, bias, True),
    ]:
        assert not can_use_stable_sigmoid_topk(bl, bb, bk)
        with pytest.raises(ValueError):
            stable_sigmoid_topk(bl, bb, bk)

    topk_mod._launch_fn.cache_clear()
    assert not is_stable_sigmoid_topk_prepared()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_stable_sigmoid_topk"):
        topk_mod._launch_fn()
    monkeypatch.undo()

    prepare_stable_sigmoid_topk()
    assert is_stable_sigmoid_topk_prepared()
    l_buf = torch.randn((33, 576), device="cuda", dtype=torch.bfloat16)
    b_buf = torch.randn((576,), device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        w_out, i_out = stable_sigmoid_topk(l_buf, b_buf, 8, renormalize=True)
    nl = torch.randn_like(l_buf)
    l_buf.copy_(nl)
    g.replay()
    w_ref, i_ref = stable_sigmoid_topk(nl, b_buf, 8, renormalize=True)
    torch.cuda.synchronize()
    torch.testing.assert_close(i_out, i_ref, rtol=0, atol=0)
    torch.testing.assert_close(w_out, w_ref, rtol=0, atol=0)
