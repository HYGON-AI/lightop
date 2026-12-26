# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for gfx938 fused KDA RMSNorm(HD=128) + sigmoid gate + per-token INT8 quant."""

import pytest
import torch

import lightop.norm
import lightop.norm.rms_norm_gated_quant as kda_mod
from lightop.norm import (
    can_use_rms_norm_gated_sigmoid_quant_int8,
    prepare_rms_norm_gated_sigmoid_quant_int8,
    rms_norm_gated_sigmoid_quant_int8,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _torch_ref(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float):
    heads = x.shape[-2]
    width = heads * 128
    rows = x.numel() // width
    if rows == 0:
        return (
            torch.empty((0, width), device=x.device, dtype=torch.int8),
            torch.empty((0, 1), device=x.device, dtype=torch.float32),
        )
    xf = x.reshape(rows, heads, 128).float()
    gf = gate.reshape(rows, heads, 128).float()
    wf = weight.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (xf * inv * wf * torch.sigmoid(gf)).to(torch.bfloat16).reshape(rows, width)
    yf = y.float()
    absmax = yf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    scales = absmax / 127.0
    q = torch.round(yf * (127.0 / absmax)).clamp(-127, 127).to(torch.int8)
    return q, scales


def test_public_exports() -> None:
    for name in (
        "can_use_rms_norm_gated_sigmoid_quant_int8",
        "prepare_rms_norm_gated_sigmoid_quant_int8",
        "rms_norm_gated_sigmoid_quant_int8",
    ):
        assert name in lightop.norm.__all__
        assert hasattr(lightop.norm, name)


@pytest.mark.parametrize(
    "heads,mode",
    [(12, 0), (12, 1), (12, 2), (12, 4), (24, 1), (48, 1), (96, 1)],
)
def test_kda_rms_norm_gated_quant_all_heads(heads: int, mode: int) -> None:
    _require_gfx938()
    torch.manual_seed(1000 + heads * 10 + mode)
    weight = torch.randn((128,), device="cuda", dtype=torch.bfloat16)

    for shape in ((0, heads, 128), (1, heads, 128), (19, heads, 128), (2, 7, heads, 128)):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        assert can_use_rms_norm_gated_sigmoid_quant_int8(x, gate, weight, 1e-6, mode=mode)

        q, scales = rms_norm_gated_sigmoid_quant_int8(x, gate, weight, 1e-6, mode=mode)
        q_ref, s_ref = _torch_ref(x, gate, weight, 1e-6)
        torch.cuda.synchronize()

        assert q.shape == q_ref.shape and q.dtype == torch.int8
        assert scales.shape == s_ref.shape and scales.dtype == torch.float32
        if q.numel() > 0:
            s_rel = ((scales - s_ref).abs() / s_ref.abs().clamp_min(1e-12)).max().item()
            q_diff = (q.int() - q_ref.int()).abs()
            exact = (q_diff == 0).float().mean().item()
            assert s_rel <= 1e-2, f"heads={heads} mode={mode} shape={shape} s_rel={s_rel}"
            assert q_diff.max().item() <= 1, f"heads={heads} mode={mode} q_max={q_diff.max().item()}"
            assert exact >= 0.995, f"heads={heads} mode={mode} exact={exact}"


def test_kda_rms_norm_gated_quant_edge_values() -> None:
    _require_gfx938()
    torch.manual_seed(77)
    heads = 12
    weight = torch.ones((128,), device="cuda", dtype=torch.bfloat16)
    x = torch.randn((6, heads, 128), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((6, heads, 128), device="cuda", dtype=torch.bfloat16)

    x[0].zero_()
    gate[1].zero_()
    gate[2].fill_(50.0)
    gate[3].fill_(-50.0)
    x[4].fill_(1e-4)
    x[5].fill_(1e3)

    q, scales = rms_norm_gated_sigmoid_quant_int8(x, gate, weight, 1e-6)
    q_ref, s_ref = _torch_ref(x, gate, weight, 1e-6)
    torch.cuda.synchronize()

    assert torch.isfinite(scales).all()
    assert (q[0] == 0).all()
    assert (q[3] == 0).all()
    s_rel = ((scales - s_ref).abs() / s_ref.abs().clamp_min(1e-12)).max().item()
    assert s_rel <= 1e-2
    assert (q.int() - q_ref.int()).abs().max().item() <= 1


def test_kda_rms_norm_gated_quant_rejects_invalid_inputs() -> None:
    _require_gfx938()
    x = torch.randn((4, 12, 128), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((4, 12, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    assert can_use_rms_norm_gated_sigmoid_quant_int8(x, gate, w, 1e-6)

    buf = torch.randn((4 * 12 * 128 + 8,), device="cuda", dtype=torch.bfloat16)
    x_unaligned = buf[1 : 1 + 4 * 12 * 128].view(4, 12, 128)
    assert x_unaligned.is_contiguous() and x_unaligned.data_ptr() % 16 != 0

    bad_calls = [
        (x.cpu(), gate.cpu(), w.cpu(), 1e-6, 1),
        (x.float(), gate.float(), w.float(), 1e-6, 1),
        (x.half(), gate.half(), w.half(), 1e-6, 1),
        (x.transpose(1, 2), gate, w, 1e-6, 1),
        (x, gate.transpose(1, 2), w, 1e-6, 1),
        (x.reshape(4, 12 * 128), gate.reshape(4, 12 * 128), w, 1e-6, 1),
        (torch.randn((4, 12, 64), device="cuda", dtype=torch.bfloat16), torch.randn((4, 12, 64), device="cuda", dtype=torch.bfloat16), torch.randn((64,), device="cuda", dtype=torch.bfloat16), 1e-6, 1),
        (torch.randn((4, 16, 128), device="cuda", dtype=torch.bfloat16), torch.randn((4, 16, 128), device="cuda", dtype=torch.bfloat16), w, 1e-6, 1),
        (x, torch.randn((2, 12, 128), device="cuda", dtype=torch.bfloat16), w, 1e-6, 1),
        (x, gate, torch.randn((64,), device="cuda", dtype=torch.bfloat16), 1e-6, 1),
        (x, gate, w, 0.0, 1),
        (x, gate, w, -1e-6, 1),
        (x, gate, w, float("nan"), 1),
        (x, gate, w, float("inf"), 1),
        (x, gate, w, True, 1),
        (x, gate, w, 1e-6, 3),
        (x, gate, w, 1e-6, 5),
        (x, gate, w, 1e-6, -1),
        (x, gate, w, 1e-6, True),
        (torch.randn((4, 24, 128), device="cuda", dtype=torch.bfloat16), torch.randn((4, 24, 128), device="cuda", dtype=torch.bfloat16), w, 1e-6, 2),
        (torch.randn((4, 24, 128), device="cuda", dtype=torch.bfloat16), torch.randn((4, 24, 128), device="cuda", dtype=torch.bfloat16), w, 1e-6, 4),
        (x_unaligned, gate, w, 1e-6, 1),
    ]
    for bx, bg, bw, beps, bmode in bad_calls:
        assert not can_use_rms_norm_gated_sigmoid_quant_int8(bx, bg, bw, beps, mode=bmode)
        with pytest.raises(ValueError):
            rms_norm_gated_sigmoid_quant_int8(bx, bg, bw, beps, mode=bmode)


def test_kda_rms_norm_gated_quant_capture_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()

    kda_mod._launch_fn.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_rms_norm_gated_sigmoid_quant_int8"):
        kda_mod._launch_fn()


@pytest.mark.parametrize("mode", [0, 1, 2, 4])
def test_kda_rms_norm_gated_quant_cuda_graph_replay(mode: int) -> None:
    _require_gfx938()

    prepare_rms_norm_gated_sigmoid_quant_int8()
    x_buf = torch.randn((1, 65, 12, 128), device="cuda", dtype=torch.bfloat16)
    g_buf = torch.randn((1, 65, 12, 128), device="cuda", dtype=torch.bfloat16)
    w_buf = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_out, s_out = rms_norm_gated_sigmoid_quant_int8(
            x_buf, g_buf, w_buf, 1e-6, mode=mode
        )

    nx = torch.randn_like(x_buf)
    ng = torch.randn_like(g_buf)
    x_buf.copy_(nx)
    g_buf.copy_(ng)
    graph.replay()
    q_eager, s_eager = rms_norm_gated_sigmoid_quant_int8(
        nx, ng, w_buf, 1e-6, mode=mode
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(q_out, q_eager, rtol=0, atol=0)
    torch.testing.assert_close(s_out, s_eager, rtol=0, atol=0)


def test_kda_gated_quant_uses_input_device_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KDA launch must enter with torch.cuda.device(x.device) when current_device differs."""
    _require_gfx938()
    import lightop.norm.rms_norm_gated_quant as kda_mod

    seen_devs = []
    active_dev = [1]

    class _SpyDevice:
        def __init__(self, d):
            self._d = d
            self._prev = None

        def __enter__(self):
            self._prev = active_dev[0]
            active_dev[0] = torch.device(self._d).index
            return self

        def __exit__(self, *exc):
            active_dev[0] = self._prev
            return False

    x = torch.randn((1, 16, 12, 128), device="cuda:0", dtype=torch.bfloat16)
    g = torch.randn_like(x)
    w = torch.randn((128,), device="cuda:0", dtype=torch.bfloat16)

    def _spy_launch():
        seen_devs.append(active_dev[0])
        return lambda *args: 0

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(kda_mod, "_launch_fn", _spy_launch)
    kda_mod.rms_norm_gated_sigmoid_quant_int8(x, g, w, 1e-6, mode=1)
    assert seen_devs == [0]
    monkeypatch.undo()

    if torch.cuda.device_count() >= 2:
        props1 = torch.cuda.get_device_properties(1)
        if getattr(props1, "gcnArchName", "").split(":")[0] == "gfx938":
            with torch.cuda.device(1):
                x1 = torch.randn((1, 16, 12, 128), device="cuda:1", dtype=torch.bfloat16)
                g1 = torch.randn_like(x1)
                w1 = torch.randn((128,), device="cuda:1", dtype=torch.bfloat16)
                q_ref, s_ref = kda_mod.rms_norm_gated_sigmoid_quant_int8(x1, g1, w1, 1e-6, mode=1)
                torch.cuda.synchronize(1)
            with torch.cuda.device(0):
                q_cross, s_cross = kda_mod.rms_norm_gated_sigmoid_quant_int8(x1, g1, w1, 1e-6, mode=1)
            torch.cuda.synchronize(1)
            torch.testing.assert_close(q_cross, q_ref, rtol=0, atol=0)
            torch.testing.assert_close(s_cross, s_ref, rtol=0, atol=0)


def _ref_rank_major(t: torch.Tensor, padded_rows: int, cp_size: int) -> torch.Tensor:
    out = t.new_zeros((padded_rows, *t.shape[1:]))
    if t.shape[0]:
        out[: t.shape[0]] = t
    return out.reshape(padded_rows // cp_size, cp_size, *t.shape[1:]).transpose(0, 1).reshape(padded_rows, *t.shape[1:]).contiguous()


@pytest.mark.parametrize(
    "heads,mode",
    [(12, 0), (12, 1), (12, 2), (12, 4), (24, 1), (48, 1), (96, 1)],
)
def test_kda_rms_norm_gated_quant_cp_rank_major_zero_bit(heads: int, mode: int) -> None:
    _require_gfx938()
    torch.manual_seed(2026 + heads * 10 + mode)
    weight = torch.randn((128,), device="cuda", dtype=torch.bfloat16)

    cases = (
        (64, 8, 64),
        (61, 8, 64),
        (1, 8, 8),
        (0, 8, 8),
        (13, 4, 20),
        (19, 8, None),
    )
    for rows, cp_size, padded_rows in cases:
        x = torch.randn((1, rows, heads, 128), device="cuda", dtype=torch.bfloat16)
        gate = torch.randn((1, rows, heads, 128), device="cuda", dtype=torch.bfloat16)
        assert can_use_rms_norm_gated_sigmoid_quant_int8(
            x, gate, weight, 1e-6, mode=mode, cp_size=cp_size, padded_rows=padded_rows
        )
        q_rm, s_rm = rms_norm_gated_sigmoid_quant_int8(
            x, gate, weight, 1e-6, mode=mode, cp_size=cp_size, padded_rows=padded_rows
        )
        q_seq, s_seq = rms_norm_gated_sigmoid_quant_int8(
            x, gate, weight, 1e-6, mode=mode
        )
        exp_padded = (
            ((rows + cp_size - 1) // cp_size) * cp_size
            if padded_rows is None
            else padded_rows
        )
        q_exp = _ref_rank_major(q_seq, exp_padded, cp_size)
        s_exp = _ref_rank_major(s_seq, exp_padded, cp_size)
        torch.cuda.synchronize()
        torch.testing.assert_close(q_rm, q_exp, rtol=0, atol=0)
        torch.testing.assert_close(s_rm, s_exp, rtol=0, atol=0)


def test_kda_rms_norm_gated_quant_cp_rank_major_rejects_invalid() -> None:
    _require_gfx938()
    x = torch.randn((1, 13, 12, 128), device="cuda", dtype=torch.bfloat16)
    g = torch.randn_like(x)
    w = torch.randn((128,), device="cuda", dtype=torch.bfloat16)

    for cp_size, padded_rows in (
        (0, None),
        (-2, None),
        (True, None),
        (8, 8),
        (8, 13),
        (8, 18),
        (8, True),
    ):
        assert not can_use_rms_norm_gated_sigmoid_quant_int8(
            x, g, w, 1e-6, cp_size=cp_size, padded_rows=padded_rows
        )
        with pytest.raises(ValueError):
            rms_norm_gated_sigmoid_quant_int8(
                x, g, w, 1e-6, cp_size=cp_size, padded_rows=padded_rows
            )


def test_kda_rms_norm_gated_quant_cp_rank_major_cuda_graph() -> None:
    _require_gfx938()
    prepare_rms_norm_gated_sigmoid_quant_int8()
    x_buf = torch.randn((1, 65, 12, 128), device="cuda", dtype=torch.bfloat16)
    g_buf = torch.randn((1, 65, 12, 128), device="cuda", dtype=torch.bfloat16)
    w_buf = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_out, s_out = rms_norm_gated_sigmoid_quant_int8(
            x_buf, g_buf, w_buf, 1e-6, mode=1, cp_size=8, padded_rows=72
        )

    nx = torch.randn_like(x_buf)
    ng = torch.randn_like(g_buf)
    x_buf.copy_(nx)
    g_buf.copy_(ng)
    graph.replay()
    q_eager, s_eager = rms_norm_gated_sigmoid_quant_int8(
        nx, ng, w_buf, 1e-6, mode=1, cp_size=8, padded_rows=72
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(q_out, q_eager, rtol=0, atol=0)
    torch.testing.assert_close(s_out, s_eager, rtol=0, atol=0)
