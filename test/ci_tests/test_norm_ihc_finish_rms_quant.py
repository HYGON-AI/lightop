# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for gfx938 fused 4-stream iHC finish + RMSNorm + per-token INT8 quant."""

import pytest
import torch

import lightop.norm
import lightop.norm.ihc_finish_rms_quant as finish_mod
from lightop.norm import (
    can_use_ihc_finish_rms_quant_int8,
    ihc_finish_rms_quant_int8,
    is_ihc_finish_rms_quant_int8_prepared,
    prepare_ihc_finish_rms_quant_int8,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _make_inputs(rows: int, dim: int, seed: int):
    torch.manual_seed(seed)
    splits = (4 * dim) // 1024
    residual = torch.randn((rows, 4 * dim), device="cuda", dtype=torch.bfloat16)
    partial = torch.randn((rows, splits, 8), device="cuda", dtype=torch.float32) * 0.5
    squares = torch.rand((rows, splits), device="cuda", dtype=torch.float32) * 50.0 + 1.0
    scale = torch.tensor([0.25, 0.35], device="cuda", dtype=torch.float32)
    base = torch.linspace(-0.2, 0.2, 8, device="cuda", dtype=torch.float32)
    rms_weight = torch.randn((dim,), device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    return residual, partial, squares, scale, base, rms_weight


def _torch_ref(
    residual: torch.Tensor,
    partial: torch.Tensor,
    squares: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
    rms_norm_eps: float,
    *,
    round_mode: str = "away",
):
    rows, width = residual.shape
    dim = width // 4
    if rows == 0:
        return (
            residual.new_empty((0, dim), dtype=torch.bfloat16),
            residual.new_empty((0, 4), dtype=torch.float32),
            residual.new_empty((0, dim), dtype=torch.int8),
            residual.new_empty((0, 1), dtype=torch.float32),
        )
    inv = torch.rsqrt(squares.sum(dim=1, keepdim=True) / float(width) + rms_eps)
    logits = partial.sum(dim=1) * inv
    s_vec = torch.cat(
        [scale[0:1].expand(4), scale[1:2].expand(4)], dim=0
    ).unsqueeze(0)
    gates = torch.sigmoid(logits * s_vec + base[:8].unsqueeze(0))
    post = gates[:, 4:8] * magnitude
    pre = gates[:, 0:4] + hc_eps

    streams = residual.view(rows, 4, dim).float()
    mixed = (
        ((streams[:, 0] * pre[:, 0:1] + streams[:, 1] * pre[:, 1:2])
         + streams[:, 2] * pre[:, 2:3])
        + streams[:, 3] * pre[:, 3:4]
    ).to(torch.bfloat16).float()
    rstd = torch.rsqrt((mixed * mixed).sum(dim=1, keepdim=True) / float(dim) + rms_norm_eps)
    out_bf16 = (mixed * rstd * rms_weight.float().unsqueeze(0)).to(torch.bfloat16)

    nf = out_bf16.float()
    finite_abs = torch.where(torch.isnan(nf), torch.zeros_like(nf), nf.abs())
    absmax = finite_abs.amax(dim=1, keepdim=True).clamp(min=1e-10)
    out_s = absmax / 127.0
    scaled = nf * (127.0 / absmax)
    if round_mode == "away":
        r = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)
    else:
        r = torch.round(scaled)
    r = torch.where(torch.isnan(scaled), torch.zeros_like(r), r)
    out_q = r.clamp(-127.0, 127.0).to(torch.int8)
    return out_bf16, post, out_q, out_s


def test_public_exports() -> None:
    for name in (
        "can_use_ihc_finish_rms_quant_int8",
        "ihc_finish_rms_quant_int8",
        "is_ihc_finish_rms_quant_int8_prepared",
        "prepare_ihc_finish_rms_quant_int8",
    ):
        assert name in lightop.norm.__all__
        assert hasattr(lightop.norm, name)


def test_ihc_finish_rms_quant_zero_rows() -> None:
    _require_gfx938()
    args = _make_inputs(0, 7168, 10)
    assert can_use_ihc_finish_rms_quant_int8(*args, 1e-5, 1e-6, 2.0, 1e-5)
    out_b, post, out_q, out_s = ihc_finish_rms_quant_int8(*args, 1e-5, 1e-6, 2.0, 1e-5)
    assert out_b.shape == (0, 7168) and out_b.dtype == torch.bfloat16
    assert post.shape == (0, 4) and post.dtype == torch.float32
    assert out_q.shape == (0, 7168) and out_q.dtype == torch.int8
    assert out_s.shape == (0, 1) and out_s.dtype == torch.float32


@pytest.mark.parametrize(
    "dim,rows",
    [(7168, 1), (7168, 16), (7168, 128), (7168, 512), (1024, 32), (4096, 24)],
)
@pytest.mark.parametrize("round_mode", ["away", "even"])
def test_ihc_finish_rms_quant_accuracy_and_preallocated_out(
    dim: int, rows: int, round_mode: str
) -> None:
    _require_gfx938()
    args = _make_inputs(rows, dim, 3000 + dim + rows)
    out_buf = torch.empty((rows, dim), device="cuda", dtype=torch.bfloat16)

    out_b, post, out_q, out_s = ihc_finish_rms_quant_int8(
        *args, 1e-5, 1e-6, 2.0, 1e-5, out_bf16=out_buf, round_mode=round_mode
    )
    assert out_b.data_ptr() == out_buf.data_ptr()
    ref_b, ref_p, ref_q, ref_s = _torch_ref(
        *args, 1e-5, 1e-6, 2.0, 1e-5, round_mode=round_mode
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(post, ref_p, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out_b, ref_b, rtol=1e-2, atol=1e-2)
    s_rel = ((out_s - ref_s).abs() / ref_s.abs().clamp_min(1e-12)).max().item()
    assert s_rel <= 1e-2, f"dim={dim} rows={rows} mode={round_mode} s_rel={s_rel}"
    q_diff = (out_q.int() - ref_q.int()).abs()
    assert q_diff.max().item() <= 1, f"q_diff max={q_diff.max().item()}"
    assert (q_diff == 0).float().mean().item() >= 0.995


def test_ihc_finish_rms_quant_half_integer_rounding_and_nan_row() -> None:
    """Verify ties-away vs ties-to-even at exact +/-32.5 and NaN -> 0."""
    _require_gfx938()
    dim = 7168
    splits = 28
    # Construct inputs where mixed == rms_weight == 1 -> rstd ~ 1,
    # then set rms_weight so normed has exact absmax=127.0 and values +/-32.5.
    residual = torch.ones((2, 4 * dim), device="cuda", dtype=torch.bfloat16)
    partial = torch.zeros((2, splits, 8), device="cuda", dtype=torch.float32)
    squares = torch.ones((2, splits), device="cuda", dtype=torch.float32)
    scale = torch.zeros((2,), device="cuda", dtype=torch.float32)
    base = torch.zeros((8,), device="cuda", dtype=torch.float32)  # sigmoid(0)=0.5
    # With pre=0.5 per stream, 4 streams * 0.5 = 2.0 -> mixed == 2.0 everywhere
    # -> mean(mixed^2) = 4.0 -> with tiny rms_norm_eps=1e-12, rstd = 0.5 -> mixed*rstd = 1.0.
    rms_weight = torch.full((dim,), 32.5, device="cuda", dtype=torch.bfloat16)
    rms_weight[0] = 127.0
    rms_weight[1] = -32.5

    # Row 1 injects a NaN element into stream 0 col 2.
    residual[1, 2] = float("nan")

    out_b_a, _, q_a, s_a = ihc_finish_rms_quant_int8(
        residual, partial, squares, scale, base, rms_weight,
        1e-5, 0.0, 2.0, 1e-12, round_mode="away",
    )
    out_b_e, _, q_e, s_e = ihc_finish_rms_quant_int8(
        residual, partial, squares, scale, base, rms_weight,
        1e-5, 0.0, 2.0, 1e-12, round_mode="even",
    )
    torch.cuda.synchronize()

    assert s_a[0].item() == pytest.approx(1.0, rel=1e-5)
    assert s_e[0].item() == pytest.approx(1.0, rel=1e-5)
    assert q_a[0, 0].item() == 127
    assert q_a[0, 1].item() == -33
    assert q_a[0, 2].item() == 33
    assert q_e[0, 0].item() == 127
    assert q_e[0, 1].item() == -32
    assert q_e[0, 2].item() == 32
    # Row 1: NaN produces NaN rstd -> every normed elem is NaN -> quantized to 0 (never -127)
    assert (q_a[1] == 0).all()
    assert (q_e[1] == 0).all()
    assert torch.isnan(out_b_a[1]).all() and torch.isnan(out_b_e[1]).all()


def test_ihc_finish_rms_quant_rejects_invalid_inputs() -> None:
    _require_gfx938()
    res, part, sq, sc, ba, rw = _make_inputs(4, 7168, 55)
    assert can_use_ihc_finish_rms_quant_int8(res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5)

    bad_buf = torch.randn((4 * 28672 + 8,), device="cuda", dtype=torch.bfloat16)
    res_unaligned = bad_buf[1 : 1 + 4 * 28672].view(4, 28672)
    assert res_unaligned.is_contiguous() and res_unaligned.data_ptr() % 16 != 0

    bad_calls = [
        (res.cpu(), part.cpu(), sq.cpu(), sc.cpu(), ba.cpu(), rw.cpu(), 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res.float(), part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res_unaligned, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res[:, :4000].contiguous(), part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res, part[:, :20].contiguous(), sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res, part, sq[:, :20].contiguous(), sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res, part, sq, sc[:1], ba, rw, 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res, part, sq, sc, ba[:7], rw, 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res, part, sq, sc, ba, rw[:1024].contiguous(), 1e-5, 1e-6, 2.0, 1e-5, None, "away"),
        (res, part, sq, sc, ba, rw, 0.0, 1e-6, 2.0, 1e-5, None, "away"),
        (res, part, sq, sc, ba, rw, 1e-50, 1e-6, 2.0, 1e-5, None, "away"),
        (res, part, sq, sc, ba, rw, 1e-5, -1.0, 2.0, 1e-5, None, "away"),
        (res, part, sq, sc, ba, rw, 1e-5, 1e-6, -2.0, 1e-5, None, "away"),
        (res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 0.0, None, "away"),
        (res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-50, None, "away"),
        (res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, None, "nearest"),
        (res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, torch.empty((2, 7168), device="cuda", dtype=torch.bfloat16), "away"),
    ]
    for *c_args, out_b, rmode in bad_calls:
        assert not can_use_ihc_finish_rms_quant_int8(
            *c_args, out_bf16=out_b, round_mode=rmode
        )
        with pytest.raises(ValueError):
            ihc_finish_rms_quant_int8(*c_args, out_bf16=out_b, round_mode=rmode)


@pytest.mark.parametrize("dim", [7168, 1024])
def test_ihc_finish_rms_quant_rejects_overlapping_output_allows_disjoint(
    dim: int,
) -> None:
    """Reject any preallocated out_bf16 overlapping an input byte range,
    while allowing disjoint slices from the same backing allocation."""
    _require_gfx938()
    rows = 1024
    backing = torch.randn((rows + rows // 4, 4 * dim), device="cuda", dtype=torch.bfloat16)
    res = backing[:rows]
    _, part, sq, sc, ba, rw = _make_inputs(rows, dim, 42 + dim)

    # Reviewer P1 repro: different starting pointer, overlapping interior slice.
    overlap_mid = res[512:768].view(rows, dim)
    overlap_start = res[:256].view(rows, dim)
    overlap_end = res[768:1024].view(rows, dim)
    assert overlap_mid.data_ptr() != res.data_ptr()
    for bad_out in (overlap_mid, overlap_start, overlap_end):
        assert not can_use_ihc_finish_rms_quant_int8(
            res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, out_bf16=bad_out
        )
        with pytest.raises(ValueError):
            ihc_finish_rms_quant_int8(
                res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5, out_bf16=bad_out
            )

    # Also reject overlap with another input (rms_weight sharing backing storage).
    rw_shared = backing[rows, :dim]
    disjoint_same_backing = backing[rows : rows + rows // 4].view(rows, dim)
    assert not can_use_ihc_finish_rms_quant_int8(
        res, part, sq, sc, ba, rw_shared, 1e-5, 1e-6, 2.0, 1e-5,
        out_bf16=disjoint_same_backing,
    )

    # Disjoint slice of the same backing allocation MUST be allowed and exact.
    assert can_use_ihc_finish_rms_quant_int8(
        res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5,
        out_bf16=disjoint_same_backing,
    )
    ob_ref, p_ref, q_ref, s_ref = ihc_finish_rms_quant_int8(
        res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5
    )
    ob_dis, p_dis, q_dis, s_dis = ihc_finish_rms_quant_int8(
        res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5,
        out_bf16=disjoint_same_backing,
    )
    torch.cuda.synchronize()
    assert ob_dis.data_ptr() == disjoint_same_backing.data_ptr()
    torch.testing.assert_close(ob_dis, ob_ref, rtol=0, atol=0)
    torch.testing.assert_close(p_dis, p_ref, rtol=0, atol=0)
    torch.testing.assert_close(q_dis, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(s_dis, s_ref, rtol=0, atol=0)


def test_ihc_finish_rms_quant_capture_guard_and_cuda_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()
    finish_mod._launch_fn.cache_clear()
    assert not is_ihc_finish_rms_quant_int8_prepared()

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_ihc_finish_rms_quant_int8"):
        finish_mod._launch_fn()
    monkeypatch.undo()

    prepare_ihc_finish_rms_quant_int8()
    assert is_ihc_finish_rms_quant_int8_prepared()

    res, part, sq, sc, ba, rw = _make_inputs(64, 7168, 707)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ob_g, p_g, q_g, s_g = ihc_finish_rms_quant_int8(
            res, part, sq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5
        )

    nres, npart, nsq, _, _, _ = _make_inputs(64, 7168, 808)
    res.copy_(nres)
    part.copy_(npart)
    sq.copy_(nsq)
    graph.replay()
    ob_e, p_e, q_e, s_e = ihc_finish_rms_quant_int8(
        nres, npart, nsq, sc, ba, rw, 1e-5, 1e-6, 2.0, 1e-5
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(ob_g, ob_e, rtol=0, atol=0)
    torch.testing.assert_close(p_g, p_e, rtol=0, atol=0)
    torch.testing.assert_close(q_g, q_e, rtol=0, atol=0)
    torch.testing.assert_close(s_g, s_e, rtol=0, atol=0)


def test_ihc_finish_rms_quant_uses_input_device_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()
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

    args = _make_inputs(8, 7168, 19)

    def _spy_launch():
        seen_devs.append(active_dev[0])
        return lambda *a: 0

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(finish_mod, "_launch_fn", _spy_launch)
    ihc_finish_rms_quant_int8(*args, 1e-5, 1e-6, 2.0, 1e-5)
    assert seen_devs == [0]
    monkeypatch.undo()

    if torch.cuda.device_count() >= 2:
        props1 = torch.cuda.get_device_properties(1)
        if getattr(props1, "gcnArchName", "").split(":")[0] == "gfx938":
            with torch.cuda.device(1):
                args1 = _make_inputs(16, 7168, 99)
                ref = ihc_finish_rms_quant_int8(*args1, 1e-5, 1e-6, 2.0, 1e-5)
                torch.cuda.synchronize(1)
            with torch.cuda.device(0):
                cross = ihc_finish_rms_quant_int8(*args1, 1e-5, 1e-6, 2.0, 1e-5)
            torch.cuda.synchronize(1)
            for a, b in zip(cross, ref):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
