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


def _ref_soft_swiglu_quant(x: torch.Tensor, limit: float):
    from lightop.quant import per_token_quant_int8

    out_width = x.shape[1] // 2
    gate = limit * torch.tanh(x[:, :out_width].float() / limit)
    up = limit * torch.tanh(x[:, out_width:].float() / limit)
    y_bf16 = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    # Independent two-step LightOp per_token_quant_int8 reference (same IEEE mx/127.0f)
    q_lo, s_lo = per_token_quant_int8(y_bf16)
    y = y_bf16.float()
    y_fin = torch.where(torch.isnan(y), torch.zeros_like(y), y)
    mx = y_fin.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    s_torch = mx / 127.0
    return q_lo, s_lo, s_torch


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
    # NaN mixed row: finite positions drive scale, NaN position must quantize to 0
    x[5].zero_()
    x[5, 0] = 5.0
    x[5, out_width] = 5.0
    x[5, 1] = float("nan")
    x[5, out_width + 1] = 1.0

    assert can_use_soft_clamp_swiglu_quant_int8(x, 10.0)
    q, scales = soft_clamp_swiglu_quant_int8(x, 10.0)
    torch.cuda.synchronize()
    assert q.shape == (rows, out_width) and q.dtype == torch.int8
    assert scales.shape == (rows, 1) and scales.dtype == torch.float32

    q_ref, s_ref, s_torch = _ref_soft_swiglu_quant(x, 10.0)
    assert torch.isfinite(scales).all()
    assert (q[0] == 0).all()
    assert q[5, :4].tolist() == [127, 0, 0, 0]
    torch.testing.assert_close(scales, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(scales, s_torch, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)


@pytest.mark.parametrize("out_width", [3072, 5376])
def test_soft_swiglu_quant_bf16_midpoint_and_nan_regressions(out_width: int) -> None:
    """Cover reviewer P1 midpoint repros and P2 NaN->0 on both wave4 and block paths."""
    _require_gfx938()
    in_width = 2 * out_width

    # 1. Reviewer seed=5 stress test (covers rows 941 & 3142 BF16 midpoints at width 6144)
    torch.manual_seed(5)
    x_rand = (
        torch.randn((4096 if out_width == 3072 else 256, in_width), device="cuda", dtype=torch.float32)
        * 0.55
    ).bfloat16()
    q_ref, s_ref, s_torch = _ref_soft_swiglu_quant(x_rand, 10.0)
    q, s = soft_clamp_swiglu_quant_int8(x_rand, 10.0)
    torch.cuda.synchronize()
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_torch, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)

    # 2. Reviewer deterministic midpoint boundary: (3.8125, 1.75) peak vs (1.0, 0.5)
    x_det = torch.empty((128, in_width), device="cuda", dtype=torch.bfloat16)
    x_det[:, :out_width] = 1.0
    x_det[:, out_width:] = 0.5
    x_det[:, 0] = 3.8125
    x_det[:, out_width] = 1.75
    q_ref, s_ref, s_torch = _ref_soft_swiglu_quant(x_det, 10.0)
    q, s = soft_clamp_swiglu_quant_int8(x_det, 10.0)
    torch.cuda.synchronize()
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_torch, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)

    # 3. Reviewer P2 NaN mixed row: NaN column must quantize to 0, not -127
    x_nan = torch.zeros((128, in_width), device="cuda", dtype=torch.bfloat16)
    x_nan[:, 0] = 5.0
    x_nan[:, out_width] = 5.0
    x_nan[:, 1] = float("nan")
    x_nan[:, out_width + 1] = 1.0
    q_ref, s_ref, s_torch = _ref_soft_swiglu_quant(x_nan, 10.0)
    q, s = soft_clamp_swiglu_quant_int8(x_nan, 10.0)
    torch.cuda.synchronize()
    assert q[0, :4].tolist() == [127, 0, 0, 0]
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_torch, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,out_width,limit",
    [(0, 3072, 10.0), (0, 2688, 10.0), (256, 2688, 7.5), (256, 3072, 20.0), (2048, 2688, 10.0)],
)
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

    q_ref, s_ref, s_torch = _ref_soft_swiglu_quant(x, limit)
    torch.testing.assert_close(scales, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(scales, s_torch, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)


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
        (valid[:, :3000].contiguous(), 10.0),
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
    swiglu_mod._LUT_CACHE.clear()
    assert not is_soft_clamp_swiglu_quant_int8_prepared()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_soft_clamp_swiglu_quant_int8"):
        swiglu_mod._launch_fn()
    monkeypatch.undo()

    # Compiled library ready, but unmaterialized LUT must also reject capture
    swiglu_mod._launch_fn()
    assert not is_soft_clamp_swiglu_quant_int8_prepared(12.5)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_soft_clamp_swiglu_quant_int8"):
        swiglu_mod._get_luts(torch.cuda.current_device(), 12.5)
    monkeypatch.undo()

    prepare_soft_clamp_swiglu_quant_int8(10.0)
    assert is_soft_clamp_swiglu_quant_int8_prepared(10.0)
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
        _, sorted_ids = torch.sort(
            scores + bias.view(1, -1), dim=-1, descending=True, stable=True
        )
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


@pytest.mark.parametrize("out_width", [3072, 5376])
def test_soft_swiglu_quant_round_away_and_custom_luts(out_width: int) -> None:
    """Verify round_mode='away' (32.5->33, -32.5->-33) and custom FP32 LUTs."""
    _require_gfx938()
    in_width = 2 * out_width
    x = torch.ones((128, in_width), device="cuda", dtype=torch.bfloat16)
    x[:, out_width:] = 0.69921875
    x[:, out_width] = 2.796875

    q_even, s_even = soft_clamp_swiglu_quant_int8(x, 10.0, round_mode="even")
    q_away, s_away = soft_clamp_swiglu_quant_int8(x, 10.0, round_mode="away")
    torch.cuda.synchronize()
    torch.testing.assert_close(s_even, s_away, rtol=0, atol=0)
    assert q_even[0, :4].tolist() == [127, 32, 32, 32]
    assert q_away[0, :4].tolist() == [127, 33, 33, 33]

    # Negative tie: -32.5 -> -33 (away) vs -32 (even)
    x_neg = x.clone()
    x_neg[:, out_width + 1 :] = -0.69921875
    q_ne, _ = soft_clamp_swiglu_quant_int8(x_neg, 10.0, round_mode="even")
    q_na, _ = soft_clamp_swiglu_quant_int8(x_neg, 10.0, round_mode="away")
    torch.cuda.synchronize()
    assert q_ne[0, :4].tolist() == [127, -32, -32, -32]
    assert q_na[0, :4].tolist() == [127, -33, -33, -33]

    # Custom LUT validation & pass-through
    gl, ul = swiglu_mod._get_luts(torch.cuda.current_device(), 10.0)
    q_cust, s_cust = soft_clamp_swiglu_quant_int8(
        x, 10.0, round_mode="away", luts=(gl, ul)
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(q_cust, q_away, rtol=0, atol=0)
    torch.testing.assert_close(s_cust, s_away, rtol=0, atol=0)

    assert not can_use_soft_clamp_swiglu_quant_int8(x, 10.0, round_mode="invalid")
    assert not can_use_soft_clamp_swiglu_quant_int8(x, 10.0, luts=(gl[:10], ul))
    assert not can_use_soft_clamp_swiglu_quant_int8(x, 10.0, activation_mode="invalid")
    assert not can_use_soft_clamp_swiglu_quant_int8(
        x, 10.0, luts=(gl, ul), activation_mode="w4a8_triton"
    )
    with pytest.raises(ValueError):
        soft_clamp_swiglu_quant_int8(x, 10.0, round_mode="invalid")
    with pytest.raises(ValueError):
        soft_clamp_swiglu_quant_int8(x, 10.0, luts=(gl.half(), ul))
    with pytest.raises(ValueError):
        soft_clamp_swiglu_quant_int8(x, 10.0, activation_mode="invalid")
    with pytest.raises(ValueError):
        soft_clamp_swiglu_quant_int8(
            x, 10.0, luts=(gl, ul), activation_mode="w4a8_triton"
        )


@pytest.mark.parametrize("out_width", [384, 2688, 3072, 5376, 10752])
@pytest.mark.parametrize("limit", [7.5, 10.0, 20.0])
def test_soft_swiglu_quant_w4a8_triton_nolut_bit_exact(
    out_width: int, limit: float
) -> None:
    """Verify no-LUT activation_mode='w4a8_triton' matches Triton 2*sigmoid-1 bit-exact."""
    _require_gfx938()
    import triton
    import triton.language as tl

    @triton.jit
    def _w4a8_lut_k(GateOut, UpOut, lim_val, inv_lim):
        offs = tl.program_id(0) * 256 + tl.arange(0, 256)
        raw = offs.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        v = lim_val * (2.0 * tl.sigmoid(2.0 * raw * inv_lim) - 1.0)
        tl.store(GateOut + offs, v * tl.sigmoid(v))
        tl.store(UpOut + offs, v)

    gate_lut = torch.empty(65536, device="cuda", dtype=torch.float32)
    up_lut = torch.empty(65536, device="cuda", dtype=torch.float32)
    _w4a8_lut_k[(256,)](gate_lut, up_lut, float(limit), 1.0 / float(limit), num_warps=4)

    in_width = 2 * out_width
    torch.manual_seed(17 + out_width)
    x = (torch.randn((128, in_width), device="cuda", dtype=torch.float32) * 1.5).bfloat16().contiguous()
    # Deterministic 32.5 -> 33 / -32.5 -> -33 and mixed-NaN rows
    x[0].fill_(1.0)
    x[0, out_width:] = 0.69921875
    x[0, out_width] = 2.796875
    x[1].zero_()
    x[1, 0] = 5.0
    x[1, out_width] = 5.0
    x[1, 1] = float("nan")
    x[1, out_width + 1] = 1.0
    x[2].zero_()

    swiglu_mod._LUT_CACHE.clear()
    prepare_soft_clamp_swiglu_quant_int8(limit, activation_mode="w4a8_triton")
    assert is_soft_clamp_swiglu_quant_int8_prepared(limit, activation_mode="w4a8_triton")
    assert (torch.cuda.current_device(), float(limit)) not in swiglu_mod._LUT_CACHE

    for round_mode in ("away", "even"):
        q_lut, s_lut = soft_clamp_swiglu_quant_int8(
            x, limit, round_mode=round_mode, luts=(gate_lut, up_lut), activation_mode="tanh"
        )
        q_alu, s_alu = soft_clamp_swiglu_quant_int8(
            x, limit, round_mode=round_mode, activation_mode="w4a8_triton"
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(s_alu, s_lut, rtol=0, atol=0)
        torch.testing.assert_close(q_alu, q_lut, rtol=0, atol=0)
        assert q_alu[1, :4].tolist() == [127, 0, 0, 0]
        assert (q_alu[2] == 0).all()
        if limit == 10.0 and round_mode == "away":
            assert q_alu[0, :4].tolist() == [127, 33, 33, 33]

    # Exhaustive 65536 BF16 sweep on width=3072 (covers every possible BF16 bit pattern)
    if out_width == 3072:
        bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
        # Pad 65536 to 22 * 3072 = 67584
        pad = torch.zeros(22 * 3072 - 65536, device="cuda", dtype=torch.uint16)
        all_bf16 = torch.cat([bits, pad]).view(torch.bfloat16).view(22, 3072)
        x_all = torch.cat([all_bf16, all_bf16.flip(1)], dim=1).contiguous()
        q_lut, s_lut = soft_clamp_swiglu_quant_int8(
            x_all, limit, round_mode="away", luts=(gate_lut, up_lut), activation_mode="tanh"
        )
        q_alu, s_alu = soft_clamp_swiglu_quant_int8(
            x_all, limit, round_mode="away", activation_mode="w4a8_triton"
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(s_alu, s_lut, rtol=0, atol=0)
        torch.testing.assert_close(q_alu, q_lut, rtol=0, atol=0)

        # CUDA graph capture & replay without LUT allocation
        buf = torch.randn((33, 6144), device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            qg, sg = soft_clamp_swiglu_quant_int8(
                buf, limit, round_mode="away", activation_mode="w4a8_triton"
            )
        nb = torch.randn_like(buf)
        buf.copy_(nb)
        g.replay()
        qr, sr = soft_clamp_swiglu_quant_int8(
            nb, limit, round_mode="away", activation_mode="w4a8_triton"
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(qg, qr, rtol=0, atol=0)
        torch.testing.assert_close(sg, sr, rtol=0, atol=0)


def test_stable_sigmoid_topk_renormalize_wide_dynamic_range_tolerance() -> None:
    """Reviewer P3 single-row wide dynamic-range case: IDs & unnorm bit-exact, renorm within rtol=1e-6, atol=1e-7."""
    _require_gfx938()
    x = torch.zeros((2048, 576), dtype=torch.bfloat16, device="cuda")
    x[:, :8] = torch.tensor(
        [-3.546875, -5.59375, -1.375, -4.84375, -4.84375, -7.03125, -7.71875, -7.09375],
        device="cuda",
    )
    bias = torch.full((576,), -10.0, device="cuda")
    bias[:8] = torch.arange(8, 0, -1, device="cuda") * 2.0

    w_raw, ids_raw = stable_sigmoid_topk(x, bias, 8, renormalize=False)
    w_ren, ids_ren = stable_sigmoid_topk(x, bias, 8, renormalize=True)
    torch.cuda.synchronize()

    v = x.float().sigmoid().gather(1, ids_ren.long())
    ref = v / (v.sum(-1, keepdim=True) + 1e-20)
    assert ids_raw[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    torch.testing.assert_close(ids_raw, ids_ren, rtol=0, atol=0)
    torch.testing.assert_close(w_raw, v, rtol=0, atol=0)
    torch.testing.assert_close(w_ren, ref, rtol=1e-6, atol=1e-7)
