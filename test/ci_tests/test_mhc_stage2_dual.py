# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CI tests for pre-compiled mhc_stage2_dual kernel and Python bindings."""

import pytest
import torch


def _require_gfx938():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("ROCm/HIP device required")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    if arch.split(":", 1)[0] != "gfx938":
        pytest.skip(f"mhc_stage2_dual requires gfx938, got {arch!r}")


def _ref_stage2_dual(
    part_mix,
    part_sq,
    scale,
    base,
    layer_in=None,
    norm_w=None,
    rms_eps=1e-20,
    hc_eps=1e-6,
    post_mult=2.0,
    norm_eps=1e-6,
    iters=20,
    emit_int8=False,
):
    mix = part_mix.float().sum(dim=0)
    sq = part_sq.float().sum(dim=0)
    inv_rms = torch.rsqrt(sq * (1.0 / 20480.0) + rms_eps)[:, None]

    pre = torch.sigmoid(mix[:, :4] * inv_rms * scale[0].float() + base[:4].float()) + hc_eps
    post = (post_mult * torch.sigmoid(mix[:, 4:8] * inv_rms * scale[1].float() + base[4:8].float())).unsqueeze(-1)

    h = (mix[:, 8:24] * inv_rms * scale[2].float() + base[8:24].float()).reshape(-1, 4, 4)
    row_max = h.max(dim=-1, keepdim=True).values
    mat = torch.exp(h - row_max)
    mat = mat / mat.sum(dim=-1, keepdim=True) + hc_eps
    mat = mat / (mat.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(1, iters):
        mat = mat / (mat.sum(dim=-1, keepdim=True) + hc_eps)
        mat = mat / (mat.sum(dim=-2, keepdim=True) + hc_eps)

    y_out = None
    q_out = None
    q_scales = None
    if norm_w is not None:
        x_f = layer_in.float()
        r = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
        y_out = (x_f * r * norm_w.float()).to(torch.bfloat16)
        if emit_int8:
            absmax = y_out.abs().float().amax(dim=-1, keepdim=True)
            q_scales = absmax / 127.0
            inv_scale = torch.where(absmax == 0.0, torch.zeros_like(absmax), 127.0 / absmax)
            q_out = torch.round(y_out.float() * inv_scale).clamp(-128, 127).to(torch.int8)
    return pre, post, mat, y_out, q_out, q_scales


def test_stage2_dual_binding_has_no_dead_focused_fallback():
    import lightop.attention.mhc as mhc_mod

    assert callable(mhc_mod.mhc_stage2_dual)
    assert callable(mhc_mod.supports_mhc_stage2_dual)
    assert not hasattr(mhc_mod.lightop if hasattr(mhc_mod, "lightop") else object(), "_mhc_stage2_dual")
    native = mhc_mod._stage2_dual_native()
    if native is not None:
        assert native is mhc_mod.op if hasattr(mhc_mod, "op") else True


def test_resolve_hip_device_index_accepts_device_strings(monkeypatch):
    import lightop.attention.mhc as mhc_mod

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert mhc_mod._resolve_hip_device_index("cuda:0") == 0
    assert mhc_mod._resolve_hip_device_index("cuda") == 3
    assert mhc_mod._resolve_hip_device_index("cpu") is None
    assert mhc_mod._resolve_hip_device_index("not-a-device") is None


def test_supports_stage2_dual_device_string_falls_back_cleanly(monkeypatch):
    import lightop.attention.mhc as mhc_mod

    class _Native:
        def mhc_stage2_dual(self, *args):
            pass

        def supports_mhc_stage2_dual(self, device_index):
            return device_index == 0

    monkeypatch.setattr(mhc_mod, "_stage2_dual_native", lambda: _Native())
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: type("Props", (), {"gcnArchName": "gfx938:sramecc+"})(),
    )

    assert mhc_mod.supports_mhc_stage2_dual("cuda:0") is True
    assert mhc_mod.supports_mhc_stage2_dual("not-a-device") is False


@pytest.mark.parametrize("slices", [80, 160])
@pytest.mark.parametrize("m", [1, 16, 64, 256])
def test_stage2_dual_extreme_negative_sigmoid_no_nan(slices, m):
    _require_gfx938()
    from lightop.attention.mhc import mhc_stage2_dual, supports_mhc_stage2_dual

    assert supports_mhc_stage2_dual()
    device = "cuda"
    part_mix = torch.zeros((slices, m, 24), device=device, dtype=torch.float32)
    part_sq = torch.ones((slices, m), device=device, dtype=torch.float32)
    scale = torch.ones((3,), device=device, dtype=torch.float32)
    base = torch.zeros((24,), device=device, dtype=torch.float32)
    # Force exact extreme pre/post logits including v = -100, -1000 (where expf(-v) -> +inf).
    base[:4] = torch.tensor([-100.0, -1000.0, 0.0, 100.0], device=device)
    base[4:8] = torch.tensor([-100.0, -1000.0, -89.5, 1000.0], device=device)

    hc_eps = 1e-6
    post_mult = 2.0
    pre, post, comb, y_out, q_out, q_scales = mhc_stage2_dual(
        part_mix, part_sq, scale, base, hc_eps=hc_eps, post_mult=post_mult
    )
    assert y_out is None and q_out is None and q_scales is None
    assert torch.isfinite(pre).all()
    assert torch.isfinite(post).all()
    assert torch.isfinite(comb).all()

    ref_pre, ref_post, ref_comb, _, _, _ = _ref_stage2_dual(
        part_mix, part_sq, scale, base, hc_eps=hc_eps, post_mult=post_mult
    )
    torch.testing.assert_close(pre, ref_pre, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(post, ref_post, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(comb, ref_comb, atol=1e-5, rtol=1e-5)
    # Specifically verify v=-100 and v=-1000 decay to 0 sigmoid contribution.
    torch.testing.assert_close(pre[:, :2], torch.full((m, 2), hc_eps, device=device), atol=1e-7, rtol=0)
    torch.testing.assert_close(post[:, :3, 0], torch.zeros((m, 3), device=device), atol=1e-7, rtol=0)
    torch.testing.assert_close(pre[:, 3], torch.full((m,), 1.0 + hc_eps, device=device), atol=1e-6, rtol=0)
    torch.testing.assert_close(post[:, 3, 0], torch.full((m,), post_mult, device=device), atol=1e-6, rtol=0)


@pytest.mark.parametrize("slices", [80, 160])
@pytest.mark.parametrize("m", [1, 2, 7, 16, 31, 32, 48, 63, 64, 256])
@pytest.mark.parametrize("mode", ["no_norm", "norm_bf16", "norm_int8"])
def test_stage2_dual_parity_vs_pytorch(slices, m, mode):
    _require_gfx938()
    from lightop.attention.mhc import mhc_stage2_dual

    gen = torch.Generator(device="cuda").manual_seed(1000 + slices * 17 + m)
    part_mix = torch.randn((slices, m, 24), device="cuda", dtype=torch.float32, generator=gen) * 0.5
    part_sq = torch.rand((slices, m), device="cuda", dtype=torch.float32, generator=gen) * 16.0 + 1.0
    scale = torch.tensor([0.35, 0.45, 0.25], device="cuda", dtype=torch.float32)
    base = torch.randn((24,), device="cuda", dtype=torch.float32, generator=gen) * 0.2

    has_norm = mode in ("norm_bf16", "norm_int8")
    emit_int8 = mode == "norm_int8"
    layer_in = (
        torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16, generator=gen) * 1.5
        if has_norm
        else None
    )
    norm_w = (
        torch.randn((5120,), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5 + 1.0
        if has_norm
        else None
    )

    pre, post, comb, y_out, q_out, q_scales = mhc_stage2_dual(
        part_mix,
        part_sq,
        scale,
        base,
        layer_in=layer_in,
        norm_w=norm_w,
        rms_eps=1e-20,
        hc_eps=1e-6,
        post_mult=2.0,
        norm_eps=1e-6,
        iters=20,
        emit_int8=emit_int8,
    )
    ref_pre, ref_post, ref_comb, ref_y, ref_q, ref_qs = _ref_stage2_dual(
        part_mix,
        part_sq,
        scale,
        base,
        layer_in=layer_in,
        norm_w=norm_w,
        rms_eps=1e-20,
        hc_eps=1e-6,
        post_mult=2.0,
        norm_eps=1e-6,
        iters=20,
        emit_int8=emit_int8,
    )

    torch.testing.assert_close(pre, ref_pre, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post, ref_post, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(comb, ref_comb, atol=2e-5, rtol=2e-5)
    if has_norm:
        torch.testing.assert_close(y_out, ref_y, atol=2e-2, rtol=1e-2)
    else:
        assert y_out is None
    if emit_int8:
        torch.testing.assert_close(q_scales, ref_qs, atol=2e-4, rtol=2e-4)
        diff_q = (q_out.to(torch.int16) - ref_q.to(torch.int16)).abs()
        assert int(diff_q.max().item()) <= 2
    else:
        assert q_out is None and q_scales is None


def test_stage2_dual_invalid_slices_rejected():
    _require_gfx938()
    from lightop.attention.mhc import mhc_stage2_dual

    part_mix = torch.zeros((40, 4, 24), device="cuda", dtype=torch.float32)
    part_sq = torch.ones((40, 4), device="cuda", dtype=torch.float32)
    scale = torch.ones((3,), device="cuda", dtype=torch.float32)
    base = torch.zeros((24,), device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="slices must be 80 or 160"):
        mhc_stage2_dual(part_mix, part_sq, scale, base)
