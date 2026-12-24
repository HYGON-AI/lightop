# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for gfx938 wide BF16 per-token INT8 HIP kernel and method routing."""

import pytest
import torch

import lightop.quant.int8 as int8_mod
import lightop.quant._per_token_int8_hip as hip_mod
from lightop._lmslim_native.layers.gemm.int8_utils import (
    per_token_quant_int8 as triton_ref,
)
from lightop.quant import (
    per_token_quant_int8,
    prepare_per_token_quant_int8_wide_hip,
)
from lightop.quant._per_token_int8_hip import (
    SUPPORTED_WIDE_BF16_WIDTHS,
    can_use_wide_hip_int8,
    per_token_quant_int8_wide_hip,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


@pytest.mark.parametrize("width", sorted(SUPPORTED_WIDE_BF16_WIDTHS))
def test_wide_hip_all_supported_widths_match_triton(width: int) -> None:
    _require_gfx938()
    torch.manual_seed(width)

    for shape in ((0, width), (1, width), (17, width), (2, 7, width)):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        assert can_use_wide_hip_int8(x)
        q_hip, s_hip = per_token_quant_int8_wide_hip(x)
        q_ref, s_ref = triton_ref(x)
        torch.cuda.synchronize()
        assert q_hip.shape == q_ref.shape and q_hip.dtype == torch.int8
        assert s_hip.shape == s_ref.shape and s_hip.dtype == torch.float32
        torch.testing.assert_close(q_hip, q_ref, rtol=0, atol=0)
        torch.testing.assert_close(s_hip, s_ref, rtol=0, atol=0)


@pytest.mark.parametrize("width", [1280, 3072, 7168, 16384])
def test_wide_hip_edge_values(width: int) -> None:
    _require_gfx938()
    torch.manual_seed(101 + width)

    x = torch.randn((7, width), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].fill_(1e-4)
    x[2].fill_(-1e-7)
    x[3].fill_(3e4)
    x[4] = -x[4].abs() - 1.0
    x[5, 0] = float("inf")
    x[6, 0] = float("-inf")

    q_hip, s_hip = per_token_quant_int8_wide_hip(x)
    q_ref, s_ref = triton_ref(x)
    torch.cuda.synchronize()

    torch.testing.assert_close(q_hip[:5], q_ref[:5], rtol=0, atol=0)
    torch.testing.assert_close(s_hip[:5], s_ref[:5], rtol=0, atol=0)
    assert torch.isinf(s_hip[5:]).all()
    assert torch.isinf(s_ref[5:]).all()

    # Mixed row with finite values + NaN must exclude NaN from absmax (matching Triton/C++).
    x_nan = torch.zeros((2, width), device="cuda", dtype=torch.bfloat16)
    x_nan[0, 0] = 254.0
    x_nan[0, 8] = float("nan")
    x_nan[1] = torch.randn((width,), device="cuda", dtype=torch.bfloat16)
    x_nan[1, 13] = float("nan")
    q_nan, s_nan = per_token_quant_int8_wide_hip(x_nan)
    q_nan_ref, s_nan_ref = triton_ref(x_nan)
    torch.cuda.synchronize()
    torch.testing.assert_close(s_nan, s_nan_ref, rtol=0, atol=0)
    assert s_nan[0, 0].item() == 2.0
    assert q_nan[0, 0].item() == 127
    finite_mask = ~torch.isnan(x_nan)
    torch.testing.assert_close(q_nan[finite_mask], q_nan_ref[finite_mask], rtol=0, atol=0)


def test_wide_hip_rejects_invalid_inputs() -> None:
    _require_gfx938()
    valid = torch.randn((4, 7168), device="cuda", dtype=torch.bfloat16)
    assert can_use_wide_hip_int8(valid)

    buf = torch.randn((4 * 7168 + 8,), device="cuda", dtype=torch.bfloat16)
    unaligned = buf[1 : 1 + 4 * 7168].view(4, 7168)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16 != 0

    invalid_cases = [
        torch.randn((4, 7168), device="cpu", dtype=torch.bfloat16),
        torch.randn((4, 7168), device="cuda", dtype=torch.float16),
        torch.randn((4, 7168), device="cuda", dtype=torch.float32),
        torch.randn((7168,), device="cuda", dtype=torch.bfloat16),
        torch.randn((4, 1024), device="cuda", dtype=torch.bfloat16),
        torch.randn((4, 7160), device="cuda", dtype=torch.bfloat16),
        torch.randn((7168, 4), device="cuda", dtype=torch.bfloat16).t(),
        unaligned,
    ]
    for bad in invalid_cases:
        assert not can_use_wide_hip_int8(bad)
        with pytest.raises(ValueError):
            per_token_quant_int8_wide_hip(bad)


def test_per_token_quant_int8_method_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_gfx938()
    calls: list[str] = []
    dummy = (torch.empty((1, 1), dtype=torch.int8), torch.empty((1, 1), dtype=torch.float32))

    def fake_hip(x):
        calls.append("hip")
        return dummy

    class FakeSegments:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append("segments")
            return launch

    def fake_native(x_q, x, scales, block):
        calls.append("native")

    def fake_triton(x):
        calls.append("triton")
        return dummy

    monkeypatch.setattr(int8_mod, "_per_token_quant_int8_wide_hip", fake_hip)
    monkeypatch.setattr(int8_mod, "_segments_int8", FakeSegments())
    monkeypatch.setattr(int8_mod, "_wide_int8", fake_native)
    monkeypatch.setattr(int8_mod, "_per_token_quant_int8_triton", fake_triton)
    monkeypatch.setattr(int8_mod, "_wide_int8_enabled", True)

    x_3072 = torch.randn((1024, 3072), device="cuda", dtype=torch.bfloat16)
    x_7168 = torch.randn((16, 7168), device="cuda", dtype=torch.bfloat16)

    monkeypatch.setattr(int8_mod, "_int8_method", "auto")
    calls.clear()
    per_token_quant_int8(x_3072)
    per_token_quant_int8(x_7168)
    assert calls == ["hip", "hip"]

    monkeypatch.setattr(int8_mod, "_can_use_wide_hip_int8", lambda _: False)
    calls.clear()
    per_token_quant_int8(x_3072)
    assert calls == ["segments"]
    monkeypatch.setattr(int8_mod, "_can_use_wide_hip_int8", can_use_wide_hip_int8)

    monkeypatch.setattr(int8_mod, "_int8_method", "hip")
    calls.clear()
    per_token_quant_int8(x_7168)
    assert calls == ["hip"]

    monkeypatch.setattr(int8_mod, "_int8_method", "segments")
    calls.clear()
    per_token_quant_int8(x_3072)
    assert calls == ["segments"]

    monkeypatch.setattr(int8_mod, "_int8_method", "native")
    calls.clear()
    per_token_quant_int8(x_3072)
    assert calls == ["native"]

    monkeypatch.setattr(int8_mod, "_int8_method", "triton")
    calls.clear()
    per_token_quant_int8(x_3072)
    assert calls == ["triton"]

    monkeypatch.setattr(int8_mod, "_int8_method", "auto")
    monkeypatch.setattr(int8_mod, "_wide_int8_enabled", False)
    calls.clear()
    per_token_quant_int8(x_3072)
    assert calls == ["triton"]


def test_wide_hip_capture_guard_and_cuda_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()

    hip_mod._launch_fn.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_per_token_quant_int8_wide_hip"):
        hip_mod._launch_fn()
    monkeypatch.undo()

    prepare_per_token_quant_int8_wide_hip()
    x_buf = torch.randn((32, 7168), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_out, s_out = per_token_quant_int8_wide_hip(x_buf)

    new_x = torch.randn((32, 7168), device="cuda", dtype=torch.bfloat16)
    x_buf.copy_(new_x)
    g.replay()
    q_eager, s_eager = per_token_quant_int8_wide_hip(new_x)
    torch.cuda.synchronize()

    torch.testing.assert_close(q_out, q_eager, rtol=0, atol=0)
    torch.testing.assert_close(s_out, s_eager, rtol=0, atol=0)


def test_auto_cold_capture_falls_back_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()
    monkeypatch.setattr(int8_mod, "_wide_int8_enabled", True)
    monkeypatch.setattr(int8_mod, "_int8_method", "auto")

    # Pre-warm Triton so cold Wide HIP capture exercises real CUDA Graph capture.
    x_buf = torch.zeros((9, 7168), device="cuda", dtype=torch.bfloat16)
    vals = torch.tensor(
        [254.0, 1.0, 3.0, 5.0, -1.0, -3.0, -5.0],
        device="cuda",
        dtype=torch.bfloat16,
    )
    x_buf[:, : vals.numel()] = vals
    triton_ref(x_buf)
    torch.cuda.synchronize()

    # Clear Wide HIP cache so Wide HIP is cold during capture.
    hip_mod._launch_fn.cache_clear()
    assert not hip_mod.is_wide_hip_int8_prepared()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_cap, s_cap = per_token_quant_int8(x_buf)
    assert not hip_mod.is_wide_hip_int8_prepared()

    g.replay()
    # Now run warm eager (loads Wide HIP) on the exact same input.
    q_warm, s_warm = per_token_quant_int8(x_buf)
    assert hip_mod.is_wide_hip_int8_prepared()
    torch.cuda.synchronize()

    torch.testing.assert_close(q_cap, q_warm, rtol=0, atol=0)
    torch.testing.assert_close(s_cap, s_warm, rtol=0, atol=0)
    assert q_warm[0, :7].tolist() == [127, 0, 2, 2, 0, -2, -2]
    assert s_warm[0, 0].item() == 2.0

    # Warm capture + replay through public per_token_quant_int8() uses Wide HIP directly.
    g_warm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_warm):
        q_wcap, s_wcap = per_token_quant_int8(x_buf)
    x_new = torch.randn_like(x_buf)
    x_buf.copy_(x_new)
    g_warm.replay()
    q_ref2, s_ref2 = per_token_quant_int8(x_new)
    torch.cuda.synchronize()
    torch.testing.assert_close(q_wcap, q_ref2, rtol=0, atol=0)
    torch.testing.assert_close(s_wcap, s_ref2, rtol=0, atol=0)


@pytest.mark.parametrize("width", sorted(SUPPORTED_WIDE_BF16_WIDTHS))
def test_wide_hip_nan_mixed_row_all_widths(width: int) -> None:
    _require_gfx938()
    torch.manual_seed(500 + width)
    x = torch.randn((4, width), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[0, 0] = 254.0
    x[0, 8] = float("nan")
    x[1, 17] = float("nan")
    x[2, 5] = float("inf")
    x[2, 9] = float("nan")
    q_hip, s_hip = per_token_quant_int8_wide_hip(x)
    q_ref, s_ref = triton_ref(x)
    torch.cuda.synchronize()
    # Rows 0, 1, 3 have finite scales matching Triton; row 2 has Inf scale matching Triton.
    torch.testing.assert_close(s_hip[[0, 1, 3]], s_ref[[0, 1, 3]], rtol=0, atol=0)
    assert torch.isinf(s_hip[2]).all() and torch.isinf(s_ref[2]).all()
    assert s_hip[0, 0].item() == 2.0 and q_hip[0, 0].item() == 127
    fin = torch.isfinite(x) & torch.isfinite(s_ref)
    torch.testing.assert_close(q_hip[fin], q_ref[fin], rtol=0, atol=0)


def test_wide_hip_uses_input_device_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """When current_device != x.device, capture check and launch must use x.device."""
    _require_gfx938()
    import lightop.quant._per_token_int8_hip as hip_mod
    import lightop.quant.int8 as int8_mod

    # 1. Always-run unit test via device context spy (works on 1 or more GPUs)
    seen_capture_devs = []
    seen_launch_devs = []
    orig_device = torch.cuda.device
    active_dev = [0]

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

    x = torch.randn((16, 7168), device="cuda:0", dtype=torch.bfloat16)
    hip_mod._launch_fn.cache_clear()
    monkeypatch.setattr(int8_mod, "_int8_method", "auto")
    monkeypatch.setattr(int8_mod, "_wide_int8_enabled", True)
    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: (seen_capture_devs.append(active_dev[0]) or True),
    )
    active_dev[0] = 1  # Simulate mismatched current device != x.device (0)
    q, sc = int8_mod.per_token_quant_int8(x)
    assert seen_capture_devs == [0]
    assert q.shape == (16, 7168)
    monkeypatch.undo()

    # Verify per_token_quant_int8_wide_hip enters x.device before _launch_fn
    def _spy_launch():
        seen_launch_devs.append(active_dev[0])
        return lambda *args: 0

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(hip_mod, "_launch_fn", _spy_launch)
    active_dev[0] = 1
    hip_mod.per_token_quant_int8_wide_hip(x)
    assert seen_launch_devs == [0]
    monkeypatch.undo()

    # 2. Real 2-GPU test when >= 2 gfx938 devices are visible
    if torch.cuda.device_count() >= 2:
        props1 = torch.cuda.get_device_properties(1)
        if getattr(props1, "gcnArchName", "").split(":")[0] == "gfx938":
            with orig_device(1):
                x1 = torch.randn((9, 7168), device="cuda:1", dtype=torch.bfloat16)
                # Warm up fallback Triton path on device 1
                hip_mod._launch_fn.cache_clear()
                monkeypatch.setattr(int8_mod, "_int8_method", "triton")
                q_ref, s_ref = int8_mod.per_token_quant_int8(x1)
                torch.cuda.synchronize(1)

                monkeypatch.setattr(int8_mod, "_int8_method", "auto")
                s1 = torch.cuda.Stream(device=1)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(s1):
                    with torch.cuda.graph(g, stream=s1):
                        # Switch thread current_device to 0 while capturing on device 1
                        with orig_device(0):
                            q_cap, s_cap = int8_mod.per_token_quant_int8(x1)
                assert not hip_mod.is_wide_hip_int8_prepared()
                with torch.cuda.stream(s1):
                    g.replay()
                s1.synchronize()
                torch.testing.assert_close(q_cap, q_ref, rtol=0, atol=0)
                torch.testing.assert_close(s_cap, s_ref, rtol=0, atol=0)

            # Warm up Wide HIP and run on cuda:1 while current_device is cuda:0
            with orig_device(1):
                hip_mod.prepare_per_token_quant_int8_wide_hip()
            with orig_device(0):
                q_warm, s_warm = int8_mod.per_token_quant_int8(x1)
            torch.cuda.synchronize(1)
            torch.testing.assert_close(q_warm, q_ref, rtol=0, atol=0)
            torch.testing.assert_close(s_warm, s_ref, rtol=0, atol=0)
            del g, s1
            torch.cuda.set_device(0)
