# SPDX-License-Identifier: Apache-2.0
"""FP8 scorer port: direct FP32 dot/ReLU/weighted-head oracle, no service imports."""

from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def api():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"):
        pytest.skip("requires gfx938")
    from lightop.attention import glm_xt_mqa_prefill_logits

    return glm_xt_mqa_prefill_logits


def inputs(b=1, m=64, n=256, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(135)
    q = torch.randn(b, m, 64, 128, device=device, generator=gen).to(torch.float8_e4m3fn)
    k = torch.randn(b, n, 128, device=device, generator=gen).to(torch.float8_e4m3fn)
    w = torch.randn(b, m, 64, device=device, generator=gen) * 0.02
    scale = torch.rand(b, n, device=device, generator=gen) * 0.1
    return q, k, w, scale


def reference(q, k, w, scale):
    dot = torch.einsum("bmhd,bnd->bmhn", q.float(), k.float())
    return (dot.clamp_min(0) * w[:, :, :, None]).sum(2) * scale[:, None]


@pytest.mark.parametrize("b,m,n", [(1, 64, 256), (2, 128, 512), (4, 64, 256)])
@pytest.mark.parametrize("extreme", [False, True])
def test_native_and_fallback(api, b, m, n, extreme):
    from lightop import op

    args = list(inputs(b, m, n))
    if extreme:
        args[2][:, ::2] *= 1e31
        args[2][:, 1::2] *= 1e-30
    expected = reference(*args)
    with patch.object(
        op, "glm_xt_mqa_prefill_logits", wraps=op.glm_xt_mqa_prefill_logits
    ) as called:
        base = api(*args, prefix=2 * n, tail=m)
        assert called.call_count == 0
        actual = api(*args, prefix=2 * n, tail=m, native=True)
        assert called.call_count == 1
    torch.testing.assert_close(base, expected, rtol=2e-5, atol=1e-5)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-5)


def test_128k_compact_tail(api):
    args = inputs(1, 6592, 65536)
    out = api(*args, prefix=124518, tail=6554, native=True)
    assert out.shape == (1, 6554, 65536) and out.stride(-2) == 66048
    # Cover the first strip, a middle strip and the special 26-row final tile.
    for row in [0, 1023, 6528, 6553]:
        limit = min((124518 + row + 1) // 2, 65536)
        ids = torch.tensor([0, 1, 31, 255, 4095, limit - 2, limit - 1], device="cuda")
        expected = reference(
            args[0][:, row : row + 1],
            args[1][:, ids],
            args[2][:, row : row + 1],
            args[3][:, ids],
        )
        torch.testing.assert_close(
            out[:, row : row + 1, ids], expected, rtol=3e-4, atol=2e-5
        )


def test_graph_and_errors(api, monkeypatch):
    from lightop import op

    args = inputs()
    for _ in range(3):
        api(*args, prefix=512, native=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = api(*args, prefix=512, native=True)
    args[2].normal_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, reference(*args), rtol=3e-4, atol=2e-4)
    native = op.glm_xt_mqa_prefill_logits
    monkeypatch.delattr(op, "glm_xt_mqa_prefill_logits")
    with pytest.raises(RuntimeError, match="rebuild"):
        api(*args, native=True)

    def broken(*args):
        raise RuntimeError("launch sentinel")

    monkeypatch.setattr(op, "glm_xt_mqa_prefill_logits", broken, raising=False)
    with pytest.raises(RuntimeError, match="launch sentinel"):
        api(*args, native=True)
    monkeypatch.setattr(op, "glm_xt_mqa_prefill_logits", native)


def test_cpu_fallback():
    from lightop.attention import glm_xt_mqa_prefill_logits

    q = torch.randn(1, 3, 2, 128, requires_grad=True)
    k = torch.randn(1, 17, 128)
    w = torch.randn(1, 3, 2)
    scale = torch.rand(1, 17)
    out = glm_xt_mqa_prefill_logits(q, k, w, scale, native=True)
    torch.testing.assert_close(out, reference(q, k, w, scale))
    out.sum().backward()
    assert q.grad is not None
    with pytest.raises(ValueError):
        glm_xt_mqa_prefill_logits(q, k, w.half(), scale)


def test_other_device_stream(api):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible devices")
    torch.cuda.set_device(0)
    args = inputs(device="cuda:1")
    stream = torch.cuda.Stream(device=1)
    stream.wait_stream(torch.cuda.current_stream(1))
    with torch.cuda.stream(stream):
        out = api(*args, prefix=512, native=True)
    stream.synchronize()
    assert torch.cuda.current_device() == 0
    torch.testing.assert_close(out, reference(*args), rtol=3e-4, atol=2e-5)
