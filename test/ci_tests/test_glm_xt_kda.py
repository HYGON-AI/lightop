# SPDX-License-Identifier: Apache-2.0
"""KDA port: FP64 sequential delta recurrence independent of FlashKDA workspaces.

Native scope is dense BF16 K1/BV64-K2 with FP32 [V,K] state. Packed CP,
uniform-direct-final, stochastic FP16 state and paged pools are not covered.
"""

from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def api():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"):
        pytest.skip("requires gfx938")
    from lightop.attention import glm_xt_kda

    return glm_xt_kda


def inputs(b, t, h, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(639 + t)
    tensors = [
        torch.randn(b, t, h, 128, device=device, generator=gen).bfloat16()
        for _ in range(4)
    ]
    beta = torch.randn(b, t, h, device=device, generator=gen).bfloat16()
    alog = torch.randn(h, device=device, generator=gen) * 0.2
    bias = torch.randn(h, 128, device=device, generator=gen) * 0.2
    state = torch.randn(b, h, 128, 128, device=device, generator=gen) * 0.03
    return (*tensors, beta, alog, bias, state)


def reference(q, k, v, g, beta, alog, bias, initial, lower=-5.0, scale=128**-0.5):
    # Oracle keeps [K,V], transposing only at the public state boundary.
    q, k, v, g, beta, alog, bias = [x.double() for x in (q, k, v, g, beta, alog, bias)]
    q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    state = initial.double().transpose(-1, -2).clone()
    values = []
    for t in range(q.shape[1]):
        log_decay = lower * torch.sigmoid(alog.exp()[None, :, None] * (g[:, t] + bias))
        state = log_decay.exp()[..., None] * state
        delta = v[:, t] - (state * k[:, t, ..., None]).sum(-2)
        state = (
            state
            + beta[:, t].sigmoid()[..., None, None]
            * k[:, t, ..., None]
            * delta[..., None, :]
        )
        values.append((state * q[:, t, ..., None]).sum(-2) * scale)
    output = torch.stack(values, 1) if values else v
    return output, state.transpose(-1, -2)


@pytest.mark.parametrize(
    "b,t,h", [(1, 1, 1), (1, 15, 2), (2, 16, 3), (2, 17, 2), (1, 64, 4), (1, 129, 3)]
)
def test_k1_k2_numeric_and_default(api, b, t, h):
    from lightop import op

    args = inputs(b, t, h)
    before = args[-1].clone()
    expected = reference(*args)
    with patch.object(op, "glm_xt_kda", wraps=op.glm_xt_kda) as called:
        base = api(*args)
        assert called.call_count == 0
        actual = api(*args, native=True)
        assert called.call_count == 1
    for value, ref in zip(base, expected):
        torch.testing.assert_close(value.double(), ref, rtol=0.004, atol=1e-5)
    torch.testing.assert_close(actual[0].double(), expected[0], rtol=0.03, atol=4e-4)
    torch.testing.assert_close(actual[1].double(), expected[1], rtol=0.04, atol=0.003)
    torch.testing.assert_close(args[-1], before, rtol=0, atol=0)


def test_no_initial_and_graph(api):
    args = inputs(1, 32, 2)
    for _ in range(3):
        api(*args, native=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, state = api(*args, native=True)
    args[2].normal_()
    args[-1].normal_(0, 0.02)
    graph.replay()
    torch.cuda.synchronize()
    expected = reference(*args)
    torch.testing.assert_close(output.double(), expected[0], rtol=0.03, atol=4e-4)
    torch.testing.assert_close(state.double(), expected[1], rtol=0.04, atol=0.003)
    actual = api(*args[:-1], native=True)
    expected = reference(*args[:-1], torch.zeros_like(args[-1]))
    torch.testing.assert_close(actual[0].double(), expected[0], rtol=0.03, atol=4e-4)


def test_metadata_fallback_and_errors(api, monkeypatch):
    from lightop import op

    args = inputs(1, 16, 2)
    actual = api(*[x.float() for x in args], native=True)
    expected = reference(*args)
    torch.testing.assert_close(actual[0].double(), expected[0], rtol=1e-4, atol=1e-5)
    original = op.glm_xt_kda
    monkeypatch.delattr(op, "glm_xt_kda")
    with pytest.raises(RuntimeError, match="rebuild"):
        api(*args, native=True)

    def broken(*args):
        raise RuntimeError("launch sentinel")

    monkeypatch.setattr(op, "glm_xt_kda", broken, raising=False)
    with pytest.raises(RuntimeError, match="launch sentinel"):
        api(*args, native=True)
    monkeypatch.setattr(op, "glm_xt_kda", original)
    with pytest.raises(ValueError, match="metadata"):
        api(*args[:5], args[5].half(), *args[6:])


def test_cpu_grad_and_empty():
    from lightop.attention import glm_xt_kda

    args = list(inputs(1, 3, 1, device="cpu"))
    args[0] = args[0].float().requires_grad_()
    for i in [1, 2, 3, 4]:
        args[i] = args[i].float()
    output, state = glm_xt_kda(*args, native=True)
    output.sum().backward()
    assert args[0].grad is not None
    empty = list(inputs(1, 0, 1, device="cpu"))
    o, s = glm_xt_kda(*empty, native=True)
    assert o.numel() == 0
    torch.testing.assert_close(s, empty[-1])


def test_cross_device(api):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible devices")
    torch.cuda.set_device(0)
    args = inputs(1, 17, 2, "cuda:1")
    stream = torch.cuda.Stream(device=1)
    stream.wait_stream(torch.cuda.current_stream(1))
    with torch.cuda.stream(stream):
        out, state = api(*args, native=True)
    stream.synchronize()
    assert torch.cuda.current_device() == 0
    expected = reference(*args)
    torch.testing.assert_close(out.double(), expected[0], rtol=0.03, atol=4e-4)
