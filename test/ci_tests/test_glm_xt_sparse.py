# SPDX-License-Identifier: Apache-2.0
"""HIP sparse MLA port; independently gather and softmax in FP32 for correctness.

Only the tiled HIP implementation is tested here. The old patched FlashMLA
assembly binary is not linked, loaded or claimed as supported by this port.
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
    from lightop.attention import glm_xt_sparse_mla

    return glm_xt_sparse_mla


def inputs(device="cuda"):
    gen = torch.Generator(device=device).manual_seed(419)
    q = torch.randn(8, 6, 16, 512, device=device, generator=gen).bfloat16()
    kv = torch.randn(8, 128, 512, device=device, generator=gen).bfloat16()
    ids = torch.randint(
        -3, 135, (8, 6, 1027), device=device, generator=gen, dtype=torch.int32
    )
    sink = torch.randn(16, device=device, generator=gen)
    return q, kv, ids, sink


def reference(q, kv, ids, sink):
    outputs = []
    for b in range(q.shape[0]):
        queries = []
        for i in range(q.shape[1]):
            valid = (ids[b, i] >= 0) & (ids[b, i] < kv.shape[1])
            keys = kv[b, ids[b, i][valid].long()].float()
            dots = q[b, i].float() @ keys.t() / (512**0.5)
            logits = torch.cat([dots, sink[:, None]], dim=-1)
            probs = logits.softmax(-1)[:, : keys.shape[0]]
            out = probs @ keys
            out = torch.where(torch.isposinf(sink[:, None]), 0.0, out)
            if keys.shape[0] == 0:
                out = torch.zeros_like(q[b, i], dtype=torch.float32)
            queries.append(out)
        outputs.append(torch.stack(queries))
    return torch.stack(outputs).to(q.dtype)


@pytest.mark.parametrize("kind", ["random", "empty", "mixed"])
def test_native_exact_contract(api, kind):
    from lightop import op

    args = list(inputs())
    if kind == "empty":
        args[2].fill_(-1)
        args[3].fill_(-float("inf"))
    elif kind == "mixed":
        args[2][0].fill_(-1)
        args[2][:, :, 0] = -1
        args[3][0] = float("inf")
        args[3][1] = -float("inf")
    expected = reference(*args)
    with patch.object(op, "glm_xt_sparse_mla", wraps=op.glm_xt_sparse_mla) as called:
        base = api(*args)
        assert called.call_count == 0
        actual = api(*args, native=True)
        assert called.call_count == 1
    torch.testing.assert_close(base, expected, rtol=0.008, atol=0.004)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.006)


def test_graph_errors(api, monkeypatch):
    from lightop import op

    args = inputs()
    for _ in range(3):
        api(*args, native=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = api(*args, native=True)
    args[0].normal_()
    args[2].fill_(5)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, reference(*args), rtol=0.02, atol=0.006)
    original = op.glm_xt_sparse_mla
    monkeypatch.delattr(op, "glm_xt_sparse_mla")
    with pytest.raises(RuntimeError, match="rebuild"):
        api(*args, native=True)

    def broken(*args):
        raise RuntimeError("launch sentinel")

    monkeypatch.setattr(op, "glm_xt_sparse_mla", broken, raising=False)
    with pytest.raises(RuntimeError, match="launch sentinel"):
        api(*args, native=True)
    monkeypatch.setattr(op, "glm_xt_sparse_mla", original)


def test_small_cpu_grad_fallback():
    from lightop.attention import glm_xt_sparse_mla

    q = torch.randn(1, 2, 2, 512, requires_grad=True)
    kv = torch.randn(1, 7, 512)
    ids = torch.tensor([[[0, 2, -1], [9, -2, 4]]], dtype=torch.int32)
    sink = torch.tensor([0.0, -3.0])
    actual = glm_xt_sparse_mla(q, kv, ids, sink, native=True)
    torch.testing.assert_close(actual, reference(q, kv, ids, sink))
    actual.sum().backward()
    assert q.grad is not None
    with pytest.raises(ValueError, match="metadata"):
        glm_xt_sparse_mla(q, kv, ids.long(), sink)


def test_other_device_stream(api):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible devices")
    torch.cuda.set_device(0)
    args = inputs("cuda:1")
    stream = torch.cuda.Stream(device=1)
    stream.wait_stream(torch.cuda.current_stream(1))
    with torch.cuda.stream(stream):
        out = api(*args, native=True)
    stream.synchronize()
    assert torch.cuda.current_device() == 0
    torch.testing.assert_close(out, reference(*args), rtol=0.02, atol=0.006)
