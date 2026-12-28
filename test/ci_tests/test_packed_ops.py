# SPDX-License-Identifier: Apache-2.0
"""Packed attention and router API contracts and gfx938 numerical checks."""

import math

import pytest
import torch

from lightop import attention, moe, op


requires_gfx938 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"),
    reason="Packed kernels require gfx938",
)


@pytest.mark.parametrize(
    "category,name",
    [
        (attention, "dsa_sparse_attention"),
        (attention, "swa_window_ranges"),
        (attention, "swa_attention_gate_quant"),
        (attention, "swa_qk_norm_rope_cache"),
        (moe, "router_shared_gateup"),
    ],
)
def test_packed_exports(category, name):
    assert name in category.__all__
    assert callable(getattr(category, name))
    assert callable(getattr(op, name))


@pytest.mark.parametrize("rows,width", [(0, 4096), (65, 4096), (16, 4095)])
def test_router_rejects_invalid_shape(rows, width):
    x = torch.empty((rows, width), dtype=torch.bfloat16)
    xq = torch.empty_like(x, dtype=torch.int8)
    router = x.new_empty((4096, 352))
    shared = xq.new_empty((3072, 4096))
    parts = x.new_empty(4 * 80 * (352 + 3072), dtype=torch.int32)
    with pytest.raises(ValueError, match="4096"):
        moe.router_shared_gateup(x, xq, router, shared, parts)


@requires_gfx938
@pytest.mark.parametrize("rows", [1, 16, 17, 64])
def test_router_shared_splits(rows):
    # Constant packed weights make each output a sum over one ordered K split.
    x = torch.arange(rows * 4096, device="cuda").remainder(7).sub(3)
    x = x.reshape(rows, 4096).to(torch.bfloat16)
    xq = -x.to(torch.int8)
    wr = x.new_ones((4096, 352))
    wg = xq.new_ones((3072, 4096))
    padded = (rows + 15) // 16 * 16
    parts = x.new_empty(4 * padded * (352 + 3072), dtype=torch.int32)
    assert moe.router_shared_gateup(x, xq, wr, wg, parts) is parts
    router, shared = parts.split([4 * padded * 352, 4 * padded * 3072])
    for result, values in ((router.view(torch.float32), x), (shared, xq)):
        valid = result.view(4, padded, -1)[:, :rows]
        sums = values.view(rows, 4, 1024).sum(-1, dtype=result.dtype)
        expected = sums.T.unsqueeze(-1).expand_as(valid)
        torch.testing.assert_close(valid, expected, atol=0, rtol=0)

    with pytest.raises(ValueError, match="partials"):
        moe.router_shared_gateup(x, xq, wr, wg, parts[:-1])


@pytest.mark.parametrize(
    "rows,slots,splits,match",
    [(7, 513, 2, "1024"), (1024, 513, 2, "1024"), (8, 512, 2, "513"), (8, 513, 3, "splits")],
)
def test_dsa_rejects_invalid_shape_or_split(rows, slots, splits, match):
    q = torch.empty((rows, 16, 192), dtype=torch.bfloat16)
    k, v = torch.empty((1, 2, 3072), dtype=torch.float8_e4m3fn).unbind(1)
    ids = torch.empty((rows, slots), dtype=torch.int64)
    counts = torch.empty(rows, dtype=torch.int32)
    with pytest.raises(ValueError, match=match):
        attention.dsa_sparse_attention(q, k, v, ids, counts, counts, splits, 192 ** -0.5)


@requires_gfx938
@pytest.mark.parametrize("rows,splits", [(8, 2), (9, 64), (64, 8)])
def test_dsa_one_region(rows, splits):
    q = torch.zeros((rows, 16, 192), device="cuda", dtype=torch.bfloat16)
    q[:, 1::2] = 1
    k, v = q.new_ones((1, 2, 3072)).to(torch.float8_e4m3fn).unbind(1)
    ids = q.new_full((rows, 513), -1, dtype=torch.int64)
    ids[:, 0] = 0
    counts = q.new_ones(rows, dtype=torch.int32)
    scale = 192 ** -0.5
    y, lse = attention.dsa_sparse_attention(q, k, v, ids, counts, counts * 8, splits, scale)
    # Eight identical keys give equal logits within each head.
    torch.testing.assert_close(y, torch.ones_like(q))
    torch.testing.assert_close(lse, q.float().sum(-1) * scale + math.log(8))


def test_swa_rejects_invalid_layouts():
    src = torch.empty((1, 3456), dtype=torch.bfloat16)
    q = torch.empty((1, 16, 192), dtype=torch.float8_e4m3fn)
    k, v = q.new_empty((1, 2, 64, 1, 192)).unbind(1)
    pos = torch.zeros(1, dtype=torch.int64)
    w = torch.ones(192, dtype=torch.float32)
    cs = src.new_empty((1, 192))
    with pytest.raises(ValueError, match="3456"):
        attention.swa_qk_norm_rope_cache(src[:, :-1], pos, w, w, cs, 1e-5, pos, q, k, v)
    with pytest.raises(ValueError, match="interleaved"):
        attention.swa_qk_norm_rope_cache(src, pos, w, w, cs, 1e-5, pos, q, k, q.new_empty(v.shape))

    cu = torch.arange(2, dtype=torch.int32)
    lens = cu.new_ones(1)
    table = cu.new_zeros((1, 1))
    with pytest.raises(ValueError, match="table"):
        attention.swa_window_ranges(1, cu, lens, table[:, :0])
    plan = cu.new_empty((1, 8, 4))
    gate = src.new_empty((1, 16))
    out = torch.empty((1, 3072), dtype=torch.int8)
    xs = w.new_empty((1, 1))
    with pytest.raises(ValueError, match="plan"):
        attention.swa_attention_gate_quant(
            q, k, v, cu, lens, table, 192 ** -0.5, gate, out, xs, plan
        )


@requires_gfx938
@pytest.mark.parametrize("gate_value", [0, 1])
def test_swa_packed_write_and_attention(gate_value):
    src = torch.zeros((1, 3456), device="cuda", dtype=torch.bfloat16)
    src[:, 3264:] = 1
    q = src.new_empty((1, 16, 192), dtype=torch.float8_e4m3fn)
    k, v = src.new_zeros((1, 2, 64, 1, 192)).to(q.dtype).unbind(1)
    pos = src.new_zeros(1, dtype=torch.int64)
    w = src.new_ones(192, dtype=torch.float32)
    cs = src.new_zeros((1, 192))
    assert attention.swa_qk_norm_rope_cache(src, pos, w, w, cs, 1e-5, pos, q, k, v) is q
    assert torch.all(q.float() == 0)
    lens = src.new_ones(1, dtype=torch.int32)
    cu = torch.arange(2, device="cuda", dtype=torch.int32)
    table = lens.new_zeros((1, 1))
    plan = attention.swa_window_ranges(1, cu, lens, table)
    assert plan.shape == (1, 9, 4)
    out = src.new_empty((1, 3072), dtype=torch.int8)
    xs = w.new_empty((1, 1))
    gate = src.new_zeros((1, 16))
    gate[:, 1::2] = gate_value
    output, scales = attention.swa_attention_gate_quant(
        q, k, v, cu, lens, table, 192 ** -0.5, gate, out, xs, plan
    )
    assert output is out and scales is xs
    # With one token the attention output is V. The gate rounds to BF16 before quantization.
    gated = gate.float().sigmoid().bfloat16().float().repeat_interleave(192, dim=1)
    expected_scale = gated.abs().amax(dim=1, keepdim=True) / 127
    torch.testing.assert_close(xs, expected_scale)
    torch.testing.assert_close(out, (gated / expected_scale).round().to(torch.int8))
