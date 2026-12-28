# SPDX-License-Identifier: Apache-2.0
"""Step5 packed HIP ABI checks with layout-independent constant inputs."""
import math

import pytest
import torch

from lightop import attention, moe

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"),
    reason="Step5 packed kernels require gfx938",
)


@pytest.mark.parametrize("rows", [1, 17, 64])
def test_router_shared_splits(rows):
    x = torch.ones((rows, 4096), dtype=torch.bfloat16, device="cuda")
    wr = x.new_ones((4096, 352))
    wg = x.new_ones((3072, 4096), dtype=torch.int8)
    padded = (rows + 15) // 16 * 16
    parts = x.new_empty(4 * padded * (352 + 3072), dtype=torch.int32)
    xq = x.to(torch.int8)
    assert moe.step5_router_shared_gateup(x, xq, wr, wg, parts) is parts
    router, shared = parts.split([4 * padded * 352, 4 * padded * 3072])
    assert torch.all(router.view(torch.float32) == 1024)
    assert torch.all(shared == 1024)
    with pytest.raises(ValueError):
        moe.step5_router_shared_gateup(x, xq, wr, wg, parts[:-1])


@pytest.mark.parametrize("rows,splits", [(9, 64), (64, 8)])
def test_dsa_one_region(rows, splits):
    q = torch.zeros((rows, 16, 192), device="cuda", dtype=torch.bfloat16)
    k, v = q.new_ones((1, 2, 3072)).to(torch.float8_e4m3fn).unbind(1)
    ids = q.new_full((rows, 513), -1, dtype=torch.int64)
    ids[:, 0] = 0
    counts = q.new_ones(rows, dtype=torch.int32)
    y, lse = attention.step5_dsa_sparse_attention(
        q, k, v, ids, counts, counts * 8, splits, 192 ** -0.5)
    torch.testing.assert_close(y, torch.ones_like(y))
    torch.testing.assert_close(lse, torch.full_like(lse, math.log(8)))


def test_swa_packed_write_and_attention():
    src = torch.zeros((1, 3456), device="cuda", dtype=torch.bfloat16)
    src[:, 3264:] = 1
    q = src.new_empty((1, 16, 192), dtype=torch.float8_e4m3fn)
    k, v = src.new_zeros((1, 2, 64, 1, 192)).to(q.dtype).unbind(1)
    pos = src.new_zeros(1, dtype=torch.int64)
    w = src.new_ones(192, dtype=torch.float32)
    attention.step5_swa_qk_norm_rope_cache(
        src, pos, w, w, src.new_zeros((1, 192)), 1e-5, pos, q, k, v)
    assert torch.all(q.float() == 0)
    lens = src.new_ones(1, dtype=torch.int32)
    cu = torch.arange(2, device="cuda", dtype=torch.int32)
    table = lens.new_zeros((1, 1))
    plan = attention.step5_swa_window_ranges(1, cu, lens, table)
    out = src.new_empty((1, 3072), dtype=torch.int8)
    xs = w.new_empty((1, 1))
    attention.step5_swa_attention_gate_quant(
        q, k, v, cu, lens, table, 192 ** -0.5, src.new_zeros((1, 16)), out, xs, plan)
    assert torch.all(out == 127)
    torch.testing.assert_close(xs, torch.full_like(xs, 0.5 / 127))
