# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for gfx938 fused EPLB dynamic logical->physical postprocess HIP op."""

import pytest
import torch

import lightop.moe
import lightop.moe.eplb_postprocess as eplb_mod
from lightop.moe import (
    can_use_eplb_dynamic_postprocess,
    eplb_dynamic_postprocess,
    is_eplb_dynamic_postprocess_prepared,
    prepare_eplb_dynamic_postprocess,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _torch_ref(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_token_non_padded,
    log2phy_map: torch.Tensor,
    num_valid_map: torch.Tensor,
    source_rank_offset: int,
    fill_value: int = 0,
):
    rows, k = topk_ids.shape
    w_out = topk_weights.clone()
    lid = topk_ids.to(torch.int64).clone()
    row_idx = torch.arange(rows, device=topk_ids.device, dtype=torch.int64)
    if num_token_non_padded is not None:
        valid = int(num_token_non_padded.item())
        is_live = row_idx < valid
        w_out[~is_live] = 0.0
        pad_lid = fill_value if fill_value >= 0 else 0
        lid = torch.where(is_live[:, None], lid, torch.full_like(lid, pad_lid))
    else:
        is_live = torch.ones((rows,), device=topk_ids.device, dtype=torch.bool)
    nv = num_valid_map.to(torch.int64)[lid]
    chosen = (row_idx[:, None] + int(source_rank_offset)) % nv
    phy = log2phy_map.to(torch.int64)[lid, chosen]
    if num_token_non_padded is not None and fill_value < 0:
        phy = torch.where(is_live[:, None], phy, torch.full_like(phy, fill_value))
    return phy, w_out


def test_public_exports() -> None:
    for name in (
        "can_use_eplb_dynamic_postprocess",
        "eplb_dynamic_postprocess",
        "is_eplb_dynamic_postprocess_prepared",
        "prepare_eplb_dynamic_postprocess",
    ):
        assert name in lightop.moe.__all__
        assert hasattr(lightop.moe, name)


def test_eplb_dynamic_postprocess_zero_rows() -> None:
    _require_gfx938()
    ids = torch.empty((0, 8), device="cuda", dtype=torch.int32)
    w = torch.empty((0, 8), device="cuda", dtype=torch.float32)
    log2phy = torch.zeros((64, 4), device="cuda", dtype=torch.int32)
    num_valid = torch.ones((64,), device="cuda", dtype=torch.int32)
    assert can_use_eplb_dynamic_postprocess(ids, w, None, log2phy, num_valid, 0)
    out = eplb_dynamic_postprocess(ids, w, None, log2phy, num_valid, 0)
    assert out.shape == (0, 8) and out.dtype == torch.int64


@pytest.mark.parametrize("rows,k", [(1, 1), (7, 4), (64, 8), (513, 8), (4096, 16)])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("map_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("fill_value", [0, 3, -1])
def test_eplb_dynamic_postprocess_bit_exact(
    rows: int, k: int, ids_dtype, map_dtype, fill_value: int
) -> None:
    _require_gfx938()
    torch.manual_seed(1234 + rows + k)
    num_logical = 64
    max_replicas = 5
    log2phy = torch.randint(
        0, 256, (num_logical, max_replicas), device="cuda", dtype=map_dtype
    )
    num_valid = torch.randint(
        1, max_replicas + 1, (num_logical,), device="cuda", dtype=map_dtype
    )
    topk_ids = torch.randint(0, num_logical, (rows, k), device="cuda", dtype=ids_dtype)
    topk_w_base = torch.rand((rows, k), device="cuda", dtype=torch.float32) + 0.1

    for has_pad, offset in ((False, 0), (True, 0), (True, 13)):
        non_pad = (
            torch.tensor([max(0, rows // 2)], device="cuda", dtype=ids_dtype)
            if has_pad
            else None
        )
        w_hip = topk_w_base.clone()
        ids_hip = eplb_dynamic_postprocess(
            topk_ids,
            w_hip,
            non_pad,
            log2phy,
            num_valid,
            offset,
            fill_value=fill_value,
        )
        ids_ref, w_ref = _torch_ref(
            topk_ids,
            topk_w_base,
            non_pad,
            log2phy,
            num_valid,
            offset,
            fill_value=fill_value,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(ids_hip, ids_ref, rtol=0, atol=0)
        torch.testing.assert_close(w_hip, w_ref, rtol=0, atol=0)


@pytest.mark.parametrize("k", [1, 8])
@pytest.mark.parametrize("fill_value", [0, -1, -7])
def test_eplb_dynamic_postprocess_guards_invalid_live_routes_and_negative_padding(
    k: int, fill_value: int
) -> None:
    """Reviewer P1 repro: invalid live logical IDs (<0 or >=num_logical) and
    invalid num_valid counts (<=0 or >max_replicas) must never read out of
    bounds into neighboring guard rows; they must be masked with zero weight."""
    _require_gfx938()
    expected_masked = fill_value if fill_value < 0 else -1

    full_map = torch.tensor(
        [[101, 102], [10, 11], [20, 21], [301, 302]],
        device="cuda",
        dtype=torch.int64,
    )
    full_nv = torch.tensor([2, 2, 2, 2], device="cuda", dtype=torch.int64)
    # Contiguous middle slices inside a larger allocation with guard sentinels 101/301.
    log2phy = full_map[1:3]
    num_valid = full_nv[1:3]
    assert log2phy.is_contiguous() and num_valid.is_contiguous()

    # 1. Invalid live IDs (-1 and 2) alongside valid IDs (0 and 1), no padding.
    ids = torch.zeros((4, k), device="cuda", dtype=torch.int32)
    ids[0, :] = -1
    ids[1, :] = 2
    ids[2, :] = 0
    ids[3, :] = 1
    w = torch.full((4, k), 0.75, device="cuda", dtype=torch.float32)

    assert can_use_eplb_dynamic_postprocess(
        ids, w, None, log2phy, num_valid, 0, fill_value=fill_value
    )
    out = eplb_dynamic_postprocess(
        ids, w, None, log2phy, num_valid, 0, fill_value=fill_value
    )
    torch.cuda.synchronize()
    assert (out[0] == expected_masked).all() and (w[0] == 0.0).all()
    assert (out[1] == expected_masked).all() and (w[1] == 0.0).all()
    assert (out[2] == 10).all() and (w[2] == 0.75).all()
    assert (out[3] == 21).all() and (w[3] == 0.75).all()
    assert not ((out == 101).any() or (out == 301).any())

    # 2. Oversized replica count (3 > max_replicas=2) with offset=2, and count=0.
    bad_nv = torch.tensor([0, 3], device="cuda", dtype=torch.int64)
    ids2 = torch.zeros((2, k), device="cuda", dtype=torch.int32)
    ids2[0, :] = 0  # num_valid=0 -> invalid
    ids2[1, :] = 1  # num_valid=3 > 2, (1+2)%3=0 or row=0 offset=2 -> idx=2 OOB!
    w2 = torch.full((2, k), 0.5, device="cuda", dtype=torch.float32)
    out2 = eplb_dynamic_postprocess(
        ids2, w2, None, log2phy, bad_nv, 2, fill_value=fill_value
    )
    torch.cuda.synchronize()
    assert (out2[0] == expected_masked).all() and (w2[0] == 0.0).all()
    assert (out2[1] == expected_masked).all() and (w2[1] == 0.0).all()
    assert not ((out2 == 101).any() or (out2 == 301).any())

    # 3. Negative num_token_non_padded masks all rows cleanly.
    neg_pad = torch.tensor([-3], device="cuda", dtype=torch.int32)
    ids3 = torch.tensor([[0] * k, [1] * k], device="cuda", dtype=torch.int32)
    w3 = torch.full((2, k), 0.9, device="cuda", dtype=torch.float32)
    out3 = eplb_dynamic_postprocess(
        ids3, w3, neg_pad, log2phy, num_valid, 0, fill_value=fill_value
    )
    torch.cuda.synchronize()
    assert (w3 == 0.0).all()
    if fill_value < 0:
        assert (out3 == fill_value).all()
    else:
        assert (out3[0] == 10).all() and (out3[1] == 11).all()


@pytest.mark.parametrize("stride0", [1, 0])
def test_eplb_dynamic_postprocess_single_row_noncanonical_stride(
    stride0: int,
) -> None:
    """Reviewer P2 repro: a contiguous single-row map (shape=(1, 2)) can have
    stride(0) < max_replicas (e.g. (1, 1) from x[:, None].t() or (0, 1)) and
    must succeed whenever can_use_eplb_dynamic_postprocess returns True."""
    _require_gfx938()
    x = torch.tensor([10, 11], device="cuda", dtype=torch.int32)
    if stride0 == 1:
        mapping = x[:, None].t()  # shape (1, 2), stride (1, 1)
    else:
        mapping = x.as_strided((1, 2), (0, 1))
    assert mapping.shape == (1, 2) and mapping.stride() == (stride0, 1)
    assert mapping.is_contiguous()

    ids = torch.zeros((2, 8), device="cuda", dtype=torch.int32)
    weights = torch.ones_like(ids, dtype=torch.float32)
    counts = torch.tensor([2], device="cuda", dtype=torch.int32)
    args = (ids, weights, None, mapping, counts, 0)
    assert can_use_eplb_dynamic_postprocess(*args)
    out = eplb_dynamic_postprocess(*args)
    torch.cuda.synchronize()
    assert out.shape == (2, 8) and out.dtype == torch.int64
    assert out[:, 0].tolist() == [10, 11]
    assert (out[0] == 10).all() and (out[1] == 11).all()


def test_eplb_dynamic_postprocess_rejects_invalid_inputs() -> None:
    _require_gfx938()
    ids = torch.randint(0, 16, (8, 8), device="cuda", dtype=torch.int32)
    w = torch.rand((8, 8), device="cuda", dtype=torch.float32)
    npad = torch.tensor([5], device="cuda", dtype=torch.int32)
    l2p = torch.randint(0, 32, (16, 4), device="cuda", dtype=torch.int32)
    nv = torch.ones((16,), device="cuda", dtype=torch.int32)
    assert can_use_eplb_dynamic_postprocess(ids, w, npad, l2p, nv, 0, fill_value=0)

    bad_cases = [
        (ids.cpu(), w.cpu(), None, l2p.cpu(), nv.cpu(), 0, 0),
        (ids.to(torch.int16), w, None, l2p, nv, 0, 0),
        (ids, w.bfloat16(), None, l2p, nv, 0, 0),
        (ids, w[:4].contiguous(), None, l2p, nv, 0, 0),
        (torch.zeros((8, 33), device="cuda", dtype=torch.int32), torch.zeros((8, 33), device="cuda", dtype=torch.float32), None, l2p, nv, 0, 0),
        (ids, w, torch.tensor([1, 2], device="cuda", dtype=torch.int32), l2p, nv, 0, 0),
        (ids, w, None, l2p[:10].contiguous(), nv, 0, 0),
        (ids, w, None, l2p, nv, True, 0),
        (ids, w, None, l2p, nv, 0, True),
        (ids, w, None, l2p, nv, 0, 16),  # fill_value >= num_logical
    ]
    for bi, bw, bnp, bl, bnv, boff, bfill in bad_cases:
        assert not can_use_eplb_dynamic_postprocess(
            bi, bw, bnp, bl, bnv, boff, fill_value=bfill
        )
        with pytest.raises(ValueError):
            eplb_dynamic_postprocess(bi, bw, bnp, bl, bnv, boff, fill_value=bfill)


def test_eplb_dynamic_postprocess_capture_guard_and_cuda_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()
    eplb_mod._launch_fn.cache_clear()
    assert not is_eplb_dynamic_postprocess_prepared()

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_eplb_dynamic_postprocess"):
        eplb_mod._launch_fn()
    monkeypatch.undo()

    prepare_eplb_dynamic_postprocess()
    assert is_eplb_dynamic_postprocess_prepared()

    l2p = torch.randint(0, 128, (32, 4), device="cuda", dtype=torch.int32)
    nv = torch.randint(1, 5, (32,), device="cuda", dtype=torch.int32)
    ids_buf = torch.randint(0, 32, (64, 8), device="cuda", dtype=torch.int32)
    w_buf = torch.rand((64, 8), device="cuda", dtype=torch.float32) + 0.1
    npad_buf = torch.tensor([40], device="cuda", dtype=torch.int32)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = eplb_dynamic_postprocess(ids_buf, w_buf, npad_buf, l2p, nv, 5, fill_value=0)

    n_ids = torch.randint(0, 32, (64, 8), device="cuda", dtype=torch.int32)
    n_w = torch.rand((64, 8), device="cuda", dtype=torch.float32) + 0.2
    ids_buf.copy_(n_ids)
    w_buf.copy_(n_w)
    npad_buf.fill_(25)
    graph.replay()

    w_e = n_w.clone()
    out_e = eplb_dynamic_postprocess(n_ids, w_e, npad_buf, l2p, nv, 5, fill_value=0)
    torch.cuda.synchronize()

    torch.testing.assert_close(out_g, out_e, rtol=0, atol=0)
    torch.testing.assert_close(w_buf, w_e, rtol=0, atol=0)


def test_eplb_dynamic_postprocess_uses_input_device_context(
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

    ids = torch.randint(0, 16, (8, 8), device="cuda:0", dtype=torch.int32)
    w = torch.rand((8, 8), device="cuda:0", dtype=torch.float32)
    l2p = torch.randint(0, 32, (16, 4), device="cuda:0", dtype=torch.int32)
    nv = torch.ones((16,), device="cuda:0", dtype=torch.int32)

    def _spy_launch():
        seen_devs.append(active_dev[0])
        return lambda *a: 0

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(eplb_mod, "_launch_fn", _spy_launch)
    eplb_dynamic_postprocess(ids, w, None, l2p, nv, 0)
    assert seen_devs == [0]
    monkeypatch.undo()

    if torch.cuda.device_count() >= 2:
        props1 = torch.cuda.get_device_properties(1)
        if getattr(props1, "gcnArchName", "").split(":")[0] == "gfx938":
            with torch.cuda.device(1):
                ids1 = torch.randint(0, 16, (16, 8), device="cuda:1", dtype=torch.int32)
                w1 = torch.rand((16, 8), device="cuda:1", dtype=torch.float32)
                npad1 = torch.tensor([10], device="cuda:1", dtype=torch.int32)
                l2p1 = torch.randint(0, 32, (16, 4), device="cuda:1", dtype=torch.int32)
                nv1 = torch.randint(1, 5, (16,), device="cuda:1", dtype=torch.int32)
                w_ref = w1.clone()
                out_ref = eplb_dynamic_postprocess(ids1, w_ref, npad1, l2p1, nv1, 3)
                torch.cuda.synchronize(1)
            with torch.cuda.device(0):
                w_cross = w1.clone()
                out_cross = eplb_dynamic_postprocess(ids1, w_cross, npad1, l2p1, nv1, 3)
            torch.cuda.synchronize(1)
            torch.testing.assert_close(out_cross, out_ref, rtol=0, atol=0)
            torch.testing.assert_close(w_cross, w_ref, rtol=0, atol=0)
