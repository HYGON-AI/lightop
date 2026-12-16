# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run in a fresh process group on one idle gfx936 node.

timeout 900s torchrun --standalone --nproc-per-node=8 -m pytest -q \
    test/ci_tests/test_moe_int8_exchange.py -k ipc_exchange

One rank per physical GPU. A failed collective must terminate the whole job.
The independent oracle uses source/expert IDs; it never reads the kernel's
routing metadata. The dense expert output here is synthetic, not a GEMM.
"""

import os

import pytest
import torch
import torch.distributed as dist


def _inputs(counts, step):
    indices = [(r, t) for r, n in enumerate(counts) for t in range(n)]
    source, token = torch.tensor(indices, dtype=torch.long).view(-1, 2).T
    channel = torch.arange(4096)
    x = ((17 * source[:, None] + 11 * token[:, None] + channel + step) % 255 - 127).bfloat16()
    if len(x):
        x[0].zero_()
    # Include a hot expert, same-rank peers, masked slots and zero weights.
    e = (37 * source + token + step) % 61
    ids = torch.stack([e, e + 1, e + 64, e + 128, e + 448, e + 256], dim=1)
    ids = (ids + step * 64) % 512
    ids[::3, -1] = -1
    ids[1::7] = -1
    ids[2::7, 0] = 63
    if step == 3:
        ids[:, 0] = 63
    weights = torch.tensor([0.25, 0.125, 0.5, 0.0, -0.25, 0.0625]).expand(len(ids), 6).clone()
    return source, token, x, ids, weights


def _expert_rows(rows, experts):
    # Powers of two times small integers keep input products exactly representable.
    return (((rows * 7 + experts * 3)[:, None] + torch.arange(4096)) % 31 - 15).bfloat16()


def _oracle(counts, step, rank):
    source, token, x, ids, weights = _inputs(counts, step)
    local = source == rank
    offset = sum(counts[:rank])
    y = torch.zeros(counts[rank], 4096)
    unquantized = torch.zeros_like(y)
    # Reduce slots in top-k order, once per expert rank. Transport rounds
    # half away from zero, whereas dispatch input uses nearest-even.
    for owner in range(8):
        partial = torch.zeros_like(y)
        for s in range(6):
            expert = ids[local, s]
            rows = torch.where(expert // 64 == owner)[0]
            if len(rows):
                partial[rows] += (
                    _expert_rows(rows + offset, expert[rows]).float()
                    * weights[local, s][rows, None]
                )
        unquantized += partial
        rounded = partial.bfloat16().float()
        scale = (rounded.abs().amax(1, keepdim=True) / 127).clamp_min(1e-20)
        q = rounded.sign() * (rounded.abs() / scale + 0.5).floor().clamp_max(127)
        # Reconstruct a single FP32 rounding for each fused multiply-add.
        y = (q.double() * scale.double() + y.double()).float()
    rows, slots = torch.where(ids // 64 == rank)
    experts = ids[rows, slots]
    order = experts.argsort(stable=True)
    experts, rows = experts[order], rows[order]
    e = experts % 64
    sizes = torch.bincount(e, minlength=64)
    index = torch.arange(len(rows)) - (sizes.cumsum(0) - sizes)[e]
    selected = x[rows].float()
    maximum = selected.abs().amax(1, keepdim=True).clamp_min(1e-6)
    q = (selected * (127.0 / maximum)).round().to(torch.int8)
    return {
        "x": x[local],
        "ids": ids[local],
        "weights": weights[local],
        "expected": y.bfloat16(),
        "dense": unquantized,
        "counts": sizes.int(),
        "e": e,
        "index": index,
        "token": token[rows],
        "down": _expert_rows(rows, experts),
        "payload": q,
        "scales": maximum * (1.0 / 127.0),
    }


def test_exchange_reference():
    empty = _oracle([0] * 8, 0, 0)
    assert not empty["counts"].any() and empty["expected"].shape == (0, 4096)
    counts = [4, 3, 5, 0, 1, 2, 3, 4]
    results = [_oracle(counts, 0, r) for r in range(8)]
    assert sum(int(r["counts"].sum()) for r in results) == int((_inputs(counts, 0)[3] >= 0).sum())
    assert results[3]["expected"].shape == (0, 4096)
    assert not results[0]["expected"][1].any()
    assert not results[0]["payload"][0].any()
    assert torch.isfinite(results[0]["scales"]).all()
    assert any((r["dense"] != r["expected"].float()).any() for r in results)


@pytest.mark.parametrize("capacity", [1, 5, 40, 80, 128])
def test_exchange_workspace_layout(capacity):
    """Check the wire sizes, including the sentinel at maximum capacity."""
    from lightop.communication.moe_int8_exchange import _layout

    page_bytes = 4096 + 16
    total, regions = _layout(capacity, page_bytes)
    assert [size for _, size in regions] == [
        page_bytes,
        (6 * capacity + 1) * 8,
        8 * capacity * (4096 + 4),
        128,
    ]
    end = 0
    for start, size in regions:
        assert start == (end + 255) // 256 * 256
        end = start + size
    assert total == (end + 255) // 256 * 256


def test_combine_rejects_invalid_tensors_before_ipc(monkeypatch):
    """An invalid local tensor must never be published to the peer group."""
    from types import SimpleNamespace

    from lightop.communication import MoeInt8Exchange

    exchange = MoeInt8Exchange.__new__(MoeInt8Exchange)
    exchange.capacity = 2
    exchange.device = torch.device("meta")
    ids = torch.empty((2, 6), device="meta", dtype=torch.int64)
    exchange._pending = (17, ids, ids.float())
    stream = SimpleNamespace(cuda_stream=17)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    down = torch.empty((64, 16, 4096), device="meta", dtype=torch.bfloat16)
    for invalid in (down.float(), down[:, :4], down.transpose(0, 1)):
        with pytest.raises(ValueError, match="expert rows"):
            exchange.combine(invalid)
    for invalid in (
        down.new_empty((2, 4096), dtype=torch.float32),
        down.new_empty((1, 4096)),
        down.new_empty((2, 8192))[:, ::2],
        torch.empty((2, 4096), dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="out"):
            exchange.combine(down, out=invalid)
    assert exchange._pending is not None


def _load_inputs(data, x, ids, weights, down):
    x.copy_(data["x"])
    ids.copy_(data["ids"])
    weights.copy_(data["weights"])
    down[data["e"].to(x.device), data["index"].to(x.device)] = data["down"].to(x.device)


def _verify(data, result):
    ((packed, scales), sizes), y = result
    e = data["e"].to(y.device)
    j = data["index"].to(y.device)
    assert torch.equal(sizes.cpu(), data["counts"])
    assert torch.equal(packed[e, j].cpu(), data["payload"])
    assert torch.equal(scales[e, j].cpu(), data["scales"])
    assert torch.equal(y.cpu().view(torch.int16), data["expected"].view(torch.int16))


def _case(exchange, device, rank, counts):
    n = counts[rank]
    x = torch.empty((n, 4096), device=device, dtype=torch.bfloat16)
    ids = torch.empty((n, 6), device=device, dtype=torch.long)
    weights = torch.empty((n, 6), device=device)
    down = torch.empty((64, 8 * exchange.capacity, 4096), device=device, dtype=torch.bfloat16)
    initial = _oracle(counts, 0, rank)
    _load_inputs(initial, x, ids, weights, down)
    eager = exchange.dispatch(x, ids, weights), exchange.combine(down)
    _verify(initial, eager)
    del eager
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = exchange.dispatch(x, ids, weights), exchange.combine(down)
    for step in (1, 2, 3):
        case = _oracle(counts, step, rank)
        _load_inputs(case, x, ids, weights, down)
        for _ in range(3):
            graph.replay()
        _verify(case, captured)


@pytest.mark.skipif(
    not torch.version.hip or os.getenv("WORLD_SIZE") != "8" or os.getenv("LOCAL_WORLD_SIZE") != "8",
    reason="requires an isolated torchrun group of eight peer-connected HCUs",
)
def test_ipc_exchange():
    from lightop.communication import MoeInt8Exchange

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            for early, prefix in [(False, False), (True, False), (True, True)]:
                exchange = MoeInt8Exchange(
                    dist.group.WORLD, 128, device, early_publish=early, wave_prefix=prefix
                )
                for counts in [
                    [0] * 8,
                    [0, 1, 12, 13, 16, 17, 40, 80],
                    [40] * 8,
                    [80] * 8,
                    [128, 127, 96, 70, 60, 32, 2, 0],
                ]:
                    _case(exchange, device, rank, counts)
                exchange.close()
    finally:
        dist.destroy_process_group()
