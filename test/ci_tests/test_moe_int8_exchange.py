# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run in a fresh process group on one idle wave64 HIP node.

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


_LOCAL = {4096: 64, 5120: 48}


def _inputs(counts, step, hidden_size):
    width = _LOCAL[hidden_size]
    indices = [(r, t) for r, n in enumerate(counts) for t in range(n)]
    source, token = torch.tensor(indices, dtype=torch.long).view(-1, 2).T
    channel = torch.arange(hidden_size)
    x = ((17 * source[:, None] + 11 * token[:, None] + channel + step) % 255 - 127).bfloat16()
    # Exercise non-unit scales and ties without changing the row maximum.
    x[:, ::7] *= 0.25
    x *= (2.0 ** ((source + token + step) % 5 - 2)).bfloat16()[:, None]
    if len(x):
        x[0].zero_()
    # Include a hot expert, same-rank peers, masked slots and zero weights.
    e = (37 * source + token + step) % (width - 3)
    ids = torch.stack(
        [e, e + 1, e + width, e + 2 * width, e + 7 * width, e + 4 * width], dim=1
    )
    ids = (ids + step * width) % (8 * width)
    ids[::3, -1] = -1
    ids[1::7] = -1
    ids[2::7, 0] = 8 * width - 1
    if step == 3:
        ids[:, 0] = width - 1
    weights = torch.tensor([0.25, 0.125, 0.5, 0.0, -0.25, 0.0625]).expand(len(ids), 6).clone()
    return source, token, x, ids, weights


def _expert_rows(rows, experts, hidden_size):
    # Powers of two times small integers keep input products exactly representable.
    return (((rows * 7 + experts * 3)[:, None] + torch.arange(hidden_size)) % 31 - 15).bfloat16()


def _oracle(counts, step, rank, hidden_size):
    width = _LOCAL[hidden_size]
    source, token, x, ids, weights = _inputs(counts, step, hidden_size)
    local = source == rank
    offset = sum(counts[:rank])
    y = torch.zeros(counts[rank], hidden_size)
    unquantized = torch.zeros_like(y)
    # Reduce slots in top-k order, once per expert rank. Transport rounds
    # half away from zero, whereas dispatch input uses nearest-even.
    for owner in range(8):
        partial = torch.zeros_like(y)
        for s in range(6):
            expert = ids[local, s]
            rows = torch.where(expert // width == owner)[0]
            if len(rows):
                partial[rows] += (
                    _expert_rows(rows + offset, expert[rows], hidden_size).float()
                    * weights[local, s][rows, None]
                )
        unquantized += partial
        rounded = partial.bfloat16().float()
        scale = (rounded.abs().amax(1, keepdim=True) / 127).clamp_min(1e-20)
        q = rounded.sign() * (rounded.abs() / scale + 0.5).floor().clamp_max(127)
        # Reconstruct a single FP32 rounding for each fused multiply-add.
        y = (q.double() * scale.double() + y.double()).float()
    rows, slots = torch.where(ids // width == rank)
    experts = ids[rows, slots]
    order = experts.argsort(stable=True)
    experts, rows = experts[order], rows[order]
    e = experts % width
    sizes = torch.bincount(e, minlength=width)
    index = torch.arange(len(rows)) - (sizes.cumsum(0) - sizes)[e]
    origins = torch.bincount(e * 8 + source[rows], minlength=width * 8).view(width, 8)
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
        "ranges": ((origins.cumsum(1) - origins) << 32) | origins,
        "down": _expert_rows(rows, experts, hidden_size),
        "payload": q,
        "scales": maximum * (1.0 / 127.0),
    }


@pytest.mark.parametrize("hidden_size", [4096, 5120])
def test_exchange_reference(hidden_size):
    empty = _oracle([0] * 8, 0, 0, hidden_size)
    assert not empty["counts"].any() and empty["expected"].shape == (0, hidden_size)
    counts = [4, 3, 5, 0, 1, 2, 3, 4]
    results = [_oracle(counts, 0, r, hidden_size) for r in range(8)]
    assert sum(int(r["counts"].sum()) for r in results) == int((_inputs(counts, 0, hidden_size)[3] >= 0).sum())
    assert results[3]["expected"].shape == (0, hidden_size)
    assert not results[0]["expected"][1].any()
    assert not results[0]["payload"][0].any()
    assert torch.isfinite(results[0]["scales"]).all()
    assert any((r["dense"] != r["expected"].float()).any() for r in results)


@pytest.mark.parametrize("capacity", [1, 5, 40, 80, 128, 192])
@pytest.mark.parametrize("hidden_size", [4096, 5120])
def test_exchange_workspace_layout(capacity, hidden_size):
    """Check the wire sizes, including the sentinel at maximum capacity."""
    from lightop.communication.moe_int8_exchange import _layout

    from lightop import op

    page_bytes = op.moe_int8_dispatch_workspace_bytes(hidden_size)
    # Both slots reserve six 32-token routing words, even for shorter requests.
    routing_bytes = 8 * _LOCAL[hidden_size] * (192 // 32) * 4
    assert page_bytes == 128 + 2 * (routing_bytes + 192 * (4 + hidden_size))
    if hidden_size == 4096:
        assert op.moe_int8_dispatch_workspace_bytes() == page_bytes
    total, regions = _layout(capacity, page_bytes, hidden_size)
    assert [size for _, size in regions] == [
        page_bytes,
        (6 * capacity + 1) * 8,
        8 * capacity * (hidden_size + 4),
        128,
    ]
    end = 0
    for start, size in regions:
        assert start == (end + 255) // 256 * 256
        end = start + size
    assert total == (end + 255) // 256 * 256


@pytest.mark.parametrize("hidden_size", [4096, 5120])
def test_combine_rejects_invalid_tensors_before_ipc(monkeypatch, hidden_size):
    """An invalid local tensor must never be published to the peer group."""
    from types import SimpleNamespace

    from lightop.communication import MoeInt8Exchange

    exchange = MoeInt8Exchange.__new__(MoeInt8Exchange)
    exchange.hidden_size = hidden_size
    exchange.local_experts = _LOCAL[hidden_size]
    exchange.capacity = 2
    exchange.device = torch.device("meta")
    ids = torch.empty((2, 6), device="meta", dtype=torch.int64)
    exchange._pending = (17, ids, ids.float())
    stream = SimpleNamespace(cuda_stream=17)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    down = torch.empty((exchange.local_experts, 16, hidden_size), device="meta", dtype=torch.bfloat16)
    for invalid in (down.float(), down[:, :4], down.transpose(0, 1)):
        with pytest.raises(ValueError, match="expert rows"):
            exchange.combine(invalid)
    for invalid in (
        down.new_empty((2, hidden_size), dtype=torch.float32),
        down.new_empty((1, hidden_size)),
        down.new_empty((2, 2 * hidden_size))[:, ::2],
        torch.empty((2, hidden_size), dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="out"):
            exchange.combine(down, out=invalid)
    assert exchange._pending is not None


def _load_inputs(data, x, ids, weights, down):
    x.copy_(data["x"])
    ids.copy_(data["ids"])
    weights.copy_(data["weights"])
    down[data["e"].to(x.device), data["index"].to(x.device)] = data["down"].to(x.device)


def _verify(data, result, exchange):
    ((packed, scales), sizes), y = result
    e = data["e"].to(y.device)
    j = data["index"].to(y.device)
    assert torch.equal(sizes.cpu(), data["counts"])
    assert torch.equal(exchange._source[e, j].cpu(), data["token"].int())
    assert torch.equal(exchange._ranges.cpu(), data["ranges"])
    assert torch.equal(packed[e, j].cpu(), data["payload"])
    assert torch.equal(scales[e, j].cpu(), data["scales"])
    assert torch.equal(y.cpu().view(torch.int16), data["expected"].view(torch.int16))


def _case(exchange, device, rank, counts):
    n = counts[rank]
    hidden_size = exchange.hidden_size
    x = torch.empty((n, hidden_size), device=device, dtype=torch.bfloat16)
    ids = torch.empty((n, 6), device=device, dtype=torch.long)
    weights = torch.empty((n, 6), device=device)
    down = torch.empty(
        (_LOCAL[hidden_size], 8 * exchange.capacity, hidden_size), device=device, dtype=torch.bfloat16
    )
    initial = _oracle(counts, 0, rank, hidden_size)
    _load_inputs(initial, x, ids, weights, down)
    eager = exchange.dispatch(x, ids, weights), exchange.combine(down)
    _verify(initial, eager, exchange)
    del eager
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = exchange.dispatch(x, ids, weights), exchange.combine(down)
    for step in (1, 2, 3):
        case = _oracle(counts, step, rank, hidden_size)
        _load_inputs(case, x, ids, weights, down)
        for _ in range(3):
            graph.replay()
        _verify(case, captured, exchange)


@pytest.fixture(scope="module")
def ipc_group():
    # Reuse the torchrun rendezvous across widths. Reinitializing Gloo without
    # an external synchronization can reconnect to peers from the previous test.
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if torch.cuda.get_device_properties(device).warp_size != 64:
        pytest.skip("requires wave64")
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        yield rank, device
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.version.hip or os.getenv("WORLD_SIZE") != "8" or os.getenv("LOCAL_WORLD_SIZE") != "8",
    reason="requires an isolated torchrun group of eight peer-connected HCUs",
)
@pytest.mark.parametrize("hidden_size", [4096, 5120])
def test_ipc_exchange(hidden_size, ipc_group):
    from lightop.communication import MoeInt8Exchange

    rank, device = ipc_group
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(ValueError, match="matching capacity"):
            MoeInt8Exchange(dist.group.WORLD, 192, device, hidden_size=5120 if rank else 4096)
        with pytest.raises(ValueError, match="matching capacity"):
            MoeInt8Exchange(dist.group.WORLD, 193, device, hidden_size=hidden_size)
        # Existing callers can still reserve the shorter expert stride.
        exchange = MoeInt8Exchange(dist.group.WORLD, 128, device, hidden_size=hidden_size)
        _case(exchange, device, rank, [128, 127, 96, 70, 60, 32, 2, 0])
        exchange.close()
        for early, prefix in [(False, False), (True, False), (True, True)]:
            exchange = MoeInt8Exchange(
                dist.group.WORLD, 192, device, hidden_size=hidden_size,
                early_publish=early, wave_prefix=prefix
            )
            for counts in [
                [0] * 8,
                [0, 1, 12, 13, 16, 17, 40, 80],
                *([[6 * bs] * 8 for bs in range(1, 17)] if hidden_size == 5120 and early
                  and not prefix else [[40] * 8, [80] * 8]),
                [128, 127, 96, 70, 60, 32, 2, 0],
                [192, 191, 161, 160, 129, 128, 1, 0],
                [192] * 8,
            ]:
                _case(exchange, device, rank, counts)
            exchange.close()
