# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU IPC layout, buffer reuse, and EP rank-partial correctness.

The tests use independent collective, vocabulary lookup, and quantization
references. Run on a single host with visible peer-connected HCU devices.

For the multinode test, run torchrun with two or more hosts, with the same
number of workers (four or eight) per host, and pass -m pytest with -k multinode.
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def test_communication_exports():
    from lightop import communication as comm

    assert {
        "IpcPeerBuffer",
        "MoeInt8Combine",
        "MoeInt8Exchange",
        "MultinodeAllGather",
        "VocabEmbeddingExchange",
    } <= set(comm.__all__)
    assert all("prefill" not in name.lower() for name in comm.__all__)
    assert callable(comm.VocabEmbeddingExchange.embed)
    assert callable(comm.MoeInt8Combine.combine)
    assert callable(comm.MoeInt8Exchange.dispatch)
    assert callable(comm.MoeInt8Exchange.combine)
    assert callable(comm.MoeInt8Exchange.close)
    assert comm.IpcPeerBuffer.gather is comm.IpcPeerBuffer.all_gather
    assert comm.MultinodeAllGather.gather is comm.MultinodeAllGather.all_gather
    assert comm.PrefillPeerBuffer is comm.IpcPeerBuffer
    assert comm.PrefillVocabExchange is comm.VocabEmbeddingExchange
    assert comm.Int8RankPartials is comm.MoeInt8Combine
    assert comm.MultinodePrefillGather is comm.MultinodeAllGather
    assert issubclass(comm.TwoNodePrefillGather, comm.MultinodeAllGather)
    assert comm.TwoNodePrefillGather._required_nodes == 2


def _gather(tensor, world):
    rows = [torch.empty_like(tensor) for _ in range(world)]
    dist.all_gather(rows, tensor)
    return rows


def _check_ipc_all_gather_and_vocab_embedding(rank, world, control):
    from lightop.communication import IpcPeerBuffer, VocabEmbeddingExchange

    device = torch.device("cuda", rank)
    peer = IpcPeerBuffer(
        dist.group.WORLD, 257 * 64 * 2, device, control, peer_sync=True, double_buffer=True
    )
    base = torch.arange(257 * 64, device=device).reshape(257, 64)
    for step in range(5):
        local = ((base + rank + step) % 101 - 50).to(torch.bfloat16)
        interleaved = step != 0
        expand = step == 4
        output = torch.empty(
            (local.shape[0] * world, local.shape[1]),
            device=device,
            dtype=torch.float32 if expand else local.dtype,
        )
        peer.all_gather(
            output.view(-1).view(torch.int32),
            local.view(-1).view(torch.int32),
            row_words=local.shape[1] // 2 if interleaved else 0,
            expand_bf16=expand,
        )
        gathered = _gather(local, world)
        expected = (
            torch.stack(gathered, dim=1).flatten(0, 1) if interleaved else torch.cat(gathered)
        )
        assert torch.equal(output, expected.to(output.dtype)), (rank, step)

    # Misaligned words exercise the scalar copy and non-power-of-two row layout.
    peer = IpcPeerBuffer(
        dist.group.WORLD, 9 * 4, device, control, peer_sync=True, double_buffer=True
    )
    for step in range(4):
        values = torch.arange(18, device=device).add(rank + step).to(torch.bfloat16).view(3, 6)
        actual = torch.empty((3 * world, 6), device=device, dtype=torch.float32)
        peer.all_gather(
            actual.view(torch.int32), values.view(torch.int32), row_words=3, expand_bf16=True
        )
        expected = torch.stack(_gather(values, world), dim=1).flatten(0, 1).float()
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), (rank, step)

    rows_per_shard = 8
    vocab = rows_per_shard * world
    width = 5120
    full = ((torch.arange(vocab * width, device=device).reshape(vocab, width) % 251) - 125).to(
        torch.bfloat16
    )
    full[0, :2] = -0.0
    start = rank * rows_per_shard
    end = start + rows_per_shard
    exchange = VocabEmbeddingExchange(dist.group.WORLD, device, max_rows=16, control_group=control)
    for offset, dtype in ((0, torch.int32), (3, torch.int64)):
        ids = (torch.arange(16 * world, device=device, dtype=dtype) + offset) % vocab
        ids[1] = -1
        ids[-1] = vocab
        result = exchange.embed(ids, full[start:end], start, end, vocab)
        local_ids = ids[rank::world].to(torch.int64)
        expected = full[local_ids.clamp(0, vocab - 1)].clone()
        expected[(local_ids < 0) | (local_ids >= vocab)] = 0
        expected[expected == 0] = 0
        assert torch.equal(result.view(torch.int16), expected.view(torch.int16)), rank


def _expert_rows(rank, cap, hidden, world, topk, device):
    columns = torch.arange(hidden, device=device)
    rows = torch.arange(world * cap * topk, device=device)[:, None]
    # Each tile gets a known positive maximum. Its INT8 scaled nonzero values
    # stay away from half-integer boundaries under different division codegen.
    values = (rows + 2 * rank + columns) % 3 - 1
    values = torch.where(columns % 256 == 0, 1, values)
    if hidden == 5120:
        # Different ranges ensure the two layouts produce different scales.
        values = values * (1 << (columns // 256 % 4))
    return values.to(torch.bfloat16)


def _check_moe_int8_combine(rank, world, control):
    _check_moe_int8_combine_layout(
        rank, world, control, hidden=512, per_token=None, scale_width=256
    )
    _check_moe_int8_combine_layout(
        rank, world, control, hidden=512, per_token=True, scale_width=256
    )
    _check_moe_int8_combine_layout(
        rank, world, control, hidden=5120, per_token=False, scale_width=256
    )
    _check_moe_int8_combine_layout(
        rank, world, control, hidden=5120, per_token=True, scale_width=5120
    )


def _check_moe_int8_combine_layout(rank, world, control, hidden, per_token, scale_width):
    from lightop.communication import MoeInt8Combine

    device = torch.device("cuda", rank)
    cap, topk = 8, 4
    counts = torch.arange(world * cap * topk, device=device, dtype=torch.int32).view(
        world, cap, topk
    )
    inverse = torch.full_like(counts, -1)
    inverse[rank, :, :2] = counts[rank, :, :2]
    inverse[(rank - 1) % world, :, 2] = counts[(rank - 1) % world, :, 2]
    weight = torch.tensor([0.5, 0.25, 0.125, 0.0], device=device).expand_as(counts).contiguous()
    down = _expert_rows(rank, cap, hidden, world, topk, device)
    next_rank = (rank + 1) % world
    ids = (
        torch.tensor([2 * rank, 2 * rank + 1, 2 * next_rank, -1], device=device, dtype=torch.int32)
        .expand(cap, topk)
        .contiguous()
    )
    shared = torch.full((cap, hidden), 0.25, device=device, dtype=torch.bfloat16)
    result = torch.empty_like(shared)
    options = {} if per_token is None else {"per_token": per_token}
    partials = MoeInt8Combine(
        dist.group.WORLD,
        cap,
        hidden,
        device,
        control_group=control,
        **options,
    )
    assert partials.tiles == hidden // scale_width

    def roundtrip(partial):
        partial = partial.to(torch.bfloat16).float().view(cap, -1, scale_width)
        scale = (partial.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(1e-20)
        magnitude = (partial.abs() / scale + 0.5).floor().clamp_max(127)
        return (torch.copysign(magnitude, partial) * scale).view(cap, hidden)

    routes = counts[rank].to(torch.int64)
    local = roundtrip(0.5 * down[routes[:, 0]].float() + 0.25 * down[routes[:, 1]].float())
    other = _expert_rows(next_rank, cap, hidden, world, topk, device)
    remote = roundtrip(0.125 * other[routes[:, 2]].float())
    unfused = (local + remote).to(torch.bfloat16)
    expected = (unfused.float() * 0.5).to(torch.bfloat16)
    expected = (expected.float() + shared.float()).to(torch.bfloat16)

    actual = partials.combine(
        inverse,
        weight,
        down,
        ids,
        result,
        local_experts=2,
        topk=topk,
        shared_output=shared,
        routed_scaling_factor=0.5,
    )
    assert actual is result and torch.equal(actual, expected)
    partials.barrier()

    for skip_invalid in (False, True):
        partials.send(
            inverse,
            weight,
            down,
            topk,
            groups_per_cta=4,
            num_warps=2,
            skip_invalid_routes=skip_invalid,
        )
        partials.barrier()
        partials.receive(ids, result, 2, topk, shared_output=shared, routed_scaling_factor=0.5)
        assert torch.equal(result, expected), (rank, skip_invalid)
        partials.barrier()

    partials.send(inverse, weight, down, topk, groups_per_cta=1, num_warps=1)
    partials.barrier()
    # Different ID width, non-vector-aligned output, and no fused epilogue.
    unaligned = torch.empty(cap * hidden + 1, device=device, dtype=torch.bfloat16)[1:]
    partials.receive(ids.to(torch.int64), unaligned.view(cap, hidden), 2, topk, receive_block=128)
    assert torch.equal(unaligned.view(cap, hidden), unfused), rank
    partials.barrier()


def _run_rank(rank, world, init_file, case):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        control = dist.new_group(backend="gloo")
        case(rank, world, control)
        torch.cuda.synchronize()
        dist.barrier(group=control)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world, case", [(2, _check_ipc_all_gather_and_vocab_embedding), (8, _check_moe_int8_combine)]
)
def test_ipc_communication(tmp_path, world, case):
    if not torch.version.hip or torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} peer-connected HCU devices")
    mp.spawn(_run_rank, args=(world, str(tmp_path / "rendezvous"), case), nprocs=world, join=True)


@pytest.mark.parametrize(
    "counts, topology",
    [
        ((4, 4), (2, 4)),
        ((8, 8), (2, 8)),
        ((4, 4, 4), (3, 4)),
        ((8, 8, 8, 8), (4, 8)),
        ((4, 8), None),
        ((4, 4, 8), None),
        ((8,), None),
    ],
)
def test_multinode_all_gather_topology(counts, topology):
    from lightop.communication.multinode_all_gather import _all_gather_topology

    hosts = [str(host) for host, count in enumerate(counts) for _ in range(count)]
    if topology is not None:
        assert _all_gather_topology(hosts) == topology
        hosts[0], hosts[-1] = hosts[-1], hosts[0]
    with pytest.raises(ValueError):
        _all_gather_topology(hosts)


def test_ipc_peer_buffer_device_normalization_and_context(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from lightop.communication import ipc_peer_buffer as mod

    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    with pytest.raises(ValueError, match="HCU device"):
        mod.IpcPeerBuffer(group, 64, "cpu")

    active, seen = [], []

    @contextmanager
    def fake_device(dev):
        active.append(dev)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(mod.torch.cuda, "device", fake_device)
    monkeypatch.setattr(mod.torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(mod.torch.cuda, "current_stream", lambda dev: dev)
    monkeypatch.setattr(mod.torch.cuda, "Event", lambda: SimpleNamespace(record=lambda s: None))
    monkeypatch.setattr(mod.ctypes, "CDLL", lambda name: SimpleNamespace())
    monkeypatch.setattr(mod.torch, "zeros", lambda *a, device=None, **kw: device)
    monkeypatch.setattr(
        mod.dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out))
    )
    monkeypatch.setattr(
        mod.IpcPeerBuffer,
        "_allocate",
        lambda self, size, *, fine_grained=False: (seen.append(active[-1]), (SimpleNamespace(value=1), [1, 2]))[1],
    )

    assert mod.IpcPeerBuffer(group, 64, "cuda:3").device == torch.device("cuda", 3)
    assert mod.IpcPeerBuffer(group, 64, torch.device("cuda")).device == torch.device("cuda", 2)
    assert seen == [torch.device("cuda", 3), torch.device("cuda", 2)]


def test_multinode_all_gather():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if local_size not in (4, 8) or world < 2 * local_size or world % local_size:
        pytest.skip("requires torchrun on multiple hosts with four or eight ranks per host")
    if not torch.version.hip or torch.cuda.device_count() < local_size:
        pytest.skip("requires peer-connected HCU devices")
    from lightop.communication import MultinodeAllGather

    assert MultinodeAllGather.is_available(), "LightOp must be built with RCCL"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank()
        control = dist.new_group(backend="gloo")
        gather = MultinodeAllGather(control, device, 4 << 20)
        try:
            for rows in (1, 16, 128, 512, 1024):
                shard = torch.arange(rows * 1024, dtype=torch.int32, device=device)
                shard = shard.view(rows, 1024).add_(rank * 2000000)
                output = shard.new_empty((world * rows, 1024))
                for interleave in (False, True):
                    gathered = _gather(shard, world)
                    expected = (
                        torch.stack(gathered, dim=1).reshape_as(output)
                        if interleave
                        else torch.cat(gathered)
                    )
                    matched = torch.ones((), dtype=torch.bool, device=device)
                    for _ in range(25):
                        shard.add_(1)
                        expected.add_(1)
                        gather.all_gather(output, shard, interleave=interleave)
                        matched.logical_and_((output == expected).all())
                    assert matched.item(), (rank, rows, interleave)
            for rows, cols in ((2048, 256), (17, 12), (2048, 48)):
                shard = torch.arange(rows * cols, dtype=torch.int32, device=device)
                shard = shard.view(rows, cols).add_(rank * 2000000)
                output = shard.new_empty((world * rows, cols))
                gather.all_gather(output, shard, interleave=True)
                expected = torch.stack(_gather(shard, world), dim=1).reshape_as(output)
                assert torch.equal(output, expected)
        finally:
            dist.barrier(group=control)
            gather.close()
    finally:
        dist.destroy_process_group()
