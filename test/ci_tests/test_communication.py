# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU IPC layout, buffer reuse, and EP rank-partial correctness.

The tests use independent collective, vocabulary lookup, and quantization
references. Run on a single host with visible peer-connected HCU devices.
"""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def test_communication_exports():
    from lightop import communication as comm

    assert comm.IpcPeerBuffer.gather is comm.IpcPeerBuffer.all_gather
    assert comm.PrefillPeerBuffer is comm.IpcPeerBuffer
    assert comm.PrefillVocabExchange is comm.VocabEmbeddingExchange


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
    "world, case", [(2, _check_ipc_all_gather_and_vocab_embedding)]
)
def test_ipc_communication(tmp_path, world, case):
    if not torch.version.hip or torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} peer-connected HCU devices")
    mp.spawn(_run_rank, args=(world, str(tmp_path / "rendezvous"), case), nprocs=world, join=True)
