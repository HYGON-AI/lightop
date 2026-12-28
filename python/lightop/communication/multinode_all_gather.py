# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Cross-node RCCL exchange and node-local HIP IPC gather."""

import socket

import torch
import torch.distributed as dist

from .. import op
from .ipc_peer_buffer import IpcPeerBuffer


def _all_gather_topology(hosts: list[str]) -> tuple[int, int]:
    """Return (nodes, local_size) for equally sized, contiguous host blocks."""
    local_size = hosts.count(hosts[0])
    nodes, remainder = divmod(len(hosts), local_size)
    starts = hosts[::local_size]
    if (
        local_size not in (4, 8)
        or nodes < 2
        or remainder
        or len(set(starts)) != nodes
        or any(host != starts[rank // local_size] for rank, host in enumerate(hosts))
    ):
        raise ValueError("Expected equally sized, contiguous host blocks of four or eight ranks")
    return nodes, local_size


class MultinodeAllGather:
    """Gather across contiguous host blocks of four or eight ranks.

    All group members must call gather in the same order with equal shard
    shapes. Each rank submits the cross-node exchange, local barrier and pull on
    its current stream.
    """

    _required_nodes = None

    @staticmethod
    def is_available() -> bool:
        return hasattr(op, "multinode_all_gather")

    def __init__(self, cpu_group, device: torch.device, max_bytes: int) -> None:
        if not self.is_available():
            raise RuntimeError("Multinode all-gather requires a LightOp build with RCCL")
        size = cpu_group.size()
        if size < 8 or size % 4 or max_bytes <= 0 or max_bytes % 16:
            raise ValueError("Expected a valid CP size and a 16-byte-aligned capacity")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Multinode all-gather requires an HCU device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.max_bytes = max_bytes
        hosts = [None] * size
        dist.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
        self.nodes, self.local_size = _all_gather_topology(hosts)
        if self._required_nodes is not None and self.nodes != self._required_nodes:
            raise ValueError(f"Expected exactly {self._required_nodes} hosts")
        if size > 65535 or max_bytes * size > (1 << 31) - 1:
            raise ValueError("Multinode all-gather capacity exceeds the kernel index range")
        node, self.local_rank = divmod(cpu_group.rank(), self.local_size)
        ranks = dist.get_process_group_ranks(cpu_group)
        start = node * self.local_size
        local = dist.new_group(
            ranks[start : start + self.local_size],
            backend="gloo",
            use_local_synchronization=True,
        )
        self._ipc = IpcPeerBuffer(
            local,
            max_bytes * self.nodes,
            self.device,
            local,
            peer_sync=True,
            double_buffer=True,
        )
        ids = [None] * size
        uid = op.multinode_all_gather_unique_id() if node == 0 else None
        dist.all_gather_object(ids, uid, group=cpu_group)
        self._comm = op.multinode_all_gather_init(
            ids[self.local_rank], node, self.device.index, self.nodes
        )
        self._slot = 0

    def all_gather(
        self, output: torch.Tensor, shard: torch.Tensor, *, interleave: bool = False
    ) -> None:
        """Write all shards into output in rank-major or interleaved row order."""
        if not self._comm:
            raise RuntimeError("Multinode all-gather communicator is closed")
        if not 0 < shard.nbytes <= self.max_bytes:
            raise ValueError("Shard exceeds the multinode all-gather capacity")
        ipc = self._ipc
        # Once every local peer has published N+1, no peer can still be
        # reading N. N+2 then reuses the slot from N.
        ipc.start()
        op.multinode_all_gather(
            output,
            shard,
            ipc.peers,
            ipc.flags,
            self._comm,
            ipc.storage.value,
            ipc.flag_storage.value,
            self._slot * ipc.size,
            self.local_rank,
            interleave,
            self.nodes,
        )
        ipc.finish()
        self._slot ^= 1

    gather = all_gather

    def close(self) -> None:
        if self._comm:
            self._ipc.completed.synchronize()
            try:
                op.multinode_all_gather_destroy(self._comm)
            finally:
                self._comm = 0
                self._ipc.close()


class TwoNodeAllGather(MultinodeAllGather):
    """Compatibility entry point for an exact two-host topology."""

    _required_nodes = 2


TwoNodePrefillGather = TwoNodeAllGather
