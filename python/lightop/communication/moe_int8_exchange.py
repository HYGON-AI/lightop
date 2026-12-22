# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Paired rowwise INT8 expert exchange for a single eight-rank IPC group."""

from typing import NamedTuple

import torch
import torch.distributed as dist

from .. import op
from .ipc_peer_buffer import IpcPeerBuffer

# Keep the public tensor shapes and the IPC partition sizes in sync with
# csrc/kernels/communication/moe_int8_ipc.h.
_RANKS = 8
_HIDDEN = 4096
_EXPERTS_BY_WIDTH = {_HIDDEN: 64, 5120: 48}
_TOP_K = 6
_MAX_CAPACITY = 192
_ALIGNMENT = 256


class _Partition(NamedTuple):
    peers: torch.Tensor
    address: int
    size: int


def _layout(
    capacity: int, page_bytes: int, hidden_size: int = _HIDDEN
) -> tuple[int, list[tuple[int, int]]]:
    """Return the allocation size and (offset, size) in bytes for each IPC region."""
    # One extra Route (INT32 expert, FP32 weight) carries the source row count.
    metadata_bytes = (_TOP_K * capacity + 1) * 8
    # Each rank sends one INT8 vector and one FP32 scale per token.
    data_bytes = _RANKS * capacity * (hidden_size + 4)
    epoch_bytes = 128
    position, regions = 0, []
    for size in (page_bytes, metadata_bytes, data_bytes, epoch_bytes):
        regions.append((position, size))
        position += (size + _ALIGNMENT - 1) & -_ALIGNMENT
    return position, regions


class MoeInt8Exchange:
    """Collectively construct on one wave64 host with HIP IPC before graph capture.

    Each rank must call dispatch and combine in pairs, even with zero input
    tokens. Use one ordered stream per pair, no concurrent pairs or replays,
    and keep the object alive for all replays. The routes must contain distinct
    physical experts or -1 for padding. Width 4096 has 64 experts per rank
    (512 total), width 5120 has 48 (384 total). Do not mutate routing
    tensors until combine completes. Only the counted expert rows are defined.

    All ranks must agree on width, capacity, group order and publication. With
    early_publish=False the same wire format is used, but the route metadata
    is published by combine with a separate barrier for comparison. The
    optional wave_prefix also uses the wave scan for batches of 40 or more.
    """

    hidden_size = _HIDDEN
    local_experts = _EXPERTS_BY_WIDTH[_HIDDEN]

    def __init__(
        self,
        group,
        capacity: int,
        device: torch.device,
        *,
        control_group=None,
        hidden_size: int = _HIDDEN,
        early_publish: bool = True,
        wave_prefix: bool = False,
    ) -> None:
        device = torch.device(device)
        control = group if control_group is None else control_group
        if group.size() != _RANKS or control.size() != _RANKS:
            raise ValueError("MoeInt8Exchange requires eight ranks")
        if device.type != "cuda":
            raise ValueError("MoeInt8Exchange requires an HCU device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("Initialize the HCU exchange before graph capture")
            wave_size = torch.cuda.get_device_properties(device).warp_size
            width = hidden_size if type(hidden_size) is int else None
            local_experts = _EXPERTS_BY_WIDTH.get(width)
            # Negotiate support before allocating or mapping any IPC pages. A
            # mixed build or invalid width must reject collectively on all ranks.
            page_bytes = 0
            if local_experts is not None:
                try:
                    if width == _HIDDEN:
                        page_bytes = op.moe_int8_dispatch_workspace_bytes()
                    else:
                        page_bytes = op.moe_int8_dispatch_workspace_bytes(width)
                except (AttributeError, TypeError, RuntimeError):
                    pass
            info = (
                wave_size,
                width,
                local_experts,
                capacity if type(capacity) is int else None,
                bool(early_publish),
                page_bytes,
                bool(wave_prefix),
            )
            membership = [None] * _RANKS
            dist.all_gather_object(membership, (group.rank(), info), group=control)
            if (
                membership != [(i, info) for i in range(_RANKS)]
                or wave_size != 64
                or type(capacity) is not int
                or not 1 <= capacity <= _MAX_CAPACITY
                or page_bytes <= 0
            ):
                raise ValueError(
                    "Expected wave64 ranks, matching capacity 1..192, width 4096/5120 and IPC layout"
                )
            self.hidden_size, self.local_experts = width, local_experts
            self.device, self.rank = device, group.rank()
            self.capacity, self._early = capacity, bool(early_publish)
            self._wave_prefix = bool(wave_prefix)
            self._pending = None
            # The metadata fits one in-flight pair. Reuse it across layers.
            self._source = torch.empty(
                (self.local_experts, _RANKS * capacity), dtype=torch.int32, device=device
            )
            self._ranges = torch.empty((self.local_experts, _RANKS), dtype=torch.int64, device=device)
            size, regions = _layout(capacity, page_bytes, self.hidden_size)
            self._storage = IpcPeerBuffer(
                group, size, device, control_group=control, data_fine_grained=True
            )
            base, peers = self._storage.storage.value, self._storage.peers
            self._page, self._meta, self._data, self._epoch = (
                _Partition(peers + offset if offset else peers, base + offset, nbytes)
                for offset, nbytes in regions
            )
            self._storage.finish()

    def dispatch(
        self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Return ((INT8 payload, FP32 scales), INT32 counts) in physical expert order.

        x is contiguous BF16 [N,H]. ids and weights are contiguous INT64 and
        FP32 [N,6]. N can differ between ranks, up to the configured capacity.
        The payload is [local_experts, 8 * capacity, H], with one FP32
        scale per row and one count per local expert. Only the counted rows may be read.
        """
        if self._storage is None or self._pending is not None:
            raise RuntimeError("Closed exchange or unmatched dispatch")
        if (
            x.ndim != 2
            or x.size(1) != self.hidden_size
            or x.size(0) > self.capacity
            or ids.shape != (x.size(0), _TOP_K)
            or weights.shape != ids.shape
            or x.dtype != torch.bfloat16
            or ids.dtype != torch.int64
            or weights.dtype != torch.float32
            or any(t.device != self.device or not t.is_contiguous() for t in (x, ids, weights))
        ):
            raise ValueError(
                "Expected contiguous BF16 [N,H], INT64 [N,6] and FP32 [N,6] "
                "on the exchange device with N <= capacity"
            )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rows = self.capacity * _RANKS
        payload = x.new_empty((self.local_experts, rows, self.hidden_size), dtype=torch.int8)
        scales = x.new_empty((self.local_experts, rows, 1), dtype=torch.float32)
        counts = x.new_empty((self.local_experts,), dtype=torch.int32)
        self._storage.start()
        op.moe_int8_dispatch(
            self._page.peers,
            self._page.address,
            self.rank,
            x,
            ids,
            payload,
            scales,
            counts,
            self._source,
            self._ranges,
            weights if self._early else None,
            self._meta.address if self._early else 0,
            self._meta.size if self._early else 0,
            self._page.size,
            self._wave_prefix,
        )
        self._pending = stream, ids, weights
        return (payload, scales), counts

    def combine(self, down: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        """Combine BF16 expert outputs [local_experts,8*capacity,H] into BF16 [N,H].

        Optional out must be contiguous, on the exchange device and disjoint
        from all inputs. N is the local token count from the paired dispatch.
        """
        if self._pending is None:
            raise RuntimeError("Combine requires a matching dispatch")
        stream, ids, weights = self._pending
        if torch.cuda.current_stream(self.device).cuda_stream != stream:
            raise RuntimeError("Dispatch and combine must execute on the same stream")
        if (
            down.shape != (self.local_experts, _RANKS * self.capacity, self.hidden_size)
            or down.dtype != torch.bfloat16
            or down.device != self.device
            or not down.is_contiguous()
        ):
            raise ValueError("Expected contiguous BF16 expert rows on the exchange device")
        if out is None:
            out = down.new_empty((ids.size(0), self.hidden_size))
        elif (
            out.shape != (ids.size(0), self.hidden_size)
            or out.dtype != torch.bfloat16
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError("Expected contiguous BF16 out [N,H] on the exchange device")
        op.moe_int8_combine_compact(
            self._meta.peers,
            self._data.peers,
            self._epoch.peers,
            self._meta.address,
            self._data.address,
            self._epoch.address,
            down.view(-1, self.hidden_size),
            self._source,
            self._ranges,
            ids,
            weights,
            out,
            self.rank,
            self.capacity,
            self._meta.size,
            self._data.size,
            self._epoch.size,
            self._early,
        )
        self._storage.finish()
        self._pending = None
        return out

    def close(self) -> None:
        """Collectively close once the last pair and all its replays are done."""
        if self._pending is not None:
            raise RuntimeError("Cannot release an exchange with unfinished expert work")
        if self._storage is not None:
            self._storage.close()
            self._storage = None
            self._source = self._ranges = None
            self._page = self._meta = self._data = self._epoch = None
