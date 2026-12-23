# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in, single-host peer buffers for HCU communication."""

import ctypes
import socket

import torch
import torch.distributed as dist

from .. import op


class IpcPeerBuffer:
    """Manage a single-host HIP IPC workspace with size bytes per slot.

    Pass a CPU control group with matching ranks to exchange IPC handles.
    Double buffering requires peer synchronization.
    """

    def __init__(
        self,
        group,
        size: int,
        device: torch.device,
        control_group=None,
        *,
        peer_sync: bool = False,
        data_fine_grained: bool = False,
        double_buffer: bool = False,
        native_sync: bool = True,
    ) -> None:
        self.group = group
        self.control_group = control_group if control_group is not None else group
        self.rank = group.rank()
        if group.size() not in (2, 4, 8) or size <= 0 or size % 4:
            raise ValueError(
                "HIP IPC requires 2, 4, or 8 ranks and a positive word-aligned capacity"
            )
        self.size = size
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("HIP IPC requires an HCU device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.double_buffer = double_buffer and peer_sync
        self._slot = 0
        hosts = [None] * group.size()
        dist.all_gather_object(hosts, socket.gethostname(), group=self.control_group)
        if len(set(hosts)) != 1:
            raise ValueError("HIP IPC requires a process group on one host")

        self.hip = ctypes.CDLL("libamdhip64.so")
        self.flags = None
        with torch.cuda.device(self.device):
            self.storage, self.peers = self._allocate(
                size * (2 if self.double_buffer else 1),
                fine_grained=(peer_sync or data_fine_grained),
            )
            self.local = self.peers[self.rank : self.rank + 1]
            self.fence = torch.zeros(1, dtype=torch.int32, device=self.device)
            if peer_sync and native_sync:
                self.flag_storage, self.flags = self._allocate(128, fine_grained=True)
            self.completed = torch.cuda.Event()
            self.completed.record(torch.cuda.current_stream(self.device))

    def _allocate(self, size, *, fine_grained=False):
        storage = ctypes.c_void_p()
        if fine_grained:
            # hipDeviceMallocFinegrained supports system-scope peer atomics.
            self._check(
                self.hip.hipExtMallocWithFlags(
                    ctypes.byref(storage), ctypes.c_size_t(size), ctypes.c_uint(1)
                )
            )
            self._check(self.hip.hipMemset(storage, 0, ctypes.c_size_t(size)))
            self._check(self.hip.hipDeviceSynchronize())
        else:
            self._check(self.hip.hipMalloc(ctypes.byref(storage), ctypes.c_size_t(size)))
        local_handle = _HipIpcHandle()
        self._check(self.hip.hipIpcGetMemHandle(ctypes.byref(local_handle), storage))
        handles = [None] * self.group.size()
        dist.all_gather_object(handles, bytes(local_handle), group=self.control_group)
        peer_ptrs = []
        for rank, handle in enumerate(handles):
            if rank == self.rank:
                peer_ptrs.append(storage.value)
            else:
                peer = ctypes.c_void_p()
                self._check(
                    self.hip.hipIpcOpenMemHandle(
                        ctypes.byref(peer), _HipIpcHandle.from_buffer_copy(handle), ctypes.c_uint(1)
                    )
                )
                peer_ptrs.append(peer.value)
        return storage, torch.tensor(peer_ptrs, dtype=torch.int64, device=self.device)

    def _check(self, code):
        if code:
            raise RuntimeError(f"HIP IPC operation failed with HIP status {code}")

    def close(self) -> None:
        """Collectively unmap peers before releasing either local allocation.

        Call after the last graph replay, before destroying the control group.
        Never run a collective from a finalizer or while unwinding a failed rank.
        """
        if self.storage is None:
            return
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            dist.barrier(group=self.control_group)
            for table in (self.peers, self.flags):
                if table is not None:
                    for rank, address in enumerate(table.tolist()):
                        if rank != self.rank:
                            self._check(self.hip.hipIpcCloseMemHandle(ctypes.c_void_p(address)))
            dist.barrier(group=self.control_group)
            if self.flags is not None:
                self._check(self.hip.hipFree(self.flag_storage))
                self.flags = self.flag_storage = None
            self._check(self.hip.hipFree(self.storage))
            self.storage = self.local = self.peers = None

    def start(self) -> None:
        if self.storage is None:
            raise RuntimeError("HIP IPC buffer is closed")
        self.completed.wait(torch.cuda.current_stream(self.device))

    def finish(self) -> None:
        self.completed.record(torch.cuda.current_stream(self.device))

    def barrier(self) -> None:
        if self.storage is None:
            raise RuntimeError("HIP IPC buffer is closed")
        # Publish the copy before peer reads and prevent the next collective
        # from reusing the same staging bytes until all peer reads have finished.
        if self.flags is None:
            dist.all_reduce(self.fence, group=self.group)
        else:
            op.ipc_barrier(self.flags, self.flag_storage.value, self.rank)

    def all_gather(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        block: int = 2048,
        *,
        row_words: int = 0,
        expand_bf16: bool = False,
    ) -> None:
        """Gather int32 storage views into output on the current stream.

        A nonzero row_words interleaves rows across ranks. With expand_bf16
        each packed pair is converted to two FP32 values during the copy.
        """
        words = input.numel()
        size = self.group.size()
        if (
            input.dtype != torch.int32
            or output.dtype != torch.int32
            or input.device != self.device
            or output.device != self.device
            or not input.is_contiguous()
            or not output.is_contiguous()
            or block <= 0
            or row_words < 0
            or not 0 < words * 4 <= self.size
            or output.numel() != words * size * (2 if expand_bf16 else 1)
            or (expand_bf16 and not row_words)
            or (row_words and words % row_words)
        ):
            raise ValueError("Invalid word layout for the HIP IPC buffer")
        slot_words = self._slot * (self.size // 4)
        self.start()
        op.ipc_all_gather_stage(input, self.storage.value, slot_words, block)
        self.barrier()
        op.ipc_all_gather_pull(
            self.peers, output, slot_words, words, block, self.rank, row_words, expand_bf16
        )
        if self.double_buffer:
            # Each rank finishes reading N before publishing N+1. All ranks
            # have observed that publication before N+2 can reuse N's slot.
            self._slot ^= 1
        else:
            self.barrier()
        self.finish()

    gather = all_gather


def ipc_pull_rank_major(
    output: torch.Tensor,
    input: torch.Tensor,
    local_slot_address: int,
    peers: torch.Tensor,
    signal_address: int,
    rank: int,
    slot_offset: int,
    blocks_per_peer: int = 8,
) -> None:
    """Stage local payload, barrier on generation signal, and pull 8 ranks in rank-major layout."""
    op.ipc_pull_rank_major(
        output,
        input,
        local_slot_address,
        peers,
        signal_address,
        rank,
        slot_offset,
        blocks_per_peer,
    )


class _HipIpcHandle(ctypes.Structure):
    _fields_ = [("opaque", ctypes.c_char * 64)]
