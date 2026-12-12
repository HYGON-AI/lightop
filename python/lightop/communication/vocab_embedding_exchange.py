# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Direct round-robin vocabulary embedding exchange for co-located CP and TP."""

import torch

from .. import op
from .ipc_peer_buffer import IpcPeerBuffer


class VocabEmbeddingExchange:
    """Keep a staging buffer private to the model's vocab TP group."""

    def __init__(
        self, group, device: torch.device, max_rows: int = 4096, *, control_group=None
    ) -> None:
        self.world = group.size()
        self.max_rows = max_rows
        self.width = 5120
        self.buffer = IpcPeerBuffer(
            group,
            max_rows * self.width * 2,
            device,
            control_group=control_group,
            peer_sync=True,
        )

    def embed(
        self,
        ids: torch.Tensor,
        weight: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
        vocab_size: int,
        *,
        num_warps: int = 4,
    ) -> torch.Tensor:
        """Return BF16 embeddings for ids[rank::world], zeroing invalid token IDs."""
        rows = ids.numel() // self.world
        if (
            not 0 < rows <= self.max_rows
            or ids.numel() % self.world
            or ids.ndim != 1
            or not ids.is_contiguous()
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.device != self.buffer.device
            or weight.device != self.buffer.device
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.ndim != 2
            or weight.shape[1] != self.width
            or num_warps not in (1, 2, 4, 8, 16)
            or not 0 <= vocab_start <= vocab_end <= vocab_size
            or vocab_end - vocab_start > weight.shape[0]
        ):
            raise ValueError(
                "Invalid tokens, vocabulary shard, or device for Prefill IPC embedding"
            )
        output = torch.empty((rows, self.width), device=weight.device, dtype=torch.bfloat16)
        self.buffer.start()
        # Complete local copies from the preceding chunk on all ranks before
        # any peer overwrites its staging slot.
        self.buffer.barrier()
        op.vocab_embedding_scatter(
            ids,
            weight.view(torch.int32),
            self.buffer.peers,
            vocab_start,
            vocab_end,
            vocab_size,
            self.buffer.rank,
            num_warps,
        )
        self.buffer.barrier()
        op.ipc_copy_local(self.buffer.storage.value, output.view(torch.int32))
        self.buffer.finish()
        return output
