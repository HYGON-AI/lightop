# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pack W4A8 expert rank partials into INT8 before peer writes."""

from typing import Optional

import torch

from .. import op
from .ipc_peer_buffer import IpcPeerBuffer


class MoeInt8Combine:
    """Float-weighted EP8 rank partials with INT8 transport.

    Call combine on every rank, or split the same operation into send,
    barrier and receive. The caller owns the route and expert buffers.
    All ranks must use the same scale layout. The default uses one scale per
    256 elements. Set per_token=True to use one scale for a 5120-element row;
    other supported widths retain the groupwise layout.
    """

    BLOCK = 256
    _PER_TOKEN_WIDTH = 5120

    def __init__(
        self,
        group,
        cap: int,
        hidden: int,
        device: torch.device,
        *,
        peer_sync: bool = True,
        control_group=None,
        per_token: bool = False,
    ) -> None:
        if cap <= 0 or hidden <= 0 or hidden % self.BLOCK or group.size() != 8:
            raise ValueError("INT8 rank partials require EP8 and H divisible by 256")
        self.cap, self.hidden = cap, hidden
        self.ranks, self.rank = group.size(), group.rank()
        self.per_token = per_token and hidden == self._PER_TOKEN_WIDTH
        self.tiles = 1 if self.per_token else hidden // self.BLOCK
        nbytes = self.ranks * cap * (hidden + self.tiles * 4)
        self.buffer = IpcPeerBuffer(
            group,
            nbytes,
            device,
            control_group=control_group,
            data_fine_grained=True,
            peer_sync=peer_sync,
        )

    def combine(
        self,
        inverse: torch.Tensor,
        weights: torch.Tensor,
        down: torch.Tensor,
        ids: torch.Tensor,
        output: torch.Tensor,
        *,
        local_experts: int,
        topk: int,
        routed_scaling_factor: float = 1.0,
        shared_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Reduce routed contributions and write the combined BF16 result in place.

        All ranks must participate, including ranks with no local output rows.
        As with the split send/receive API, the caller must synchronize ranks
        before reusing the buffer, e.g. in the next dispatch.
        """
        self.send(inverse, weights, down, topk)
        self.barrier()
        self.receive(
            ids,
            output,
            local_experts,
            topk,
            routed_scaling_factor=routed_scaling_factor,
            shared_output=shared_output,
        )
        return output

    def send(
        self,
        inverse: torch.Tensor,
        weights: torch.Tensor,
        down: torch.Tensor,
        topk: int,
        *,
        num_warps: int = 4,
        groups_per_cta: int = 32,
        skip_invalid_routes: bool = False,
    ) -> None:
        """Send weighted partials. Only the groupwise kernel uses launch hints.

        Both kernels always skip invalid routes. The skip_invalid_routes
        keyword is accepted for compatibility with earlier callers.
        """
        self.buffer.start()
        op.moe_int8_combine_send(
            self.buffer.peers,
            inverse,
            weights,
            down,
            self.cap,
            self.hidden,
            self.rank,
            topk,
            groups_per_cta,
            num_warps,
            self.per_token,
        )

    def barrier(self) -> None:
        """Make each rank's partial visible before receiving."""
        self.buffer.barrier()

    def receive(
        self,
        ids: torch.Tensor,
        output: torch.Tensor,
        local_experts: int,
        topk: int,
        *,
        receive_block: int = 1024,
        routed_scaling_factor: float = 1.0,
        shared_output: Optional[torch.Tensor] = None,
    ) -> None:
        """Dequantize and reduce peer contributions into the caller's output."""
        if output.shape[0]:
            op.moe_int8_combine_receive(
                self.buffer.storage.value,
                ids,
                output,
                shared_output,
                routed_scaling_factor,
                self.cap,
                local_experts,
                topk,
                receive_block,
                self.per_token,
            )
        self.buffer.finish()
