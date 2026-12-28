# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node=4 -m pytest -q this_file.py."""

import os

import pytest
import torch
import torch.distributed as dist

from lightop import op
from lightop.communication import IpcPeerBuffer


def test_tp_exports():
    assert callable(op.tp_reduce_scatter_rmsnorm_quant)
    assert callable(op.tp_int8_all_gather)
    assert callable(op.add_rmsnorm_int8_quant)
    assert callable(op.tp_add_rmsnorm_quant_all_gather)
    assert callable(op.tp_fabric_available)
    assert callable(op.tp_fabric_context)
    assert isinstance(op.tp_fabric_available(), bool)
    with pytest.raises(RuntimeError, match="HIP device"):
        op.tp_int8_all_gather(
            torch.zeros(4, dtype=torch.long),
            0,
            torch.empty(4, 4096, dtype=torch.int8),
            torch.empty(4),
            1,
        )


@pytest.mark.skipif(
    os.getenv("WORLD_SIZE") != "4" or not torch.cuda.is_available(),
    reason="requires a single-host TP4 torchrun",
)
def test_tp_peer_slots():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx938"):
        pytest.skip("needs gfx938")
    dist.init_process_group("gloo")
    group = dist.group.WORLD
    rank, rows = group.rank(), 16
    ipc = IpcPeerBuffer(group, (16 << 20) + 4096, device, data_fine_grained=True)
    try:
        storage = torch._C._construct_storage_from_data_pointer(ipc.storage.value, device, 16 << 20)
        buf = torch.empty(0, dtype=torch.uint8, device=device).set_(storage, 0, (16 << 20,))
        r = torch.zeros(rows, 4096, device=device)
        w, summed = r.new_zeros(4096), torch.empty_like(r)
        x = r.new_full(r.shape, rank + 1, dtype=torch.bfloat16)
        routed = torch.zeros_like(x)
        norm = torch.empty_like(x)
        q = r.new_empty((rows * 4, 4096), dtype=torch.int8)
        scales = r.new_empty(rows * 4)
        ref, ref_s = torch.empty_like(q), torch.empty_like(scales)
        local = buf[:rows * 4096].view(torch.int8).view(rows, 4096)
        local_s = buf[rows * 4096:rows * 4100].view(torch.float32)
        rs_sum = torch.empty_like(r)
        rs_q, rs_s = torch.empty_like(local), torch.empty_like(local_s)

        def forward():
            op.add_rmsnorm_int8_quant(x, routed, r, w, summed, local, local_s, None, 1e-5)
            op.tp_int8_all_gather(ipc.peers, rank, ref, ref_s, rows)
            for i, offset in enumerate((0, 4 << 20, 9 << 19, 4 << 20)):
                buf[offset:offset + rows * 4 * 8192].view(torch.bfloat16).fill_(rank + 1)
                op.tp_reduce_scatter_rmsnorm_quant(
                    ipc.peers, rank, r, w, rs_sum, norm, rs_q, rs_s, 1e-5, offset, i in (1, 2)
                )
            op.tp_add_rmsnorm_quant_all_gather(
                ipc.peers, rank, x, routed, r, w, summed, q, scales, None, 1e-5, 5 << 20, False, 2
            )

        torch.cuda.synchronize()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                forward()
            for step in range(8):
                x.fill_((rank + 1) * (-1 if (rank + step) % 2 else 1))
                graph.replay()
        torch.cuda.synchronize()
        assert torch.all(rs_sum == 10) and torch.all(rs_q == 127)
        assert torch.all(q.view(4, rows, 4096)[::2] == -127)
        assert torch.all(q.view(4, rows, 4096)[1::2] == 127)
        assert torch.equal(ref, q) and torch.equal(ref_s, scales)
    finally:
        ipc.close()
        dist.destroy_process_group()
