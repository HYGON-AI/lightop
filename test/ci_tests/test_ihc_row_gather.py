# SPDX-License-Identifier: Apache-2.0
"""Check iHC addressing on one GPU. Inter-device ordering needs a TP4 run."""

import pytest
import torch


@torch.inference_mode()
def test_ihc_row_gather():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HIP")
    d = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(d)
    if props.gcnArchName.split(":")[0] != "gfx938" or props.multi_processor_count < 64:
        pytest.skip("requires gfx938 with at least 64 CUs")

    from lightop.verify.ihc_finish import _ROW_CAPACITY, finish_gather

    dim, rank = 7168, 2
    slot = finish_gather.row_slot_bytes
    pool = torch.zeros(4, 2 * slot + 128 * _ROW_CAPACITY, dtype=torch.int8, device=d)
    peers = torch.tensor([row.data_ptr() for row in pool], device=d, dtype=torch.int64)
    flags = pool[rank, 2 * slot :].view(torch.int32).view(-1, 32)
    gen = torch.Generator(device=d).manual_seed(152)

    def rand(*shape, bf=False):
        dtype = torch.bfloat16 if bf else torch.float32
        return torch.randn(shape, dtype=dtype, device=d, generator=gen)

    # Alternate one and two CTAs per row and reuse the same slots across
    # graph shapes. The other three ranks are prepopulated on this device.
    for rows, bf in ((24, True), (48, False), (25, True), (7, True), (23, False)):
        args = (
            rand(rows, 4 * dim, bf=True),
            rand(rows, 28, 8),
            rand(rows, 28).abs(),
            rand(2),
            rand(8),
            rand(dim, bf=True),
            1e-6,
            1e-5,
            2.0,
            1e-6,
        )
        q = torch.empty(rows, dim, dtype=torch.int8, device=d)
        s = torch.empty(rows, 1, device=d)
        local, post, _, _ = finish_gather(*args, gather_quant=(q, s))
        epoch = flags[:rows, 4].long()
        index = torch.arange(rows, device=d) + (epoch % 2) * _ROW_CAPACITY
        reference = [[], [], []]
        for peer in range(4):
            if peer == rank:
                values = local, q, s
            else:
                values = (
                    rand(rows, dim, bf=True),
                    torch.full_like(q, peer),
                    rand(rows, 1),
                )
                data = pool[peer, : 2 * slot].view(2, slot)
                stride = _ROW_CAPACITY * dim
                planes = (
                    data[:, : 2 * stride].view(torch.bfloat16).view(2, -1, dim),
                    data[:, 2 * stride : 3 * stride].view(2, -1, dim),
                    data[:, 3 * stride :].view(torch.float32).view(2, -1, 1),
                )
                for plane, value in zip(planes, values):
                    plane[index // _ROW_CAPACITY, index % _ROW_CAPACITY] = value
                flags[:rows, peer] = epoch + 1
                flags[:rows, 12 + peer] = epoch + 1
            for parts, value in zip(reference, values):
                parts.append(value)
        y, gate, quant, scales = finish_gather(
            *args, fused_gather=(peers, rank, slot, bf)
        )
        expected = [torch.cat(parts) for parts in reference]
        for actual, ref in (
            (y, expected[0] if bf else local),
            (gate, post),
            (quant, expected[1]),
            (scales, expected[2]),
        ):
            assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(flags[:rows, 4], flags[:rows, 5])
