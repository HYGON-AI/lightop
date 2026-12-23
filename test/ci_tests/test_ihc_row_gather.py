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
    for rows, bf, force_absmax in (
        (16, True, False),
        (48, False, False),
        (24, True, False),
        (7, True, False),
        (6, True, True),
        (23, False, False),
        (_ROW_CAPACITY + 1, True, False),
        (2 * _ROW_CAPACITY, False, False),
        (17, True, False),
    ):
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
        rounds = (rows + _ROW_CAPACITY - 1) // _ROW_CAPACITY
        active = (rows + rounds - 1) // rounds
        ids = torch.arange(rows, device=d)
        physical = ids % active
        epoch = flags[:active, 4].long()
        slot_id = (epoch[physical] + ids // active) % 2
        latest = epoch + (rows + active - 1 - ids[:active]) // active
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
                if bf and (force_absmax or 4 * rows > _ROW_CAPACITY):
                    x = values[0]
                    x[:, 0] = 127
                    x[:, 1] = 2.5
                    x[:, 2] = -3.5
                    values = x, torch.round(x.float()).to(torch.int8), torch.ones_like(s)
                    # Poison the unused INT8 plane. Reconstruct from BF16
                    # with an exact unit scale, including ties to even.
                    payload = x, torch.full_like(q, -99), torch.full_like(s, 127)
                else:
                    payload = values
                data = pool[peer, : 2 * slot].view(2, slot)
                stride = _ROW_CAPACITY * dim
                planes = (
                    data[:, : 2 * stride].view(torch.bfloat16).view(2, -1, dim),
                    data[:, 2 * stride : 3 * stride].view(2, -1, dim),
                    data[:, 3 * stride :].view(torch.float32).view(2, -1, 1),
                )
                for plane, value in zip(planes, payload):
                    plane[slot_id, physical] = value
                flags[:active, peer] = latest
                flags[:active, 12 + peer] = latest
            for parts, value in zip(reference, values):
                parts.append(value)
        y, gate, quant, scales = finish_gather(
            *args, fused_gather=(peers, rank, slot, bf), fused_absmax=force_absmax
        )
        expected = [torch.cat(parts) for parts in reference]
        for actual, ref in (
            (y, expected[0] if bf else local),
            (gate, post),
            (quant, expected[1]),
            (scales, expected[2]),
        ):
            assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(flags[:active, 4], latest)
        assert torch.equal(flags[:active, 5], latest)
