# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from lightop.kvcache import dsv4_dequantize_k_cache_paged_out


@pytest.mark.parametrize("ring_rows,scratch_rows,page_size,strided", [
    (0, 0, 2, False), (0, 13, 64, True), (1, 0, 256, False),
    (13, 127, 256, True), (256, 4223, 256, True), (256, 32895, 256, False),
])
def test_window_read(ring_rows, scratch_rows, page_size, strided):
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    rows = ring_rows + scratch_rows
    width = page_size * 584 + (1 if strided else 32)
    pages = max(5, (rows + 511) // page_size + 1)
    raw = torch.randint(0, 256, (pages * width + 1,), dtype=torch.uint8, device="cuda")
    cache = raw[int(strided):int(strided) + pages * width].view(pages, width)
    ring = torch.arange(ring_rows, dtype=torch.int32, device="cuda")
    if ring_rows >= 4:
        ring[:4] = torch.tensor([-88, 5, 5, pages * page_size], device=ring.device)
    old = torch.full((rows, 1, 528), 12, dtype=torch.bfloat16, device="cuda")
    new = old.clone()
    offset = int(strided)
    args = (3, -2) if strided else (17, 253)
    ids = torch.cat((ring + args[0], torch.arange(args[1], args[1] + scratch_rows,
                                                  device="cuda", dtype=torch.int32)))
    dsv4_dequantize_k_cache_paged_out(cache, ids, old[:, :, offset:offset + 512], page_size)
    dsv4_dequantize_k_cache_paged_out(cache, ring, new[:, :, offset:offset + 512],
                                     page_size, window_offsets=args)
    assert torch.equal(old.view(torch.int16), new.view(torch.int16))


@pytest.mark.parametrize("invalid", ["ring_dtype", "output_short", "counted"])
def test_window_rejects_invalid_input(invalid):
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    cache = torch.zeros((1, 149760), device="cuda", dtype=torch.uint8)
    ring = torch.arange(3, device="cuda", dtype=torch.int32)
    out = torch.empty((4, 1, 512), device="cuda", dtype=torch.bfloat16)
    kwargs = {"window_offsets": (0, 0)}
    if invalid == "ring_dtype":
        ring = ring.long()
    elif invalid == "output_short":
        out = out[:2]
    else:
        kwargs["valid_count"] = ring[:1]
    with pytest.raises((RuntimeError, ValueError)):
        dsv4_dequantize_k_cache_paged_out(cache, ring, out, 256, **kwargs)
