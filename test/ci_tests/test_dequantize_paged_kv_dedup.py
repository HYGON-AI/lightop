# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Paged E4M3FN/BF16 gather, cross-query deduplication and masked graph replay."""

import pytest
import torch


def _pages():
    # Each possible exponent sees all 256 E4M3FN codes. Include random sign
    # patterns, four signed zeros, and nontrivial bit patterns in the BF16 tail.
    rng = torch.Generator().manual_seed(883)
    pages = torch.randint(256, (2, 149760), generator=rng, dtype=torch.uint8)
    data = pages[:, : 256 * 576].view(2, 256, 576)
    codes = torch.arange(256, dtype=torch.uint8)
    data[0, :, :256] = codes
    data[0, :, 256:260] = torch.tensor([0, 128, 0, 128], dtype=torch.uint8)
    scales = pages[:, 256 * 576 : 256 * 584].view(2, 256, 8)
    scales[0] = codes[:, None]
    scales[1] = torch.tensor([127, 125, 128, 126, 120, 139, 123, 0], dtype=torch.uint8)
    return pages


def _reference(pages):
    # Interpret the stored bytes using PyTorch dtypes, independently of the
    # vector conversion or atomics in the device implementation.
    data = pages[:, : 256 * 576].reshape(-1, 576)
    scale_bytes = pages[:, 256 * 576 : 256 * 584].reshape(-1, 8)
    scales = (scale_bytes[:, :7].int() << 23).view(torch.float32)
    raw = data[:, :448].view(torch.float8_e4m3fn).float()
    values = (raw * scales.repeat_interleave(64, dim=1)).bfloat16()
    return torch.cat((values, data[:, 448:].view(torch.bfloat16)), dim=1)


def _indices(rows, width):
    ids = torch.arange(rows * width, dtype=torch.int32).reshape(rows, 1, width) % 512
    ids[:, :, 7::13] = -1
    ids[0, 0, :8] = torch.tensor([0, 255, 256, 511, -1, 512, -9, 256])
    if rows > 1:
        ids[-1].fill_(-1)
    return ids


def _verify(pages, ids, owners, out, compact):
    # An owner is nondeterministic. A valid mapping must point back to the
    # same physical slot and every occurrence of that slot must share it.
    valid = (ids >= 0) & (ids < owners.numel())
    assert torch.equal(compact == -1, ~valid)
    slots = ids[valid].long()
    refs = compact[valid].long()
    assert torch.all((refs >= 0) & (refs < ids.numel()))
    assert torch.equal(ids.flatten()[refs], ids[valid])
    assert torch.equal(owners[slots], compact[valid])
    unique = torch.unique(slots)
    actual = out.view(-1, 512)[owners[unique].long().to(out.device)].cpu()
    expected = _reference(pages)[unique]
    # The BF16 tail is copied bit-for-bit, even for NaN payloads.
    assert torch.equal(actual[:, 448:].view(torch.int16), expected[:, 448:].view(torch.int16))
    a, b = actual[:, :448], expected[:, :448]
    assert torch.equal(a.isnan(), b.isnan())
    finite_or_inf = ~b.isnan()
    assert torch.equal(a.view(torch.int16)[finite_or_inf], b.view(torch.int16)[finite_or_inf])


def test_reference_layout_and_mask():
    pages = _pages()
    ref = _reference(pages)
    assert ref[127, [0, 1, 56, 126, 184]].tolist() == [0, 2**-9, 1, 448, -1]
    assert ref[127, 127].isnan() and ref[127, 255].isnan()
    assert ref[127, 128].signbit() and not ref[127, 0].signbit()
    ids = _indices(5, 640)
    owners = torch.full((512,), -1, dtype=torch.int32)
    compact = torch.full_like(ids, -1)
    out = torch.empty((ids.numel(), 512), dtype=torch.bfloat16)
    for i, slot in enumerate(ids.flatten().tolist()):
        if 0 <= slot < len(owners):
            if owners[slot] == -1:
                owners[slot] = i
                out[i] = ref[slot]
            compact.flatten()[i] = owners[slot]
    _verify(pages, ids, owners, out, compact)
    compact[-1, 0, 0] = 0
    with pytest.raises(AssertionError):
        _verify(pages, ids, owners, out, compact)


@pytest.fixture
def op():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires HIP")
    from lightop.kvcache import dequantize_paged_kv_dedup_out

    return dequantize_paged_kv_dedup_out


def _buffers(pages, ids):
    return (
        pages.cuda(),
        ids.cuda(),
        torch.full((pages.shape[0] * 256,), -7, dtype=torch.int32, device="cuda"),
        torch.empty((ids.numel() // 128, 128, 1, 512), dtype=torch.bfloat16, device="cuda"),
        torch.empty_like(ids, device="cuda"),
    )


@pytest.mark.parametrize(
    "rows,width",
    [(1, 128), (20, 2176), (40, 1152), (41, 640)] + [(5 * bs, 640) for bs in range(1, 17)],
)
def test_gather(op, rows, width):
    pages, ids = _pages(), _indices(rows, width)
    args = _buffers(pages, ids)
    assert op(*args) is None
    _verify(pages, ids, args[2].cpu(), args[3], args[4].cpu())


def test_replay_changes_owners_and_masks(op):
    pages, ids = _pages(), _indices(5, 640)
    args = _buffers(pages, ids)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op(*args)
        for new_ids in (ids.flip(-1), torch.full_like(ids, -1), ids.roll(2, 0)):
            args[1].copy_(new_ids)
            graph.replay()
            _verify(pages, new_ids, args[2].cpu(), args[3], args[4].cpu())


def test_reject_bad_workspace(op):
    pages, ids, owners, out, compact = _buffers(_pages(), _indices(5, 640))
    with pytest.raises(RuntimeError):
        op(pages, ids, owners[:-1], out, compact)
    with pytest.raises(RuntimeError):
        op(pages, ids, owners, out, ids)
    with pytest.raises(RuntimeError):
        op(pages, ids, owners, out[:-1], compact)
    with pytest.raises(RuntimeError):
        op(pages, ids.long(), owners, out, compact)
    with pytest.raises(RuntimeError):
        op(pages[:, 1:], ids, owners, out, compact)
