# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from lightop import op


def _exact(got, wanted):
    assert torch.equal(got.cpu().view(torch.uint8), wanted.view(torch.uint8))


@pytest.mark.parametrize("integer", [torch.int32, torch.int64])
def test_overlap_snapshots_page_before_commit(integer):
    # Row 0 commits page 1, whose *old* value is needed by row 1 in this step.
    # Row 2 reads negative physical page -1 and row 3 is a padding request.
    n, width, padding = 4, 1024, 4
    pos = torch.tensor([255, 256, 512, 8], dtype=integer)
    req = torch.tensor([0, 1, 2, -9], dtype=integer)
    slots = torch.tensor([511, 768, 1024, -1], dtype=integer)
    last = torch.tensor([0, 1, 2, 3], dtype=integer)
    valid = torch.tensor([True, True, True, False])
    table = torch.zeros((4, 524), dtype=integer, device="cuda")[:, 4:516]
    table[1, 255] = 511
    table[2, 511] = -1
    torch.manual_seed(107)
    x, g = [torch.randn(n, width) for _ in range(2)]
    caches = [torch.randn(rows, 1, width) for rows in (5, 5, 6, 6)]
    actual = [value.cuda() for value in caches]
    args = [x, g, pos, slots, req, pos, valid, last, valid]
    pairs, gates, mask = op.decode_overlap_history(
        *(t.cuda() for t in args), table, *actual, 256, padding
    )
    for out, fresh, state, pages, got_state, got_pages in (
        (pairs, x, caches[0], caches[2], actual[0], actual[2]),
        (gates, g, caches[1], caches[3], actual[1], actual[3]),
    ):
        expected = torch.zeros(n, 2, width)
        expected[:3, 1] = fresh[:3]
        expected[0, 0] = state[0, 0]
        expected[1, 0] = pages[1, 0]
        expected[2, 0] = pages[-1, 0]
        _exact(out, expected)
        state[:3, 0] = fresh[:3]
        pages[1, 0] = fresh[0]
        _exact(got_state, state)
        _exact(got_pages, pages)
    _exact(mask, valid[:, None].expand(n, 2).contiguous())


@pytest.mark.parametrize("integer", [torch.int32, torch.int64])
def test_index_complete_pending_idle_and_negative_slot(integer):
    torch.manual_seed(937)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    pos = torch.tensor([3, 256, 2, -1], dtype=integer)
    req = torch.tensor([1, 0, 3, 2], dtype=integer)
    valid = torch.tensor([True, True, True, False])
    slots = torch.tensor([511, 768, -5, -8], dtype=integer)
    keys = torch.randn(5, 3, 128, dtype=torch.bfloat16)
    positions = torch.zeros(5, dtype=integer)
    tails = torch.randn(5, 3, 128, dtype=torch.bfloat16)
    state = [t.cuda() for t in (keys, positions, tails)]
    out, compact, complete, starts = op.decode_index_state(
        *(t.cuda() for t in (x, pos, req, valid, slots)), *state, 4, 256
    )
    blocks = torch.zeros(4, 4, 128, dtype=torch.bfloat16)
    for row, (position, request, slot, live) in enumerate(zip(pos.tolist(), req.tolist(), slots.tolist(), valid.tolist())):
        blocks[row, :3] = keys[request if live else 4]
        phase = position % 4
        blocks[row, phase] = x[row]
        if live:
            keys[request] = 0 if phase == 3 else blocks[row, :3]
            positions[request] = position + 1
            if slot >= 0:
                tails[slot // 256] = keys[request]
    for seen, want in zip((out, compact, complete, starts, *state),
                          (blocks, slots >> 2, valid & ((pos & 3) == 3), (pos & ~3).clamp_min(0), keys, positions, tails)):
        _exact(seen, want)
