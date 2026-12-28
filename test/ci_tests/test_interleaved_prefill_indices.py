# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from lightop import op
from lightop.dsv4_prefill import build_interleaved_prefill_indices


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "gfx936" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="requires gfx936",
)


@pytest.mark.parametrize("rank", [0, 7])
def test_interleaved_addresses_and_shared_selection(rank):
    rows, columns = 80, 256
    positions = torch.arange(rows, device="cuda") * 8 + rank
    prefix = torch.full_like(positions, 192)
    floor = torch.full_like(positions, 60)
    req = torch.arange(rows, device="cuda") % 2
    valid = (req == 0) | (positions < 400)
    picks = (torch.arange(256, device="cuda").repeat(rows, 1) % 68) - 2
    table = torch.arange(2 * columns, device="cuda", dtype=torch.int32).reshape(2, columns)
    table[:, 5::11] = -1
    main, swa, scratch = 1024, 4096, 8192
    args = (picks, positions, req, prefix, valid, floor, table)
    result = build_interleaved_prefill_indices(*args, main, swa, scratch, rank, 8)
    pos = positions[:, None] + torch.arange(-127, 1, device="cuda")
    addresses = torch.where(pos >= prefix[:, None], scratch + pos, swa + req[:, None] * 256 + pos % 256)
    expected_swa = torch.where(valid[:, None] & (pos >= floor[:, None]), addresses, -1)
    logical = (picks[:, :, None] * 4 + torch.arange(4, device="cuda")).flatten(1)
    slots = table[req[:, None], logical.clamp(0, columns - 1)]
    expected_main = torch.where(valid[:, None] & (logical >= 0) & (logical < columns) & (slots >= 0), slots + main, -1)
    assert torch.equal(result, torch.cat((expected_swa, expected_main), 1).int())
    shared = build_interleaved_prefill_indices(*args, main, swa + 256, scratch, rank, 8, saved=result)
    fresh = build_interleaved_prefill_indices(*args, main, swa + 256, scratch, rank, 8)
    assert torch.equal(shared, fresh)


def test_prepacked_keys_match_ordered_scores():
    rng = torch.Generator(device="cuda").manual_seed(731)
    keys = torch.randn(8192, 128, dtype=torch.bfloat16, device="cuda", generator=rng)
    q = torch.randn(256, 32, 128, dtype=keys.dtype, device="cuda", generator=rng)
    w = torch.rand(256, 32, device="cuda", generator=rng)
    lengths = torch.arange(256, device="cuda", dtype=torch.int32) * 32
    for _ in range(2):
        keys.normal_(generator=rng)
        packed = op.pack_ordered_mqa_keys(keys)
        expected = op.ordered_mqa_logits_bf16(q, keys, w, lengths, len(keys), None, None)
        actual = op.ordered_mqa_logits_bf16(q, keys, w, lengths, len(keys), None, None, packed)
        assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))
