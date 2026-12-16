# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.hip
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx938", "gfx946"),
    reason="verify requires gfx938 or gfx946",
)


def oracle(scores, lengths, q, positions, origins):
    b = q.size(0)
    valid = torch.isfinite(scores) & (torch.arange(65600) < lengths[:, None])
    vals, ids = scores.masked_fill(~valid, -torch.inf).sort(descending=True, stable=True)
    ids = ids[:, :1024].masked_fill(~vals[:, :1024].isfinite(), -1)
    pos = positions.long().reshape(-1, 1)
    seen = (pos + 1) // 2
    raw = (2 * seen - 2).clamp_min(0) + torch.arange(3)
    rel = raw - origins.long().repeat_interleave(6)[:, None]
    rel[(rel < 0) | (rel >= 8) | (raw > pos)] = -1
    key = torch.where((ids >= 0) & (ids < seen) & (ids < 65539), ids + 8, -1)
    perm = torch.where(key >= 0, key >> 13, 15).argsort(stable=True)
    flat = torch.where(key >= 0, key + torch.arange(b).repeat_interleave(6)[:, None] * 65547, -1)
    grouped = flat.gather(1, perm).reshape(b, 6, 4, 256).permute(1, 2, 0, 3)
    replicas = q.transpose(0, 1)[:, None].expand(-1, 4, -1, -1, -1)
    return ids.int(), torch.cat((rel, key), 1).int(), grouped.int(), replicas


@pytest.mark.parametrize("b", [1, 2, 8])
def test_topk_prepare_mla(b):
    from lightop.attention.topk_mla import topk_prepare_mla

    gen = torch.Generator().manual_seed(483 + b)
    s = torch.randn(6 * b, 65600, generator=gen)
    q = torch.randn(b, 6, 16, 512, generator=gen).bfloat16()
    pos = (131072 + torch.arange(6, dtype=torch.int32)).repeat(b, 1)
    n = ((pos + 1) // 2).flatten()
    if b == 1:
        n[:] = torch.tensor([0, 1, 63, 1023, 1024, 2049])
        s[:, :3] = torch.tensor([float("nan"), -torch.inf, torch.inf])
    if b == 2:
        s[0].fill_(0)
        s[1, :1500] = 100
        s[2].fill_(-torch.inf)
        s[3].round_()
        s[4, ::2] = -0.0
        s[5, :4097] = 100
        s[6, 65536:65539] = 90
        n[6] = 65600
        s[7] = torch.arange(65600).float()
        s[8, 1::2] = float("nan")
        s[9, :100] = torch.inf
        s[10].fill_(-5)
        s[10, 65535] = -1
        # Distributed ties exercise the histogram-to-merge fallback.
        s[11].zero_()
        s[11, ::40] = 1.0
    origin = torch.arange(b, dtype=torch.int32) + 131070
    args = s, n, q, pos, origin
    ref = oracle(*args)
    device = tuple(x.cuda() for x in args)
    counts = None
    for variant in (0, 1, 2, 3, 3):
        got = topk_prepare_mla(*device, variant=variant)
        if counts is not None:
            assert torch.equal(counts, got[-1])
        counts = got[-1]
        for out, expected in zip(got[:4], ref):
            torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    with pytest.raises(ValueError):
        topk_prepare_mla(device[0], device[1][:b], *device[2:])


@pytest.mark.parametrize("m,clamp", [(1, False), (6, True), (24, False), (48, True), (48, False)])
def test_ihc(m, clamp):
    from lightop.attention.ihc import (
        ihc_clamp_table,
        ihc_pack_gate,
        ihc_post,
        ihc_post_pre,
    )

    gen = torch.Generator().manual_seed(731 + m)

    def rand(*shape):
        return torch.randn(shape, generator=gen)

    x, r, post = rand(m, 7168).bfloat16(), rand(m, 4, 7168).bfloat16(), rand(m, 4, 1)
    w, scale, base = rand(8, 28672) * 0.005, rand(2), rand(8)
    if clamp:
        r[:, :, :4] = torch.tensor([-1e5, 3904, 10000, 1e5]).bfloat16()
    args = tuple(t.cuda() for t in (x, r, post))
    table = ihc_clamp_table(args[0].device) if clamp else None
    u = (r.float() + x[:, None].float() * post).bfloat16()
    if clamp:
        u = (50000 * torch.tanh(u.float() / 50000)).bfloat16()
    flat = u.flatten(1).float()
    gates = (flat @ w.T) * torch.rsqrt(flat.square().mean(1, keepdim=True) + 1e-5)
    pre = (gates[:, :4] * scale[0] + base[:4]).sigmoid() + 1e-6
    ref = (pre[:, :, None] * u.float()).sum(1).bfloat16()
    nxt = 2 * (gates[:, 4:] * scale[1] + base[4:]).sigmoid()
    for width, masked in [(1024, False), (512, True), (256, True), (512, False), (1024, True)]:
        out = ihc_post(*args, table=table, width=width, masked=masked)
        torch.testing.assert_close(out.cpu(), u, atol=0, rtol=0)
    packed = ihc_pack_gate(w.cuda())
    for split, block in [
        (None, 1024),
        (128, 2048),
        (256, 1024),
        (256, 2048),
        (128, 1024),
        (512, 1024),
        (512, 2048),
        (64, 2048),
    ]:
        updated, y, g = ihc_post_pre(
            *args, packed, scale.cuda(), base.cuda(), table=table, split=split, block=block
        )
        torch.testing.assert_close(updated.cpu(), u, atol=0, rtol=0)
        torch.testing.assert_close(g.cpu().squeeze(-1), nxt, atol=1e-4, rtol=1e-4)
        diff = (ref.float() - y.cpu().float()).norm() / ref.float().norm()
        assert diff < 0.001, (m, split, block, diff)
