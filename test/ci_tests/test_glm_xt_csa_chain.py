# SPDX-License-Identifier: Apache-2.0
"""Bitwise checks with analytic CSA inputs and an independent CPU FP8 oracle."""

import math
from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def api():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    from lightop import attention

    return attention


BF = torch.bfloat16
FP8 = torch.float8_e4m3fn
D, INDEX_DIM, PAGE = 512, 128, 32


def make_case(api, t):
    def branch(d, sign):
        # Uniform gates and zero APE. Each value vector has constant columns
        # so RMSNorm (eps=0) reduces to the sign of the pooled scalar.
        x = torch.zeros(t, 4 * d, dtype=BF, device="cuda")
        x[:, :d] = sign
        x[:, d : 2 * d] = (
            sign * torch.tensor([1, 3, -2, -4][:t], device="cuda")[:, None]
        )
        ring = torch.full((3, 3, 4 * d), sign * 2, dtype=BF, device="cuda")
        return x, ring, torch.zeros(4, d, device="cuda"), torch.ones(d, device="cuda")

    x, ring, ape, w = branch(D, 1)
    src, state, pos, iw = branch(INDEX_DIM, -1)
    q = torch.randint(
        -4, 5, (t, 3, INDEX_DIM), generator=torch.Generator().manual_seed(28)
    ).to("cuda", BF)
    weights = torch.tensor([0.5, -1.0, 2.0], dtype=BF, device="cuda").repeat(t, 1)
    query = api.CsaChainQueries(
        q,
        weights,
        0.5,
        torch.empty_like(q, dtype=FP8),
        torch.empty_like(weights, dtype=torch.float32),
    )
    pages = torch.full(
        (2, PAGE * (INDEX_DIM + 4)), 37, device="cuda", dtype=torch.uint8
    )
    index = api.CsaChainIndex(
        src, state, pos, iw, 0.0, pages, torch.empty_like(src), query
    )
    slots = torch.tensor([1], device="cuda")
    prefix = torch.tensor([3 if t == 1 else 0], device="cuda")
    loc = torch.arange(t, device="cuda") + 2 * (PAGE - 1)
    args = (x, ring, ape, w, 0.0, slots, prefix, loc)
    opts = dict(
        chain_len=t,
        index=index,
        stash=torch.empty_like(x),
        cache=torch.full((2 * PAGE, D), 7.0, device="cuda", dtype=BF),
        raw_out=torch.empty(t, 3, D, device="cuda", dtype=BF),
    )
    if t == 1:
        opts.update(write_ring=True, track_slots=slots + 1, track_mask=slots > 0)
    return args, opts


def bytes_equal(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.cpu().contiguous().view(torch.uint8),
        expected.cpu().contiguous().view(torch.uint8),
    )


def quantize(rows, query):
    # Explicit Sylvester matrix, independent of the wave butterfly schedule.
    h = torch.ones(1, 1)
    while h.size(0) < INDEX_DIM:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    v = ((rows.cpu().float() @ h) / math.sqrt(INDEX_DIM)).to(BF).float()
    scale = v.abs().amax(dim=-1).clamp_min(1e-4) / 448
    if query:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    return (v / scale[..., None]).clamp(-448, 448).to(FP8), scale


@pytest.mark.parametrize("t", [1, 4])
def test_chain_outputs_and_sentinels(api, t):
    args, opts = make_case(api, t)
    x, ring = args[:2]
    index = opts["index"]
    q = index.queries
    cache = opts["cache"].cpu()
    pages = index.pages.cpu()
    states = [ring.cpu(), index.ring.cpu()]
    assert api.supports_glm_xt_csa_chain(*args, **opts)
    with patch(
        "lightop.attention.glm_xt_csa_chain.supports_glm_xt_csa_chain",
        wraps=api.supports_glm_xt_csa_chain,
    ) as check:
        assert api.glm_xt_csa_chain_(*args, **opts) is None
        check.assert_called_once()
    bytes_equal(opts["stash"], x)
    bytes_equal(index.stash, index.source)

    raw = torch.zeros(t, 3, D, dtype=BF)
    windows = [[1, 1]] if t == 1 else [[1], [1, 1], [1, 1, -1], [-1, -1]]
    for n, window in enumerate(windows):
        raw[n, : len(window)] = torch.tensor(window)[:, None]
    bytes_equal(opts["raw_out"], raw)

    # The T4 chain closes two blocks straddling a page boundary. The two
    # branches have opposite signs. T1 closes only one, leaving row 0 intact.
    if t == 4:
        pages[0, :INDEX_DIM] = 0
        pages[0, PAGE * INDEX_DIM :].view(torch.float32)[0] = 1e-4 / 448
    for row, sign in enumerate(([1] if t == 1 else [1, -1]), PAGE - 1):
        cache[row] = sign
        key, scale = quantize(torch.full((INDEX_DIM,), -sign), False)
        pg, off = divmod(row, PAGE)
        pages[pg, off * INDEX_DIM : (off + 1) * INDEX_DIM] = key.view(torch.uint8)
        pages[pg, PAGE * INDEX_DIM :].view(torch.float32)[off] = scale
    bytes_equal(opts["cache"], cache)
    bytes_equal(index.pages, pages)
    out, scale = quantize(q.query, True)
    bytes_equal(q.output, out)
    bytes_equal(q.votes, (q.weights.cpu() * q.score_scale).float() * scale)
    for expected, actual, src in zip(states, (ring, index.ring), (x, index.source)):
        if t == 1:
            expected[1, 0] = src[0].cpu()
            expected[2] = expected[1]
        bytes_equal(actual, expected)


def test_reject_before_writes(api):
    args, opts = make_case(api, 4)
    index = opts["index"]
    pages = index.pages.clone()
    cache = opts["cache"].clone()
    q = index.queries
    for override in (
        dict(write_ring=True),
        dict(chain_len=3),
        dict(track_slots=args[5]),
        dict(index=index._replace(pages=index.pages[:, :-1].contiguous())),
        dict(index=index._replace(queries=q._replace(query=q.query.float()))),
        dict(index=index._replace(queries=q._replace(output=q.output.cpu()))),
        dict(raw_out=opts["raw_out"][:1].expand(4, -1, -1)),
        dict(stash=None),
        dict(key_scale=0.0),
    ):
        invalid = {**opts, **override}
        assert not api.supports_glm_xt_csa_chain(*args, **invalid)
        with pytest.raises(api.UnsupportedCsaChainError):
            api.glm_xt_csa_chain_(*args, **invalid)
    bytes_equal(index.pages, pages)
    bytes_equal(opts["cache"], cache)


def test_supports_does_not_launch(api):
    args, opts = make_case(api, 4)
    with patch("lightop.attention.glm_xt_csa_chain._module") as load:
        assert api.supports_glm_xt_csa_chain(*args, **opts)
        assert not api.supports_glm_xt_csa_chain(*args, **{**opts, "chain_len": 0})
        load.assert_not_called()
