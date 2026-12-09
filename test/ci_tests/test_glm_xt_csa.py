# SPDX-License-Identifier: Apache-2.0
"""GLM-XT ratio-2 overlap: standalone Torch oracle, no SGLang dependency.

The native path consumes separate [B,T,2D] values/gates and [2,2D] APE,
including two halo rows for resumed chunks. It returns normalized rows only;
cache writes, FP8 conversion and Indexer selection are separate operations.
"""

from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def api():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"):
        pytest.skip("requires gfx938")
    from lightop.attention import glm_xt_csa_compress

    return glm_xt_csa_compress


def inputs(batch, tokens, dim, device="cuda", dtype=torch.bfloat16):
    gen = torch.Generator(device=device).manual_seed(811 + tokens)
    return (
        torch.randn(batch, tokens, 2 * dim, device=device, generator=gen).to(dtype),
        torch.randn(batch, tokens, 2 * dim, device=device, generator=gen).to(dtype),
        torch.randn(2, 2 * dim, device=device, generator=gen),
        1 + 0.1 * torch.randn(dim, device=device, generator=gen),
    )


def reference(kv, gate, ape, weight, *, origin=0, first_block=0, blocks=None):
    # Explicit candidate order: previous block A0/A1, current block B0/B1.
    b, t, w = kv.shape
    d = w // 2
    count = (origin + t) // 2 - first_block if blocks is None else blocks
    if not count or not b:
        return kv.new_empty((b, count, d))
    closed = torch.arange(first_block, first_block + count, device=kv.device) * 2
    positions = closed[:, None] + torch.tensor([-2, -1, 0, 1], device=kv.device)[None]
    local = positions - origin
    values = []
    logits = []
    for slot in range(4):
        start = (slot // 2) * d
        valid = local[:, slot] >= 0
        row = local[:, slot].clamp_min(0)
        v = kv[:, row, start : start + d].float()
        g = gate[:, row, start : start + d].float() + ape[slot % 2, start : start + d]
        values.append(torch.where(valid[None, :, None], v, 0.0))
        logits.append(g.masked_fill(~valid[None, :, None], -torch.inf))
    probability = torch.softmax(torch.stack(logits, -2), -2)
    pooled = (torch.stack(values, -2) * probability).sum(-2).to(kv.dtype)
    result = (
        pooled.float()
        * torch.rsqrt(pooled.float().square().mean(-1, keepdim=True) + 1e-5)
        * weight
    )
    return result.to(kv.dtype)


@pytest.mark.parametrize("dim", [128, 512])
@pytest.mark.parametrize(
    "geometry", [(1, 2, 0, 0), (2, 14, 0, 0), (1, 16, 10, 6), (1, 6556, 124516, 62259)]
)
def test_first_resumed_and_128k_tail(api, dim, geometry):
    import lightop

    batch, tokens, origin, first = geometry
    args = inputs(batch, tokens, dim)
    expected = reference(*args, origin=origin, first_block=first)
    before = args[0].clone()
    with patch.object(
        lightop.op, "glm_xt_csa_compress", wraps=lightop.op.glm_xt_csa_compress
    ) as called:
        base = api(*args, origin=origin, first_block=first)
        assert called.call_count == 0
        out = api(*args, origin=origin, first_block=first, native=True)
        assert called.call_count == 1
    torch.testing.assert_close(base, expected, rtol=0, atol=0)
    torch.testing.assert_close(out, expected, rtol=0.008, atol=0.004)
    torch.testing.assert_close(args[0], before, rtol=0, atol=0)


def test_empty_float_cpu_layout_and_grad_fallback(api):
    import lightop

    with patch.object(
        lightop.op, "glm_xt_csa_compress", side_effect=AssertionError("fallback")
    ):
        for device, dtype, dim, tokens in [
            ("cpu", torch.float32, 32, 4),
            ("cuda", torch.float32, 128, 8),
            ("cuda", torch.bfloat16, 128, 0),
        ]:
            args = inputs(1, tokens, dim, device, dtype)
            out = api(*args, native=True)
            torch.testing.assert_close(out, reference(*args), rtol=0, atol=0)
        args = list(inputs(1, 8, 128))
        wide = torch.empty(1, 8, 512, device="cuda", dtype=torch.bfloat16)
        wide[..., ::2] = args[0]
        args[0] = wide[..., ::2]
        torch.testing.assert_close(
            api(*args, native=True), reference(*args), rtol=0, atol=0
        )
        args = list(inputs(1, 8, 128))
        args[3].requires_grad_()
        with torch.enable_grad():
            api(*args, native=True).float().sum().backward()
        assert args[3].grad is not None


def test_invalid_overlap_and_metadata(api):
    import lightop

    args = inputs(1, 8, 128)
    with pytest.raises(ValueError, match="overlap halo"):
        api(*args, origin=12, first_block=6, native=True)
    with pytest.raises(ValueError, match="epsilon"):
        api(*args, eps=0, native=True)
    with pytest.raises(RuntimeError, match="BF16"):
        lightop.op.glm_xt_csa_compress(args[0].float(), *args[1:], 1e-5, 0, 0, 4)
    with patch.object(
        lightop.op, "glm_xt_csa_compress", side_effect=RuntimeError("launch sentinel")
    ):
        with pytest.raises(RuntimeError, match="launch sentinel"):
            api(*args, native=True)


def test_graph_replay_and_nonfinite(api):
    args = list(inputs(2, 14, 512))

    def run():
        return api(*args, native=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for _ in range(2):
        args[0].normal_()
        args[1].normal_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, reference(*args), rtol=0.008, atol=0.004)
    args[0][0, 0, 512] = float("nan")
    args[1][1, 1, 512] = float("inf")
    torch.testing.assert_close(
        run().float(), reference(*args).float(), rtol=0.008, atol=0.004, equal_nan=True
    )


def test_cross_device(api):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible gfx938 HCUs")
    previous = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        args = inputs(1, 14, 128, "cuda:1")
        out = api(*args, native=True)
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(out, reference(*args), rtol=0.008, atol=0.004)
    finally:
        torch.cuda.set_device(previous)


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("tokens,first", [(4, 1), (20, 17)])
def test_prefix_cache_regions(api, batch, tokens, first):
    from lightop.attention import glm_xt_csa_prefix_cache_
    from lightop import op

    main, index = inputs(batch, tokens, 512), inputs(batch, tokens, 128)
    blocks = (tokens - 2) // 2
    main_cache = torch.full(
        (batch, tokens + first + blocks + 3, 512),
        -3.0,
        dtype=torch.bfloat16,
        device="cuda",
    )
    index_cache = torch.full(
        (batch, first + blocks + 5, 128), 7.0, dtype=torch.bfloat16, device="cuda"
    )
    expected_main = main_cache.clone()
    expected_index = index_cache.clone()
    kwargs = dict(origin=2 * first - 2, first_block=first)
    expected_main[:, tokens + first : tokens + first + blocks] = reference(
        *main, **kwargs
    )
    expected_index[:, first : first + blocks] = reference(*index, **kwargs)
    with patch.object(
        op, "glm_xt_csa_prefix_cache_", wraps=op.glm_xt_csa_prefix_cache_
    ) as call:
        result = glm_xt_csa_prefix_cache_(
            *main, *index, main_cache, index_cache, first_block=first, native=True
        )
        assert call.call_count == 1
        assert result[0] is main_cache and result[1] is index_cache
    torch.testing.assert_close(main_cache, expected_main, rtol=0.008, atol=0.004)
    torch.testing.assert_close(index_cache, expected_index, rtol=0.008, atol=0.004)
    # Fallback overwrites precisely the same cache windows.
    result = glm_xt_csa_prefix_cache_(
        *main, *index, main_cache, index_cache, first_block=first
    )
    torch.testing.assert_close(result[0], expected_main, rtol=0, atol=0)
    torch.testing.assert_close(result[1], expected_index, rtol=0, atol=0)


def test_prefix_cache_graph_and_validation(api):
    from lightop.attention import glm_xt_csa_prefix_cache_

    main, index = inputs(1, 14, 512), inputs(1, 14, 128)
    cache = torch.empty(1, 30, 512, dtype=torch.bfloat16, device="cuda")
    icache = torch.empty(1, 14, 128, dtype=torch.bfloat16, device="cuda")

    def run():
        return glm_xt_csa_prefix_cache_(
            *main, *index, cache, icache, first_block=4, native=True
        )

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    main[0].normal_()
    index[0].normal_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        cache[:, 18:24],
        reference(*main, origin=6, first_block=4),
        rtol=0.008,
        atol=0.004,
    )
    torch.testing.assert_close(
        icache[:, 4:10],
        reference(*index, origin=6, first_block=4),
        rtol=0.008,
        atol=0.004,
    )
    with pytest.raises(ValueError, match="overlap"):
        glm_xt_csa_prefix_cache_(
            *main, *index, main[0].view(1, 28, 512), icache, first_block=4
        )
    with pytest.raises(ValueError, match="capacity"):
        glm_xt_csa_prefix_cache_(*main, *index, cache[:, :5], icache, first_block=4)
