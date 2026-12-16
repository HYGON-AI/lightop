# SPDX-License-Identifier: Apache-2.0
"""Independent FP32 oracle for the opt-in gfx938 Verify scorer."""
import pytest
import torch


@pytest.fixture(scope="module")
def verify():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    from lightop.attention import paged_mqa_logits_verify_fp8

    return paged_mqa_logits_verify_fp8


def inputs(batch, steps, width, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(747)
    opts = dict(device=device, generator=gen)
    pages = (width + 31) // 32
    q = torch.randn(batch, steps, 64, 128, **opts).to(torch.float8_e4m3fn)
    w = torch.randn(batch * steps, 64, **opts) * 0.02
    keys = torch.randn(batch * pages, 4096, **opts).to(q.dtype)
    scales = torch.rand(batch * pages, 32, **opts) * 0.1
    cache = torch.cat([keys.view(torch.uint8), scales.view(torch.uint8)], 1)
    # Keep a nontrivial table stride, independent pages and nonmonotone counts.
    table = torch.randperm(batch * pages, **opts).int().view(batch, pages)
    table = torch.nn.functional.pad(table, (0, 3), value=-1)[:, :pages]
    counts = [width, 0, 1, width - 1, 31, 32, 33, width // 2]
    lengths = torch.tensor([counts[i % len(counts)] for i in range(batch * steps)],
                           device=device, dtype=torch.int32).view(batch, steps)
    return q, cache.view(-1, 32, 1, 132), w, lengths, table, width


def reference(q, cache, weights, lengths, table, width):
    batch, steps = q.shape[:2]
    pages = cache.flatten(1)
    present = (table >= 0) & (table < len(pages))
    data = pages[table.masked_fill(~present, 0).long()]
    keys = data[..., :4096].view(q.dtype).float().reshape(batch, -1, 128)
    scales = data[..., 4096:].view(torch.float32).masked_fill(~present[..., None], 0)
    dot = torch.einsum("bshd,bnd->bshn", q.float(), keys)
    scores = (dot.relu() * weights.view(batch, steps, 64, 1)).sum(2)
    scores *= scales.reshape(batch, 1, -1)
    valid = torch.arange(width, device=q.device) < lengths.view(-1, 1)
    return scores.flatten(0, 1)[:, :width].masked_fill(~valid, -torch.inf), valid


@pytest.mark.parametrize("batch,steps,width", [
    (1, 1, 1), (3, 3, 33), (2, 4, 1024), (4, 6, 2111), (2, 7, 4160),
])
@pytest.mark.parametrize("clean", [True, False])
def test_ragged_pages(verify, batch, steps, width, clean):
    args = inputs(batch, steps, width)
    if width > 1024:
        args[4][0, 1] = -1
        args[4][-1, 2] = len(args[1])
    expected, valid = reference(*args)
    out = verify(*args, clean_logits=clean)
    assert out.shape == (batch * steps, width) and out.dtype == torch.float32
    if not clean:
        out.masked_fill_(~valid, -torch.inf)
    torch.testing.assert_close(out, expected, rtol=3e-4, atol=2e-5)


def test_clipped_lengths_and_padded_cache(verify):
    q, cache, w, lens, table, width = inputs(2, 3, 1031)
    lens[0, 0] = -1
    lens[1, 2] = width + 1
    padded = torch.nn.functional.pad(cache.flatten(1), (0, 64))[:, :4224].view_as(cache)
    out = verify(q, padded, w, lens, table, width)
    expected, _ = reference(q, cache, w, lens, table, width)
    torch.testing.assert_close(out, expected, rtol=3e-4, atol=2e-5)


def test_graph_replay(verify):
    args = inputs(2, 6, 2103)
    verify(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = verify(*args)
    args[3].fill_(2049)
    args[4].copy_(args[4].flip(1))
    graph.replay()
    torch.testing.assert_close(out, reference(*args)[0], rtol=3e-4, atol=2e-5)


def test_extreme_weights(verify):
    args = inputs(2, 4, 1088)
    args[3].fill_(1088)
    args[2][::2] *= 1e32
    args[2][1::2] *= 1e-30
    torch.testing.assert_close(verify(*args), reference(*args)[0], rtol=3e-4, atol=2e-5)


def test_largest_finite_dot(verify):
    q, cache, w, lens, table, width = inputs(1, 2, 1024)
    q.view(torch.uint8).fill_(0x7E)  # E4M3FN 448
    cache.flatten(1)[:, :4096].fill_(0x7E)
    cache.flatten(1)[:, 4096:].view(torch.float32).fill_(1)
    w.fill_(1)
    lens.fill_(width)
    out = verify(q, cache, w, lens, table, width)
    assert (out == 64 * 128 * 448**2).all()


def test_invalid_arguments(verify):
    q, cache, w, lens, table, width = inputs(2, 4, 128)
    with pytest.raises(RuntimeError, match="table"):
        verify(q, cache, w, lens, table[:, :-1], width)
    with pytest.raises(RuntimeError, match="lengths"):
        verify(q, cache, w, lens.flatten(), table, width)
    with pytest.raises(RuntimeError, match="weights"):
        verify(q, cache, w.half(), lens, table, width)
    with pytest.raises(RuntimeError, match="device"):
        verify(q, cache, w, lens.cpu(), table, width)
    shifted = torch.empty(q.numel() + 1, device=q.device, dtype=q.dtype)[1:].view_as(q)
    with pytest.raises(RuntimeError, match="align"):
        verify(shifted, cache, w, lens, table, width)


def test_nondefault_stream(verify):
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    current = torch.cuda.current_device()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        args = inputs(2, 4, 1025, device)
        out = verify(*args)
        expected, _ = reference(*args)
    stream.synchronize()
    assert torch.cuda.current_device() == current
    torch.testing.assert_close(out, expected, rtol=3e-4, atol=2e-5)
