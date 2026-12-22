# SPDX-License-Identifier: Apache-2.0
"""Check six independent compressed lengths and legacy decode dispatch."""
import pytest
import torch

from lightop.attention import paged_mqa_logits


@pytest.mark.parametrize("dtype,n", [("fp8", 6), ("fp8", 1), ("fp8", 2),
                                     ("bf16", 1), ("int8", 2)])
def test_verify_and_legacy(dtype, n):
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in (
        "gfx938", "gfx946"
    ):
        pytest.skip("requires gfx938 or gfx946")
    gen = torch.Generator().manual_seed(20260914)
    b, heads = 2, 64
    width = 65600 if n == 6 else 320
    table = torch.full((b, width // 64), -1, dtype=torch.int32)
    table[:, :5] = torch.tensor([[2, 4, 6, 8, 0], [2, 1, 3, 5, 7]])
    lengths = torch.tensor([0, 1, 63, 64, 65, 256, 17, 17, 129, 255, 256, 257]
                           if n == 6 else [65, 257], dtype=torch.int32)
    q = torch.randn((b, n, heads, 128), generator=gen)
    keys = torch.randn((9, 64, 128), generator=gen)
    w = torch.randn((b * n, heads), generator=gen)
    scales = torch.ones((9, 64))
    if dtype == "bf16":
        q, keys = q.bfloat16(), keys.bfloat16()
        cache = keys.unsqueeze(2)
    else:
        if dtype == "fp8":
            q, keys = q.to(torch.float8_e4m3fn), keys.to(torch.float8_e4m3fn)
            storage = torch.uint8
        else:
            q, keys = (q * 13).to(torch.int8), (keys * 13).to(torch.int8)
            storage = torch.int8
        scales = torch.rand((9, 64), generator=gen) + 0.1
        cache = torch.cat([keys.view(storage).flatten(1), scales.view(storage)], 1).view(9, 64, 1, 132)
    args = [x.cuda() for x in (q, cache, w, lengths, table)]
    out = paged_mqa_logits(*args, None, width, clean_logits=True).cpu()
    assert out.shape == (b * n, width) and out.dtype == torch.float32
    for i in range(b * n):
        count = int(lengths[i] if n == 6 else lengths[i // n] - n + 1 + i % n)
        ids = table[i // n, :5].long()
        k = keys.float()[ids].view(-1, 128)[:count]
        scores = (q[i // n, i % n].float() @ k.T).relu()
        expected = (scores * w[i, :, None]).sum(0) * scales[ids].flatten()[:count]
        torch.testing.assert_close(out[i, :count], expected, rtol=1e-3, atol=1e-3)
        assert torch.isneginf(out[i, count:]).all()
    if n == 6:
        with pytest.raises(RuntimeError, match="verify requires lengths"):
            paged_mqa_logits(*args[:3], args[3][:b], args[4], None, width)


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8, 16, 17, 18, 20, 32, 33, 34])
def test_verify_fp8_page_order(batch):
    """Run each LIGHTOP_MQA_VERIFY_PLAN and LIGHTOP_MQA_MULTIDIE setting in a fresh process."""
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in (
        "gfx938", "gfx946"
    ):
        pytest.skip("requires gfx938 or gfx946")
    rows, pages = batch * 6, 1025
    lengths = torch.tensor([
        0, 1, 63, 64, 65, 257,
        2047, 2048, 2049, 4095, 4096, 4097,
        65535, 65536, 65537, 65538, 65539, 65600,
        16384, 32768, 49152, 65536, 65599, 65600,
    ], dtype=torch.int32).repeat((batch + 3) // 4)[:rows]
    table = ((torch.arange(batch * pages).reshape(batch, pages) * 7) % 17).int()
    table[2::4, 9] = -1
    q = torch.ones(batch, 6, 64, 128).to(torch.float8_e4m3fn)
    k = torch.ones(17, 64, 128).to(torch.float8_e4m3fn)
    scale = torch.arange(1, 17 * 64 + 1, dtype=torch.float32).view(17, 64)
    cache = torch.cat([k.view(torch.uint8).flatten(1), scale.view(torch.uint8)], 1).view(17, 64, 1, 132)
    weights = torch.zeros(rows, 64)
    weights[:, 0] = torch.arange(1, rows + 1)

    def reference():
        expected = scale[table.clamp_min(0).long()].masked_fill(table[..., None] < 0, 0)
        expected = expected.flatten(1).repeat_interleave(6, dim=0) * (128 * weights[:, :1])
        return expected.masked_fill_(torch.arange(pages * 64)[None, :] >= lengths[:, None], -torch.inf)

    args = [x.cuda() for x in (q, cache, weights, lengths, table)]

    def launch():
        return paged_mqa_logits(*args, None, pages * 64, clean_logits=True)

    torch.testing.assert_close(launch().cpu(), reference(), atol=0, rtol=0)
    if batch not in (2, 4, 8, 18, 20, 32):
        return

    # Reuse a captured grid with new page IDs and lengths. In particular, G4
    # and G5 can change traversal order between replays without recapture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = launch()
    # With one live row the final pair must still be found after a run
    # of empty pairs, including owners above lane 31 for batch 32.
    for end, last in ((65536, 65536), (0, 0), (0, 65539), (65001, 65001)):
        lengths.fill_(end)
        lengths[-1] = last
        table.copy_(table.roll(1, dims=1))
        args[3].copy_(lengths)
        args[4].copy_(table)
        graph.replay()
        torch.testing.assert_close(actual.cpu(), reference(), atol=0, rtol=0)
