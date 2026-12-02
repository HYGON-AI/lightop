# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.attention import fused_infer_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU")
@pytest.mark.parametrize(
    "queries, keys, heads, kv_heads",
    [(32, 32, 4, 4), (7, 23, 4, 2), (1, 23, 4, 2)],
)
@torch.inference_mode()
def test_bf16_causal_output_and_lse(queries, keys, heads, kv_heads):
    gen = torch.Generator(device="cuda").manual_seed(21)

    def inputs(h, s):
        return torch.randn(1, h, s, 128, dtype=torch.bfloat16, device="cuda", generator=gen)

    q, k, v = inputs(heads, queries), inputs(kv_heads, keys), inputs(kv_heads, keys)
    result, lse = fused_infer_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True,
    )
    k = k.float().repeat_interleave(heads // kv_heads, dim=1)
    v = v.float().repeat_interleave(heads // kv_heads, dim=1)
    scores = (q.float() @ k.transpose(-2, -1)) * (128 ** -0.5)
    causal = torch.arange(keys, device="cuda")[None, :] <= (
        torch.arange(queries, device="cuda")[:, None] + keys - queries
    )
    scores.masked_fill_(~causal, -torch.inf)
    expected = (scores.softmax(dim=-1) @ v).transpose(1, 2).bfloat16()
    torch.testing.assert_close(result, expected, rtol=0.016, atol=0.016)
    torch.testing.assert_close(lse, scores.logsumexp(-1, keepdim=True), rtol=0.001, atol=0.001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU")
def test_long_bw1100_prefill_checks_layout_before_native_dispatch():
    if getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("layout restriction is specific to BW1100")
    backing = torch.empty(1, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
    query = backing.expand(1, 2000000, 32, 128)
    with pytest.raises(ValueError, match="contiguous BNSD"):
        fused_infer_attention(query, query, query, causal=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU")
@torch.inference_mode()
def test_bw1100_long_causal_prefill_matches_sampled_fp32_attention():
    if getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("long prefill scheduling is specific to BW1100")
    if torch.cuda.mem_get_info()[0] < 16 * 1024**3:
        pytest.skip("324000-token prefill needs 16 GiB of free device memory")
    seq, heads, dim = 324000, 32, 128
    gen = torch.Generator(device="cuda").manual_seed(21032)
    q, k, v = [
        torch.randn(1, heads, seq, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
        for _ in range(3)
    ]
    out, lse = fused_infer_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True,
    )
    assert out.shape == (1, seq, heads, dim) and out.dtype == torch.bfloat16
    assert lse.shape == (1, heads, seq, 1) and lse.dtype == torch.float32
    # Compute only the sampled query rows in FP32, retaining all keys and values.
    rows = torch.tensor([0, 65535, seq // 2, seq - 1], device="cuda")
    masked = torch.arange(seq, device="cuda")[None, :] > rows[:, None]
    for head in (0, 15, 31):
        queries = q[0, head].index_select(0, rows).float()
        logits = (queries @ k[0, head].float().T) * dim**-0.5
        logits.masked_fill_(masked, -torch.inf)
        expected = logits.softmax(-1) @ v[0, head].float()
        torch.testing.assert_close(out[0, :, head].index_select(0, rows).float(), expected,
                                   rtol=0.025, atol=0.012)
        torch.testing.assert_close(lse[0, head, :, 0].index_select(0, rows), logits.logsumexp(-1),
                                   rtol=0, atol=0.001)
