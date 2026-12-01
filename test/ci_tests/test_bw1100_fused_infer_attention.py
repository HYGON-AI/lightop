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
