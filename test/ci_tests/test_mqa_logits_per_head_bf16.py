# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 Prefill FP8 logits retain BF16 rounding before the per-key scale."""
import pytest
import torch

from lightop import mqa_logits


def _check(m, n, use_out, provider=mqa_logits):
    torch.manual_seed(5303)
    q = torch.randn(m, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn(n, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(m, 32, device="cuda") * 0.2
    scale = (torch.rand(n + 1, device="cuda") * 0.008 + 0.002)[1:]
    rows = torch.arange(m, device="cuda", dtype=torch.int32)
    starts = (rows // 37) % 11
    ends = (n - rows % 29).clamp_min(0)
    ends[0] = starts[0]

    columns = torch.arange(n, device="cuda")[None, :]
    valid = (columns >= starts[:, None]) & (columns < ends[:, None])
    dots = torch.einsum("mhd,nd->hmn", q.bfloat16(), k.bfloat16()).float()
    reference = ((dots * scale).relu() * weights.T[:, :, None]).sum(dim=0)
    reference.masked_fill_(~valid, -torch.inf)
    out = torch.full((m + 1, n + 7), 123.0, device="cuda") if use_out else None
    actual = provider(q, k, weights, starts, ends, scale, D_out=out, round_per_head_bf16=True)

    assert actual.shape == (m, n) and actual.dtype == torch.float32
    assert torch.isneginf(actual[~valid]).all().item()
    torch.testing.assert_close(actual[valid], reference[valid], atol=2e-6, rtol=1e-5)
    selectors = min(512, n // 2)
    expected_indices = reference[1:].topk(selectors).indices.sort(dim=-1).values
    actual_indices = actual[1:].topk(selectors).indices.sort(dim=-1).values
    torch.testing.assert_close(actual_indices, expected_indices, atol=0, rtol=0)
    if out is not None:
        assert actual.data_ptr() == out.data_ptr()
        assert (out[:m, n:] == 123).all().item() and (out[m:] == 123).all().item()


def _require_gfx938():
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("per-head BF16 MQA requires gfx938")


@pytest.mark.parametrize("m,n,use_out", [(512, 1024, False), (129, 1025, True), (2048, 2048, False)])
def test_fp8_per_head_bf16(m, n, use_out):
    _require_gfx938()
    _check(m, n, use_out)


def _check_round_order(provider=mqa_logits):
    q = torch.zeros(1, 32, 128, device="cuda")
    k = torch.zeros(3, 128, device="cuda")
    q[0, 0, :2] = torch.tensor([1.0, 1.0 / 128.0], device="cuda")
    k[:, :2] = torch.tensor([[1.0, 0.75], [1.0, 0.75], [1.0, 0.5]], device="cuda")
    weights = torch.zeros(1, 32, device="cuda")
    weights[0, 0] = 1.0
    starts = torch.tensor([0], device="cuda", dtype=torch.int32)
    ends = torch.tensor([3], device="cuda", dtype=torch.int32)
    scales = torch.tensor([0.25, -0.5, 0.25], device="cuda")
    result = provider(q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn), weights,
                      starts, ends, scales, round_per_head_bf16=True)
    # The raw dots round up, round up, and tie-to-even down, respectively.
    # The middle Key's negative scale must be applied before ReLU.
    expected = torch.tensor([[0.251953125, 0.0, 0.25]], device="cuda")
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_fp8_per_head_bf16_round_order():
    _require_gfx938()
    _check_round_order()
