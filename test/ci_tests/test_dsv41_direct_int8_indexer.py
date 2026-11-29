# SPDX-License-Identifier: Apache-2.0
"""Direct INT8 Indexer: independent RoPE/quantization and integer-dot references.

The INT8 path deliberately omits FP4 fake quantization. The cache is physical
page-planar [INT8 payload | FP32 scales], even for eight-token candidate tables.

Run: python -m pytest -q test/ci_tests/test_dsv41_direct_int8_indexer.py
The public attention API preserves positional defaults; candidate-table
addressing and physical cache page size are separate contracts.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip,
                              reason="requires HIP")


def reference_prep(q, freqs, positions, ratio=1):
    values = q.cpu().float()
    f = freqs.cpu()[positions.cpu().long() & ~(ratio - 1)]
    re, im = values[..., 64::2].clone(), values[..., 65::2].clone()
    cosine, sine = f.real[:, None], f.imag[:, None]
    values[..., 64::2] = (re*cosine - im*sine).bfloat16().float()
    # The kernel follows the existing native HIP RoPE imaginary FMA.
    imaginary = (im.double()*cosine.double() + (re*sine).double()).float()
    values[..., 65::2] = imaginary.bfloat16().float()
    scales = values.abs().amax(-1).clamp_min(1e-6) / 127
    payload = (values / scales[..., None]).round().clamp(-127,127).to(torch.int8)
    return payload.cuda(), scales.cuda()


def operands(rows, heads):
    torch.manual_seed(1703 + rows + heads)
    q = torch.randn(rows, heads, 128, device="cuda", dtype=torch.bfloat16)
    phase = torch.randn(max(129,rows*2), 32, device="cuda")
    freqs = torch.polar(torch.ones_like(phase), phase)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64)*2 + 1
    raw = torch.randn(rows, heads, device="cuda", dtype=torch.bfloat16)
    return q, freqs, positions, raw


@pytest.mark.parametrize("rows,heads", [(0,32),(1,1),(7,16),(17,32),(65,64)])
def test_query_quantization(rows, heads):
    from lightop.attention import dsv41_indexer_rope_int8
    q,f,p,w=operands(rows,heads)
    if rows:q[0].zero_()
    payload,scales,weights=dsv41_indexer_rope_int8(q,f,p,w,.173)
    ref,scale=reference_prep(q,f,p)
    torch.testing.assert_close(payload,ref,rtol=0,atol=0)
    torch.testing.assert_close(scales,scale,rtol=1e-7,atol=0)
    torch.testing.assert_close(weights,(w*.173).float()*scale,rtol=1e-7,atol=0)


def test_fused_key_norm_before_rope_quantization():
    from lightop.attention import dsv41_indexer_rope_int8
    q,f,p,_=operands(65,1)
    weight=torch.randn(128,device="cuda",dtype=torch.bfloat16)
    normalized=(q.float()*torch.rsqrt(q.float().square().mean(-1,keepdim=True)+1e-6)*weight.float()).bfloat16()
    expected,scales=reference_prep(normalized,f,p,2)
    actual,got_scales,_=dsv41_indexer_rope_int8(q,f,p,ratio=2,norm_weight=weight)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    torch.testing.assert_close(got_scales,scales,rtol=1e-7,atol=0)
