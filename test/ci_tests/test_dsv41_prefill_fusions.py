# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from lightop.attention.engram_prefill import gated_residual
from lightop.attention.rope import inverse_rope_copy_bf16_64
from lightop.dsv4_prefill import build_interleaved_swa_prefill_indices
from lightop.engram import engram_gather_owned_fp8


def is_gfx936():
    return torch.cuda.is_available() and getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).split(":")[0] == "gfx936"


pytestmark = pytest.mark.skipif(not is_gfx936(), reason="requires gfx936")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_engram_owned_strided_rows(dtype):
    ids = torch.tensor([[29, 30, 31, 63], [31, -1, 30, 63]], dtype=dtype, device="cuda")[:, :3]
    scales = torch.tensor([[127, 128] * 4, [126, 127] * 4], dtype=torch.uint8, device="cuda")
    weights = torch.tensor([[0x38] * 256, [0xB8] * 256], dtype=torch.uint8, device="cuda")
    out = engram_gather_owned_fp8(ids, weights.data_ptr(), scales.data_ptr(), 30, 32)
    first = torch.tensor([1.0, 2.0] * 4, device="cuda").repeat_interleave(32)
    second = torch.tensor([-0.5, -1.0] * 4, device="cuda").repeat_interleave(32)
    zero = torch.zeros_like(first)
    expected = torch.stack([zero, first, second, second, zero, first]).reshape_as(out).bfloat16()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("prefix", [0, 32768])
def test_interleaved_swa_window(prefix):
    pos = prefix + 8 * torch.arange(16, device="cuda") + 3
    floor = (pos - 73).clamp_min(0)
    valid = pos % 7 != 0
    table = torch.zeros((2, 65536), device="cuda", dtype=torch.int32)
    result = build_interleaved_swa_prefill_indices(
        pos, torch.ones_like(pos), torch.full_like(pos, prefix),
        valid, floor, table, 70000, 72000, 3, 8,
    )
    logical = pos[:, None] + torch.arange(-127, 1, device="cuda")
    src = torch.where(logical >= prefix, 72000 + logical - prefix, 70256 + logical % 256)
    expected = torch.where(valid[:, None] & (logical >= floor[:, None]), src, -1).int()
    assert result.dtype == torch.int32 and torch.equal(result, expected)


@pytest.mark.parametrize("tokens", [512, 4096])
def test_inverse_rope_new_output(tokens):
    generator = torch.Generator(device="cuda").manual_seed(707)
    x = torch.randn((tokens, 64, 512), generator=generator, device="cuda", dtype=torch.bfloat16)
    original = x.clone()
    freqs = torch.full((tokens, 32), 1j, device="cuda", dtype=torch.complex64)
    positions = torch.arange(tokens - 1, -1, -1, device="cuda")
    out = inverse_rope_copy_bf16_64(x, freqs, positions)
    assert out.data_ptr() != x.data_ptr() and torch.equal(x, original)
    assert torch.equal(out[..., :448], x[..., :448])
    assert torch.equal(out[..., 448::2], x[..., 449::2])
    assert torch.equal(out[..., 449::2], -x[..., 448::2])


def test_fused_gate():
    generator = torch.Generator(device="cuda").manual_seed(819)
    def sample(shape):
        return torch.randn(shape, device="cuda", generator=generator, dtype=torch.bfloat16)
    x = sample((32, 4, 4096))
    kv = sample((32, 20480))
    qw, kw, gw = [sample((4, 4096)) for _ in range(3)]
    k = kv[:, :16384].reshape_as(x).float()
    v = kv[:, 16384:].float()[:, None, :]
    def norm(value):
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-20)
    dot = (norm(x.float()) * qw * (norm(k) * kw)).sum(-1, keepdim=True) * 0.015625
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    value = v * gate
    expected = (x.float() + value + torch.nn.functional.silu(norm(value) * gw)).bfloat16()
    assert torch.equal(gated_residual(x, kv, qw, kw, gw).view(torch.int16), expected.view(torch.int16))


def test_inverse_rope_rejects_invalid_layout():
    x = torch.zeros((1, 4, 512), device="cuda", dtype=torch.bfloat16)
    frequencies = torch.ones((8, 32), device="cuda", dtype=torch.complex64)
    with pytest.raises(RuntimeError, match="expected aligned contiguous BF16"):
        inverse_rope_copy_bf16_64(x, frequencies, torch.zeros(1, device="cuda", dtype=torch.int32))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_owned_columns_exchange(dtype):
    from lightop.attention.engram_prefill import columns_supported, gather_owned_columns
    n = 4
    owner = torch.arange(24, device="cuda") // 3
    ids = (owner * 10).repeat(n, 1).to(dtype)
    raw = torch.arange(8 * n * 5, device="cuda").bfloat16().reshape(8, n, 5, 1)
    buf = raw.expand(8, n, 5, 256).contiguous().reshape(n * 8, 5, 256)
    buf[..., 0] = -0.0
    assert columns_supported(ids, 80)
    actual = gather_owned_columns(ids, buf, 80)
    cols = torch.arange(24, device="cuda") - (owner * 3 - 1).clamp(0, 19)
    expected = buf.view(8, n, 5, 256)[owner, torch.arange(n, device="cuda")[:, None], cols]
    expected[..., 0] = 0.0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    ids[0, 0] = 80
    assert not columns_supported(ids, 80)


@pytest.mark.parametrize("negative", [True, False])
def test_inverse_rope_zero_bits(negative):
    zero = -0.0 if negative else 0.0
    x = torch.full((8, 64, 512), zero, device="cuda", dtype=torch.bfloat16)
    phases = torch.tensor([1+1j, 1-1j, -1+1j, -1-1j], device="cuda").repeat(8, 8)
    out = inverse_rope_copy_bf16_64(x, phases, torch.arange(8, device="cuda"))
    assert torch.equal(out[..., :448].view(torch.int16), x[..., :448].view(torch.int16))
    f = torch.view_as_real(phases)
    even_negative = ((f[..., 0] < 0) != negative) & ((f[..., 1] < 0) != negative)
    sign_bits = torch.where(even_negative, -32768, 0).to(torch.int16)
    assert torch.equal(out[..., 448::2].view(torch.int16), sign_bits[:, None, :].expand(-1, 64, -1))
    assert torch.count_nonzero(out[..., 449::2].view(torch.int16)) == 0


@pytest.mark.parametrize("rows", [0, 7, 8192])
def test_index_max4_norm(rows):
    from lightop.attention.prefill_index import index_max4_norm

    torch.manual_seed(7631)
    x = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, device=x.device, dtype=x.dtype)
    eps = 1e-6

    def expected():
        pooled = x.max(dim=1).values.float()
        inv_rms = (pooled.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
        return (pooled * inv_rms * weight.float()).bfloat16()

    result = index_max4_norm(x, weight, eps)
    assert result.shape == (rows, 128)
    assert result.dtype == torch.bfloat16
    if rows == 0:
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = index_max4_norm(x, weight, eps)
    for _ in range(3):
        x.normal_()
        x[:, 1, 8] = x[:, 0, 8]
        x[::13, :, 4] = 0
        x[::13, 0, 4] = -0.0
        x[::19, 2, 6] = float("nan")
        graph.replay()
        assert torch.equal(result.view(torch.int16), expected().view(torch.int16))
