# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F

from lightop.moe import group_matmul, group_matmul_swiglu_quant


def pack_int4(values):
    bits = values.to(torch.int16) & 15
    return (bits[..., ::2] | (bits[..., 1::2] << 4)).to(torch.uint8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU")
@pytest.mark.parametrize("fmt", ["bf16", "w8a8", "w4a4"])
@pytest.mark.parametrize("k,n", [(64, 128), (130, 72)])
@torch.inference_mode()
def test_grouped_projection_and_swiglu(fmt, k, n):
    if fmt == "w4a4" and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("packed INT4 requires gfx938")
    counts = [0, 3, 35]
    groups = torch.tensor(counts, device="cuda", dtype=torch.int64)
    gen = torch.Generator().manual_seed(23)
    x = torch.randint(-8, 8, (sum(counts), k), generator=gen, dtype=torch.int8)
    w = torch.randint(-8, 8, (len(counts), k, n), generator=gen, dtype=torch.int8)
    acc = torch.cat([part.float() @ w[i].float() for i, part in enumerate(x.split(counts))])
    options = {"fmt": fmt}
    if fmt == "bf16":
        x, w = x.bfloat16(), w.bfloat16()
    else:
        xs = torch.rand(sum(counts), generator=gen) * 0.1
        ws = torch.rand(len(counts), n, generator=gen) * 0.1
        options.update(x_scale=xs.cuda(), weight_scale=ws.cuda())
        acc = acc * xs[:, None] * ws.repeat_interleave(torch.tensor(counts), dim=0)
        if fmt == "w4a4":
            x, w = pack_int4(x), pack_int4(w)
    x, w = x.cuda(), w.cuda()
    ref = acc.bfloat16()
    projection = group_matmul(x, w, groups, **options)
    torch.testing.assert_close(projection.cpu(), ref, rtol=0.008, atol=0.001)
    gate, up = ref.float().chunk(2, dim=-1)
    value = F.silu(gate) * up
    scale = value.abs().amax(dim=-1).clamp_min(1e-12) / 127
    codes = (value / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    output, output_scale = group_matmul_swiglu_quant(x, w, groups, **options)
    torch.testing.assert_close(output_scale.cpu(), scale, rtol=0.001, atol=1e-10)
    torch.testing.assert_close(output.cpu(), codes, rtol=0, atol=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU")
@pytest.mark.parametrize("as_list", [False, True])
@torch.inference_mode()
def test_bf16_expert_bias_and_smooth(as_list):
    counts = [0, 3, 5]
    sizes = torch.tensor(counts, device="cuda")
    gen = torch.Generator().manual_seed(22)
    x = torch.randint(-3, 4, (sum(counts), 64), generator=gen).bfloat16()
    weight = torch.randint(-3, 4, (3, 64, 128), generator=gen).bfloat16()
    bias = torch.rand(3, 128, generator=gen)
    smooth = torch.rand(3, 64, generator=gen)
    parts = [(part.float() @ weight[i].float() + bias[i]).bfloat16()
             for i, part in enumerate(x.split(counts))]
    reference = torch.cat(parts)
    left = x.cuda()
    weights = weight.cuda()
    if as_list:
        weights = list(weights.unbind())
    projection = group_matmul(
        list(left.split(counts)) if as_list else left, weights, sizes,
        bias=bias.cuda(), activation="relu", output_tensorlist=as_list,
    )
    if as_list:
        assert [out.shape[0] for out in projection] == counts
        projection = torch.cat(projection)
    torch.testing.assert_close(projection.cpu(), reference.relu(), rtol=0, atol=0)

    gate, up = reference.float().chunk(2, dim=-1)
    activated = F.silu(gate) * up * smooth.repeat_interleave(torch.tensor(counts), dim=0)
    scale = activated.abs().amax(dim=-1).clamp_min(1e-12) / 127
    codes = (activated / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    actual, actual_scale = group_matmul_swiglu_quant(
        left, weights, sizes, bias=bias.cuda(), smooth=smooth.cuda(),
    )
    torch.testing.assert_close(actual.cpu(), codes, rtol=0, atol=1)
    torch.testing.assert_close(actual_scale.cpu(), scale, rtol=0.001, atol=1e-8)
