# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.sampling import topk


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [256, 512, 1024, 2048])
def test_topk_into_preallocated_outputs(dtype, width):
    x = torch.arange(width, device="cuda", dtype=torch.int32)
    x = -x.remainder(73).repeat(9, 1).to(dtype)
    x[0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")], device="cuda", dtype=dtype)
    if dtype == torch.bfloat16:
        x[0, 3] = torch.finfo(dtype).max
    values = torch.empty((9, 16), device="cuda", dtype=dtype)
    indices = torch.empty((9, 16), device="cuda", dtype=torch.int64)
    previous_version = values._version

    actual_values, actual_indices = topk(x, 16, sorted=False, out=(values, indices))

    assert actual_values is values and actual_indices is indices
    assert values._version == previous_version + 1
    assert indices.min().item() >= 0 and indices.max().item() < width
    sorted_indices = indices.sort(dim=-1).values
    assert (sorted_indices[:, 1:] > sorted_indices[:, :-1]).all().item()
    torch.testing.assert_close(values, x.gather(-1, indices), atol=0, rtol=0, equal_nan=True)
    expected = torch.topk(x, 16, sorted=True).values
    ordered = values.sort(dim=-1, descending=True).values
    torch.testing.assert_close(ordered, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("kwargs", [{"sorted": True}, {"largest": False, "sorted": False}, {"dim": 0}])
def test_topk_out_falls_back_to_pytorch(kwargs):
    x = torch.arange(64 * 1024, device="cuda", dtype=torch.float32).reshape(64, 1024)
    expected = torch.topk(x, 16, **kwargs)
    values = torch.empty_like(expected.values)
    indices = torch.empty_like(expected.indices)

    actual_values, actual_indices = topk(x, 16, out=(values, indices), **kwargs)

    assert actual_values is values and actual_indices is indices
    torch.testing.assert_close(values, expected.values, atol=0, rtol=0)
    torch.testing.assert_close(indices, expected.indices, atol=0, rtol=0)


def test_topk_out_on_cpu_and_legacy_call():
    x = torch.arange(32, dtype=torch.float32)
    expected = torch.topk(x, 16)
    assert torch.equal(topk(x, 16)[0], expected.values)
    values, indices = torch.empty_like(expected.values), torch.empty_like(expected.indices)
    actual = topk(x, 16, out=(values, indices))
    assert actual[0] is values and actual[1] is indices
    torch.testing.assert_close(values, expected.values)
    torch.testing.assert_close(indices, expected.indices)
