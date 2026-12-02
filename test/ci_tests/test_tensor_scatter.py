# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.tensor import scatter_rows


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


@pytest.mark.parametrize("width", [1024, 1025, 2055])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_scatter_row_tails(width, dtype):
    generator = torch.Generator(device="cuda").manual_seed(7)
    src = torch.randn((19, width), device="cuda", dtype=dtype, generator=generator)
    rows = torch.arange(20, 1, -1, device="cuda", dtype=torch.int64)
    rows[-2:] = torch.tensor([-1, 22], device="cuda", dtype=torch.int64)
    dst = torch.full((22, width), -2, device="cuda", dtype=dtype)
    expected = dst.clone()
    expected.index_copy_(0, rows[:-2], src[:-2])

    assert scatter_rows(dst, rows, src) is dst
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_scatter_strided_indices():
    src = torch.arange(9 * 13, device="cuda", dtype=torch.float32).reshape(9, 13)
    index = torch.arange(18, device="cuda", dtype=torch.int64)[::2]
    dst = torch.full((20, 13), -1.0, device="cuda")
    expected = dst.clone()
    expected.index_copy_(0, index, src)

    scatter_rows(dst, index, src)

    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_scatter_empty_source():
    src = torch.empty((0, 2055), device="cuda")
    index = torch.empty(0, device="cuda", dtype=torch.int64)
    dst = torch.full((5, 2055), -1.0, device="cuda")
    assert scatter_rows(dst, index, src) is dst
    assert (dst == -1).all().item()
