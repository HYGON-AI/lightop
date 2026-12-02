# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.tensor import index_add_


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [1024, 1025])
def test_unique_index_add(dtype, width):
    generator = torch.Generator(device="cuda").manual_seed(7)
    dst = torch.randn((35, width), device="cuda", dtype=dtype, generator=generator)
    src = torch.randn((17, width), device="cuda", dtype=dtype, generator=generator)
    index = torch.arange(34, device="cuda", dtype=torch.int64)[::2]
    expected = dst.clone().index_add_(0, index, src)
    assert index_add_(dst, 0, index, src, assume_unique=True) is dst
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_duplicate_index_add_default():
    dst = torch.zeros((4, 7), dtype=torch.float64)
    src = torch.ones((3, 7), dtype=torch.float64)
    index = torch.tensor([1, 0, 1])
    expected = dst.clone().index_add_(0, index, src, alpha=2)
    index_add_(dst, 0, index, src, alpha=2)
    torch.testing.assert_close(dst, expected)
