# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.tensor import embedding


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("count,width,dtype", [
    (4096, 1024, torch.float16), (4095, 1024, torch.float16), (4097, 1024, torch.float16),
    (4096, 1025, torch.float16), (4096, 1024, torch.bfloat16),
])
def test_embedding_matches_torch(count, width, dtype):
    rng = torch.Generator(device="cuda").manual_seed(7)
    weight = torch.randn((8192, width), device="cuda", dtype=dtype, generator=rng)
    index = torch.randint(weight.size(0), (count * 2,), device=weight.device, generator=rng)[::2]
    dst = torch.empty((count, width), device=weight.device, dtype=dtype)
    expected = torch.index_select(weight, 0, index)

    assert embedding(dst, index, weight) is dst
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
