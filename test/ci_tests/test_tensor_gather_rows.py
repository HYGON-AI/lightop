# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.tensor import gather_rows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("count,width,dtype", [
    (256, 8192, torch.float32), (255, 8192, torch.float32), (257, 8192, torch.float32),
    (256, 8193, torch.float32), (256, 8192, torch.bfloat16),
])
def test_gather_rows_matches_torch(count, width, dtype):
    rng = torch.Generator(device="cuda").manual_seed(7)
    src = torch.randn((512, width), device="cuda", dtype=dtype, generator=rng)
    index = torch.randint(src.size(0), (count,), device=src.device, generator=rng)
    dst = torch.empty((count, width), device=src.device, dtype=dtype)
    expected = torch.index_select(src, 0, index)

    assert gather_rows(dst, index, src) is dst
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
