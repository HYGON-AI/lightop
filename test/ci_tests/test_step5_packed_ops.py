# SPDX-License-Identifier: Apache-2.0
"""Step5 packed HIP ABI checks with layout-independent constant inputs."""

import pytest
import torch

from lightop import moe

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"),
    reason="Step5 packed kernels require gfx938",
)


@pytest.mark.parametrize("rows", [1, 17, 64])
def test_router_shared_splits(rows):
    x = torch.ones((rows, 4096), dtype=torch.bfloat16, device="cuda")
    wr = x.new_ones((4096, 352))
    wg = x.new_ones((3072, 4096), dtype=torch.int8)
    padded = (rows + 15) // 16 * 16
    parts = x.new_empty(4 * padded * (352 + 3072), dtype=torch.int32)
    xq = x.to(torch.int8)
    assert moe.step5_router_shared_gateup(x, xq, wr, wg, parts) is parts
    router, shared = parts.split([4 * padded * 352, 4 * padded * 3072])
    assert torch.all(router.view(torch.float32) == 1024)
    assert torch.all(shared == 1024)
    with pytest.raises(ValueError):
        moe.step5_router_shared_gateup(x, xq, wr, wg, parts[:-1])
