# SPDX-License-Identifier: Apache-2.0
"""Compare the device-sized grid against the original single-wave-width grid."""
import unittest
from unittest.mock import patch

import torch

from lightop.verify import swiglu_masked as op


class TestMaskedGrid(unittest.TestCase):
    def test_grid_stride_and_padding(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires HIP")
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        if props.gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")
        blocks = op._grid_size(device)
        self.assertEqual(blocks, max(64, 2 * props.multi_processor_count))
        for experts in (1, 18, 36, 64):
            capacity = (2 * blocks + 1 + experts - 1) // experts + 3
            x = torch.randn(experts, capacity, 6144, device=device, dtype=torch.bfloat16)
            x[0, 0].zero_()
            rows = torch.arange(capacity, device=device)
            for live in (0, 1, 64, 65, blocks - 1, blocks, blocks + 1, 2 * blocks + 1):
                counts = torch.full(
                    (experts,), live // experts, device=device, dtype=torch.int32
                )
                counts[: live % experts] += 1
                with patch.object(op, "_grid_size", return_value=64):
                    ref_q, ref_s = op.swiglu_quant_masked(x, counts, nan_column=0)
                q, s = op.swiglu_quant_masked(x, counts, nan_column=0)
                valid = rows < counts[:, None]
                padded = rows < ((counts[:, None] + 15) // 16) * 16
                self.assertTrue(torch.equal(q[valid], ref_q[valid]))
                self.assertTrue(
                    torch.equal(s[padded].view(torch.int32), ref_s[padded].view(torch.int32))
                )
                self.assertTrue((s[padded & ~valid] == 1).all().item())


if __name__ == "__main__":
    unittest.main()
