# SPDX-License-Identifier: Apache-2.0
"""Each residual row owns its projection, including the final split."""
import unittest

import torch

from lightop.verify.ihc_reduce import post_reduce


class TestIhcReduction(unittest.TestCase):
    def test_row_and_split_ownership(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires HIP")
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")
        # Small integers keep all products and sums exact. Every split has
        # a distinct nonzero contribution, including its last element.
        hidden = torch.zeros(6, 7168, device=device, dtype=torch.bfloat16)
        residual = torch.zeros(6, 28, 1024, device=device, dtype=hidden.dtype)
        post = torch.ones(6, 4, device=device)
        weights = torch.arange(1, 9, device=device, dtype=torch.float32)
        matrix = weights[:, None].expand(-1, 28672).contiguous()
        for shared in (None, torch.zeros_like(hidden)):
            residual[:, :, -1] = torch.arange(1, 7, device=device)[:, None]
            residual[:, :, 0] = torch.arange(28, device=device)
            updated, partial, squares = post_reduce(
                hidden, residual.flatten(1), post, matrix, shared, 2.0
            )
            values = updated.view_as(residual).float()
            self.assertTrue(torch.equal(updated, residual.flatten(1)))
            expected = values.sum(-1, keepdim=True) * weights
            self.assertTrue(torch.equal(partial, expected))
            self.assertTrue(torch.equal(squares, values.square().sum(-1)))


if __name__ == "__main__":
    unittest.main()
