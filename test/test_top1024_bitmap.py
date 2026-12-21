# SPDX-License-Identifier: Apache-2.0
"""Check cutoff ties, bitmap boundaries and partial four-column groups."""
import unittest

import torch

from lightop.verify.csa_top1024 import csa_top1024


class TestTop1024Bitmap(unittest.TestCase):
    def test_live_prefix(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires HIP")
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")
        for width in (12288, 32772, 51200):
            with self.subTest(width=width):
                self.check_width(device, width)

    def check_width(self, device, width):
        pages = (width + 31) // 32
        fp8 = torch.float8_e4m3fn
        query = torch.ones(6, 64, 128, device=device).to(fp8)
        weights = torch.ones(6, 64, device=device)
        table = torch.arange(pages, dtype=torch.int32, device=device).view(1, -1)
        cache = torch.empty(pages, 32, 1, 132, dtype=torch.uint8, device=device)
        flat = cache.view(pages, -1)
        flat[:, :4096].view(fp8).fill_(1)
        # Identical dots give each column a score proportional to its scale.
        # Put tied winners across word boundaries and at every possible tail.
        scales = torch.ones(pages * 32)
        scales[:640] = 4
        scales[640:1600] = 2
        scales[width - 7 : width] = 8
        flat[:, 4096:].view(torch.float32).copy_(scales.view(pages, 32))
        lengths = [0, 1024, 1025, width - 3, width - 2, width - 1]
        counts = torch.tensor(lengths, device=device, dtype=torch.int32)
        expected = torch.full((6, 1024), -1, dtype=torch.int32)
        for row, length in enumerate(lengths):
            order = torch.argsort(scales[:length], descending=True, stable=True)[:1024]
            expected[row, : order.numel()] = order.sort().values
        # Unit dots use the bounded candidate list. Large dots put every
        # positive value in one clipped bin and force a missed pivot.
        for weight in (1 / 8192, 1.0):
            weights.fill_(weight)
            actual = csa_top1024(query, cache, weights, counts, table, width)
            self.assertIsNotNone(actual)
            self.assertTrue(torch.equal(actual.cpu(), expected))


if __name__ == "__main__":
    unittest.main()
