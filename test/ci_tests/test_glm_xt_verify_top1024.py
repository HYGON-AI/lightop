# SPDX-License-Identifier: Apache-2.0
"""Verify long-row compaction and exact index order with a CPU sort oracle."""
import unittest

import torch

from lightop.verify.csa_top1024 import csa_top1024


class TestVerifyLongCandidates(unittest.TestCase):
    def test_long_candidates(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires HIP")
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")
        # A single nonzero head makes the FP32 score exactly +/- the scale.
        # Include a partial vector, partial final tile and multiple bitmap windows.
        width = 131108
        pages = (width + 31) // 32
        q = torch.ones(2, 64, 128, device=device).to(torch.float8_e4m3fn)
        w = torch.zeros(2, 64, device=device)
        w[0, 0], w[1, 0] = 1 / 128, -1 / 128
        lens = (width - 1, width - 3)
        counts = torch.tensor(lens, device=device, dtype=torch.int32)
        table = torch.arange(pages, dtype=torch.int32, device=device)[None]
        flat = torch.empty(pages, 4224, device=device, dtype=torch.uint8)
        flat[:, :4096].view(torch.float8_e4m3fn).fill_(1)
        cache = flat.view(pages, 32, 1, 132)
        rng = torch.Generator().manual_seed(17)
        order = torch.randperm(min(lens), generator=rng)

        def check(scores):
            flat[:, 4096:].view(torch.float32).copy_(scores.view(pages, 32))
            ids = csa_top1024(q, cache, w, counts, table, width)
            self.assertIsNotNone(ids)
            for row, n in enumerate(lens):
                ref = torch.argsort(scores[:n], descending=row == 0, stable=True)
                self.assertTrue(torch.equal(ids[row].cpu(), ref[:1024].sort().values))

        # All higher scores must count against the capacity too. Exercise
        # exact fit, one over and a full winning bucket with no radix pass.
        scores = torch.empty(pages * 32)
        for size in (1024, 5119, 5120, 5121, 18000):
            scores.fill_(1)
            scores[order[:size]] = 2
            scores[order[:37]] = 3
            scores[order[-size:]] = 0.5
            scores[order[-37:]] = 0.25
            scores[max(lens):] = 16
            check(scores)
        # A clipped bucket must narrow before compaction. Both signs, both
        # tails and signed zeros use the same stable tie policy.
        for factor in (2.0**-18, 1.0, 2.0**18):
            scores.uniform_(0.5, 2.0, generator=rng).mul_(factor)
            check(scores)
        scores.zero_()
        scores[1::2] = -0.0
        scores[65536:66036] = 1
        check(scores)
