# SPDX-License-Identifier: Apache-2.0
"""Verify long-row compaction and exact index order with a CPU sort oracle."""
import unittest

import torch

from lightop.verify.csa_top1024 import csa_top1024


class TestVerifyLongCandidates(unittest.TestCase):
    def setUp(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires HIP")
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")
        self.device = device

    def test_nonfinite_dot(self):
        # A NaN in any feature makes the dot a NaN. Its ReLU contribution
        # must be +0, so a poisoned prefix cannot outrank the finite suffix.
        d = self.device
        width = 65568
        pages = width // 32
        q = torch.ones(2, 64, 128, device=d).to(torch.float8_e4m3fn)
        w = torch.full((2, 64), 1 / 8192, device=d)
        cache = torch.empty(pages, 4224, device=d, dtype=torch.uint8)
        cache[:, :4096].view(torch.float8_e4m3fn).fill_(1)
        cache[:, 4096:].view(torch.float32).fill_(1)
        keys = cache[:, :4096].view(pages, 32, 128)
        keys[:-32, ::2, 0] = 0x7F
        keys[:-32, 1::2, 0] = 0xFF
        counts = torch.full((2,), width, device=d, dtype=torch.int32)
        table = torch.arange(pages, device=d, dtype=torch.int32)[None]
        expected = torch.arange(width - 1024, width, dtype=torch.int32)
        out = csa_top1024(q, cache.view(pages, 32, 1, 132), w, counts, table, width)
        self.assertIsNotNone(out)
        self.assertTrue(torch.equal(out.cpu(), expected.expand(2, -1)))

    def test_page_pipeline(self):
        # Every page has a different scale pattern. The two queries use
        # opposite signs, so a stale page, scale or row bound changes the IDs.
        d = self.device
        q = torch.zeros(2, 64, 128, device=d)
        q[0, 0, 0], q[1, 0, 0] = 1, -1
        q = q.to(torch.float8_e4m3fn)
        w = torch.zeros(2, 64, device=d)
        w[:, 0] = 1
        rng = torch.Generator().manual_seed(29)
        for width in (4124, 67588):
            pages = (width + 31) // 32
            x = torch.arange(pages * 32)
            keys = torch.zeros(pages * 32, 128)
            keys[:, 0] = torch.where(x % 2 == 0, 1.0, -1.0)
            keys[::13, 0] = -0.0
            scales = (x + 1).float().view(pages, 32)
            cache = torch.empty(pages, 4240, dtype=torch.uint8, device=d)
            cache[:, :4096].copy_(
                keys.to(torch.float8_e4m3fn).view(torch.uint8).view(pages, -1)
            )
            cache[:, 4096:4224].view(torch.float32).copy_(scales)
            cache = cache[:, :4224].view(pages, 32, 1, 132)
            table = torch.empty(1, pages, dtype=torch.int32, device=d)
            counts = torch.empty(2, dtype=torch.int32, device=d)
            for lengths in ((width - 3, 2049), (1057, width - 1), (2048, 2047)):
                ids = torch.randperm(pages, generator=rng)
                # Missing pages between valid ones must not stop prefetch.
                ids[5], ids[6], ids[31], ids[32] = -1, pages, -1, pages
                table[0].copy_(ids)
                counts.copy_(torch.tensor(lengths, dtype=torch.int32))
                out = csa_top1024(q, cache, w, counts, table, width)
                self.assertIsNotNone(out)
                logical = ids.clamp(0, pages - 1)
                dots = keys[:, 0].view(pages, 32)[logical]
                for row, n in enumerate(lengths):
                    scores = (dots if row == 0 else -dots).relu() * scales[logical]
                    scores[(ids < 0) | (ids >= pages)] = 0
                    order = scores.flatten()[:n].argsort(descending=True, stable=True)
                    expected = order[:1024].sort().values
                    self.assertTrue(torch.equal(out[row].cpu(), expected), lengths)

    def test_long_candidates(self):
        device = self.device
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
        dest = torch.empty((2, 1024), device=device, dtype=torch.int32)

        def check(scores):
            flat[:, 4096:].view(torch.float32).copy_(scores.view(pages, 32))
            ids = csa_top1024(q, cache, w, counts, table, width)
            self.assertIsNotNone(ids)
            dest.fill_(-1)
            direct = csa_top1024(q, cache, w, counts, table, width, out=dest)
            self.assertIs(direct, dest)
            self.assertTrue(torch.equal(direct, ids))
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

        # Keep the allocation fixed while the two live prefixes straddle a
        # wave, a group of four reads, and the next 65536-column window.
        # Poison the suffix so masking errors would displace a real winner.
        for boundary in (16384, 65536, 65536 + 64, 65536 + 4096, 131072):
            lens = (boundary - 1, boundary + 1)
            counts.copy_(torch.tensor(lens, dtype=torch.int32))
            scores.fill_(1)
            scores[boundary - 1023 : boundary + 1] = 2
            scores[boundary + 1 :] = 4
            check(scores)
            scores[: boundary + 1].uniform_(0.5, 2.0, generator=rng)
            check(scores)
