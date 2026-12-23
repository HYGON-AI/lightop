# SPDX-License-Identifier: Apache-2.0
"""Changing the KDA grid must preserve per-request outputs and rollback state."""
import unittest

import torch

from lightop.attention.kda_conv_fg import kda_conv_fg_


class TestKdaTiles(unittest.TestCase):
    def test_batch_partition(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires HIP")
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")

        def bf(*shape):
            return torch.randn(shape, device=device, dtype=torch.bfloat16)

        weights = torch.randn(9216, 4, device=device)
        gates = bf(2, 3072, 128)
        for steps, rows in ((4, 4), (4, 5), (4, 6), (6, 4), (6, 16), (6, 19), (5, 7), (3, 2)):
            qkv, bfg = bf(rows * steps, 9216), bf(rows * steps, 280)
            initial = bf(rows, 3, 9216)

            def run(start, end):
                n = end - start
                tokens = slice(start * steps, end * steps)
                ids = torch.arange(n, device=device, dtype=torch.int32)
                state = initial[start:end].clone()
                windows = bf(n, steps, 3, 9216)
                beta, fg = bf(n * steps, 24), bf(2, n * steps, 3072)
                out = kda_conv_fg_(
                    qkv[tokens], weights, state, windows, ids, ids,
                    bfg[tokens], gates, beta, fg,
                )
                return out, state, windows, beta, fg.transpose(0, 1)

            mid = rows // 2
            full = run(0, rows)
            left, right = run(0, mid), run(mid, rows)
            for x, a, b in zip(full, left, right, strict=True):
                ref = torch.cat((a, b))
                self.assertTrue(
                    torch.equal(x.contiguous().view(torch.uint8), ref.view(torch.uint8))
                )


if __name__ == "__main__":
    unittest.main()
