# SPDX-License-Identifier: Apache-2.0
"""Check token tiling, split-K strides and the padded suffix against one tile."""

import unittest

import torch

from lightop.verify.router_gate_up import router_gate_up
from lightop.verify.router_topk8 import router_topk8_swiglu_


class TestRouterTiles(unittest.TestCase):
    def test_partition_and_graph(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires HIP")
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")

        def rand(*shape):
            return torch.randn(shape, device=device)

        def ints(*shape):
            return torch.randint(-10, 11, shape, device=device, dtype=torch.int8)

        w = rand(576, 7168).bfloat16()
        gate = ints(112, 192, 2, 64, 16).view(torch.int32)
        sw = rand(6144)
        bias = rand(576)
        for m in (17, 24, 49, 97):
            x = rand(m, 7168).bfloat16()
            q, sx = ints(m, 7168), rand(m)
            valid = torch.tensor(m - 3, device=device, dtype=torch.int32)

            def run(start, end, count):
                p, g = router_gate_up(
                    x[start:end], w, q[start:end], sx[start:end], gate, sw
                )
                logits = p.new_empty((end - start, 576))
                values = router_topk8_swiglu_(p, bias, logits, count, g, -1, True, 1.0)
                return (p.transpose(0, 1), g, logits, *values)

            run(0, m, valid)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = run(0, m, valid)
            for length in (m - 3, m, 1):
                valid.fill_(length)
                graph.replay()
                refs = [
                    run(i, min(m, i + 16), (valid - i).clamp(0, 16))
                    for i in range(0, m, 16)
                ]
                for y, parts in zip(outputs, zip(*refs), strict=True):
                    self.assertTrue(
                        torch.equal(
                            y.contiguous().view(torch.uint8),
                            torch.cat(parts).view(torch.uint8),
                        )
                    )


if __name__ == "__main__":
    unittest.main()
