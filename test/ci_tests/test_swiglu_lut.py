# SPDX-License-Identifier: Apache-2.0
"""Bitwise checks for the masked BF16 gate, including cold graph capture."""
import unittest
from unittest.mock import patch

import torch

from lightop.verify import swiglu_masked as op


class TestGateCache(unittest.TestCase):
    def test_implicit_device_uses_current_index(self):
        values = {torch.device("cuda", i): object() for i in (0, 1)}
        with patch.object(op, "_tables", values):
            for device, table in values.items():
                with patch.object(torch.cuda, "current_device", return_value=device.index):
                    self.assertIs(op._gate_values(torch.device("cuda")), table)
                    self.assertIs(op._gate_values(device), table)


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "HIP only")
class TestGateTable(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")
        op.prepare()
        self.stream = torch.cuda.Stream()

    def test_all_bf16_encodings(self):
        with torch.cuda.stream(self.stream):
            device = self.device
            x = torch.zeros(2, 25, 6144, dtype=torch.bfloat16, device=device)
            x[:, :, 3072:] = 1
            raw = x.view(torch.int16)
            # The same full BF16 domain used on the gate and the up side.
            count = torch.tensor([25, 25], dtype=torch.int32, device=device)
            for j in range(3):
                a = torch.arange(22 * 3072, dtype=torch.int32, device=device).short()
                raw[0, :22, :3072] = a.view(22, -1)
                raw[1, :22, 3072:] = a.flip(0).view(22, -1)
                if j:
                    x[0, :22, 3072:].normal_()
                    x[1, :22, :3072].normal_()
                raw[:, 22, :3072] = 0x7FA1
                raw[:, 23, 3072:] = -15
                raw[:, 24, :3072] = -22
                raw[:, 24, 3072:] = 0x7FD7
                column = (0, 983, 3071)[j]
                with patch.object(op, "_gate_values", return_value=None):
                    q0, s0 = op.swiglu_quant_masked(x, count, nan_column=column)
                q, s = op.swiglu_quant_masked(x, count, nan_column=column)
                self.assertTrue(torch.equal(q, q0))
                self.assertTrue(torch.equal(s.view(torch.int32), s0.view(torch.int32)))
                self.assertTrue(torch.isnan(s[:, 22:]).all().item())
            # All finite out-of-range gates and infinities share an endpoint.
            # Compare FP32 bits, including zero signs and every NaN payload.
            bits = torch.arange(65536, device=device, dtype=torch.int32)
            magnitude = bits & 0x7FFF
            index = (bits & 0x8000) | torch.where(
                magnitude > 0x7F80, magnitude, magnitude.clamp(0x3280, 0x4380)
            )
            fp32 = op._gate_values(device).view(torch.int32)
            self.assertTrue(torch.equal(fp32, fp32[index]))
            self.assertEqual(op._gate_values(device).numel(), 1 << 16)
            self.assertEqual(op._gate_values(device).dtype, torch.float32)

    def test_graph_reuse(self):
        with patch.object(op, "_tables", {}), torch.cuda.stream(self.stream):
            d = self.device
            x = torch.randn(19, 37, 6144, dtype=torch.bfloat16, device=d)
            counts = torch.zeros(19, dtype=torch.int32, device=d)

            def call():
                return op.swiglu_quant_masked(x, counts, nan_column=7)

            with patch.object(op, "_gate_values", return_value=None):
                call()
            cu = torch.cuda.get_device_properties(d).multi_processor_count
            direct, _, lookup = op._module()

            def capture(expected, blocks):
                graph = torch.cuda.CUDAGraph()
                with patch.object(op, "launch", wraps=op.launch) as launch:
                    with torch.cuda.graph(graph, stream=self.stream):
                        q, s = call()
                launch.assert_called_once()
                args = launch.call_args.args
                self.assertIs(args[0], expected)
                self.assertEqual(args[8], max(64, blocks * cu))
                if expected is lookup:
                    self.assertEqual(args[9], op._tables[d].data_ptr())
                return graph, q, s

            cold, q0, s0 = capture(direct, 2)
            self.assertNotIn(d, op._tables)
            call()
            ptr = op._gate_values(d).data_ptr()
            self.assertIs(op._gate_values(torch.device("cuda")), op._tables[d])
            self.assertEqual(list(op._tables), [d])
            warm, q, s = capture(lookup, 4)
            rows = torch.arange(37, device=d)
            for j in range(30):
                x.view(torch.int16).random_(-32768, 32768)
                counts.random_(0, 38)
                if j < 6:
                    counts.fill_((0, 1, 15, 16, 17, 37)[j])
                cold.replay()
                warm.replay()
                live = rows < counts[:, None]
                valid = rows < (counts[:, None] + 15) // 16 * 16
                self.assertTrue(torch.equal(q[live], q0[live]))
                self.assertTrue(torch.equal(s[valid].view(torch.int32), s0[valid].view(torch.int32)))
                self.assertTrue((s[valid & ~live] == 1).all().item())
                self.assertEqual(op._gate_values(d).data_ptr(), ptr)


if __name__ == "__main__":
    unittest.main()
