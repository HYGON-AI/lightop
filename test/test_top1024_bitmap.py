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
        for width in (1056, 12288, 32772, 51200, 65532, 65536, 131136, 262208, 524352):
            with self.subTest(width=width):
                self.check_width(device, width)
        self.check_request_offsets(device)
        self.check_rounding_at_cutoff(device, 131136, 1024)
        # 1M input + 4096 generated tokens + a six-token verification chain.
        # Only the final query can see the challenger on the last partial page.
        columns = ((1 << 20) + 4096 + 6) // 2
        self.check_rounding_at_cutoff(device, columns, columns - 1)

    def check_rounding_at_cutoff(self, device, columns, challenger):
        # The last two candidates contribute [1, 0, 0, 0] and [1, e, 0, e].
        # At e=2**-24 the adjacent-head sum rounds to 1, so ID 1023 wins.
        fp8 = torch.float8_e4m3fn
        rows, steps = 24, 6
        pages = (columns + 31) // 32
        q = torch.zeros(rows, 64, 128, device=device)
        q[:, :4, :4] = torch.eye(4, device=device)
        q = q.to(fp8)
        w = torch.zeros(rows, 64, device=device)
        w[:, 0] = 1
        remaining = torch.arange(steps - 1, -1, -1, dtype=torch.int32, device=device)
        lengths = (columns - (remaining + 1) // 2).repeat(rows // steps)
        # Reuse a zero page for the gap between the first and last candidates.
        table = torch.full((rows // steps, pages), 33, device=device, dtype=torch.int32)
        table[:, :32] = torch.arange(32, device=device, dtype=torch.int32)
        table[:, challenger // 32] = 32
        keys = torch.zeros(34 * 32, 128, device=device)
        keys[:1023, 0] = 2
        slot = 1024 + challenger % 32
        keys[1023, 0] = keys[slot, 0] = 1
        keys[slot, 1] = keys[slot, 3] = 1
        flat = torch.empty(34, 4224, dtype=torch.uint8, device=device)
        flat[:, :4096].copy_(keys.to(fp8).view(torch.uint8).view(34, 4096))
        flat[:, 4096:].view(torch.float32).fill_(1)
        cache = flat.view(34, 32, 1, 132)
        expected = torch.arange(1024, device=device, dtype=torch.int32).repeat(rows, 1)
        for e in (0, 2**-24, 2**-23):
            w[:, 1] = w[:, 3] = e
            if e == 2**-23:
                expected[:, -1] = torch.where(lengths > challenger, challenger, 1023)
            actual = csa_top1024(q, cache, w, lengths, table, pages * 32)
            self.assertIsNotNone(actual)
            self.assertTrue(torch.equal(actual, expected), (columns, e))

    def check_request_offsets(self, device):
        # Two four-token chains read disjoint pages with inverted rankings.
        width = 65536
        pages = width // 32
        fp8 = torch.float8_e4m3fn
        query = torch.ones(8, 64, 128, device=device).to(fp8)
        weights = torch.ones(8, 64, device=device)
        counts = torch.full((8,), width, device=device, dtype=torch.int32)
        table = torch.arange(2 * pages, device=device, dtype=torch.int32).view(2, -1)
        cache = torch.empty(2 * pages, 32, 1, 132, dtype=torch.uint8, device=device)
        flat = cache.view(2 * pages, -1)
        flat[:, :4096].view(fp8).fill_(1)
        scales = flat[:, 4096:].view(torch.float32)
        scales.fill_(1)
        scales[-32:].fill_(2)
        actual = csa_top1024(query, cache, weights, counts, table, width)
        with self.assertRaises(ValueError):
            alias = cache.view(torch.int32).flatten()[: actual.numel()].view_as(actual)
            csa_top1024(query, cache, weights, counts, table, width, out=alias)
        with self.assertRaises(ValueError):
            csa_top1024(query, cache, weights, counts, table, width, out=actual.t())
        first = torch.arange(1024, device=device, dtype=torch.int32)
        self.assertTrue(torch.equal(actual[:4], first.expand(4, -1)))
        self.assertTrue(torch.equal(actual[4:], (first + width - 1024).expand(4, -1)))

    def check_width(self, device, width):
        # Use rows with different live lengths, including partial last pages.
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
        if width < 65536:
            return

        # Both halves overflow a 16-bit sum. The final 1023 highest scores
        # must be emitted after the first tied winner, even across windows.
        graph = torch.cuda.CUDAGraph()
        dest = torch.empty_like(actual)
        with torch.cuda.graph(graph):
            replayed = csa_top1024(query, cache, weights, counts, table, width, out=dest)
        self.assertIs(replayed, dest)
        for n in (width, 65535, 32769, 1025, width - 17):
            scales.fill_(1)
            scales[n - 1023:n] = 2
            scales[n:] = 4  # poison padding and the inactive graph suffix
            flat[:, 4096:].view(torch.float32).copy_(scales.view(pages, 32))
            counts.fill_(n)
            graph.replay()
            ref = torch.cat((torch.zeros(1, dtype=torch.int32),
                             torch.arange(n - 1023, n, dtype=torch.int32)))
            self.assertTrue(torch.equal(replayed.cpu(), ref.expand(6, -1)))


def benchmark():
    """Time graph replays of both kernels after running the correctness tests."""
    import statistics

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(f"{props.name}, {props.multi_processor_count} CU, FP8 E4M3FN, 24 rows")
    torch.manual_seed(1423)
    rows, steps = 24, 6
    fp8 = torch.float8_e4m3fn
    for n, width in ((131072, 131136), (262144, 262208), (524288, 526368)):
        pages = (width + 31) // 32
        total = rows // steps * pages
        q = torch.randn(rows, 64, 128, device=device).to(fp8)
        w = torch.randn(rows, 64, device=device) * 0.01
        flat = torch.empty(total, 4224, device=device, dtype=torch.uint8)
        for chunk in flat.split(4096):
            keys = torch.randn(len(chunk), 4096, device=device).to(fp8)
            chunk[:, :4096].copy_(keys.view(torch.uint8))
        flat[:, 4096:].view(torch.float32).uniform_(0.4, 1.6)
        cache = flat.view(total, 32, 1, 132)
        table = torch.randperm(total, device=device, dtype=torch.int32).view(-1, pages)
        lens = [n - (i % steps + 1) // 2 for i in range(rows)]
        counts = torch.tensor(lens, dtype=torch.int32, device=device)
        args = (q, cache, w, counts, table, width)
        expected = csa_top1024(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = csa_top1024(*args)
        for _ in range(10):
            graph.replay()
        if expected is None or not torch.equal(expected, out):
            raise AssertionError("eager and graph outputs differ")
        events = [torch.cuda.Event(enable_timing=True) for _ in range(101)]
        events[0].record()
        for event in events[1:]:
            graph.replay()
            event.record()
        events[-1].synchronize()
        times = [a.elapsed_time(b) * 1000 for a, b in zip(events, events[1:])]
        mean = statistics.mean(times)
        # Logical KV traffic counts each key once per pair, including its scale.
        kv = 132 * sum(max(lens[i:i + 2]) for i in range(0, rows, 2))
        print(f"{n=} {width=} mean {mean:.2f} us p50 {statistics.median(times):.2f} us "
              f"p90 {sorted(times)[89]:.2f} us logical KV {kv / mean / 1000:.1f} GB/s")


if __name__ == "__main__":
    import sys

    if "--bench" in sys.argv:
        sys.argv.remove("--bench")
        result = unittest.main(exit=False).result
        if not result.wasSuccessful() or result.skipped:
            raise SystemExit(1)
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            benchmark()
    else:
        unittest.main()
