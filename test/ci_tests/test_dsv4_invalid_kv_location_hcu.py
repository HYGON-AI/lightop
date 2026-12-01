# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for invalid KV locations entering the dequantization path.

Historically ``dequantize_selected_wave_kernel`` and
``dequantize_k_cache_paged_hcu_kernel`` validated ``logical_row`` but never
``token_ids[logical_row]``.  An unmapped page produced ``-page_size + offset``
(via ``map[page] * page_size + offset`` with ``map[page] == -1``), which formed a
pointer one page step *before* the cache base: a GPUVM fault when that address
was unmapped, silently wrong KV values when a neighbour allocation was mapped.

These tests pin the fixed contract: any out-of-range location, including the
incident value ``-page_size + offset``, yields an all-zero row and never forms a
load address.
"""
import unittest

import torch

from lightop.kvcache.topk_workspace import _get_workspace_native

TOKEN_BYTES = 576
NOPE_DIM = 448
ROPE_DIM = 64
# The HCU entry accepts any page_size <= cache.size(-1)/584; 512 is included
# because the incident address (-147456 = -256 * 576) implies page_size > 256.
SUPPORTED_PAGE_SIZES = (2, 64, 256, 512)


@unittest.skipUnless(torch.cuda.is_available(), "GPU required")
class InvalidKvLocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        if not arch.startswith(("gfx936", "gfx938")):
            raise unittest.SkipTest("gfx936/gfx938 only")
        cls.native = _get_workspace_native()
        for symbol in ("dequantize_k_cache_paged_hcu_selected",
                       "dequantize_k_cache_paged_hcu_counted"):
            if not hasattr(cls.native, symbol):
                raise unittest.SkipTest(f"rebuild LightOp with {symbol}")

    @staticmethod
    def make_cache(page_size, num_pages=4):
        """Deterministic V4-packed cache: every NoPE byte 0x38, scale 2^0."""
        stride = page_size * 584
        cache = torch.zeros((num_pages, stride), dtype=torch.uint8, device="cuda")
        data = cache[:, : page_size * TOKEN_BYTES].view(num_pages, page_size, TOKEN_BYTES)
        data[..., :NOPE_DIM] = 0x38
        data[..., NOPE_DIM:] = 0
        scales = cache[:, page_size * TOKEN_BYTES:
                          page_size * TOKEN_BYTES + page_size * 8].view(
            num_pages, page_size, 8)
        scales[..., : NOPE_DIM // 64] = 127
        return cache, num_pages * page_size

    @staticmethod
    def expected_nonzero(row):
        """448 finite NoPE values per row; the RoPE tail is +0.0."""
        return int(torch.count_nonzero(row)) == NOPE_DIM

    def test_invalid_locations_produce_zero_rows(self):
        for page_size in SUPPORTED_PAGE_SIZES:
            cache, num_locations = self.make_cache(page_size)
            # map[page] == -1 makes remap emit -page_size + offset; keep the
            # offset inside the page so the value stays negative for page_size=2.
            incident = -page_size + (4 % page_size)
            bad = [-1, -page_size, incident, -(1 << 31),
                   num_locations, num_locations + page_size - 1]
            legal = [0, 1, page_size - 1]
            locs = torch.tensor(legal + bad, dtype=torch.int32, device="cuda")
            rows = locs.numel()
            selected = torch.arange(rows, dtype=torch.int32, device="cuda")
            count = torch.tensor([rows], dtype=torch.int32, device="cuda")
            for fnuz in (False, True):
                with self.subTest(page_size=page_size, fnuz=fnuz):
                    out = torch.full((rows, 1, 512), 7.0,
                                     dtype=torch.bfloat16, device="cuda")
                    self.native.dequantize_k_cache_paged_hcu_selected(
                        cache, locs, selected, count, out, page_size, fnuz)
                    torch.cuda.synchronize()
                    self.assertEqual(int(torch.count_nonzero(out[len(legal):])), 0,
                                     "invalid locations must produce zero rows")
                    for row in range(len(legal)):
                        self.assertTrue(self.expected_nonzero(out[row]),
                                        f"legal loc {legal[row]} changed")

                    counted = torch.full((rows, 1, 512), 7.0,
                                         dtype=torch.bfloat16, device="cuda")
                    self.native.dequantize_k_cache_paged_hcu_counted(
                        cache, locs, counted, page_size, fnuz, count)
                    torch.cuda.synchronize()
                    self.assertEqual(int(torch.count_nonzero(counted[len(legal):])), 0,
                                     "counted entry must reject the same locations")
                    self.assertTrue(torch.equal(out, counted),
                                    "selected and counted entries must agree")

    def test_selected_indirection_is_guarded(self):
        # count < num_tokens selects the indirection path; the selected rows
        # themselves point at invalid locations and must still be zeroed.
        for page_size in SUPPORTED_PAGE_SIZES:
            cache, num_locations = self.make_cache(page_size)
            incident = -page_size + (4 % page_size)
            locs = torch.tensor([0, -1, incident, -(1 << 31),
                                 num_locations + page_size - 1],
                                dtype=torch.int32, device="cuda")
            rows = locs.numel()
            # The API requires a full-capacity table; only the first `count`
            # entries are read, so the prefix points at invalid locations.
            selected = torch.tensor([1, 2, 0, 0, 0], dtype=torch.int32,
                                    device="cuda")
            count = torch.tensor([2], dtype=torch.int32, device="cuda")
            out = torch.full((rows, 1, 512), 7.0, dtype=torch.bfloat16, device="cuda")
            self.native.dequantize_k_cache_paged_hcu_selected(
                cache, locs, selected, count, out, page_size, False)
            torch.cuda.synchronize()
            self.assertEqual(int(torch.count_nonzero(out[selected[:2].long()])), 0,
                             "indirected invalid rows must be zero")
            # Row 0 is legal but not selected: it keeps its fill untouched.
            self.assertEqual(float(out[0, 0, 0]), 7.0)
            self.assertEqual(int(torch.count_nonzero(out[0])), 512)


if __name__ == "__main__":
    unittest.main()
