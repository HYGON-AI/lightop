# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Selected-row dequantization against the existing floating-point kernel."""
from lightop.kvcache import dsv4_dequantize_k_cache_paged_out
import pytest
from lightop.kvcache.dequantize_k_cache_paged import (
    dsv4_commit_cp_kv_out,
    dsv4_dequantize_k_cache_paged_out,
    dsv4_pack_cp_kv_out,
    dsv4_store_masked_fp8_rows,
)
import unittest

import torch

from lightop.kvcache.topk_workspace import (
    _get_workspace_native,
    dsv4_dequantize_sparse_topk_out,
)


def make_cache(page_size, exhaustive=False, padding=0):
    physical = 256 if exhaustive else ((37 + page_size - 1) // page_size) * page_size
    pages = physical // page_size
    stride = page_size * 584 + padding
    cache = torch.zeros((pages, 1, stride), dtype=torch.uint8, device="cuda")
    data = cache[:, 0, :page_size * 576].view(pages, page_size, 576)
    scale = cache[:, 0, page_size * 576:page_size * 584].view(pages, page_size, 8)
    raw = torch.arange(448, device="cuda", dtype=torch.int32)[None].expand(physical, -1)
    raw = (raw & 255) if exhaustive else raw % 127
    data[:, :, :448] = raw.byte().reshape(pages, page_size, 448)
    values = torch.arange(physical, device="cuda", dtype=torch.int32) if exhaustive else torch.full((physical,), 128, device="cuda", dtype=torch.int32)
    scale[:, :, :7] = values.byte().view(pages, page_size, 1)
    if exhaustive:
        rope = ((torch.arange(physical * 64, device="cuda", dtype=torch.int32) * 7919) & 65535).short().view(torch.bfloat16)
    else:
        rope = (torch.arange(physical * 64, device="cuda", dtype=torch.float32).remainder(127) / 31).bfloat16()
    data[:, :, 448:] = rope.view(torch.uint8).reshape(pages, page_size, 128)
    return cache, physical


@unittest.skipUnless(torch.cuda.is_available(), "GPU required")
class SelectedDequantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not getattr(torch.cuda.get_device_properties(0),'gcnArchName','').startswith(("gfx936","gfx938")):
            raise unittest.SkipTest("gfx936/gfx938 only")
        cls.native = _get_workspace_native()

    def assert_bits(self, actual, expected):
        a, e = actual.contiguous().view(torch.int16).cpu(), expected.contiguous().view(torch.int16).cpu()
        if not torch.equal(a, e):
            bad = torch.nonzero(a != e)
            examples = [(index.tolist(), int(a[tuple(index)]), int(e[tuple(index)])) for index in bad[:16]]
            self.fail("BF16 bit mismatches: %d; examples=%s" % (bad.shape[0], examples))

    def reference(self, cache, ids, page_size, fnuz):
        out = torch.empty((ids.numel(), 1, 512), dtype=torch.bfloat16, device="cuda")
        count = torch.tensor([ids.numel()], dtype=torch.int32, device="cuda")
        self.native.dequantize_k_cache_paged_hcu_counted(cache, ids, out, page_size, fnuz, count)
        return out

    def test_dequant_with_compact_indices(self):
        from lightop.kvcache.dequantize_k_cache_paged import (
            dsv4_dequantize_k_cache_paged_indices_out,
            dsv4_dequantize_k_cache_paged_out,
        )

        for page_size in (2, 64, 256):
            cache, physical = make_cache(page_size, exhaustive=True, padding=16)
            cache = cache[:, 0]
            for dtype in (torch.int32, torch.int64):
                ids = torch.tensor([0, -1, physical - 1, physical, 5, 0],
                                   dtype=dtype, device="cuda")
                output = torch.empty((len(ids), 1, 512), dtype=torch.bfloat16, device="cuda")
                reference = torch.empty_like(output)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    compact = dsv4_dequantize_k_cache_paged_indices_out(
                        cache, ids, output, page_size
                    )
                for _ in range(3):
                    ids.copy_(ids.roll(1))
                    graph.replay()
                    dsv4_dequantize_k_cache_paged_out(cache, ids, reference, page_size)
                    expected = torch.arange(len(ids), dtype=torch.int32, device="cuda")
                    expected.masked_fill_((ids < 0) | (ids >= physical), -1)
                    self.assert_bits(output, reference)
                    self.assertTrue(torch.equal(compact, expected))

    def test_exhaustive_fp8_scale_bits(self):
        cache, physical = make_cache(64, exhaustive=True)
        ids = torch.arange(physical, dtype=torch.int32, device="cuda")
        selected = ids.flip(0).contiguous()
        count = torch.tensor([physical], dtype=torch.int32, device="cuda")
        for fnuz in [False, True]:
            with self.subTest(fnuz=fnuz):
                expected = self.reference(cache, ids, 64, fnuz)
                actual = torch.empty_like(expected)
                self.native.dequantize_k_cache_paged_hcu_selected(cache, ids, selected, count, actual, 64, fnuz)
                torch.cuda.synchronize()
                self.assert_bits(actual, expected)

    def test_all_fp8_byte_pairs(self):
        # Packed arithmetic must not carry from the low BF16 into the high
        # BF16. Exercise every pair, including mixed zeros, signs and NaNs.
        n, page_size = 65536, 64
        pages = n // page_size
        cache = torch.zeros((pages, 1, page_size * 584), dtype=torch.uint8, device="cuda")
        data = cache[:, 0, :page_size * 576].view(pages, page_size, 576)
        scales = cache[:, 0, page_size * 576:].view(pages, page_size, 8)
        pairs = torch.arange(n, dtype=torch.int32, device="cuda").view(pages, page_size, 1)
        data[:, :, :448:2] = (pairs & 255).byte()
        data[:, :, 1:448:2] = (pairs >> 8).byte()
        ids = torch.arange(n, dtype=torch.int32, device="cuda")
        count = torch.tensor([n], dtype=torch.int32, device="cuda")
        actual = torch.empty((n, 1, 512), dtype=torch.bfloat16, device="cuda")
        for scale in [0, 11, 127, 128, 246, 255]:
            scales.fill_(scale)
            for fnuz in [False, True]:
                with self.subTest(scale=scale, fnuz=fnuz):
                    expected = self.reference(cache, ids, page_size, fnuz)
                    self.native.dequantize_k_cache_paged_hcu_selected(cache, ids, ids, count, actual, page_size, fnuz)
                    torch.cuda.synchronize()
                    self.assert_bits(actual, expected)
                    del expected

    def inputs(self, n, page_size, dtype, padding=0):
        cache, physical = make_cache(page_size, padding=padding)
        ids = torch.arange(n, device="cuda").remainder(min(physical, 37)).to(dtype)
        generator = torch.Generator(device="cuda").manual_seed(8401 + n)
        indices = torch.randint(-1, n, (65, 48), generator=generator, dtype=torch.int32, device="cuda")
        indices[:, 32:] = n + torch.arange(16, device="cuda", dtype=torch.int32)
        lengths = torch.randint(0, 49, (65,), generator=generator, dtype=torch.int32, device="cuda")
        return cache, ids, indices, lengths

    def check_selected(self, ids, indices, lengths, output, count, expected):
        i, l = indices.cpu(), lengths.cpu()
        valid = (torch.arange(i.shape[1])[None] < l[:, None]) & (i >= 0) & (i < ids.numel())
        union = torch.unique(i[valid].long()).cuda()
        self.assertEqual(int(count.cpu()[0]), union.numel())
        self.assertEqual(count.untyped_storage().nbytes(), 4)
        selected = torch.zeros(ids.numel(), dtype=torch.bool, device="cuda")
        selected[union] = True
        self.assert_bits(output[selected], expected[selected])
        self.assert_bits(output[~selected], torch.full_like(output[~selected], -3.5))
        return valid.cuda()

    def test_logical_aliases_strides_and_attention_reads(self):
        for page_size in [1, 3, 8, 64]:
            for dtype in [torch.int32, torch.int64]:
                for fnuz in [False, True]:
                    with self.subTest(page_size=page_size,dtype=dtype,fnuz=fnuz):
                        cache,ids,indices,lengths = self.inputs(1025,page_size,dtype,padding=4)
                        before = indices.clone()
                        expected = self.reference(cache,ids,page_size,fnuz)
                        backing = torch.full((1025,1,513),17.0,dtype=torch.bfloat16,device="cuda")
                        output = backing[:,:,:512];output.fill_(-3.5)
                        count = dsv4_dequantize_sparse_topk_out(
                            cache, ids, indices, lengths, output, 32, page_size,
                            fp8_fnuz=fnuz,
                        )
                        torch.cuda.synchronize()
                        valid = self.check_selected(ids,indices,lengths,output,count,expected)
                        self.assert_bits(backing[:,:,512:],torch.full_like(backing[:,:,512:],17.0))
                        torch.testing.assert_close(indices,before,rtol=0,atol=0)
                        packed,remapped,u = self.native.dsv4_pack_sparse_topk_workspace(ids,indices,lengths,32,ids.numel(),16)
                        compact = torch.empty_like(expected)
                        self.native.dequantize_k_cache_paged_hcu_counted(cache,packed,compact,page_size,fnuz,u)
                        # Compare the actual compressed KV values seen by every
                        # valid Attention reference, preserving duplicates.
                        self.assert_bits(output[indices[valid].long()],compact[remapped[valid].long()])

    def test_nondefault_stream_graph_refresh_and_empty_union(self):
        cache,ids,indices,lengths = self.inputs(257,8,torch.int64)
        original = [indices.clone(),lengths.clone(),ids.clone()]
        expected = self.reference(cache,ids,8,False)
        output = torch.full_like(expected,-3.5)
        stream = torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            count = dsv4_dequantize_sparse_topk_out(
                cache, ids, indices, lengths, output, 32, 8, fp8_fnuz=False,
            )
        pointers = (output.data_ptr(),count.data_ptr())
        for state in ['A','empty','B','A']:
            output.fill_(-3.5)
            if state=='empty':lengths.zero_()
            else:
                indices.copy_(original[0]);lengths.copy_(original[1]);ids.copy_(original[2])
                if state=='B':
                    indices[:,:32].remainder_(17)
                    ids.copy_((original[2]+1).remainder(37))
            expected = self.reference(cache,ids,8,False)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):graph.replay()
            stream.synchronize()
            self.check_selected(ids,indices,lengths,output,count,expected)
            self.assertEqual(pointers,(output.data_ptr(),count.data_ptr()))

    def test_rejects_compact_capacity(self):
        cache,ids,indices,lengths = self.inputs(1025,8,torch.int32)
        out = torch.empty((1025,1,512),dtype=torch.bfloat16,device="cuda")
        with self.assertRaisesRegex(RuntimeError,"full-capacity"):
            self.native.dsv4_dequantize_sparse_topk_out(cache,ids,indices[:1],lengths[:1],out,32,8,False)

    def test_local_union_dispatch_boundaries_and_partial_query_groups(self):
        # Cross both capacity cutoffs and the query-count threshold. A final
        # partial CTA must preserve the same logical union and untouched rows.
        for q, n in [(1023, 65535), (1024, 65536), (1025, 65537),
                     (1031, 114688), (1033, 114689), (4097, 33)]:
            with self.subTest(q=q, n=n):
                cache, physical = make_cache(64, padding=4)
                ids = torch.arange(n, device="cuda", dtype=torch.int64).remainder(37)
                generator = torch.Generator(device="cuda").manual_seed(4013 + n + q)
                backing = torch.empty((q, 643), device="cuda", dtype=torch.int32)
                indices = backing[:, :640]
                indices.copy_(torch.randint(-2, n, (q, 640), generator=generator,
                                            device="cuda", dtype=torch.int32))
                indices[:, 512:] = n + torch.arange(128, device="cuda", dtype=torch.int32)
                lengths = torch.randint(0, 641, (q,), generator=generator,
                                        device="cuda", dtype=torch.int32)
                for fnuz in [False, True]:
                    expected = self.reference(cache, ids, 64, fnuz)
                    output = torch.full_like(expected, -3.5)
                    count = dsv4_dequantize_sparse_topk_out(
                        cache, ids, indices, lengths, output, 512, 64, fp8_fnuz=fnuz,
                    )
                    torch.cuda.synchronize()
                    self.check_selected(ids, indices, lengths, output, count, expected)


@pytest.mark.parametrize("ranks,rows,start", [(1, 2, 255), (2, 256, 137), (8, 512, 0)])
def test_packed_cp_window(ranks, rows, start):
    device = torch.device("cuda")
    x = torch.randn((ranks, rows, 528), dtype=torch.bfloat16, device=device)[:, :, 8:520]
    x[:, ::11, :4] = torch.tensor([0.0, -0.0, 0.5, -1.0], device=device, dtype=x.dtype)
    x[:, ::13, 448:] = float("nan")
    n = ranks * rows
    wire = torch.empty((ranks, rows * 584), dtype=torch.uint8, device=device)
    for rank in range(ranks):
        dsv4_pack_cp_kv_out(x[rank], wire[rank])
    slots = torch.arange(start, start + n, dtype=torch.int32, device=device)
    reference = torch.full(((start+n+255)//256 + 1, 149760), 167, dtype=torch.uint8, device=device)
    actual = reference.clone()
    out = torch.empty((n, 512), dtype=x.dtype, device=device)
    expected = torch.empty_like(out)
    ordered = x.transpose(0, 1).reshape(n, 512).contiguous()
    dsv4_store_masked_fp8_rows(ordered, reference, slots, torch.ones_like(slots, dtype=torch.bool))
    dsv4_dequantize_k_cache_paged_out(reference, slots, expected[:, None], 256)
    dsv4_commit_cp_kv_out(wire, actual, start, out)
    assert torch.equal(expected.view(torch.int16), out.view(torch.int16))
    assert torch.equal(reference, actual)


@pytest.mark.parametrize("ring_rows,scratch_rows,page_size,strided", [
    (0, 0, 2, False), (0, 13, 64, True), (1, 0, 256, False),
    (13, 127, 256, True), (256, 4223, 256, True), (256, 32895, 256, False),
])
def test_window_read(ring_rows, scratch_rows, page_size, strided):
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    rows = ring_rows + scratch_rows
    width = page_size * 584 + (1 if strided else 32)
    pages = max(5, (rows + 511) // page_size + 1)
    raw = torch.randint(0, 256, (pages * width + 1,), dtype=torch.uint8, device="cuda")
    cache = raw[int(strided):int(strided) + pages * width].view(pages, width)
    ring = torch.arange(ring_rows, dtype=torch.int32, device="cuda")
    if ring_rows >= 4:
        ring[:4] = torch.tensor([-88, 5, 5, pages * page_size], device=ring.device)
    old = torch.full((rows, 1, 528), 12, dtype=torch.bfloat16, device="cuda")
    new = old.clone()
    offset = int(strided)
    args = (3, -2) if strided else (17, 253)
    ids = torch.cat((ring + args[0], torch.arange(args[1], args[1] + scratch_rows,
                                                  device="cuda", dtype=torch.int32)))
    dsv4_dequantize_k_cache_paged_out(cache, ids, old[:, :, offset:offset + 512], page_size)
    dsv4_dequantize_k_cache_paged_out(cache, ring, new[:, :, offset:offset + 512],
                                     page_size, window_offsets=args)
    assert torch.equal(old.view(torch.int16), new.view(torch.int16))


@pytest.mark.parametrize("invalid", ["ring_dtype", "output_short", "counted"])
def test_window_rejects_invalid_input(invalid):
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    cache = torch.zeros((1, 149760), device="cuda", dtype=torch.uint8)
    ring = torch.arange(3, device="cuda", dtype=torch.int32)
    out = torch.empty((4, 1, 512), device="cuda", dtype=torch.bfloat16)
    kwargs = {"window_offsets": (0, 0)}
    if invalid == "ring_dtype":
        ring = ring.long()
    elif invalid == "output_short":
        out = out[:2]
    else:
        kwargs["valid_count"] = ring[:1]
    with pytest.raises((RuntimeError, ValueError)):
        dsv4_dequantize_k_cache_paged_out(cache, ring, out, 256, **kwargs)

if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
class DecodePhysicalIdsTest(unittest.TestCase):
    def test_invalid_and_strided(self):
        from lightop.attention.sparse import physical_ids

        for dtype in (torch.int32, torch.int64):
            indices = torch.tensor([[-2, -1, 0, 7], [8, 9, 2, 1]], dtype=dtype, device="cuda")
            for value in (indices, indices.T, indices[:, :0]):
                expected = torch.where((value >= 0) & (value < 8), value, -1).int()
                self.assertTrue(torch.equal(physical_ids(value, 8), expected))


class SelectedAttentionRowsTest(unittest.TestCase):
    def test_address_metadata_and_dequant(self):
        from lightop.kvcache import dequantize_selected_attention_rows
        from lightop.kvcache.dequantize_k_cache_paged import dsv4_dequantize_k_cache_paged_indices_out

        cache, _ = make_cache(256, exhaustive=True, padding=3)
        cache = cache[:, 0]
        def vector(data, dtype):
            return torch.tensor(data, device=cache.device, dtype=dtype)
        positions = vector([10, 3, 256, 0], torch.int64)
        requests = vector([0, 1, 0, 0], torch.int32)
        prefixes = vector([11, 2, 999, 1], torch.int32)
        valid = vector([True, True, True, False], torch.bool)
        floors = vector([9, 0, 999, 0], torch.int32)
        selection = vector([[1, 0], [2, -1], [0, 0], [0, 0]], torch.int64)
        table = vector([[5, -1, 7, 500, 2], [6, 10, 0, 8, 13]], torch.int64)
        kw = dict(ratio=2, window=3, ring=7, swa_offset=1, main_offset=20,
                  scratch_offset=52, direct_ring=False, alignment=4)
        # Row 0 crosses floor 9. Row 1 reads history plus two scratch rows.
        # A partial trailing block in the table is excluded. Row 2 repeats block 0.
        physical = vector([
            [-1, 3, 4, 27, 520, 25, -1, -1],
            [9, 52, 53, -1, -1, -1, -1, -1],
            [-1, -1, -1, 25, -1, 25, -1, -1],
            [-1] * 8,
        ], torch.int32)
        kv, compact = dequantize_selected_attention_rows(
            cache, positions, requests, prefixes, valid, floors, selection, table, **kw,
        )
        ref = torch.empty_like(kv)
        ref_compact = dsv4_dequantize_k_cache_paged_indices_out(cache, physical.flatten(), ref, 256)
        self.assertTrue(torch.equal(compact, ref_compact.view(4, 1, 8)))
        self.assertTrue(torch.equal(kv.view(torch.int16), ref.view(torch.int16)))
