# SPDX-License-Identifier: Apache-2.0
"""Direct INT8 Indexer: independent RoPE/quantization and integer-dot references.

The INT8 path deliberately omits FP4 fake quantization. The cache is physical
page-planar [INT8 payload | FP32 scales], even for eight-token candidate tables.

Run: python -m pytest -q test/ci_tests/test_dsv41_direct_int8_indexer.py
The public attention API preserves positional defaults; candidate-table
addressing and physical cache page size are separate contracts.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip,
                              reason="requires HIP")


def score_paged_int8(q, cache, weights, lengths, table, width,
                     table_block_size=64, candidate_blocks=None, clean_logits=True):
    from lightop.attention import sparse_paged_mqa_logits
    return sparse_paged_mqa_logits(
        q, cache, weights, lengths, table, width,
        is_prefill=candidate_blocks is not None,
        table_block_size=table_block_size, candidate_blocks=candidate_blocks,
        clean_logits=clean_logits,
    )


def reference_prep(q, freqs, positions, ratio=1):
    values = q.cpu().float()
    f = freqs.cpu()[positions.cpu().long() & ~(ratio - 1)]
    re, im = values[..., 64::2].clone(), values[..., 65::2].clone()
    cosine, sine = f.real[:, None], f.imag[:, None]
    values[..., 64::2] = (re*cosine - im*sine).bfloat16().float()
    # The kernel follows the existing native HIP RoPE imaginary FMA.
    imaginary = (im.double()*cosine.double() + (re*sine).double()).float()
    values[..., 65::2] = imaginary.bfloat16().float()
    scales = values.abs().amax(-1).clamp_min(1e-6) / 127
    payload = (values / scales[..., None]).round().clamp(-127,127).to(torch.int8)
    return payload.cuda(), scales.cuda()


def operands(rows, heads):
    torch.manual_seed(1703 + rows + heads)
    q = torch.randn(rows, heads, 128, device="cuda", dtype=torch.bfloat16)
    phase = torch.randn(max(129,rows*2), 32, device="cuda")
    freqs = torch.polar(torch.ones_like(phase), phase)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64)*2 + 1
    raw = torch.randn(rows, heads, device="cuda", dtype=torch.bfloat16)
    return q, freqs, positions, raw


@pytest.mark.parametrize("rows,heads", [(0,32),(1,1),(7,16),(17,32),(65,64)])
def test_query_quantization(rows, heads):
    from lightop.attention import dsv41_indexer_rope_int8
    q,f,p,w=operands(rows,heads)
    if rows:q[0].zero_()
    payload,scales,weights=dsv41_indexer_rope_int8(q,f,p,w,.173)
    ref,scale=reference_prep(q,f,p)
    torch.testing.assert_close(payload,ref,rtol=0,atol=0)
    torch.testing.assert_close(scales,scale,rtol=1e-7,atol=0)
    torch.testing.assert_close(weights,(w*.173).float()*scale,rtol=1e-7,atol=0)


@pytest.mark.parametrize("ratio",[1,2])
def test_key_store_reserved_slots_and_gather(ratio):
    from lightop.attention import dsv41_indexer_rope_int8,dsv41_gather_index_k_int8
    q,f,p,_=operands(67,1)
    loc=torch.arange(67,device="cuda",dtype=torch.int64)+61
    loc[0]=0;loc[1]=-1
    cache=torch.zeros(3,64*132,device="cuda",dtype=torch.uint8)
    dsv41_indexer_rope_int8(q,f,p,cache=cache,locations=loc,ratio=ratio)
    payload,scales=dsv41_gather_index_k_int8(cache,loc)
    ref,scale=reference_prep(q,f,p,ratio)
    torch.testing.assert_close(payload[2:],ref[2:,0],rtol=0,atol=0)
    torch.testing.assert_close(scales[2:],scale[2:,0],rtol=1e-7,atol=0)
    assert not payload[:2].any() and not scales[:2].any()


def test_fused_key_norm_before_rope_quantization():
    from lightop.attention import dsv41_indexer_rope_int8
    q,f,p,_=operands(65,1)
    weight=torch.randn(128,device="cuda",dtype=torch.bfloat16)
    normalized=(q.float()*torch.rsqrt(q.float().square().mean(-1,keepdim=True)+1e-6)*weight.float()).bfloat16()
    expected,scales=reference_prep(normalized,f,p,2)
    actual,got_scales,_=dsv41_indexer_rope_int8(q,f,p,ratio=2,norm_weight=weight)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    torch.testing.assert_close(got_scales,scales,rtol=1e-7,atol=0)


@pytest.mark.parametrize("context", [32768, 65536, 131072, 262144, 524288, 1048576])
@pytest.mark.parametrize("rows", [1, 16, 96])
def test_long_context_auxiliary_quantization_store_and_gather(context, rows):
    """High RoPE positions and cache addresses must preserve payloads and scales.

    Cover bounded Prefill rows and Decode Verify rows. Comparing the complete
    sentinel cache catches writes to padding or payload/scale regions belonging
    to other tokens; gather also checks both supported slot index dtypes.
    """
    from lightop.attention import dsv41_indexer_rope_int8, dsv41_gather_index_k_int8

    q, _, _, raw_weights = operands(rows, 32)
    frequencies = torch.ones(context, 32, device="cuda", dtype=torch.complex64)
    positions = torch.arange(context - rows, context, device="cuda", dtype=torch.int64)
    # Keep the independent reference small; the native input retains high indices.
    phase = torch.randn(rows + 1, 32, device="cuda")
    tail = torch.polar(torch.ones_like(phase), phase)
    first = max(0, context - rows - 1)
    frequencies[first:context] = tail[-(context - first):]
    compact_positions = torch.arange(rows, device="cuda", dtype=torch.int64)
    selected = frequencies[positions]
    expected_q, expected_q_scale = reference_prep(q, selected, compact_positions)
    actual_q, actual_q_scale, weights = dsv41_indexer_rope_int8(
        q, frequencies, positions, raw_weights, .173)
    torch.testing.assert_close(actual_q, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(actual_q_scale, expected_q_scale, rtol=1e-7, atol=0)
    torch.testing.assert_close(weights, (raw_weights * .173).float() * expected_q_scale,
                               rtol=1e-7, atol=0)

    key = q[:, :1].contiguous()
    pages = (context + 127) // 64
    capacity = pages * 64
    locations = torch.arange(context - rows + 64, context + 64,
                             device="cuda", dtype=torch.int64)
    if rows > 1:
        locations[:3] = torch.tensor([0, -1, capacity], device="cuda")
    for ratio, dtype in [(1, torch.int32), (2, torch.int64)]:
        slots = locations.to(dtype)
        cache = torch.full((pages, 64 * 132), 37, device="cuda", dtype=torch.uint8)
        expected_cache = cache.clone()
        selected = frequencies[positions & ~(ratio - 1)]
        ref_payload, ref_scale = reference_prep(key, selected, compact_positions)
        valid = (locations > 0) & (locations < capacity)
        valid_slots = locations[valid]
        page, offset = valid_slots // 64, valid_slots % 64
        expected_cache[:, :64 * 128].view(torch.int8).view(pages, 64, 128)[page, offset] = ref_payload[valid, 0]
        expected_cache[:, 64 * 128:].view(torch.float32)[page, offset] = ref_scale[valid, 0]
        dsv41_indexer_rope_int8(key, frequencies, positions, cache=cache,
                               locations=slots, ratio=ratio)
        gathered, scales = dsv41_gather_index_k_int8(cache, slots)
        torch.testing.assert_close(gathered[valid], ref_payload[valid, 0], rtol=0, atol=0)
        torch.testing.assert_close(scales[valid], ref_scale[valid, 0], rtol=1e-7, atol=0)
        # Reserved slot zero reads its owner's data; invalid slots produce zeros.
        invalid = (locations < 0) | (locations >= capacity)
        assert not gathered[invalid].any() and not scales[invalid].any()
        assert torch.equal(cache, expected_cache)


def packed_cache(pages=7,page_size=64):
    torch.manual_seed(273)
    k=torch.randint(-127,128,(pages*page_size,128),device="cuda",dtype=torch.int8)
    scale=torch.rand(pages*page_size,device="cuda")*.03+.001
    cache=torch.cat((k.view(pages,page_size*128).view(torch.uint8),
                     scale.view(pages,page_size).view(torch.uint8)),1).view(pages,page_size,1,132)
    return k,scale,cache


@pytest.mark.parametrize("rows", [0, 1, 31, 32, 33, 129])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page_size,byte_offset", [(1, 0), (64, 0), (64, 4)])
def test_gather_vector_boundaries_and_alignment_fallback(rows, index_dtype, page_size, byte_offset):
    """Independent raw-key oracle for both transport paths, tails and duplicates."""
    from lightop.attention import dsv41_gather_index_k_int8
    keys, scale, source = packed_cache(page_size=page_size)
    storage = torch.empty(source.numel() + byte_offset, device="cuda", dtype=torch.uint8)
    cache = storage[byte_offset:].view(7, page_size * 132)
    cache.copy_(source.view_as(cache))
    capacity = keys.shape[0]
    slots = torch.randint(0, capacity, (rows,), device="cuda", dtype=index_dtype)
    if rows:
        slots[0] = -1
    if rows > 1:
        slots[1] = capacity
    if rows > 2:
        slots[2] = 0  # Reserved row is read, unlike skipped K cache writes.
    valid = (slots >= 0) & (slots < capacity)
    expected = torch.zeros(rows, 128, device="cuda", dtype=torch.int8)
    expected_scale = torch.zeros(rows, device="cuda")
    expected[valid] = keys[slots[valid].long()]
    expected_scale[valid] = scale[slots[valid].long()]
    actual, actual_scale = dsv41_gather_index_k_int8(cache, slots, page_size)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_scale, expected_scale, rtol=0, atol=0)
    assert torch.equal(cache, source.view_as(cache))


@pytest.mark.parametrize("heads",[16,32,64])
@pytest.mark.parametrize("mode",["dense","physical8","sparse"])
@pytest.mark.parametrize("storage_page",[32,64,96])
def test_paged_integer_dot_and_masks(heads,mode,storage_page):
    k,scale,cache=packed_cache(page_size=storage_page)
    rows=7;width=259 if mode=="dense" else 40
    q=torch.randint(-127,128,(rows,1,heads,128),device="cuda",dtype=torch.int8)
    weights=torch.randn(rows,heads,device="cuda")*.001
    table=torch.tensor([3,1,5,2,6],device="cuda",dtype=torch.int32)[None].expand(rows,-1)
    lens=torch.tensor([0,1,7,8,15,137,259],device="cuda",dtype=torch.int32)
    candidates=None;table_block=64
    if mode=="physical8":
        table=table*8+1;table_block=8;lens=lens.clamp_max(width)
    if mode=="sparse":
        candidates=torch.tensor([0,3,8,16,-1],device="cuda",dtype=torch.int32)[None].expand(rows,-1)
    actual=score_paged_int8(q,cache,weights,lens,table,width,table_block,candidates)
    expected=torch.full((rows,width),-torch.inf,dtype=torch.float32)
    keys=k.cpu().int();queries=q[:,0].cpu().int();w=weights.cpu();s=scale.cpu()
    for row in range(rows):
        for column in range(width):
            logical=column if candidates is None else int(candidates[row,column//8])*8+column%8
            if not 0<=logical<int(lens[row]) or logical//table_block>=table.shape[1]:continue
            physical=int(table[row,logical//table_block])*table_block+logical%table_block
            if not 0<=physical<keys.shape[0]:continue
            dots=queries[row] @ keys[physical]
            expected[row,column]=(dots.float().clamp_min(0)*w[row]).sum()*s[physical]
    assert torch.equal(torch.isneginf(actual).cpu(),torch.isneginf(expected))
    torch.testing.assert_close(actual.cpu(),expected,rtol=2e-5,atol=2e-4)


@pytest.mark.parametrize("rows",[1,17,1025])
def test_prefill_query_uses_same_int8_contract(rows):
    from lightop.attention import dsv41_indexer_rope_int8
    from lightop.attention.mqa import prepare_prefill_sparse_query
    q,f,p,w=operands(rows,32)
    a=dsv41_indexer_rope_int8(q,f,p,w,.173)
    b=prepare_prefill_sparse_query(q,w,f,p,64,.173,2,2048,native_int8=True)
    for actual,expected in zip(b[:3],a):
        torch.testing.assert_close(actual.reshape_as(expected),expected,rtol=0,atol=0)
    torch.testing.assert_close(b[3],((p+1)//2).int(),rtol=0,atol=0)


@pytest.mark.parametrize("rows", [1, 4, 16, 31, 32, 33, 64])
@pytest.mark.parametrize("pattern", ["varied", "unordered", "duplicate", "invalid"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_short_prefill_int8_query_candidate_and_page_contract(rows, pattern, ratio):
    """Short preparation must retain every ID, certificate and physical page.

    R31/R32/R33 pin the short-row boundary and R64 the generic fallback.
    Unsorted/duplicate/invalid inputs pin the existing sorting protocol
    independently of the scoring or TopK kernel.
    """
    from lightop import op

    context = 32768
    q, small_freq, _, raw = operands(rows, 32)
    q[0].zero_()
    positions = torch.arange(context*ratio-rows, context*ratio,
                             device="cuda", dtype=torch.int64)
    frequencies = torch.ones(context*ratio, 32, device="cuda", dtype=torch.complex64)
    frequencies[positions] = small_freq[:rows]
    last = (((positions+1)//ratio-1)//8).cpu().tolist()
    source = torch.stack([
        torch.cat((torch.randperm(n, device="cuda")[:2047],
                   torch.tensor([n], device="cuda"))).sort().values.int()
        for n in last
    ])
    if pattern == "duplicate":
        source[:, 1] = source[:, 0]
    if pattern == "invalid":
        source[:, :4] = torch.tensor([-1, -17, 2147483647, 1000000], device="cuda")
    if pattern != "varied":
        source = source[:, torch.randperm(2048, device="cuda")].contiguous()
    physical_pages = torch.randperm(context//64, device="cuda").long()+3
    logical = torch.arange(context*ratio, device="cuda")
    mapping = (physical_pages[logical//(64*ratio)]*(64*ratio)+logical%(64*ratio))
    mapping = torch.stack((mapping+64*ratio, mapping)).to(torch.int64 if ratio == 2 else torch.int32)
    request = torch.tensor([1], device="cuda", dtype=torch.int64)
    flags = torch.full((rows,), -77, device="cuda", dtype=torch.int32)
    out = op.prefill_sparse_native_prepare_query(
        q, raw, frequencies, positions, 64, .173, ratio, 2048, True,
        source, mapping, request, context, 64, flags, 8, True)
    payload, scale = reference_prep(q, frequencies, positions)
    torch.testing.assert_close(out[0].view_as(payload), payload, rtol=0, atol=0)
    torch.testing.assert_close(out[1].view_as(scale), scale, rtol=1e-7, atol=0)
    torch.testing.assert_close(out[2], (raw*.173).float()*scale, rtol=1e-7, atol=0)
    lengths = ((positions+1)//ratio).int()
    kept = ((lengths+7)//8).clamp_max(2048)
    valid = torch.where(lengths>0, 8*(kept-1)+(lengths-1)%8+1, 0)
    assert torch.equal(out[3], lengths) and torch.equal(out[4], valid)
    assert torch.equal(out[5], torch.arange(rows, device="cuda", dtype=torch.int32)//2)
    assert not out[6].any()
    expected = source.cpu().long()
    expected[expected<0] = 2147483647
    expected = expected.sort(-1).values.int()
    assert torch.equal(out[7].cpu(), expected)
    unique = [int(len([v for v in row if v!=2147483647]) ==
                  len(set(v for v in row if v!=2147483647))) for row in expected.tolist()]
    assert torch.equal(flags.cpu(), torch.tensor(unique, dtype=torch.int32))
    assert torch.equal(out[8].long(), physical_pages)


@pytest.mark.parametrize("heads", [16, 32, 64])
def test_paged_repeated_multi_tile_visibility(heads):
    """Repeated full/tail pages exercise LDS reuse across tiles and waves."""
    k, scales, cache = packed_cache(pages=20)
    rows, width = 24, 1025
    q = torch.randint(-127, 128, (rows, 1, heads, 128), device="cuda", dtype=torch.int8)
    weights = torch.randn(rows, heads, device="cuda") * .001
    table = torch.randint(0, 20, (rows, 17), device="cuda", dtype=torch.int32)
    lengths = torch.tensor([0,1,15,16,31,32,63,64,65,127,128,129,
                            255,256,257,511,512,513,767,768,769,1023,1024,1025],
                           device="cuda", dtype=torch.int32)
    cols = torch.arange(width, device="cuda")
    slots = table[:, cols // 64].long() * 64 + cols % 64
    # INT8 products and their 128-term integer sums are exactly representable
    # in FP32; disable reduced-mantissa matrix modes for this independent oracle.
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dots = torch.bmm(q[:, 0].float(), k[slots].float().transpose(1, 2))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    expected = (dots.clamp_min(0) * weights[:, :, None]).sum(1) * scales[slots]
    expected.masked_fill_(cols[None, :] >= lengths[:, None], -torch.inf)
    for _ in range(20):
        actual = score_paged_int8(q, cache, weights, lengths, table, width)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize("width", [128, 1048576])
def test_graph_replay_updates_operands(width):
    k,s,cache=packed_cache()
    q=torch.randint(-127,128,(4,1,32,128),device="cuda",dtype=torch.int8)
    w=torch.rand(4,32,device="cuda")
    lens=torch.full((4,),128,device="cuda",dtype=torch.int32)
    table=torch.tensor([[2,3]],device="cuda",dtype=torch.int32).expand(4,-1)
    table=torch.nn.functional.pad(table,(0,(width+63)//64-2),value=-1)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        score_paged_int8(q,cache,w,lens,table,width)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        actual=score_paged_int8(q,cache,w,lens,table,width)
    q.zero_()
    for length in [7,0,128]:
        lens.fill_(length);graph.replay();torch.cuda.synchronize()
        assert torch.equal(actual[:,:length],torch.zeros_like(actual[:,:length]))
        assert torch.isneginf(actual[:,length:]).all()


def test_candidate_output_columns_are_not_logical_positions():
    """Repeated candidates remain valid even beyond the context-length column."""
    k,s,cache=packed_cache()
    q=torch.ones((1,1,32,128),device="cuda",dtype=torch.int8)
    w=torch.ones((1,32),device="cuda")
    lens=torch.tensor([8],device="cuda",dtype=torch.int32)
    table=torch.tensor([[0]],device="cuda",dtype=torch.int32)
    candidates=torch.zeros((1,128),device="cuda",dtype=torch.int32)
    actual=score_paged_int8(q,cache,w,lens,table,1024,64,candidates)
    expected=(k[:8].int().sum(-1).clamp_min(0)*32).float()*s[:8]
    torch.testing.assert_close(actual,expected.repeat(128).view(1,-1),rtol=2e-5,atol=2e-4)


@pytest.mark.parametrize("heads", [16, 32, 64])
def test_live_grid_long_walk_and_graph_lengths(heads):
    """Many live iterations and 1M graph shape; independent INT8 sum oracle."""
    k,scale,cache=packed_cache()
    rows,width=7,1048576
    q=torch.ones((rows,1,heads,128),device="cuda",dtype=torch.int8)
    weights=torch.ones((rows,heads),device="cuda")
    table=(torch.arange(width//64,device="cuda",dtype=torch.int32)%7)[None,:].expand(rows,-1)
    sizes=[0,1,511,512,16385,65537,196609]
    lens=torch.tensor(sizes,device="cuda",dtype=torch.int32)
    def score(clean=False):
        return score_paged_int8(q,cache,weights,lens,table,width,clean_logits=clean)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):score()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):actual=score()
    graph.replay();torch.cuda.synchronize()
    integer_dot=k.int().sum(-1).clamp_min(0)*heads
    per_slot=integer_dot.float()*scale
    for row,length in enumerate(sizes):
        expected=per_slot[torch.arange(length,device="cuda")%(7*64)]
        torch.testing.assert_close(actual[row,:length],expected,rtol=2e-5,atol=2e-4)
    # A later replay changes both visibility and Q without recapture.
    q.zero_();lens.fill_(65537);graph.replay();torch.cuda.synchronize()
    assert torch.equal(actual[:,:65537],torch.zeros_like(actual[:,:65537]))
    cleaned=score(True)
    assert torch.isneginf(cleaned[:,65537:]).all()


@pytest.mark.parametrize("rows", [1, 16, 24, 48, 96])
@pytest.mark.parametrize("heads", [16, 32, 64])
@pytest.mark.parametrize("clean", [False, True])
def test_public_dense_int8_invalid_pages_are_masked(rows, heads, clean, monkeypatch):
    """The public default path masks invalid pages on every supported device.

    Force holes inside the live prefix, including a negative ID other than
    -1 and an out-of-range physical page. Legitimate zero scores must survive.
    The oracle uses CPU integer dot products, independently of either kernel.
    """
    from lightop.attention import paged_mqa_logits

    monkeypatch.setenv("LIGHTOP_PAGED_MQA_LOGITS_BACKEND", "0")
    keys, scales, cache = packed_cache(pages=2)
    width = 321
    query = torch.arange(rows, dtype=torch.int8).remainder(3).sub(1)
    query = query[:, None, None].expand(rows, heads, 128).contiguous()
    q = query[:, None].cuda()
    weights = torch.ones(rows, heads, device="cuda")
    table = torch.tensor([0, -1, -2, 2, 1, 0], dtype=torch.int32)
    table = torch.stack([table.roll(row % 6) for row in range(rows)]).cuda()
    edges = [321, 0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257]
    lengths = torch.tensor([edges[row % len(edges)] for row in range(rows)],
                           device="cuda", dtype=torch.int32)
    actual = paged_mqa_logits(q, cache.view(torch.int8), weights, lengths,
                              table, None, width, clean_logits=clean)

    columns = torch.arange(width)
    physical = table.cpu()[:, columns // 64].long()
    slots = physical.clamp(0, 1) * 64 + columns % 64
    dot = torch.bmm(query.int(), keys.cpu()[slots].int().transpose(1, 2))
    expected = dot.clamp_min(0).float().sum(1) * scales.cpu()[slots]
    live = columns[None] < lengths.cpu()[:, None]
    valid = live & (physical >= 0) & (physical < 2)
    expected.masked_fill_(~valid, -torch.inf)
    actual = actual.cpu()
    checked = torch.ones_like(live) if clean else live
    assert torch.equal(torch.isneginf(actual[checked]), torch.isneginf(expected[checked]))
    torch.testing.assert_close(actual[checked], expected[checked], rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize(
    "rows,width",
    [(rows, 65542) for rows in (1, 2, 4, 6, 8, 12, 16, 24, 48, 96)]
    # C1 and C2 reserve up to two extra 256-token verification pages.
    + [
        (48, (2**20 + extra_pages * 256) // ratio)
        for ratio in (1, 2)
        for extra_pages in range(3)
    ],
)
def test_dense_row_traversal_preserves_row_pages_and_tails(rows, width):
    """CTA traversal preserves per-row paged scoring bitwise on visible keys.

    Exercise both shared and differing page tables, invalid pages, page/tile
    boundaries, a long device-side walk and updated graph operands. A separate
    integer-dot oracle samples columns across the full walk.
    """
    from lightop.attention import paged_mqa_logits

    torch.manual_seed(4289 + rows)
    keys, scales, cache = packed_cache(pages=13)
    q = torch.randint(-127, 128, (rows, 1, 32, 128), device="cuda", dtype=torch.int8)
    weights = torch.randn(rows, 32, device="cuda") * .001
    table = torch.randint(-1, 13, (rows, (width + 63)//64), device="cuda", dtype=torch.int32)
    for row in range(1, rows, 4):
        table[row].copy_(table[row - 1])
    edges = [0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129,
             255, 256, 257, 511, 512, 513, 1023, 1024, 1025,
             32767, 32768, 32769, 65537]
    lengths = torch.tensor([edges[i % len(edges)] for i in range(rows)],
                           device="cuda", dtype=torch.int32)
    if width > 65542:
        # The last request spans two groups of three queries. Share the
        # first group's pages and keep the second group's pages independent.
        table[-6, -1] = 0
        table[-5:-3].copy_(table[-6].expand(2, -1))
        table[-2, -1] = -1
        table[-1, -1] = cache.size(0)
        lengths[-6:] = width - torch.arange(6, device="cuda", dtype=torch.int32)

    def score(clean):
        return paged_mqa_logits(q, cache.view(torch.int8), weights, lengths,
                                table, None, width, clean_logits=clean)

    staged = score(True)
    direct = score(False)
    columns = torch.arange(width, device="cuda")
    visible = columns[None] < lengths[:, None]
    torch.testing.assert_close(direct[visible], staged[visible], rtol=0, atol=0)

    positions = torch.tensor([0, 1, 15, 16, 31, 32, 63, 64, 65, 127, 128,
                              255, 511, 512, 1023, 32767, 32768, 65536, width - 6, width - 1],
                             device="cuda", dtype=torch.int64)
    physical_pages = table[:, positions//64].long()
    valid_pages = (physical_pages >= 0) & (physical_pages < cache.size(0))
    slots = physical_pages.clamp(0, cache.size(0) - 1) * 64 + positions % 64
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dots = torch.bmm(q[:, 0].float(), keys[slots].float().transpose(1, 2))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    expected = (dots.clamp_min(0)*weights[:, :, None]).sum(1)*scales[slots]
    expected.masked_fill_(~valid_pages, -torch.inf)
    sampled = direct[:, positions]
    # Only the prefix promised by clean_logits=False is inspected.
    live = positions[None] < lengths[:, None]
    torch.testing.assert_close(sampled[live], expected[live], rtol=2e-5, atol=2e-4)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        replayed = score(False)
    torch.cuda.current_stream().wait_stream(stream)
    q.zero_()
    lengths.fill_(513)
    graph.replay()
    expected_zero = score(True)
    torch.testing.assert_close(replayed[:, :513], expected_zero[:, :513], rtol=0, atol=0)


def test_sparse_prefill_ragged_mapping_and_topk():
    from lightop.attention import prefill_sparse_mqa_fused
    q,f,p,w=operands(3,32)
    # Two ragged requests, ratio two, different physical page order.
    contexts=[1021,845];counts=[2,1];ratio=2
    p=torch.tensor([2039,2041,1689],device="cuda",dtype=torch.int64)
    phase=torch.randn(2050,32,device="cuda")
    f=torch.polar(torch.ones_like(phase),phase)
    k,scale,cache=packed_cache(40)
    pages=torch.stack((torch.arange(1,18,device="cuda"),torch.arange(18,35,device="cuda"))).int()
    # Include the raw-token residue in the request map; the consumer divides by ratio.
    logical=torch.arange(17*64*ratio,device="cuda")
    mapping=(pages[:,logical//(64*ratio)].long()*64*ratio+logical%(64*ratio)).int()
    source=[torch.arange(128,device="cuda",dtype=torch.int32)[None].repeat(count,1).flip(1).contiguous()
            for count in counts]
    physical=torch.empty(3,512,device="cuda",dtype=torch.int32)
    raw=torch.empty_like(physical)
    prefill_sparse_mqa_fused(q,w,f,p,weight_scale=.173,rope_dim=64,k_cache=cache,
        req_to_token=mapping,request_pool_indices=torch.tensor([0,1],device="cuda",dtype=torch.int64),
        context_lens_per_request=contexts,rows_per_request=counts,request_block_ids=source,
        compress_ratio=ratio,page_size=64,num_max_sparse_blocks=128,index_topk=512,
        out_page_indices=physical,out_raw_indices=raw,budget_bytes=1<<20,native_int8=True)
    qi,qs=reference_prep(q,f,p)
    head_weights=((w*.173).float()*qs).cpu()
    for row,request in enumerate([0,0,1]):
        length=int((p[row]+1)//ratio)
        positions=torch.arange(length)
        slots=(mapping.cpu()[request,positions*ratio]//ratio).long()
        dots=qi[row].cpu().int() @ k.cpu().int()[slots].T
        scores=(dots.float().clamp_min(0)*head_weights[row,:,None]).sum(0)*scale.cpu()[slots]
        chosen=scores.topk(512).indices.sort().values
        torch.testing.assert_close(raw[row].cpu().long(),chosen,rtol=0,atol=0)
        torch.testing.assert_close(physical[row].cpu().long(),slots[chosen],rtol=0,atol=0)


@pytest.mark.parametrize("prefill_output", [True, False])
def test_existing_dense_int8_mqa_output_stride(prefill_output):
    from lightop.attention import mqa_logits
    q=torch.randint(-127,128,(7,32,128),device="cuda",dtype=torch.int8)
    k=torch.randint(-127,128,(259,128),device="cuda",dtype=torch.int8)
    w=torch.randn(7,32,device="cuda")*.001
    s=torch.rand(259,device="cuda")*.01
    lens=torch.tensor([0,1,7,8,31,137,259],device="cuda",dtype=torch.int32)
    # Poison the visible columns to prove clean_logit writes causal padding;
    # only the out-of-K stride tail belongs to the caller.
    out=torch.full((7,264),-torch.inf if prefill_output else torch.nan,device="cuda")
    out[:,259:].fill_(-torch.inf)
    mqa_logits(q,k,w,torch.zeros_like(lens),lens,kv_scale=s,D_out=out,
               clean_logit=True,native_int8=True)
    expected=torch.full_like(out.cpu(),-torch.inf)
    for row in range(7):
        n=int(lens[row]);dots=q[row].cpu().int() @ k[:n].cpu().int().T
        expected[row,:n]=(dots.float().clamp_min(0)*w[row].cpu()[:,None]).sum(0)*s[:n].cpu()
    torch.testing.assert_close(out.cpu(),expected,rtol=2e-5,atol=2e-4)


@pytest.mark.parametrize("operand", ["q", "cache"])
def test_paged_rejects_misaligned_contiguous_storage(operand):

    _, _, cache = packed_cache()
    q = torch.ones((1, 1, 32, 128), device="cuda", dtype=torch.int8)
    original = q if operand == "q" else cache
    storage = torch.empty(original.numel() + 1, device="cuda", dtype=original.dtype)
    misaligned = storage[1:].view_as(original)
    misaligned.copy_(original)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 == 1
    if operand == "q":
        q = misaligned
    else:
        cache = misaligned
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        score_paged_int8(
            q, cache, torch.ones(1, 32, device="cuda"),
            torch.tensor([64], device="cuda", dtype=torch.int32),
            torch.tensor([[1]], device="cuda", dtype=torch.int32), 64,
        )


def test_public_attention_exports_and_defaults():
    import inspect
    from lightop import attention
    from lightop import kvcache
    from lightop.attention import mqa

    names = ("dsv41_indexer_rope_int8", "dsv41_gather_index_k_int8",
             "sparse_paged_mqa_logits")
    for name in names:
        assert attention.__all__.count(name) == 1
        assert mqa.__all__.count(name) == 1
        assert getattr(attention, name) is getattr(mqa, name)
    assert kvcache.__all__.count("dsv41_gather_index_k_int8") == 1
    assert kvcache.dsv41_gather_index_k_int8 is attention.dsv41_gather_index_k_int8
    signature = inspect.signature(attention.sparse_paged_mqa_logits)
    assert signature.parameters["table_block_size"].default is None
    assert signature.parameters["candidate_blocks"].default is None
    assert signature.parameters["clean_logits"].default is False


@pytest.mark.parametrize("clean", [False, True])
def test_existing_public_paged_dense_int8_dispatch(clean):
    """Full scoring and source layers retain the original public dense API."""
    from lightop.attention import paged_mqa_logits
    _, _, cache = packed_cache()
    q = torch.ones((3, 1, 32, 128), device="cuda", dtype=torch.int8)
    weights = torch.ones(3, 32, device="cuda")
    lengths = torch.tensor([0, 65, 259], device="cuda", dtype=torch.int32)
    table = torch.tensor([[2, 1, 4, 0, 3]], device="cuda", dtype=torch.int32).expand(3, -1)
    actual = paged_mqa_logits(q, cache.view(torch.int8), weights, lengths, table, None, 259,
                             clean_logits=clean)
    expected = score_paged_int8(q, cache, weights, lengths, table, 259)
    for row, length in enumerate([0, 65, 259]):
        torch.testing.assert_close(actual[row, :length], expected[row, :length], rtol=0, atol=0)
        if clean:
            assert torch.isneginf(actual[row, length:]).all()


@pytest.mark.parametrize("prefill", [False, True])
def test_sparse_wrapper_rejects_mixed_formats(prefill):
    from lightop.attention import sparse_paged_mqa_logits
    q = torch.ones((1, 1, 32, 128), device="cuda", dtype=torch.int8)
    cache = torch.zeros((2, 64, 1, 68), device="cuda", dtype=torch.uint8)
    args = dict(candidate_blocks=torch.zeros((1, 1), device="cuda", dtype=torch.int32)) if prefill else {}
    with pytest.raises(ValueError, match="132-byte K cache"):
        sparse_paged_mqa_logits(q, cache, torch.ones(1, 32, device="cuda"),
            torch.tensor([8], device="cuda", dtype=torch.int32),
            torch.zeros((1, 1), device="cuda", dtype=torch.int32), 8,
            is_prefill=prefill, **args)


@pytest.mark.parametrize("clean", [False, True])
def test_sparse_wrapper_preserves_fp4_decode_and_optional_mask(clean):
    from lightop.attention import mqa
    rows, width = 3, 259
    payload = torch.randint(0, 256, (7, 64 * 64), device="cuda", dtype=torch.uint8)
    scales = torch.full((7, 64), 0x7c7c7c7c, device="cuda", dtype=torch.int32)
    cache = torch.cat((payload, scales.view(torch.uint8)), 1).view(7, 64, 1, 68)
    q, freqs, pos, raw = operands(rows, 32)
    packed, sf, weights = mqa.prepare_prefill_sparse_query(q, raw, freqs, pos, 64, .173, 1, 2048)[:3]
    lengths = torch.tensor([0, 65, width], device="cuda", dtype=torch.int32)
    table = torch.arange(33, device="cuda", dtype=torch.int32)[None].expand(rows, -1)
    reference = mqa.paged_mqa_logits_fp4(packed, sf, cache, weights, lengths, table,
                                       None, width, table_block_size=8)
    actual = mqa.sparse_paged_mqa_logits((packed, sf), cache, weights, lengths, table,
                                        width, clean_logits=clean)
    for row, length in enumerate([0, 65, width]):
        torch.testing.assert_close(actual[row, :length], reference[row, :length], rtol=0, atol=0)
        if clean:
            assert torch.isneginf(actual[row, length:]).all()
