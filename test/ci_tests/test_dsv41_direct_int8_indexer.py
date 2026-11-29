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
