"""Correctness tests for consolidated HCU operators in lightop.op.

Covers:
1. strided_kv_rmsnorm_rope default vs preserve_neg_zero=True sign-bit semantics.
2. inverse_rope_tail_quant_int8 (Python op & C ABI, int32/int64, unaligned view, OOB safety, empty).
3. request_paged_mqa_logits_int8 persistent_group_size in {1, 5} against default path.
4. sampled_mqa_logits_top512_int8 exact parity, non-vacuous success, short ends, overflow/ties & retry fallback.
5. ipc_pull_rank_major (lightop.op, lightop.communication, and C ABI) functional data verification.
"""

from __future__ import annotations

import ctypes
import pytest
import torch

from lightop import op, quant
from lightop.attention import (
    request_paged_mqa_logits_int8,
    sampled_mqa_logits_top512_int8,
)
from lightop.communication import ipc_pull_rank_major


def _is_gfx936() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return arch == "gfx936"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU/HCU")
def test_strided_kv_rmsnorm_rope_preserve_neg_zero():
    torch.manual_seed(0)
    rows = 16
    raw = torch.randn((rows, 640), dtype=torch.bfloat16, device="cuda")
    kv = raw[:, :512]
    # Construct even=-0.0, odd=+0.0 with cos=+1.0, sin=+1.0:
    # fmaf(-0.0, +1.0, +0.0) -> +0.0 (default), fmaf(-0.0, +1.0, -0.0) -> -0.0 (preserve_neg_zero=True).
    kv[:, 448::2] = -0.0
    kv[:, 449::2] = 0.0
    weight = torch.ones((512,), dtype=torch.bfloat16, device="cuda")
    freqs = torch.complex(torch.ones((64, 32), device="cuda"), torch.ones((64, 32), device="cuda"))
    pos = torch.arange(rows, dtype=torch.int32, device="cuda")

    out_default = op.strided_kv_rmsnorm_rope(kv, weight, freqs, pos, 1e-6)
    out_neg0 = op.strided_kv_rmsnorm_rope(kv, weight, freqs, pos, 1e-6, preserve_neg_zero=True)
    even_def = out_default[:, 448::2].view(torch.uint16)
    even_neg = out_neg0[:, 448::2].view(torch.uint16)
    assert torch.all(even_def == 0x0000)
    assert torch.all(even_neg == 0x8000)

    # Non-zero random inputs should match bit-for-bit when odd*sin != 0.
    raw2 = torch.randn((rows, 640), dtype=torch.bfloat16, device="cuda")
    kv2 = raw2[:, :512]
    w2 = torch.randn((512,), dtype=torch.bfloat16, device="cuda")
    angles = torch.randn((64, 32), dtype=torch.float32, device="cuda")
    freqs2 = torch.complex(torch.cos(angles), torch.sin(angles))
    y0 = op.strided_kv_rmsnorm_rope(kv2, w2, freqs2, pos, 1e-6, False)
    y1 = op.strided_kv_rmsnorm_rope(kv2, w2, freqs2, pos, 1e-6, True)
    torch.testing.assert_close(y0, y1, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not _is_gfx936(), reason="requires gfx936 HCU")
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_inverse_rope_tail_quant_int8_bit_exact(pos_dtype):
    torch.manual_seed(1)
    rows = 8
    x = torch.randn((rows, 64, 512), dtype=torch.bfloat16, device="cuda").contiguous()
    angles = torch.randn((32, 32), dtype=torch.float32, device="cuda")
    freqs = torch.complex(torch.cos(angles), torch.sin(angles)).contiguous()
    pos = torch.arange(rows, dtype=pos_dtype, device="cuda")

    # Reference: lightop_inverse_rope_tail in-place + LightOp per_token_quant_int8
    ref_x = x.clone()
    lib = ctypes.CDLL(op.__file__)
    rot = lib.lightop_inverse_rope_tail
    rot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    rot.restype = ctypes.c_int
    wide = 1 if pos_dtype == torch.int64 else 0
    rc = rot(ref_x.data_ptr(), freqs.data_ptr(), pos.data_ptr(), rows, wide, torch.cuda.current_stream().cuda_stream)
    assert rc == 0
    ref_q, ref_scales = quant.per_token_quant_int8(ref_x.view(rows * 8, 4096))

    q_op, s_op = op.inverse_rope_tail_quant_int8(x, freqs, pos)
    assert q_op.shape == (rows * 8, 4096) and q_op.dtype == torch.int8
    assert s_op.shape == (rows * 8, 1) and s_op.dtype == torch.float32
    torch.testing.assert_close(s_op, ref_scales, atol=0.0, rtol=0.0)
    assert torch.equal(q_op, ref_q)

    # Verify bounded C ABI directly (preferred zero-overhead ctypes entrypoint)
    c_bounded = lib.lightop_inverse_rope_tail_quant_int8_bounded
    c_bounded.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_int64, ctypes.c_void_p]
    c_bounded.restype = ctypes.c_int
    q_c = torch.empty_like(q_op)
    s_c = torch.empty_like(s_op)
    rc2 = c_bounded(x.data_ptr(), freqs.data_ptr(), pos.data_ptr(), q_c.data_ptr(), s_c.data_ptr(),
                    rows, wide, freqs.size(0), torch.cuda.current_stream().cuda_stream)
    assert rc2 == 0
    assert torch.equal(q_c, q_op)
    assert torch.equal(s_c, s_op)
    assert c_bounded(x.data_ptr(), freqs.data_ptr(), pos.data_ptr(), q_c.data_ptr(), s_c.data_ptr(),
                     rows, wide, 0, torch.cuda.current_stream().cuda_stream) != 0

    # Verify legacy 8-arg C ABI remains exported for backward compatibility.
    c_fn = lib.lightop_inverse_rope_tail_quant_int8
    c_fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    c_fn.restype = ctypes.c_int
    rc_leg = c_fn(x.data_ptr(), freqs.data_ptr(), pos.data_ptr(), q_c.data_ptr(), s_c.data_ptr(),
                  rows, wide, torch.cuda.current_stream().cuda_stream)
    assert rc_leg == 0
    assert torch.equal(q_c, q_op)

    # Verify non-16B-aligned contiguous BF16 view works via op and is rejected by strict C ABI.
    flat = torch.empty((rows * 64 * 512 + 1,), dtype=torch.bfloat16, device="cuda")
    unaligned_x = flat[1:].view(rows, 64, 512)
    unaligned_x.copy_(x)
    assert (unaligned_x.data_ptr() & 15) != 0
    q_u, s_u = op.inverse_rope_tail_quant_int8(unaligned_x, freqs, pos)
    assert torch.equal(q_u, q_op)
    assert torch.equal(s_u, s_op)
    rc_bad = c_bounded(unaligned_x.data_ptr(), freqs.data_ptr(), pos.data_ptr(), q_c.data_ptr(), s_c.data_ptr(),
                       rows, wide, freqs.size(0), torch.cuda.current_stream().cuda_stream)
    assert rc_bad != 0

    # Verify OOB positions are guarded on device for BOTH op and bounded C ABI.
    oob_pos = torch.tensor([-1, 32, 999, -5, 0, 1, 2, 3], dtype=pos_dtype, device="cuda")
    q_oob, s_oob = op.inverse_rope_tail_quant_int8(x, freqs, oob_pos)
    q_oob_c = torch.empty_like(q_oob)
    s_oob_c = torch.empty_like(s_oob)
    assert c_bounded(x.data_ptr(), freqs.data_ptr(), oob_pos.data_ptr(), q_oob_c.data_ptr(), s_oob_c.data_ptr(),
                     rows, wide, freqs.size(0), torch.cuda.current_stream().cuda_stream) == 0
    torch.cuda.synchronize()
    unrot_q, unrot_s = quant.per_token_quant_int8(x[:4].view(32, 4096))
    assert torch.equal(q_oob[:32], unrot_q)
    torch.testing.assert_close(s_oob[:32], unrot_s, atol=0.0, rtol=0.0)
    assert torch.equal(q_oob_c, q_oob)
    assert torch.equal(s_oob_c, s_oob)

    # Verify empty rows=0 input.
    q_empty, s_empty = op.inverse_rope_tail_quant_int8(x[:0], freqs, pos[:0])
    assert q_empty.shape == (0, 4096) and s_empty.shape == (0, 1)


@pytest.mark.skipif(not _is_gfx936(), reason="requires gfx936 HCU")
@pytest.mark.parametrize("group_size", [1, 5])
def test_request_paged_mqa_logits_int8_persistent_bit_exact(group_size: int):
    torch.manual_seed(2 + group_size)
    n_req = 4
    batch = n_req * group_size
    width = 256
    slots = width * 2
    q = torch.randint(-64, 64, (batch, 32, 128), dtype=torch.int8, device="cuda").contiguous()
    keys = torch.randint(-64, 64, (slots, 128), dtype=torch.int8, device="cuda").contiguous()
    scales = (torch.rand((slots,), dtype=torch.float32, device="cuda") * 0.05 + 0.01).contiguous()
    weights = (torch.rand((batch, 32), dtype=torch.float32, device="cuda") * 0.5).contiguous()
    requests = torch.arange(n_req, dtype=torch.int32, device="cuda").repeat_interleave(group_size)
    base_pos = torch.tensor([120, 400, 720, 960], dtype=torch.int32, device="cuda").repeat_interleave(group_size)
    offsets = torch.arange(group_size, dtype=torch.int32, device="cuda").repeat(n_req)
    positions = (base_pos + offsets).contiguous()
    valid = torch.ones((batch,), dtype=torch.bool, device="cuda")
    table = (torch.randint(0, slots, (n_req, width * 4), dtype=torch.int32, device="cuda") * 4).contiguous()

    ref_scores, ref_lens = request_paged_mqa_logits_int8(
        q, keys, scales, weights, positions, requests, valid, table, width
    )
    per_scores, per_lens = request_paged_mqa_logits_int8(
        q, keys, scales, weights, positions, requests, valid, table, width,
        persistent_group_size=group_size, persistent_blocks=80 if group_size == 5 else 160,
    )
    assert torch.equal(per_lens, ref_lens)
    for r in range(batch):
        n = int(ref_lens[r].item())
        assert torch.equal(per_scores[r, :n], ref_scores[r, :n])


@pytest.mark.skipif(not _is_gfx936(), reason="requires gfx936 HCU")
def test_sampled_mqa_logits_top512_int8_exact():
    torch.manual_seed(3)
    m, n = 64, 8192
    q = torch.randint(-64, 64, (m, 32, 128), dtype=torch.int8, device="cuda").contiguous()
    k = torch.randint(-64, 64, (n, 128), dtype=torch.int8, device="cuda").contiguous()
    w = (torch.rand((m, 32), dtype=torch.float32, device="cuda") * 0.25 + 0.05).contiguous()
    scale = (torch.rand((n,), dtype=torch.float32, device="cuda") * 0.05 + 0.01).contiguous()
    ends = torch.linspace(4096, n, steps=m, dtype=torch.int32, device="cuda").contiguous()

    ids, retry, total, counts = sampled_mqa_logits_top512_int8(q, k, w, scale, ends, target=768, capacity=1536)
    assert ids.shape == (m, 512) and ids.dtype == torch.int32
    retry_cnt = int(total.item())
    assert 0 <= retry_cnt <= m
    retry_rows = set(retry[:retry_cnt].cpu().tolist())
    succeeded = m - len(retry_rows)
    # Non-vacuous assertion: normal random distribution must succeed on the vast majority of rows.
    assert succeeded >= m // 2, f"Too many retry rows ({retry_cnt}/{m}); test must not vacuously pass"

    starts = torch.zeros((m,), dtype=torch.int32, device="cuda")
    dense = op.mqa_logits(q, k, w, starts, ends, m, n, 32, 128, scale, True, None, True)
    if retry_cnt > 0:
        retry_idx = retry[:retry_cnt].to(torch.long)
        assert torch.all(ids[retry_idx] == -1)
        # Independently execute dense mqa_logits fallback on only the retry rows.
        fb_starts = torch.zeros((retry_cnt,), dtype=torch.int32, device="cuda")
        fb_ends = ends[retry_idx].contiguous()
        fb_logits = op.mqa_logits(
            q[retry_idx].contiguous(), k, w[retry_idx].contiguous(),
            fb_starts, fb_ends, retry_cnt, n, 32, 128, scale, True, None, True,
        )
        for j, r in enumerate(retry_idx.cpu().tolist()):
            end = int(ends[r].item())
            fb_top = torch.topk(fb_logits[j, :end], k=512, largest=True, sorted=False).indices
            ids[r] = torch.sort(fb_top.to(torch.int32)).values

    for r in range(m):
        end = int(ends[r].item())
        ref_idx = torch.topk(dense[r, :end], k=512, largest=True, sorted=False).indices
        ref_sorted = torch.sort(ref_idx.to(torch.int32)).values
        assert torch.equal(ids[r], ref_sorted), f"Row {r} Top-512 mismatch"

    # Case 2: insufficient candidates (ends <= 512) -> exact [0..end-1, -1...] with 0 retries.
    short_ends = torch.tensor([0, 1, 17, 255, 511, 512], dtype=torch.int32, device="cuda")
    s_ids, s_retry, s_total, _ = sampled_mqa_logits_top512_int8(
        q[:6].contiguous(), k, w[:6].contiguous(), scale, short_ends, target=768, capacity=1536
    )
    assert int(s_total.item()) == 0
    for r, end in enumerate(short_ends.cpu().tolist()):
        expected = list(range(end)) + [-1] * (512 - end)
        assert s_ids[r].cpu().tolist() == expected

    # Case 3: all-equal scores (q == 0) -> candidate overflow triggers retry on all rows with end > 512.
    q_zero = torch.zeros((8, 32, 128), dtype=torch.int8, device="cuda")
    w_zero = w[:8].contiguous()
    ends_big = torch.full((8,), 4096, dtype=torch.int32, device="cuda")
    z_ids, z_retry, z_total, z_counts = sampled_mqa_logits_top512_int8(
        q_zero, k, w_zero, scale, ends_big, target=768, capacity=1024
    )
    assert int(z_total.item()) == 8
    assert set(z_retry[:8].cpu().tolist()) == set(range(8))
    assert torch.all(z_ids == -1)
    assert torch.all(z_counts > 1024)


@pytest.mark.skipif(not _is_gfx936(), reason="requires gfx936 HCU")
@pytest.mark.parametrize("rank,blocks_per_peer", [(0, 1), (3, 8)])
def test_ipc_pull_rank_major_functional(rank: int, blocks_per_peer: int):
    torch.manual_seed(10 + rank)
    slot_offset = 256  # 16B-aligned non-zero byte offset
    payload_bytes = 4096
    payload_elems = payload_bytes // 4  # int32

    # Allocate 8 distinct peer buffers (each large enough for slot_offset + payload_bytes)
    peer_bufs = [
        torch.randint(-100000, 100000, ((slot_offset + payload_bytes) // 4,), dtype=torch.int32, device="cuda")
        for _ in range(8)
    ]
    peers = torch.tensor([b.data_ptr() for b in peer_bufs], dtype=torch.int64, device="cuda")
    local_input = torch.randint(-100000, 100000, (payload_elems,), dtype=torch.int32, device="cuda")
    local_slot = torch.zeros_like(local_input)
    output = torch.zeros((8, payload_elems), dtype=torch.int32, device="cuda")
    # Pre-seed ticket=7 so single-GPU call completes the 8-rank generation barrier cleanly without hanging.
    signal = torch.tensor([7, 0], dtype=torch.int32, device="cuda")

    ipc_pull_rank_major(
        output, local_input, local_slot.data_ptr(), peers, signal.data_ptr(),
        rank, slot_offset, blocks_per_peer,
    )
    torch.cuda.synchronize()

    assert torch.equal(local_slot, local_input)
    assert signal.cpu().tolist() == [8, 1]
    off_elems = slot_offset // 4
    for p in range(8):
        expected = local_input if p == rank else peer_bufs[p][off_elems : off_elems + payload_elems]
        assert torch.equal(output[p], expected), f"Peer {p} mismatch for rank={rank}"

    # Verify C ABI matches identically and rejects invalid arguments.
    lib = ctypes.CDLL(op.__file__)
    assert hasattr(lib, "lightop_ipc_pull_rank_major")
    assert not hasattr(lib, "lightop_x3_cp_pull")
    c_fn = lib.lightop_ipc_pull_rank_major
    c_fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p,
    ]
    c_fn.restype = ctypes.c_int
    output_c = torch.zeros_like(output)
    local_slot_c = torch.zeros_like(local_slot)
    signal_c = torch.tensor([7, 0], dtype=torch.int32, device="cuda")
    rc = c_fn(
        output_c.data_ptr(), local_input.data_ptr(), local_slot_c.data_ptr(),
        peers.data_ptr(), signal_c.data_ptr(), rank, slot_offset, payload_bytes,
        blocks_per_peer, torch.cuda.current_stream().cuda_stream,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert torch.equal(output_c, output)
    assert torch.equal(local_slot_c, local_input)

    with pytest.raises(RuntimeError):
        ipc_pull_rank_major(
            output, local_input, local_slot.data_ptr(), peers, signal.data_ptr(),
            rank=8, slot_offset=slot_offset, blocks_per_peer=blocks_per_peer,
        )
