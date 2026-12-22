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

from lightop import attention, kvcache, op, quant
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


def _ref_inverse_rope_tail_quant_int8(x: torch.Tensor, freqs: torch.Tensor, pos: torch.Tensor, group_major: bool):
    rows = x.size(0)
    x_f = x.view(rows, 64, 512).float().clone()
    tail = x_f[:, :, 448:].view(rows, 64, 32, 2)
    freqs_rows = freqs.size(0)
    pos_l = pos.to(torch.int64)
    valid = (pos_l >= 0) & (pos_l < freqs_rows)
    safe_pos = pos_l.clamp(0, freqs_rows - 1)
    ph = freqs[safe_pos].unsqueeze(1)  # [rows, 1, 32] complex64
    c, s = ph.real, ph.imag
    a, b = tail[..., 0], tail[..., 1]
    lo = (a * c + b * s).bfloat16().float()
    hi = (b * c - a * s).bfloat16().float()
    vm = valid.view(rows, 1, 1)
    tail[..., 0] = torch.where(vm, lo, a)
    tail[..., 1] = torch.where(vm, hi, b)
    grouped = x_f.view(rows, 8, 4096)
    maxima = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-10)
    scales = maxima / 127.0
    q = torch.round(grouped * (127.0 / maxima)).clamp(-127, 127).to(torch.int8)
    if group_major:
        q = q.transpose(0, 1).contiguous().view(8 * rows, 4096)
        scales = scales.transpose(0, 1).contiguous().view(8 * rows, 1)
    else:
        q = q.contiguous().view(8 * rows, 4096)
        scales = scales.contiguous().view(8 * rows, 1)
    return q, scales


@pytest.mark.skipif(not _is_gfx936(), reason="requires gfx936 HCU")
@pytest.mark.parametrize("rows", [40, 128, 129])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_inverse_rope_tail_quant_int8_group_major_and_c_abi(rows, pos_dtype):
    assert getattr(attention, "INVERSE_ROPE_TAIL_QUANT_LAYOUT_ABI", 0) >= 1
    inverse_rope_tail_quant_int8 = attention.inverse_rope_tail_quant_int8
    torch.manual_seed(rows + (1 if pos_dtype == torch.int64 else 0))
    x = torch.randn((rows, 64, 512), dtype=torch.bfloat16, device="cuda").contiguous()
    angles = torch.randn((rows + 8, 32), dtype=torch.float32, device="cuda")
    freqs = torch.complex(torch.cos(angles), torch.sin(angles)).contiguous()
    pos = torch.arange(rows, dtype=pos_dtype, device="cuda")
    # Exercise out-of-bounds positions (-1, freqs_rows, and huge int64).
    pos[0] = -1
    pos[1] = freqs.size(0)
    if pos_dtype == torch.int64:
        pos[2] = 1 << 40

    q_tm, s_tm = inverse_rope_tail_quant_int8(x, freqs, pos, group_major=False)
    q_gm, s_gm = inverse_rope_tail_quant_int8(x, freqs, pos, group_major=True)
    expected_q = q_tm.view(rows, 8, 4096).transpose(0, 1).contiguous().view(8 * rows, 4096)
    expected_s = s_tm.view(rows, 8, 1).transpose(0, 1).contiguous().view(8 * rows, 1)
    assert torch.equal(q_gm, expected_q)
    torch.testing.assert_close(s_gm, expected_s, atol=0.0, rtol=0.0)

    # Independent PyTorch reference check (both layouts).
    ref_q_tm, ref_s_tm = _ref_inverse_rope_tail_quant_int8(x, freqs, pos, group_major=False)
    ref_q_gm, ref_s_gm = _ref_inverse_rope_tail_quant_int8(x, freqs, pos, group_major=True)
    torch.testing.assert_close(s_tm, ref_s_tm, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(s_gm, ref_s_gm, atol=1e-6, rtol=1e-5)
    assert (q_tm.int() - ref_q_tm.int()).abs().max().item() <= 1
    assert (q_gm.int() - ref_q_gm.int()).abs().max().item() <= 1

    lib = ctypes.CDLL(op.__file__)
    wide = 1 if pos_dtype == torch.int64 else 0
    stream = torch.cuda.current_stream().cuda_stream

    # 10-arg layout bounded C ABI
    c_layout = lib.lightop_inverse_rope_tail_quant_int8_layout_bounded
    c_layout.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_int64, ctypes.c_void_p]
    c_layout.restype = ctypes.c_int
    q_c = torch.empty_like(q_gm)
    s_c = torch.empty_like(s_gm)
    rc = c_layout(
        x.data_ptr(), freqs.data_ptr(), pos.data_ptr(),
        q_c.data_ptr(), s_c.data_ptr(), rows, wide, 1, freqs.size(0), stream,
    )
    assert rc == 0
    assert torch.equal(q_c, expected_q)
    torch.testing.assert_close(s_c, expected_s, atol=0.0, rtol=0.0)
    # Invalid group_major or freqs_rows must be rejected cleanly.
    assert c_layout(x.data_ptr(), freqs.data_ptr(), pos.data_ptr(), q_c.data_ptr(), s_c.data_ptr(), rows, wide, 2, freqs.size(0), stream) == -1
    assert c_layout(x.data_ptr(), freqs.data_ptr(), pos.data_ptr(), q_c.data_ptr(), s_c.data_ptr(), rows, wide, 1, 0, stream) == -1

    # Legacy 9-arg bounded & 8-arg unbounded C ABI regression
    c_bounded = lib.lightop_inverse_rope_tail_quant_int8_bounded
    c_bounded.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_int64, ctypes.c_void_p]
    c_bounded.restype = ctypes.c_int
    q_b = torch.empty_like(q_tm)
    s_b = torch.empty_like(s_tm)
    assert c_bounded(x.data_ptr(), freqs.data_ptr(), pos.data_ptr(), q_b.data_ptr(), s_b.data_ptr(), rows, wide, freqs.size(0), stream) == 0
    assert torch.equal(q_b, q_tm)
    torch.testing.assert_close(s_b, s_tm, atol=0.0, rtol=0.0)

    pos_valid = torch.arange(rows, dtype=pos_dtype, device="cuda")
    q_tm_v, s_tm_v = inverse_rope_tail_quant_int8(x, freqs, pos_valid, group_major=False)
    c_legacy = lib.lightop_inverse_rope_tail_quant_int8
    c_legacy.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    c_legacy.restype = ctypes.c_int
    q_l = torch.empty_like(q_tm_v)
    s_l = torch.empty_like(s_tm_v)
    assert c_legacy(x.data_ptr(), freqs.data_ptr(), pos_valid.data_ptr(), q_l.data_ptr(), s_l.data_ptr(), rows, wide, stream) == 0
    assert torch.equal(q_l, q_tm_v)
    torch.testing.assert_close(s_l, s_tm_v, atol=0.0, rtol=0.0)


def _assert_kv_dedup_matches_ref(pages, indices, variant):
    dequantize_paged_kv_dedup_out = kvcache.dequantize_paged_kv_dedup_out
    rows, _, width = indices.shape
    capacity = pages.size(0) * 256
    owners_ref = torch.empty(capacity, dtype=torch.int32, device="cuda")
    out_ref = torch.empty((rows * width // 128, 128, 1, 512), dtype=torch.bfloat16, device="cuda")
    compact_ref = torch.empty_like(indices)
    dequantize_paged_kv_dedup_out(pages, indices, owners_ref, out_ref, compact_ref, variant=0)

    owners_v = torch.empty(capacity, dtype=torch.int32, device="cuda")
    out_v = torch.empty_like(out_ref)
    compact_v = torch.empty_like(indices)
    dequantize_paged_kv_dedup_out(pages, indices, owners_v, out_v, compact_v, variant=variant)

    ref_mask = compact_ref >= 0
    v_mask = compact_v >= 0
    assert torch.equal(ref_mask, v_mask)
    if ref_mask.any():
        flat_ref = out_ref.view(-1, 512)[compact_ref[ref_mask].long()]
        flat_v = out_v.view(-1, 512)[compact_v[v_mask].long()]
        assert torch.equal(flat_ref.view(torch.uint16), flat_v.view(torch.uint16))


@pytest.mark.skipif(not _is_gfx936(), reason="requires gfx936 HCU")
@pytest.mark.parametrize("rows,width", [(40, 640), (41, 640), (80, 640), (20, 2176)])
@pytest.mark.parametrize("variant", [2, 5])
def test_dequantize_paged_kv_dedup_variant_bit_exact_and_graph(rows, width, variant):
    assert getattr(kvcache, "DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI", 0) >= 1
    dequantize_paged_kv_dedup_out = kvcache.dequantize_paged_kv_dedup_out
    torch.manual_seed(rows * 100 + width + variant)
    num_pages = 8
    capacity = num_pages * 256
    pages = torch.randint(0, 256, (num_pages, 149760), dtype=torch.uint8, device="cuda")
    # Heavy shared-prefix duplication across rows plus -1 masks and OOB sentinel values.
    base_row = torch.randint(0, capacity, (1, 1, width), dtype=torch.int32, device="cuda")
    indices = base_row.repeat(rows, 1, 1).contiguous()
    indices[:, :, -17:] = -1
    indices[0, 0, 0] = -2
    indices[0, 0, 1] = capacity
    indices[0, 0, 2] = (1 << 31) - 1
    if rows >= 5:
        indices[1::5, :, 10:30] = torch.randint(0, capacity, (len(range(1, rows, 5)), 1, 20), dtype=torch.int32, device="cuda")

    _assert_kv_dedup_matches_ref(pages, indices, variant)

    # Reject invalid variant
    owners_v = torch.empty(capacity, dtype=torch.int32, device="cuda")
    out_v = torch.empty((rows * width // 128, 128, 1, 512), dtype=torch.bfloat16, device="cuda")
    compact_v = torch.empty_like(indices)
    with pytest.raises(RuntimeError):
        dequantize_paged_kv_dedup_out(pages, indices, owners_v, out_v, compact_v, variant=10)

    # HIP Graph capture + multi-replay (large -> small -> all -1) with mutated indices
    if rows == 40 and width == 640 and variant == 5:
        owners_ref = torch.empty(capacity, dtype=torch.int32, device="cuda")
        out_ref = torch.empty_like(out_v)
        compact_ref = torch.empty_like(indices)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            dequantize_paged_kv_dedup_out(pages, indices, owners_v, out_v, compact_v, variant=5)

        cases = [
            torch.randint(0, capacity, indices.shape, dtype=torch.int32, device="cuda"),
            torch.full_like(indices, 7),
            torch.full_like(indices, -1),
        ]
        cases[0][:, :, -5:] = -1
        for case in cases:
            indices.copy_(case)
            dequantize_paged_kv_dedup_out(pages, indices, owners_ref, out_ref, compact_ref, variant=0)
            g.replay()
            m = compact_ref >= 0
            assert torch.equal(m, compact_v >= 0)
            if m.any():
                assert torch.equal(
                    out_ref.view(-1, 512)[compact_ref[m].long()].view(torch.uint16),
                    out_v.view(-1, 512)[compact_v[m].long()].view(torch.uint16),
                )


@pytest.mark.skipif(not _is_gfx936(), reason="requires gfx936 HCU")
def test_dequantize_paged_kv_dedup_variant_edges_and_all_dispatches():
    assert getattr(kvcache, "DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI", 0) >= 1
    torch.manual_seed(777)
    num_pages = 32
    capacity = num_pages * 256
    pages = torch.randint(0, 256, (num_pages, 149760), dtype=torch.uint8, device="cuda")

    # 1. All -1 (unique_cnt == 0), single owner, and all-unique max queue.
    for shape in ((5, 1, 640),):
        _assert_kv_dedup_matches_ref(pages, torch.full(shape, -1, dtype=torch.int32, device="cuda"), 5)
        _assert_kv_dedup_matches_ref(pages, torch.full(shape, 42, dtype=torch.int32, device="cuda"), 5)
        all_unique = torch.arange(5 * 640, dtype=torch.int32, device="cuda").view(shape)
        _assert_kv_dedup_matches_ref(pages, all_unique, 5)
        _assert_kv_dedup_matches_ref(pages, all_unique, 2)

    # 2. Unaligned (4B-aligned, non-16B-aligned) contiguous indices forcing vec4 fallback on even variant=2.
    backing = torch.randint(0, capacity, (5 * 640 + 1,), dtype=torch.int32, device="cuda")
    unaligned = backing[1:].view(5, 1, 640)
    assert (unaligned.data_ptr() & 15) != 0
    _assert_kv_dedup_matches_ref(pages, unaligned, 2)

    # 3. Remaining variant dispatch grid configs (1, 3, 4, 6, 7, 8, 9).
    sample = torch.randint(0, capacity, (10, 1, 640), dtype=torch.int32, device="cuda")
    sample[:, :, -9:] = -1
    for v in (1, 3, 4, 6, 7, 8, 9):
        _assert_kv_dedup_matches_ref(pages, sample, v)


@pytest.mark.skipif(not _is_gfx936(), reason="requires gfx936 HCU")
@pytest.mark.parametrize("pre_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("strided", [False, True])
def test_mhc_combine_rmsnorm_accuracy_and_guards(pre_dtype, strided):
    mhc_combine_rmsnorm = attention.mhc_combine_rmsnorm
    torch.manual_seed(42)
    rows = 40
    if strided:
        backing = torch.randn((rows, 16384 + 64), dtype=torch.bfloat16, device="cuda")
        x_flat = backing[:, :16384]
    else:
        x_flat = torch.randn((rows, 16384), dtype=torch.bfloat16, device="cuda")
    pre = torch.randn((rows, 4), dtype=pre_dtype, device="cuda")
    weight = torch.randn((4096,), dtype=torch.bfloat16, device="cuda")
    eps = 1e-6

    y = mhc_combine_rmsnorm(x_flat, pre, weight, rmsnorm_eps=eps)
    assert y.shape == (rows, 4096) and y.dtype == torch.bfloat16

    # Reference: BF16-rounded 4-stream combine + FP32 RMSNorm * BF16 weight
    x4 = x_flat.view(rows, 4, 4096).float()
    pf = pre.float().unsqueeze(-1)
    combined = (x4 * pf).sum(dim=1).bfloat16().float()
    inv_rms = torch.rsqrt(combined.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref = (combined * inv_rms * weight.float()).bfloat16()
    torch.testing.assert_close(y.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # 3D [rows, 4, 1] pre matches 2D bit-for-bit
    y3 = mhc_combine_rmsnorm(x_flat, pre.unsqueeze(-1), weight, rmsnorm_eps=eps)
    assert torch.equal(y3.view(torch.uint16), y.view(torch.uint16))

    # Empty rows
    y0 = mhc_combine_rmsnorm(x_flat[:0], pre[:0], weight, rmsnorm_eps=eps)
    assert y0.shape == (0, 4096) and y0.dtype == torch.bfloat16

    # Invalid input and float32 eps guards
    with pytest.raises(RuntimeError):
        mhc_combine_rmsnorm(x_flat[:, :4096], pre, weight, rmsnorm_eps=eps)
    for bad_eps in (-1.0, 0.0, 1e-50, 1e40, float("inf"), float("nan")):
        with pytest.raises(RuntimeError):
            mhc_combine_rmsnorm(x_flat, pre, weight, rmsnorm_eps=bad_eps)
