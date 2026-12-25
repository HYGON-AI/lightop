# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GPU CI tests for lightop.attention.csa_gather_compress_fp8 on gfx938."""

import pytest
import torch

from lightop.attention import (
    can_use_csa_gather_compress_fp8,
    csa_gather_compress_fp8,
    is_csa_gather_compress_fp8_prepared,
    prepare_csa_gather_compress_fp8,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _ref_gather_compress_fp8(
    block_last: torch.Tensor,
    block_batch: torch.Tensor,
    pos_start: torch.Tensor,
    in_start: torch.Tensor,
    slots: torch.Tensor,
    inputs: torch.Tensor,
    ring: torch.Tensor,
    ape: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    head_dim: int,
    page_size: int = 64,
):
    """Exact CPU FP32 reference matching gather + softmax-pool + RMSNorm + FP8."""
    nblk = block_last.numel()
    offs = torch.tensor([3, 2, 1, 0], dtype=torch.int64)
    pos = block_last.cpu().to(torch.int64).unsqueeze(1) - offs.unsqueeze(0)  # [B, 4]
    valid = pos >= 0
    safe = pos.clamp(min=0)
    nseq = pos_start.numel()
    batch = block_batch.cpu().to(torch.int64)
    batch = torch.where(batch < 0, batch + nseq, batch).unsqueeze(1).expand_as(pos)

    pstart_c = pos_start.cpu().to(torch.int64)[batch]
    istart_c = in_start.cpu().to(torch.int64)[batch]
    slot_c = slots.cpu().to(torch.int64)[batch].clamp(min=0)
    use_in = safe >= pstart_c
    irow = (istart_c + safe - pstart_c).clamp(0, inputs.shape[0] - 1)
    rrow = (slot_c * 3 + safe % 3).clamp(0, ring.shape[0] * 3 - 1)

    in_c = inputs.cpu()
    ring_c = ring.cpu().reshape(-1, ring.shape[-1])
    gathered = torch.where(use_in.unsqueeze(-1), in_c[irow], ring_c[rrow]).float()
    gathered = gathered * valid.unsqueeze(-1).float()
    # Split into [value_overlap, value_own, score_overlap, score_own]
    vo, vown, so, sown = gathered.split(head_dim, dim=-1)
    vals = torch.cat((vo[:, :2], vown[:, 2:]), dim=1)
    scrs = torch.cat((so[:, :2], sown[:, 2:]), dim=1) + ape.cpu().unsqueeze(0)
    scrs = scrs.masked_fill(~valid.unsqueeze(-1), float("-inf"))
    probs = scrs.softmax(dim=1)
    pooled = (vals * probs).sum(dim=1).to(torch.bfloat16).float()
    rstd = torch.rsqrt((pooled * pooled).mean(dim=-1, keepdim=True) + eps)
    norm = pooled * rstd * weight.cpu().float()

    if head_dim == 512:
        val_bf = norm.to(torch.bfloat16).float()
        clipped = val_bf.clamp(-448.0, 448.0)
        clipped = torch.where(torch.isnan(val_bf), val_bf, clipped)
        return clipped.to(torch.float8_e4m3fn), None

    # D = 128: BF16 -> FWHT -> BF16 -> per-row FP8 + scale
    x = norm.to(torch.bfloat16).float()
    for stage in range(7):
        step = 1 << stage
        x = x.view(nblk, 128 // (2 * step), 2, step)
        x = torch.stack((x[:, :, 0, :] + x[:, :, 1, :], x[:, :, 0, :] - x[:, :, 1, :]), dim=2).reshape(nblk, 128)
    rot = (x * (128.0**-0.5)).to(torch.bfloat16).float()
    has_nan = torch.isnan(rot).any(dim=-1, keepdim=True)
    mx = torch.where(torch.isnan(rot), torch.zeros_like(rot), rot.abs()).amax(dim=-1, keepdim=True).clamp_min(1e-4)
    mx = torch.where(has_nan, torch.full_like(mx, float("nan")), mx)
    scales = (mx / 448.0).squeeze(-1)
    res = rot * (1.0 / (mx / 448.0))
    clipped = res.clamp(-448.0, 448.0)
    res = torch.where(torch.isnan(res), res, clipped)
    return res.to(torch.float8_e4m3fn), scales


@pytest.mark.parametrize("head_dim", [512, 128])
@pytest.mark.parametrize("num_blocks", [0, 1, 7, 17, 128])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
def test_csa_gather_compress_fp8_accuracy_and_edges(
    head_dim: int,
    num_blocks: int,
    idx_dtype: torch.dtype,
    w_dtype: torch.dtype,
) -> None:
    _require_gfx938()
    torch.manual_seed(7100 + head_dim + num_blocks)
    nseq = 4
    ninput = 256
    nslot = 8
    width = 4 * head_dim

    inputs = torch.randn((ninput, width), device="cuda", dtype=torch.bfloat16) * 2.0
    # Test non-contiguous ring stride (extra padding in dim 1)
    ring_base = torch.randn((nslot, 4, width), device="cuda", dtype=torch.bfloat16) * 2.0
    ring = ring_base[:, :3, :]
    in_start = torch.tensor([0, 64, 128, 192], device="cuda", dtype=idx_dtype)
    pos_start = torch.tensor([0, 10, 50, 100], device="cuda", dtype=idx_dtype)
    slots = torch.tensor([1, 2, 3, 4], device="cuda", dtype=idx_dtype)

    # Mix positions: early pos (valid mask with pos<0), ring hits (pos < start),
    # mixed ring+input across the 4-token window, and pure input hits, plus negative batch_rows!
    block_batch = torch.arange(num_blocks, device="cuda", dtype=idx_dtype) % nseq
    block_last = torch.empty((num_blocks,), device="cuda", dtype=idx_dtype)
    if num_blocks > 0:
        for i in range(num_blocks):
            b = i % nseq
            if i == 0:
                block_last[i] = 1  # pos = [-2, -1, 0, 1]: masked invalid tokens!
            elif i == 1:
                block_last[i] = 0  # pos = [-3, -2, -1, 0]
            elif i == 2:
                block_last[i] = int(pos_start[b]) + 1  # straddles ring and input!
            elif i == 3:
                block_last[i] = max(0, int(pos_start[b]) - 1)  # pure ring!
            else:
                block_last[i] = int(pos_start[b]) + (i % 20) * 2 + 1
        if num_blocks >= 5:
            block_batch[4] = -1  # negative batch index

    ape = torch.randn((4, head_dim), device="cuda", dtype=torch.float32) * 0.2
    weight = torch.randn((head_dim,), device="cuda", dtype=w_dtype) * 0.5 + 1.0
    dest_rows = torch.arange(num_blocks, device="cuda", dtype=idx_dtype)

    if head_dim == 512:
        cache = torch.zeros((max(num_blocks, 1), 512), device="cuda", dtype=torch.float8_e4m3fn)
    else:
        page_sz = 32 if num_blocks % 2 == 1 else 64
        num_pages = max((num_blocks + page_sz - 1) // page_sz, 1)
        cache = torch.zeros((num_pages, page_sz * 132), device="cuda", dtype=torch.uint8)

    assert can_use_csa_gather_compress_fp8(
        block_last, block_batch, pos_start, in_start, slots,
        inputs, ring, ape, weight, 1e-6, cache, dest_rows,
        head_dim=head_dim, compress_ratio=2,
    )
    out = csa_gather_compress_fp8(
        block_last, block_batch, pos_start, in_start, slots,
        inputs, ring, ape, weight, 1e-6, cache, dest_rows,
        head_dim=head_dim, compress_ratio=2,
    )
    torch.cuda.synchronize()
    assert out is cache
    if num_blocks == 0:
        return

    ref_fp8, ref_scales = _ref_gather_compress_fp8(
        block_last, block_batch, pos_start, in_start, slots,
        inputs, ring, ape, weight, 1e-6, head_dim,
    )
    if head_dim == 512:
        got = cache[:num_blocks].cpu()
        diff_rate = (got.view(torch.uint8) != ref_fp8.view(torch.uint8)).float().mean().item()
        # Allow at most 1-ULP FP8 rounding differences on <0.1% of elements from rsqrtf vs sqrt
        assert diff_rate <= 1e-3, f"D=512 FP8 diff rate too high: {diff_rate}"
        torch.testing.assert_close(got.float(), ref_fp8.float(), rtol=0.15, atol=1e-2)
    else:
        page_sz = cache.shape[1] // 132
        got_k = torch.empty((num_blocks, 128), dtype=torch.float8_e4m3fn)
        got_s = torch.empty((num_blocks,), dtype=torch.float32)
        c_cpu = cache.cpu()
        for i in range(num_blocks):
            pg, sl = i // page_sz, i % page_sz
            got_k[i] = c_cpu[pg, sl * 128 : (sl + 1) * 128].view(torch.float8_e4m3fn)
            got_s[i] = c_cpu[pg, page_sz * 128 :][sl * 4 : (sl + 1) * 4].view(torch.float32)
        torch.testing.assert_close(got_s, ref_scales, rtol=1e-5, atol=1e-6)
        diff_rate = (got_k.view(torch.uint8) != ref_fp8.view(torch.uint8)).float().mean().item()
        assert diff_rate <= 1e-3, f"D=128 FP8 diff rate too high: {diff_rate}"


@pytest.mark.parametrize("head_dim", [512, 128])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_csa_gather_compress_fp8_oob_dest_and_batch_safe(
    head_dim: int, idx_dtype: torch.dtype
) -> None:
    """Out-of-range dest_rows (-1, >= cache_rows) and batch indices skip safely."""
    _require_gfx938()
    torch.manual_seed(7150 + head_dim)
    nseq, ninput, nslot = 3, 64, 4
    width = 4 * head_dim
    inputs = torch.randn((ninput, width), device="cuda", dtype=torch.bfloat16)
    ring = torch.randn((nslot, 3, width), device="cuda", dtype=torch.bfloat16)
    in_start = torch.tensor([0, 20, 40], device="cuda", dtype=idx_dtype)
    pos_start = torch.tensor([0, 10, 20], device="cuda", dtype=idx_dtype)
    slots = torch.tensor([1, 2, 3], device="cuda", dtype=idx_dtype)
    ape = torch.randn((4, head_dim), device="cuda", dtype=torch.float32) * 0.1
    weight = torch.ones((head_dim,), device="cuda", dtype=torch.float32)

    canary = 0xA5
    if head_dim == 512:
        # Place live cache between prefix and suffix canary rows
        backing = torch.full((12, 512), canary, device="cuda", dtype=torch.uint8)
        cache = backing[2:10].view(torch.float8_e4m3fn)
        cache_rows = 8
    else:
        page_sz = 32
        backing = torch.full((3, page_sz * 132), canary, device="cuda", dtype=torch.uint8)
        cache = backing[1:2]  # 1 page = 32 rows, with prefix/suffix canary pages
        cache_rows = page_sz

    # Mix valid blocks (indices 0, 5) with invalid dest_rows (-1, -7, cache_rows, cache_rows+99)
    # and invalid block_batch_rows (-nseq-1, nseq, nseq+5)
    block_last = torch.tensor([5, 5, 5, 5, 5, 15, 5, 5, 5], device="cuda", dtype=idx_dtype)
    block_batch = torch.tensor([0, 0, 0, 0, 0, 1, -nseq - 1, nseq, nseq + 5], device="cuda", dtype=idx_dtype)
    dest_rows = torch.tensor([2, -1, -7, cache_rows, cache_rows + 99, 5, 0, 1, 3], device="cuda", dtype=idx_dtype)

    csa_gather_compress_fp8(
        block_last, block_batch, pos_start, in_start, slots,
        inputs, ring, ape, weight, 1e-6, cache, dest_rows,
        head_dim=head_dim, compress_ratio=2,
    )
    torch.cuda.synchronize()

    # Prefix & suffix canary regions outside cache must remain 100% intact
    if head_dim == 512:
        assert bool((backing[:2] == canary).all())
        assert bool((backing[10:] == canary).all())
        for r in range(cache_rows):
            if r not in (2, 5):
                assert bool((backing[2 + r] == canary).all())
        ref_fp8, _ = _ref_gather_compress_fp8(
            block_last[[0, 5]], block_batch[[0, 5]], pos_start, in_start, slots,
            inputs, ring, ape, weight, 1e-6, head_dim,
        )
        got = cache[[2, 5]].cpu()
        diff_rate = (got.view(torch.uint8) != ref_fp8.view(torch.uint8)).float().mean().item()
        assert diff_rate <= 1e-3
    else:
        assert bool((backing[0] == canary).all())
        assert bool((backing[2] == canary).all())
        c_cpu = cache.cpu()[0]
        for sl in range(cache_rows):
            if sl not in (2, 5):
                assert bool((c_cpu[sl * 128 : (sl + 1) * 128] == canary).all())
                assert bool((c_cpu[cache_rows * 128 + sl * 4 : cache_rows * 128 + (sl + 1) * 4] == canary).all())
        ref_fp8, ref_s = _ref_gather_compress_fp8(
            block_last[[0, 5]], block_batch[[0, 5]], pos_start, in_start, slots,
            inputs, ring, ape, weight, 1e-6, head_dim,
        )
        for out_i, sl in enumerate((2, 5)):
            got_k = c_cpu[sl * 128 : (sl + 1) * 128].view(torch.float8_e4m3fn)
            got_s = c_cpu[cache_rows * 128 + sl * 4 : cache_rows * 128 + (sl + 1) * 4].view(torch.float32)
            torch.testing.assert_close(got_s, ref_s[out_i : out_i + 1], rtol=1e-5, atol=1e-6)
            diff_rate = (got_k.view(torch.uint8) != ref_fp8[out_i].view(torch.uint8)).float().mean().item()
            assert diff_rate <= 1e-3


@pytest.mark.parametrize("head_dim", [512, 128])
def test_csa_gather_compress_fp8_validation_and_graph(head_dim: int) -> None:
    _require_gfx938()
    prepare_csa_gather_compress_fp8()
    assert is_csa_gather_compress_fp8_prepared()

    nblk = 64
    width = 4 * head_dim
    inputs = torch.randn((256, width), device="cuda", dtype=torch.bfloat16)
    ring_base = torch.randn((8, 4, width), device="cuda", dtype=torch.bfloat16)
    ring = ring_base[:, :3, :]
    bl = torch.arange(nblk, device="cuda", dtype=torch.int64) * 2 + 1
    bb = torch.zeros((nblk,), device="cuda", dtype=torch.int64)
    ps = torch.zeros((1,), device="cuda", dtype=torch.int64)
    ins = torch.zeros((1,), device="cuda", dtype=torch.int64)
    sl = torch.ones((1,), device="cuda", dtype=torch.int64)
    ape = torch.zeros((4, head_dim), device="cuda", dtype=torch.float32)
    w = torch.ones((head_dim,), device="cuda", dtype=torch.float32)
    if head_dim == 512:
        cache = torch.empty((nblk, 512), device="cuda", dtype=torch.float8_e4m3fn)
    else:
        cache = torch.empty((1, 64 * 132), device="cuda", dtype=torch.uint8)
    dr = torch.arange(nblk, device="cuda", dtype=torch.int64)

    assert can_use_csa_gather_compress_fp8(bl, bb, ps, ins, sl, inputs, ring, ape, w, 1e-6, cache, dr, head_dim=head_dim)
    # Invalid ratio, dim, eps, requires_grad
    assert not can_use_csa_gather_compress_fp8(bl, bb, ps, ins, sl, inputs, ring, ape, w, 1e-6, cache, dr, head_dim=head_dim, compress_ratio=4)
    assert not can_use_csa_gather_compress_fp8(bl, bb, ps, ins, sl, inputs, ring, ape, w, 0.0, cache, dr, head_dim=head_dim)
    assert not can_use_csa_gather_compress_fp8(bl, bb, ps, ins, sl, inputs.clone().requires_grad_(True), ring, ape, w, 1e-6, cache, dr, head_dim=head_dim)

    # Strided overlap detection: place cache inside ring's physical span AFTER ring.numel() * 2
    # ring_base is (8, 4, width), ring = ring_base[:, :3, :] has numel = 24 * width,
    # while physical span covers [0, 31 * width). Slot ring_base[6, 3, :] starts at 27 * width!
    if head_dim == 512:
        overlap_cache = ring_base[6, 3, :].view(torch.uint8).reshape(8, 512).view(torch.float8_e4m3fn)
    else:
        overlap_cache = ring_base[6:, :, :].reshape(-1).view(torch.uint8)[: 32 * 132].reshape(1, 32 * 132)
    assert not can_use_csa_gather_compress_fp8(bl, bb, ps, ins, sl, inputs, ring, ape, w, 1e-6, overlap_cache, dr, head_dim=head_dim)

    # CUDA Graph capture, replay #1, then in-place mutate inputs + metadata and replay #2
    ref1 = csa_gather_compress_fp8(bl, bb, ps, ins, sl, inputs, ring, ape, w, 1e-6, cache.clone(), dr, head_dim=head_dim)
    g_cache = torch.zeros_like(cache)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        csa_gather_compress_fp8(bl, bb, ps, ins, sl, inputs, ring, ape, w, 1e-6, g_cache, dr, head_dim=head_dim)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(g_cache.view(torch.uint8), ref1.view(torch.uint8), rtol=0, atol=0)

    # Mutate inputs, ring, block_last, and permute dest_rows in place
    inputs.copy_(torch.randn_like(inputs) * 1.5)
    ring.copy_(torch.randn_like(ring) * 1.5)
    bl.copy_(torch.arange(nblk, device="cuda", dtype=torch.int64) * 2 + 5)
    dr.copy_(torch.arange(nblk - 1, -1, -1, device="cuda", dtype=torch.int64))
    g_cache.zero_()
    g.replay()
    ref2 = csa_gather_compress_fp8(bl, bb, ps, ins, sl, inputs, ring, ape, w, 1e-6, torch.zeros_like(cache), dr, head_dim=head_dim)
    torch.cuda.synchronize()
    torch.testing.assert_close(g_cache.view(torch.uint8), ref2.view(torch.uint8), rtol=0, atol=0)
    assert not torch.equal(ref1.view(torch.uint8), ref2.view(torch.uint8))
