# SPDX-License-Identifier: Apache-2.0
"""Four-stream iHC. Prepare packed gates and LUT before graph capture."""

import math

import torch
import triton
import triton.language as tl

from .topk_mla import _validate


def ihc_pack_gate(weight):
    """Pack the first eight FP32 projection rows as high and low BF16 limbs."""
    if (
        weight.ndim != 2
        or weight.size(0) < 8
        or weight.size(1) != 28672
        or weight.dtype != torch.float32
    ):
        raise ValueError("expected FP32 gate weights [>=8,28672]")
    hi = weight[:8].bfloat16()
    lo = (weight[:8] - hi.float()).bfloat16()
    return torch.cat((hi.T, lo.T), dim=1).contiguous()


def ihc_clamp_table(device):
    """Exact BF16 map for the optional 50000*tanh post clamp."""
    bits = torch.arange(65536, dtype=torch.int32, device=device).short()
    x = bits.view(torch.bfloat16).float()
    mapped = (50000.0 * torch.tanh(x / 50000.0)).bfloat16().view(torch.int16)
    if not torch.equal(bits.view(2, -1)[:, :17781], mapped.view(2, -1)[:, :17781]):
        raise RuntimeError("device does not preserve the BF16 identity interval")
    return mapped.view(torch.uint16)


@triton.jit
def _post_gate(
    R,
    X,
    G,
    Y,
    Lut,
    Weight,
    Part,
    Rms,
    T: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    SW: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    CLAMP: tl.constexpr,
):
    tile, split = tl.program_id(0), tl.program_id(1)
    t = tile * BM + tl.arange(0, BM)
    lanes = tl.arange(0, 16)
    offsets = split * SW + tl.arange(0, BK)
    dots = tl.full((BM, 16), 0, tl.float32)
    squares = tl.full((BM, BK), 0, tl.float32)
    mix = tl.load(G + t * 4 + split // (7168 // SW), t < T, 0)[:, None]
    for j in range(SW // BK):
        r = tl.load(
            R + t[:, None] * WIDTH + offsets[None, :],
            (t[:, None] < T) & (offsets[None, :] < WIDTH),
            0,
        )
        # The verify split fits in one residual stream. Compute its start once
        # and give each lane a consecutive feature within the stream.
        column = (split % (7168 // SW)) * SW + j * BK + tl.arange(0, BK)
        dx = tl.load(X + t[:, None] * 7168 + column[None, :], (t[:, None] < T), 0)
        x = (r.to(tl.float32) + dx.to(tl.float32) * mix).to(tl.bfloat16)
        if CLAMP:
            u = x.to(tl.uint16, bitcast=True).to(tl.uint32)
            # ihc_clamp_table verifies the BF16 identity interval on this device.
            # Only lanes outside it need to fetch a replacement from the exact Torch table.
            mag = u & 32767
            outside = tl.max(tl.reshape(mag, (BM * BK,)), 0) > 17780
            if outside:
                slow = mag > 17780
                mapped = tl.load(Lut + u, mask=slow, other=0)
                bits = tl.where(slow, mapped, u.to(tl.uint16))
                x = bits.to(tl.bfloat16, bitcast=True)
        tl.store(
            Y + t[:, None] * WIDTH + offsets[None, :],
            x,
            (t[:, None] < T) & (offsets[None, :] < WIDTH),
        )
        w = tl.load(Weight + offsets[:, None] * 16 + lanes[None, :], offsets[:, None] < WIDTH, 0)
        dots = tl.dot(x, w, dots)
        xf = x.to(tl.float32)
        squares += xf * xf
        offsets += BK
    hi, lo = tl.split(tl.permute(tl.reshape(dots, (BM, 2, 8)), (0, 2, 1)))
    row = t * SPLITS + split
    tl.store(Part + row[:, None] * 8 + tl.arange(0, 8)[None, :], hi + lo, t[:, None] < T)
    tl.store(Rms + row, tl.sum(squares, 1), t < T)


@triton.jit
def _ihc_pre_finish(
    X,
    Partial,
    Rms,
    Scale,
    Base,
    Layer,
    Post,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    SPAD: tl.constexpr,
    BLOCK: tl.constexpr,
    RMS_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    MULT: tl.constexpr,
    SPLIT_MAJOR: tl.constexpr = False,
    TILE_FIRST: tl.constexpr = False,
    GATHER_GATE: tl.constexpr = False,
):
    t, tile = (
        (tl.program_id(1), tl.program_id(0)) if TILE_FIRST else (tl.program_id(0), tl.program_id(1))
    )
    sp = tl.arange(0, SPAD)
    rows = tl.arange(0, 8)
    if SPLIT_MAJOR:
        m = tl.load(
            Partial + (t * SPLITS + sp[:, None]) * 8 + rows[None, :], sp[:, None] < SPLITS, 0
        )
        reduced = tl.sum(m, axis=0)
    else:
        m = tl.load(
            Partial + (t * SPLITS + sp[None, :]) * 8 + rows[:, None], sp[None, :] < SPLITS, 0
        )
        reduced = tl.sum(m, axis=1)
    sums = tl.load(Rms + t * SPLITS + sp, sp < SPLITS, 0)
    inv = tl.rsqrt(tl.sum(sums) / (4 * D) + RMS_EPS)
    dot = reduced * inv
    scales = tl.load(Scale + (rows >= 4).to(tl.int32))
    if GATHER_GATE:
        d = tile * BLOCK + tl.arange(0, BLOCK)
        # Start the four residual reads while the wave is computing the gates.
        # Each stream still enters the FP32 accumulation in its original order.
        x0 = tl.load(X + (t * 4 + 0) * D + d, d < D, 0).to(tl.float32)
        x1 = tl.load(X + (t * 4 + 1) * D + d, d < D, 0).to(tl.float32)
        x2 = tl.load(X + (t * 4 + 2) * D + d, d < D, 0).to(tl.float32)
        x3 = tl.load(X + (t * 4 + 3) * D + d, d < D, 0).to(tl.float32)
    gates = tl.sigmoid(dot * scales + tl.load(Base + rows))
    if tile == 0:
        tl.store(Post + t * 4 + rows - 4, gates * MULT, rows >= 4)
    if not GATHER_GATE:
        d = tile * BLOCK + tl.arange(0, BLOCK)
    y = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(4):
        if GATHER_GATE:
            # Each residual stream uses one of the eight already-computed gates.
            gate = tl.gather(gates, tl.full((1,), i, tl.int32), 0) + HC_EPS
        else:
            gate = tl.sum(tl.where(rows == i, gates, 0.0)) + HC_EPS
        if GATHER_GATE:
            if i == 0:
                x = x0
            elif i == 1:
                x = x1
            elif i == 2:
                x = x2
            else:
                x = x3
        else:
            x = tl.load(X + (t * 4 + i) * D + d, d < D, 0).to(tl.float32)
        y += gate * x
    tl.store(Layer + t * D + d, y, d < D)


@triton.jit
def _post(x, r, g, y, table, width: tl.constexpr, clamp: tl.constexpr, masked: tl.constexpr):
    row = tl.program_id(1)
    d = tl.program_id(0) * width + tl.arange(0, width)
    h = row * 4 + tl.arange(0, 4)
    i = h[:, None] * 7168 + d[None, :]
    dx = tl.load(x + row * 7168 + d).to(tl.float32)
    gate = tl.load(g + h)
    residual = tl.load(r + i).to(tl.float32)
    v = (residual + gate[:, None] * dx[None, :]).to(tl.bfloat16)
    if clamp:
        bits = v.to(tl.uint16, bitcast=True).to(tl.uint32)
        large = (bits & 32767) > 17780
        if masked:
            result = tl.where(large, tl.load(table + bits, large, 0), bits.to(tl.uint16))
        else:
            result = bits.to(tl.uint16)
            if tl.max(tl.reshape(large.to(tl.int32), (width * 4,)), 0):
                result = tl.load(table + bits)
        v = result.to(tl.bfloat16, bitcast=True)
    tl.store(y + i, v)


def _check(x, residual, post, table, *extra):
    m = x.shape[0]
    if not 1 <= m <= 192:
        raise ValueError("expected 1 to 192 decode rows")
    lut = () if table is None else ((table, torch.uint16, (65536,)),)
    _validate(
        x,
        (x, torch.bfloat16, (m, 7168)),
        (residual, torch.bfloat16, (m, 4, 7168)),
        (post, torch.float32, (m, 4, 1)),
        *lut,
        *extra,
    )
    return m


def ihc_post(x, residual, post, *, table=None, width=512, masked=False):
    """BF16 residual update, then optional soft clamp using ihc_clamp_table."""
    m = _check(x, residual, post, table)
    if width not in (256, 512, 1024):
        raise ValueError("invalid post width")
    y = torch.empty_like(residual)
    with torch.cuda.device(x.device):
        _post[(7168 // width, m)](
            x,
            residual,
            post,
            y,
            table if table is not None else y,
            width,
            table is not None,
            masked,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return y


def ihc_post_pre(
    x,
    residual,
    post,
    packed,
    scale,
    base,
    rms_eps=1e-5,
    hc_eps=1e-6,
    magnitude=2.0,
    *,
    table=None,
    split=None,
    block=1024,
):
    """Return BF16 residual, BF16 layer input and FP32 post gates.

    Inputs are BF16 [M,7168], BF16 [M,4,7168], FP32 [M,4,1],
    ihc_pack_gate output, FP32 scale [2] and base [8].
    """
    m = _check(
        x,
        residual,
        post,
        table,
        (packed, torch.bfloat16, (28672, 16)),
        (scale, torch.float32, (2,)),
        (base, torch.float32, (8,)),
    )
    # Shorter gate reductions win with the LUT enabled on 48-row gfx946.
    tuned = (
        split is None
        and table is not None
        and m == 48
        and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx946"
    )
    if split is None:
        split = 256 if tuned else 128
    if (
        split not in (64, 128, 256, 512)
        or block not in (512, 1024, 2048)
        or not rms_eps
        or any(not math.isfinite(v) or v < 0 for v in (rms_eps, hc_eps, magnitude))
    ):
        raise ValueError("invalid iHC configuration")
    parts = 28672 // split
    updated = torch.empty_like(residual)
    layer = torch.empty_like(x)
    gates = torch.empty_like(post)
    partial = post.new_empty((m, parts, 8))
    rms = post.new_empty((m, parts))
    with torch.cuda.device(x.device):
        _post_gate[(triton.cdiv(m, 16), parts)](
            residual,
            x,
            post,
            updated,
            table if table is not None else updated,
            packed,
            partial,
            rms,
            m,
            28672,
            parts,
            split,
            16,
            128 if tuned else 64,
            table is not None,
            num_warps=1,
            enable_fp_fusion=False,
        )
        _ihc_pre_finish[(m, triton.cdiv(7168, block))](
            updated,
            partial,
            rms,
            scale,
            base,
            layer,
            gates,
            7168,
            parts,
            triton.next_power_of_2(parts),
            block,
            rms_eps,
            hc_eps,
            magnitude,
            SPLIT_MAJOR=tuned,
            GATHER_GATE=True,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return updated, layer, gates
