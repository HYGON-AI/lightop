# SPDX-License-Identifier: Apache-2.0
"""iHC gate mixing, RMSNorm and TP4 per-token INT8 publication on gfx938."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._jit import gfx938, tensor

# Limit polling to one CTA per CU on a TP group with at least 64 CUs per rank.
# Use the remaining space for FP32 scales, aligned before the next slot.
_ROW_CAPACITY = 64
_ROW_SLOT_BYTES = 3 * _ROW_CAPACITY * 7168 + 256


@triton.jit
def _ihc_publish_row(
    addr,
    token,
    epoch,
    RANK: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
    PLANE: tl.constexpr,
):
    # The release is issued by one wave. Drain every wave's global stores
    # before publishing the row on gfx938, including the FP32 scale.
    lane = tl.arange(0, 512)
    remote = addr + 2 * SLOT_BYTES + (token * 32 + PLANE + RANK) * 4
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0); v_mov_b32 $0, $1",
        constraints="=v,v,~{memory}",
        args=[epoch],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )
    tl.debug_barrier()
    # Eight wave64s cover the 512 indices once. Lanes 0..3 each publish
    # one distinct flag, using the gfx938 system release sequence without
    # the generic tensor atomic's duplicate-address handling.
    tl.inline_asm_elementwise(
        """
        v_cmp_gt_u32_e32 vcc, 4, $3
        s_and_saveexec_b64 vcc, vcc
        s_waitcnt vmcnt(0) lgkmcnt(0)
        global_atomic_swap $1, $2, off
        s_mov_b64 exec, vcc
        v_mov_b32 $0, $2
        """,
        constraints="=v,v,v,v,~{vcc},~{scc},~{memory}",
        args=[remote, epoch + tl.full((512,), 0, tl.uint32), lane],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )
    tl.debug_barrier()


@triton.jit
def _ihc_acquire_row(ready, epoch):
    # Acquire in each wave. On gfx938 a scalar Triton atomic in a
    # loop can let waves 1..7 read the previous contents of this slot.
    # Match the system acquire sequence and compare modulo 2**32:
    # the peer may already be one epoch ahead when we start polling.
    tl.inline_asm_elementwise(
        """
        1:
        global_load_dword $0, $1, off glc
        s_waitcnt vmcnt(0)
        v_sub_u32_e32 $0, $0, $2
        v_cmp_gt_i32_e32 vcc, 0, $0
        s_cbranch_vccnz 1b
        buffer_wbinvl1_vol
        """,
        constraints="=&v,v,v,~{vcc},~{memory}",
        args=[ready.to(tl.int64), epoch],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )
    tl.debug_barrier()


@triton.jit
def _ihc_pull_row(
    Peers,
    flags,
    slot,
    epoch,
    token,
    OutQ,
    OutS,
    OutBF16,
    RANK: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    BF16: tl.constexpr,
    Q: tl.constexpr,
    PLANE: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    # Each of eight waves polls all four notifications, including our own.
    # A single acquire per wave precedes the three independent peer reads.
    c = tl.arange(0, BLOCK_D)
    _ihc_acquire_row(
        flags + PLANE + (tl.arange(0, 512) % 4), epoch + tl.full((512,), 0, tl.uint32)
    )
    for j in tl.static_range(1, 4):
        peer = (RANK + j) % 4
        addr = tl.load(Peers + peer) + slot
        src = tl.multiple_of(addr.to(tl.pointer_type(tl.int8)), 16)
        row = OUTPUT_STRIDE * peer + token
        if BF16:
            bf = src.to(tl.pointer_type(tl.bfloat16))
            x = tl.load(bf + token * D + c, c < D, 0)
            tl.store(OutBF16 + row * D + c, x, c < D)
        if Q and BF16:
            # The indexer already needs the BF16 payload. Reconstruct the
            # exact INT8 operand from those bits and the producer's absmax.
            amax = tl.load(
                (src + 3 * CAPACITY * D).to(tl.pointer_type(tl.float32)) + token
            )
            q = libdevice.nearbyint(x.to(tl.float32) * (127.0 / amax)).to(tl.int8)
            tl.store(OutQ + row * D + c, q, c < D)
            tl.store(OutS + row, amax / 127.0)
        elif Q:
            qsrc = src + 2 * CAPACITY * D
            other = tl.load(qsrc + token * D + c, c < D, 0)
            ss = tl.load((qsrc + CAPACITY * D).to(tl.pointer_type(tl.float32)) + token)
            tl.store(OutQ + row * D + c, other, c < D)
            tl.store(OutS + row, ss)


@triton.jit
def _ihc_finish_rms_quant_1pass(
    X,
    Partial,
    Squares,
    Scale,
    Base,
    RmsW,
    OutBF16,
    OutQ,
    OutS,
    Post,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
    SPAD: tl.constexpr,
    EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    MULT: tl.constexpr,
    RMS_EPS: tl.constexpr,
    GATHER_ABSMAX: tl.constexpr,
    Bf16Slot=None,
    Peers=None,
    RANK: tl.constexpr = 0,
    SLOT_BYTES: tl.constexpr = 0,
    GATHER_BF16: tl.constexpr = False,
    TILE_ROWS: tl.constexpr = 6,
    OUTPUT_STRIDE: tl.constexpr = 6,
    ROW_CAPACITY: tl.constexpr = 0,
    SPLIT_BF16: tl.constexpr = False,
    RowEpoch=None,
):
    # Resolve the producer slot on device on each replay. Both planes are
    # contiguous and the register layout for the RMS reduction stays intact.
    if Bf16Slot is not None:
        # Keep the static aligned base pointers and the same vectorization
        # as the single-slot producer; indirect BF16 stores change RMS bits.
        offset = tl.where(tl.load(Bf16Slot) == OutBF16.to(tl.int64), 0, 131072)
        OutBF16 += tl.multiple_of(offset // 2, 16)
        if not GATHER_ABSMAX:
            OutQ += tl.multiple_of(offset, 16)
        OutS += offset // 4
    elif OutS is None:
        ptr = tl.load(OutQ)
        OutQ = tl.multiple_of(ptr.to(tl.pointer_type(tl.int8)), 16)
        OutS = (ptr + 6 * D).to(tl.pointer_type(tl.float32))
    token = tl.program_id(0)
    if Peers is not None:
        # The original ring assigns one receiver per remote plane.
        # The larger ring has one producer per row. It pulls INT8, or
        # reconstructs it locally if the remote payload is BF16 + absmax.
        # A small grid can delegate the BF16 pull to one extra CTA.
        # Each 128 B row holds INT8 notifications [0:4], local epochs
        # [4:11] and independent early BF16 notifications [12:16].
        worker = token // TILE_ROWS
        token = token % TILE_ROWS
        me = tl.load(Peers + RANK)
        flags = (me + 2 * SLOT_BYTES).to(tl.pointer_type(tl.int32)) + token * 32
        if RowEpoch is None:
            old = tl.load(flags + 4 + worker, volatile=True)
        else:
            old = RowEpoch
        epoch = old.to(tl.uint32) + 1
        slot = (old & 1) * SLOT_BYTES
        slot_rows: tl.constexpr = ROW_CAPACITY if ROW_CAPACITY else 6
        q_offset: tl.constexpr = 2 * slot_rows * D if ROW_CAPACITY or GATHER_BF16 else 0
        if SPLIT_BF16:
            if worker > 0:
                _ihc_pull_row(
                    Peers,
                    flags,
                    slot,
                    epoch,
                    token,
                    OutQ,
                    OutS,
                    OutBF16,
                    RANK,
                    D,
                    BLOCK_D,
                    OUTPUT_STRIDE,
                    True,
                    False,
                    12,
                    ROW_CAPACITY,
                )
                tl.store(flags + 4 + worker, epoch.to(tl.int32))
                return
        elif not ROW_CAPACITY and worker > 0:
            group = (worker - 1) % 3 + 1 if GATHER_BF16 else worker
            peer = (RANK + group) % 4
            bf_plane = (worker < 4) & GATHER_BF16
            ready = flags + peer + tl.where(bf_plane, 12, 0)
            src = tl.multiple_of(
                (tl.load(Peers + peer) + slot).to(tl.pointer_type(tl.int8)), 16
            )
            _ihc_acquire_row(ready, epoch)
            c = tl.arange(0, BLOCK_D)
            row = OUTPUT_STRIDE * peer + token
            if bf_plane:
                bf = src.to(tl.pointer_type(tl.bfloat16))
                value = tl.load(bf + token * D + c, c < D, 0)
                tl.store(OutBF16 + row * D + c, value, c < D)
            else:
                qsrc = src + q_offset
                other = tl.load(qsrc + token * D + c, c < D, 0)
                scales = (qsrc + 6 * D).to(tl.pointer_type(tl.float32))
                ss = tl.load(scales + token)
                tl.store(OutQ + row * D + c, other, c < D)
                tl.store(OutS + row, ss)
            tl.store(flags + 4 + worker, epoch.to(tl.int32))
            return
        writers = tl.arange(0, 512)
        targets = tl.load(Peers + writers, writers < 4, 0)
    split = tl.arange(0, SPAD)
    gate = tl.arange(0, 8)
    partial = tl.load(
        Partial + (token * SPLITS + split[:, None]) * 8 + gate[None, :],
        split[:, None] < SPLITS,
        0.0,
    )
    squares = tl.load(Squares + token * SPLITS + split, split < SPLITS, 0.0)
    inv = tl.rsqrt(tl.sum(squares, 0) / (4 * D) + EPS)
    logits = tl.sum(partial, 0) * inv
    scale = tl.load(Scale + (gate >= 4).to(tl.int32))
    gates = tl.sigmoid(logits * scale + tl.load(Base + gate))
    tl.store(Post + token * 4 + gate - 4, gates * MULT, gate >= 4)

    w0 = tl.sum(tl.where(gate == 0, gates, 0.0), 0) + HC_EPS
    w1 = tl.sum(tl.where(gate == 1, gates, 0.0), 0) + HC_EPS
    w2 = tl.sum(tl.where(gate == 2, gates, 0.0), 0) + HC_EPS
    w3 = tl.sum(tl.where(gate == 3, gates, 0.0), 0) + HC_EPS

    col = tl.arange(0, BLOCK_D)
    mask = col < D
    base_x = X + token * 4 * D
    v = (
        (
            tl.load(base_x + col, mask, 0.0).to(tl.float32) * w0
            + tl.load(base_x + D + col, mask, 0.0).to(tl.float32) * w1
            + tl.load(base_x + 2 * D + col, mask, 0.0).to(tl.float32) * w2
            + tl.load(base_x + 3 * D + col, mask, 0.0).to(tl.float32) * w3
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    v = tl.where(mask, v, 0.0)
    rstd = tl.rsqrt(tl.sum(v * v, 0) / D + RMS_EPS)
    rw = tl.load(RmsW + col, mask, 0.0).to(tl.float32)
    normed = (v * rstd * rw).to(tl.bfloat16)
    if GATHER_BF16:
        # The CSA indexer needs BF16. Start pulling this plane while the
        # producers compute absmax and quantize the projection operand.
        # Preserve the 16 B alignment in bytes before casting to BF16.
        aligned = tl.multiple_of((me + slot).to(tl.pointer_type(tl.int8)), 16)
        bf_dst = aligned.to(tl.pointer_type(tl.bfloat16))
        tl.store(bf_dst + token * D + col, normed, mask)
        if not ROW_CAPACITY or SPLIT_BF16:
            _ihc_publish_row(targets, token, epoch, RANK, SLOT_BYTES, 12)
        tl.store(OutBF16 + (OUTPUT_STRIDE * RANK + token) * D + col, normed, mask)
    else:
        tl.store(OutBF16 + token * D + col, normed, mask)

    nf = tl.where(mask, normed.to(tl.float32), 0.0)
    absmax = tl.maximum(tl.max(tl.abs(nf), axis=0), 1e-10)
    if GATHER_ABSMAX:
        # Keep a local byte-wide store: dropping it changes Triton's vector
        # layout and the RMS reduction tree on gfx938. These bytes are only
        # scratch. Peers read the original BF16 values and FP32 absmax.
        hi = (normed.to(tl.uint16, bitcast=True) >> 8).to(tl.uint8)
        tl.store(OutQ + token * D + col, hi, mask)
        tl.store(OutS + token, absmax)
    else:
        qscale = absmax / 127.0
        # Match the projection quantizer's nearest-even rounding.
        qc = libdevice.nearbyint(nf * (127.0 / absmax)).to(tl.int8)
        if Peers is not None:
            # N+1 cannot be published until this rank has consumed every
            # row of N. Therefore all readers have finished N before this
            # producer can reuse its slot at N+2 on the serial model stream.
            local = tl.multiple_of(
                (me + slot + q_offset).to(tl.pointer_type(tl.int8)), 16
            )
            scale_ptr = (local + slot_rows * D).to(tl.pointer_type(tl.float32)) + token
            if ROW_CAPACITY and GATHER_BF16 and not SPLIT_BF16:
                tl.store(scale_ptr, absmax)
            else:
                tl.store(local + token * D + col, qc, mask)
                tl.store(scale_ptr, qscale)
            _ihc_publish_row(targets, token, epoch, RANK, SLOT_BYTES, 0)
            tl.store(flags + 4, epoch.to(tl.int32))
            tl.store(OutQ + (OUTPUT_STRIDE * RANK + token) * D + col, qc, mask)
            tl.store(OutS + OUTPUT_STRIDE * RANK + token, qscale)
            if ROW_CAPACITY:
                if not SPLIT_BF16:
                    # A subsequent graph might assign a BF16 receiver to
                    # this row. Keep its next epoch and slot in lockstep.
                    tl.store(flags + 5, epoch.to(tl.int32))
                _ihc_pull_row(
                    Peers,
                    flags,
                    slot,
                    epoch,
                    token,
                    OutQ,
                    OutS,
                    OutBF16,
                    RANK,
                    D,
                    BLOCK_D,
                    OUTPUT_STRIDE,
                    GATHER_BF16 and not SPLIT_BF16,
                    True,
                    0,
                    ROW_CAPACITY,
                )
        else:
            tl.store(OutQ + token * D + col, qc, mask)
            tl.store(OutS + token, qscale)


@triton.jit
def _ihc_finish_rms_quant_persistent(
    X,
    Partial,
    Squares,
    Scale,
    Base,
    RmsW,
    OutBF16,
    OutQ,
    OutS,
    Post,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
    SPAD: tl.constexpr,
    EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    MULT: tl.constexpr,
    RMS_EPS: tl.constexpr,
    Peers,
    RANK: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
    GATHER_BF16: tl.constexpr,
    ROWS: tl.constexpr,
    CAPACITY: tl.constexpr,
    STRIDE: tl.constexpr,
):
    # Each resident CTA owns one physical slot row on every rank. Only
    # active rows advance their epoch, including a partial last iteration.
    lane = tl.program_id(0)
    me = tl.load(Peers + RANK)
    flags = (me + 2 * SLOT_BYTES).to(tl.pointer_type(tl.int32)) + lane * 32
    old = tl.load(flags + 4, volatile=True).to(tl.uint32)
    for i in tl.range(0, tl.cdiv(ROWS - lane, STRIDE), num_stages=1):
        start = i * STRIDE
        _ihc_finish_rms_quant_1pass(
            X + start * 4 * D,
            Partial + start * SPLITS * 8,
            Squares + start * SPLITS,
            Scale,
            Base,
            RmsW,
            OutBF16 + start * D,
            OutQ + start * D,
            OutS + start,
            Post + start * 4,
            D,
            BLOCK_D,
            SPLITS,
            SPAD,
            EPS,
            HC_EPS,
            MULT,
            RMS_EPS,
            False,
            None,
            Peers,
            RANK,
            SLOT_BYTES,
            GATHER_BF16,
            STRIDE,
            ROWS,
            CAPACITY,
            False,
            (old + i.to(tl.uint32)).to(tl.int32),
        )
        # Complete this row's remote reads before any wave publishes the
        # next epoch. The other slot remains live for slower peers.
        tl.debug_barrier()


def finish_gather(
    residual,
    partial,
    squares,
    scale,
    base,
    rms_weight,
    rms_eps,
    hc_eps,
    magnitude,
    rms_norm_eps,
    *,
    out_bf16=None,
    gather_quant=None,
    gather_destination=None,
    fused_gather=None,
    fused_absmax=False,
):
    """Consume local partials and publish into a group-owned, prevalidated workspace.

    The caller must order identical calls on a single stream on all four ranks.
    A device destination refers to two consecutive 128 KiB registered slots.
    """
    dim, splits = 7168, 28
    if not gfx938(residual) or residual.ndim != 2:
        raise ValueError("Expected gfx938 iHC input")
    tokens = residual.size(0)
    # Only the rotating destination has a fixed six-row plane layout.
    if not 0 < tokens <= (2**31 - 1) // (4 * dim) or (
        gather_destination is not None and tokens != 6
    ):
        raise ValueError("Unsupported row count for the chosen iHC transport")
    d = residual.device
    if fused_absmax and fused_gather is None:
        raise ValueError("Fused absmax requires a TP4 row workspace")
    if not (
        tensor(residual, d, torch.bfloat16, (tokens, 4 * dim), 16)
        and tensor(partial, d, torch.float32, (tokens, splits, 8))
        and tensor(squares, d, torch.float32, (tokens, splits))
        and tensor(rms_weight, d, torch.bfloat16, (dim,))
        and all(
            isinstance(t, torch.Tensor)
            and t.ndim == 1
            and t.numel() >= n
            and tensor(t, d, torch.float32, t.shape)
            for t, n in ((scale, 2), (base, 8))
        )
        and any(t is not None for t in (gather_quant, gather_destination, fused_gather))
    ):
        raise ValueError("Invalid iHC gather input")
    peers, rank, slot_bytes = None, 0, 0
    gather_bf16 = gather_absmax = False
    row_capacity = 0
    if fused_gather is not None:
        peers, rank, slot_bytes, gather_bf16 = fused_gather
        if type(slot_bytes) is int and slot_bytes == _ROW_SLOT_BYTES:
            if torch.cuda.get_device_properties(d).multi_processor_count < 64:
                raise ValueError("iHC row-wise gather exceeds the resident grid budget")
            row_capacity = _ROW_CAPACITY
        if not (
            gather_destination is None
            and gather_quant is None
            and out_bf16 is None
            and tensor(peers, d, torch.int64, (4,), 8)
            and type(rank) is int
            and 0 <= rank < 4
            and type(gather_bf16) is bool
            and (not fused_absmax or (row_capacity and gather_bf16))
            and (row_capacity or slot_bytes == (18 if gather_bf16 else 6) * dim + 128)
        ):
            raise ValueError("Invalid iHC TP4 gather workspace")
        out_q = residual.new_empty((4 * tokens, dim), dtype=torch.int8)
        out_s = residual.new_empty((4 * tokens, 1), dtype=torch.float32)
    else:
        if gather_destination is not None and not tensor(
            gather_destination, d, torch.int64, (1,), 8
        ):
            raise ValueError("Invalid iHC IPC destination")
        if gather_quant is None:
            out_q, out_s = gather_destination, None
        else:
            out_q, out_s = gather_quant
            gather_absmax = out_q is None
            if not (
                (tokens == 6 or not gather_absmax)
                and (gather_absmax or tensor(out_q, d, torch.int8, (tokens, dim), 16))
                and tensor(out_s, d, torch.float32, (tokens, 1), 4)
                and (
                    out_bf16 is not None
                    or (gather_destination is None and not gather_absmax)
                )
            ):
                raise ValueError("Invalid iHC quantization planes")
            if gather_absmax:
                out_q = residual.new_empty((tokens, dim), dtype=torch.int8)
    if out_bf16 is None:
        out_bf16 = residual.new_empty((4 * tokens if gather_bf16 else tokens, dim))
    elif not tensor(out_bf16, d, torch.bfloat16, (tokens, dim), 16):
        raise ValueError("Invalid iHC BF16 output buffer")
    post = torch.empty((tokens, 4), device=residual.device, dtype=torch.float32)
    with torch.cuda.device(residual.device):
        if row_capacity and tokens > row_capacity:
            # Spread a partial last wave of rows over the entire loop. For
            # example 65 rows use 33 CTAs, each with at most two iterations.
            blocks = triton.cdiv(tokens, triton.cdiv(tokens, row_capacity))
            _ihc_finish_rms_quant_persistent[(blocks,)](
                residual,
                partial,
                squares,
                scale,
                base,
                rms_weight,
                out_bf16,
                out_q,
                out_s,
                post,
                dim,
                triton.next_power_of_2(dim),
                splits,
                triton.next_power_of_2(splits),
                rms_eps,
                hc_eps,
                magnitude,
                rms_norm_eps,
                peers,
                rank,
                slot_bytes,
                gather_bf16,
                tokens,
                row_capacity,
                blocks,
                num_warps=8,
                enable_fp_fusion=False,
            )
            return out_bf16, post, out_q, out_s
        # Reuse the registered six-row slots on the capture stream. Each
        # slot row has independent epochs. Bound the polling grid to the
        # original resident CTA count even with a large request batch.
        # Explicit planes are sized for the full batch and need no polling.
        tile = 6 if peers is not None and not row_capacity else tokens
        # Small grids benefit from a dedicated early BF16 receiver. As
        # the links fill, send BF16 + absmax and omit the INT8 transfer.
        split_bf16 = bool(
            gather_bf16 and not fused_absmax and 4 * tokens <= row_capacity
        )
        for start in range(0, tokens, tile):
            count = min(tokens - start, tile)
            if row_capacity:
                workers = 2 if split_bf16 else 1
            else:
                workers = 7 if gather_bf16 else 4
            blocks = workers * count if peers is not None else count
            _ihc_finish_rms_quant_1pass[(blocks,)](
                residual[start:],
                partial[start:],
                squares[start:],
                scale,
                base,
                rms_weight,
                out_bf16[start:],
                out_q[start:] if peers is not None else out_q,
                out_s[start:] if peers is not None else out_s,
                post[start:],
                dim,
                triton.next_power_of_2(dim),
                splits,
                triton.next_power_of_2(splits),
                rms_eps,
                hc_eps,
                magnitude,
                rms_norm_eps,
                gather_absmax,
                gather_destination if gather_quant is not None else None,
                peers,
                rank,
                slot_bytes,
                gather_bf16,
                count,
                tokens,
                row_capacity,
                split_bf16,
                num_warps=8,
                enable_fp_fusion=False,
            )
    if gather_absmax or gather_destination is not None:
        # Scratch and absmax are not an INT8 operand. Only the IPC consumer
        # can publish the final quantized pair.
        out_q = out_s = None
    return out_bf16, post, out_q, out_s


# SGLang negotiates this capability across all peers before capture.
finish_gather.supports_variable_rows = True
finish_gather.supports_bulk_planes = True
finish_gather.row_slot_bytes = _ROW_SLOT_BYTES
finish_gather.supports_persistent_rows = True
finish_gather.supports_fused_absmax = True
