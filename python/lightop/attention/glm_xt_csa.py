# SPDX-License-Identifier: Apache-2.0
"""Ratio-2 overlap compressor for GLM-XT (separate value/gate projections)."""

import math

import torch
from .. import op
from ..norm.glm_xt_ihc import _native_ready


def glm_xt_csa_compress(
    kv,
    gate,
    ape,
    weight,
    eps=1e-5,
    *,
    origin=0,
    first_block=0,
    blocks=None,
    native=False
):
    """Pool and normalize closed blocks; return [batch, blocks, D].

    kv/gate: BF16/FP32 [B,T,2D], APE: FP32 [2,2D], weight: FP32 [D].
    origin is the absolute position of input row 0; first_block is the absolute
    block index. A resumed input must include the two preceding halo rows.
    native=True selects the gfx938 BF16 D=128/512 implementation for aligned,
    contiguous inference tensors. Other supported inputs use Torch. No cache
    is mutated. This API does not fuse raw KV or paged cache writes.
    """
    if kv.ndim != 3 or kv.shape[-1] == 0 or kv.shape[-1] % 2 or gate.shape != kv.shape:
        raise ValueError("kv/gate must be matching [batch,tokens,2*dim]")
    batch, tokens, width = kv.shape
    dim = width // 2
    if kv.dtype not in (torch.bfloat16, torch.float32) or gate.dtype != kv.dtype:
        raise ValueError("kv/gate must share BF16/FP32 dtype")
    if (
        ape.shape != (2, width)
        or weight.shape != (dim,)
        or ape.dtype != weight.dtype
        or weight.dtype != torch.float32
    ):
        raise ValueError("APE/weight must be FP32 [2,2*dim] and [dim]")
    if any(t.device != kv.device for t in (gate, ape, weight)):
        raise ValueError("compressor tensors must share one device")
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (float, int))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("epsilon must be finite and positive")
    if any(type(x) is not int or x < 0 for x in (origin, first_block)):
        raise ValueError("origin and first_block must be nonnegative integers")
    if blocks is None:
        blocks = (origin + tokens) // 2 - first_block
    if type(blocks) is not int or blocks < 0:
        raise ValueError("blocks must be a nonnegative integer")
    if blocks and (
        2 * (first_block + blocks) - origin > tokens
        or origin > max(0, 2 * first_block - 2)
    ):
        raise ValueError("input does not cover requested blocks and overlap halo")
    if blocks == 0 or batch == 0:
        return kv.new_empty((batch, blocks, dim))
    if (
        native
        and kv.dtype == torch.bfloat16
        and dim in (128, 512)
        and batch <= 65535
        and eps <= torch.finfo(torch.float32).max
        and kv.numel() <= 2147483647
        and first_block + blocks <= 1073741823
        and _native_ready(kv, gate, ape, weight)
    ):
        fn = getattr(op, "glm_xt_csa_compress", None)
        if fn is None:
            raise RuntimeError("rebuild LightOp to enable GLM-XT CSA native operator")
        return fn(kv, gate, ape, weight, eps, origin, first_block, blocks)
    rows = (torch.arange(blocks, device=kv.device)[:, None] + first_block) * 2
    rows = rows - origin - 2 + torch.arange(4, device=kv.device)[None]
    valid = rows >= 0
    safe = rows.clamp_min(0)
    values, scores = [], []
    for slot in range(4):
        offset = (slot // 2) * dim
        values.append(kv[:, safe[:, slot], offset : offset + dim])
        scores.append(
            gate[:, safe[:, slot], offset : offset + dim].float()
            + ape[slot % 2, offset : offset + dim]
        )
    values = torch.stack(values, 2).float()
    values = torch.where(valid[None, :, :, None], values, 0.0)
    scores = torch.stack(scores, 2).masked_fill(~valid[None, :, :, None], -float("inf"))
    pooled = (values * scores.softmax(2)).sum(2).to(kv.dtype).float()
    inverse = torch.rsqrt(pooled.square().mean(-1, keepdim=True) + eps)
    return (pooled * inverse * weight).to(kv.dtype)


def glm_xt_csa_prefix_cache_(
    main_kv,
    main_gate,
    main_ape,
    main_norm,
    index_kv,
    index_gate,
    index_ape,
    index_norm,
    main_cache,
    index_cache,
    *,
    first_block,
    eps=1e-5,
    native=False
):
    """Write closed prefix blocks to preallocated BF16 caches; return both caches.

    Projections include two halo rows: origin=2*first_block-2. For T input
    rows, (T-2)/2 main blocks start at main_cache[:,T+first_block]; index
    blocks start at index_cache[:,first_block]. Raw KV rows and all other
    cache regions are preserved. Caches must not overlap inputs or each other.
    """
    if main_kv.ndim != 3 or main_kv.shape[-1] != 1024:
        raise ValueError("main projection must be [batch,tokens,1024]")
    batch, tokens, _ = main_kv.shape
    if type(first_block) is not int or first_block < 1 or tokens < 4 or tokens % 2:
        raise ValueError(
            "prefix cache requires first_block>=1 and an even T>=4 with halo"
        )
    if index_kv.shape != (batch, tokens, 256):
        raise ValueError("index projection must be [batch,tokens,256]")
    if main_kv.dtype != torch.bfloat16 or index_kv.dtype != torch.bfloat16:
        raise ValueError("prefix cache projections must be BF16")
    blocks = (tokens - 2) // 2
    if (
        main_cache.ndim != 3
        or main_cache.shape[0] != batch
        or main_cache.shape[2] != 512
        or main_cache.shape[1] < tokens + first_block + blocks
        or index_cache.ndim != 3
        or index_cache.shape[0] != batch
        or index_cache.shape[2] != 128
        or index_cache.shape[1] < first_block + blocks
    ):
        raise ValueError("prefix cache dimensions or capacity are incompatible")
    tensors = (
        main_kv,
        main_gate,
        main_ape,
        main_norm,
        index_kv,
        index_gate,
        index_ape,
        index_norm,
        main_cache,
        index_cache,
    )
    if any(t.device != main_kv.device for t in tensors):
        raise ValueError("prefix cache tensors must share one device")
    if main_cache.dtype != torch.bfloat16 or index_cache.dtype != torch.bfloat16:
        raise ValueError("prefix caches must be BF16")
    for kv, gate, ape, norm, dim in (
        (main_kv, main_gate, main_ape, main_norm, 512),
        (index_kv, index_gate, index_ape, index_norm, 128),
    ):
        if (
            gate.shape != kv.shape
            or gate.dtype != kv.dtype
            or ape.shape != (2, 2 * dim)
            or norm.shape != (dim,)
            or ape.dtype != torch.float32
            or norm.dtype != torch.float32
        ):
            raise ValueError("prefix projection/gate/APE/norm metadata mismatch")
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("epsilon must be finite and positive")

    # Conservative byte-range check also rejects partially overlapping views.
    def overlaps(a, b):
        if not a.numel() or not b.numel():
            return False

        def span(t):
            last = sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            return t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size()

        a0, a1 = span(a)
        b0, b1 = span(b)
        return max(a0, b0) < min(a1, b1)

    if overlaps(main_cache, index_cache) or any(
        overlaps(cache, t) for cache in (main_cache, index_cache) for t in tensors[:8]
    ):
        raise ValueError("prefix caches must not overlap projections or each other")
    if (
        native
        and batch in (1, 2, 4, 8)
        and eps <= torch.finfo(torch.float32).max
        and batch * tokens * 1024 <= 2147483647
        and first_block + tokens + blocks <= 2147483647
        and _native_ready(*tensors)
    ):
        fn = getattr(op, "glm_xt_csa_prefix_cache_", None)
        if fn is None:
            raise RuntimeError(
                "rebuild LightOp to enable GLM-XT prefix CSA native operator"
            )
        fn(*tensors, first_block, eps)
    else:
        origin = 2 * first_block - 2
        main = glm_xt_csa_compress(
            main_kv,
            main_gate,
            main_ape,
            main_norm,
            eps,
            origin=origin,
            first_block=first_block,
            blocks=blocks,
        )
        index = glm_xt_csa_compress(
            index_kv,
            index_gate,
            index_ape,
            index_norm,
            eps,
            origin=origin,
            first_block=first_block,
            blocks=blocks,
        )
        main_cache[:, tokens + first_block : tokens + first_block + blocks].copy_(main)
        index_cache[:, first_block : first_block + blocks].copy_(index)
    return main_cache, index_cache
