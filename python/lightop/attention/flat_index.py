# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Single-stage INT8 MQA scoring for interleaved compressed index cache."""
import functools

import torch
from lightop import op


@functools.lru_cache(maxsize=8)
def _check_device(device):
    if (device.type != "cuda" or not torch.version.hip
            or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx936"):
        raise RuntimeError("flat INT8 decode requires a gfx936 HIP device")


def _compat_scores(query, keys, scales, gates, positions, requests, valid, table, width):
    # Older native packages can reuse prefill's exact signed INT8 scorer.
    from lightop.gemmopt import mqa_logits

    req = requests.long()
    lengths = ((positions.long().clamp(-1, width * 4 - 1) + 1) // 4).int()
    lengths = torch.where(valid & (req >= 0) & (req < len(table)), lengths, 0)
    if not len(keys) or not len(table):
        return torch.full((len(query),width), -torch.inf, device=query.device), lengths
    raw = table.index_select(0, req.clamp(0, len(table)-1))[:, 3:width*4:4].long()
    slots = raw // 4
    keep = (raw >= 0) & (slots < len(keys))
    slots = slots.clamp(0,len(keys)-1)
    start = torch.zeros_like(lengths[:1])
    rows = []
    for i in range(len(query)):
        scores = mqa_logits(query[i:i+1], keys.index_select(0, slots[i]).contiguous(),
                            gates[i:i+1], start, lengths[i:i+1], clean_logit=False,
                            kv_scale=scales.index_select(0, slots[i]).contiguous())
        rows.append(scores[:, :width].masked_fill(~keep[i:i+1], -torch.inf))
    return torch.cat(rows), lengths


def direct_scores(query, cache, weights, positions, requests, valid, table, width):
    """Return dense FP32 scores and per-row visibility. Only columns below lengths are defined."""
    _check_device(query.device)
    bs = query.shape[0]
    if (query.dtype != torch.int8 or query.shape != (bs, 32, 128)
            or not query.is_contiguous() or bs < 1 or bs > (2**31 - 1) // 256):
        raise ValueError("expected contiguous signed INT8 queries [batch,32,128]")
    if isinstance(cache, tuple) and len(cache) == 2:
        key_rows, scales = cache
    elif (isinstance(cache, torch.Tensor) and cache.dtype == torch.int8
          and cache.ndim == 2 and cache.shape[1] == 132
          and cache.is_contiguous() and cache.storage_offset() % 4 == 0):
        key_rows, scales = cache[:, :128], cache[:, 128:].view(torch.float32)[:, 0]
    else:
        raise ValueError("expected (signed INT8 keys, FP32 scales) or packed cache [physical_rows,132]")
    if (key_rows.dtype != torch.int8 or key_rows.ndim != 2 or key_rows.shape[1] != 128
            or key_rows.stride(1) != 1 or key_rows.stride(0) < 128
            or scales.dtype != torch.float32 or scales.shape != (len(key_rows),)
            or scales.stride(0) <= 0):
        raise ValueError("expected strided signed INT8 [physical_rows,128] keys and one FP32 scale per row")
    if weights.dtype != torch.float32 or weights.shape != (bs, 32) or not weights.is_contiguous():
        raise ValueError("expected contiguous FP32 scaled gates [batch,32]")
    if (not isinstance(width, int) or not 0 < width <= (2**31 - 1) // 4
            or table.dtype not in (torch.int32, torch.int64) or table.ndim != 2
            or table.shape[1] < width * 4 or table.stride(1) != 1 or table.stride(0) < width * 4):
        raise ValueError("expected a row-major integer slot table covering 4 * width entries")
    if (positions.dtype not in (torch.int32, torch.int64)
            or requests.dtype not in (torch.int32, torch.int64) or valid.dtype != torch.bool
            or any(x.shape != (bs,) or not x.is_contiguous() for x in (positions, requests, valid))):
        raise ValueError("expected contiguous per-query positions, request IDs and validity")
    if any(x.device != query.device for x in (key_rows, scales, weights, positions, requests, valid, table)):
        raise ValueError("all flat index operands must share one device")
    native = getattr(op, "request_paged_mqa_logits_int8", None)
    if native is None:
        return _compat_scores(query, key_rows, scales, weights, positions, requests, valid, table, width)
    return native(query, key_rows, scales, weights, positions, requests, valid, table, width)


def select_flat_int8(query, cache, weights, positions, requests, valid, table, width):
    """Rank every visible physical row with signed integer dot products and return sorted logical IDs."""
    select = getattr(op, "adaptive_top256_logical_ids", None)
    if select is None:
        raise RuntimeError("flat INT8 decode requires LightOp adaptive_top256_logical_ids")
    scores, lengths = direct_scores(query, cache, weights, positions, requests, valid, table, width)
    ids = select(scores, lengths, True)
    compact = getattr(op, "filter_paged_top256", None)
    if compact is not None:
        return compact(ids, scores, lengths)
    within = (ids >= 0) & (ids < lengths[:, None])
    live = scores.gather(1, ids.clamp(0, width - 1)) != -torch.inf
    return torch.where(within & live, ids, -1).sort(dim=1).values
