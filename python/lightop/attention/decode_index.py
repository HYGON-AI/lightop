# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl

from lightop.op import decode_index_state as append_index_rows


@triton.jit
def _unpack_index_tail(cache, scales, table, requests, lengths, output,
                       rows: tl.constexpr, keys: tl.constexpr, table_stride: tl.constexpr,
                       full: tl.constexpr, tail: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    d = tl.arange(0, 128)
    request = tl.minimum(tl.maximum(tl.load(requests + row).to(tl.int64), 0), rows - 1)
    length = tl.load(lengths + row)
    addresses = request * table_stride + 4 * (full + col) + 3
    slot = tl.load(table + addresses, (col < tail) & (full + col < length), 0).to(tl.int64)
    physical = slot >> 2
    physical = tl.where(physical < 0, physical + keys, physical)
    keep = (physical >= 0) & (physical < keys) & (col < tail)
    v = tl.load(cache + physical[:, None] * 132 + d[None, :], keep[:, None], 0).to(tl.float32)
    scale = tl.load(scales + physical * 33 + 32, keep, 0.0)
    tl.store(output + (row * tail + col[:, None]) * 128 + d[None, :],
             (v * scale[:, None]).to(tl.bfloat16), (col < tail)[:, None])


def unpack_index_tail(cache, table, requests, lengths, full, tail):
    result = torch.empty((len(lengths), tail, 128), device=cache.device, dtype=torch.bfloat16)
    _unpack_index_tail[(len(lengths), triton.cdiv(tail, 8))](
        cache, cache.view(torch.float32), table, requests.contiguous(), lengths, result,
        table.shape[0], len(cache), table.stride(0), full, tail, 8,
    )
    return result
