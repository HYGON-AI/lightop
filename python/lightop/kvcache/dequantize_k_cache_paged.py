# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSV4 paged KV-cache dequantization APIs."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
from typing import Optional

import torch

from .. import op as lightop_native


@lru_cache(maxsize=1)
def _get_counted_native():
    # A counted-only companion can preserve an installed core extension.
    # Once present, import errors must propagate instead of hiding ABI or
    # shared-library failures behind the full-core fallback.
    module_name = "lightop._dsv4_dequant_counted"
    if find_spec(module_name) is None:
        return lightop_native
    return import_module(module_name)


def dsv4_dequantize_k_cache_paged_out(
    cache_u8: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    page_size: int,
    *,
    valid_count: Optional[torch.Tensor] = None,
    window_offsets: Optional[tuple[int, int]] = None,
) -> None:
    """Dequantize selected DSV4 cache rows into caller-owned storage.

    Args:
        cache_u8: Contiguous uint8 cache with shape
            ``[num_pages, bytes_per_page]``. The first 448 values of each
            token use E4M3FN/OCP data with seven UE8M0 scales; the final 64
            BF16 values are stored as raw bytes.
        page_table: Contiguous one-dimensional int32 or int64 tensor of
            physical token locations.
        out: BF16 output tensor with shape ``[N, 1, 512]`` and inner stride 1.
            Row gaps and nonzero storage offsets are supported.
        page_size: Number of tokens per cache page. Supported values are 2,
            64, and 256.
        valid_count: Optional contiguous single-element int32 GPU tensor
            on the same device. Its value U must be in [0, N]. Only the
            first U already-packed page_table entries are read, and rows
            [U, N) of out are untouched. U is the union cardinality, not
            the per-query TopK value. None preserves the original full path.

        window_offsets: Pair of (ring_offset, scratch_start). The int32 page
            table describes the ring prefix relative to ring_offset. Remaining
            output rows read consecutive locations beginning at scratch_start.

    Note:
        All tensors must be on the same GPU and ``out`` must not overlap an
        input, including valid_count. Invalid active locations produce zero
        rows. This operator
        accepts E4M3FN/OCP bytes only; it does not infer the encoding from the
        uint8 cache dtype or fall back to another implementation.
    """
    if window_offsets is not None:
        if valid_count is not None:
            raise ValueError("window_offsets and valid_count are mutually exclusive")
        lightop_native.dsv4_dequantize_k_cache_window_out(
            cache_u8, page_table, out, page_size, *window_offsets
        )
    elif valid_count is None:
        lightop_native.dsv4_dequantize_k_cache_paged_out(
            cache_u8, page_table, out, page_size
        )
    else:
        _get_counted_native().dsv4_dequantize_k_cache_paged_out(
            cache_u8, page_table, out, page_size, valid_count
        )


def dsv4_dequantize_k_cache_paged_indices_out(
    cache_u8: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Dequantize selected rows and return their compact sparse attention indices."""
    return lightop_native.dsv4_dequantize_k_cache_paged_indices_out(
        cache_u8, page_table, out, page_size
    )


def dequantize_k_cache_paged_hcu_counted(
    cache_u8: torch.Tensor,
    token_ids: torch.Tensor,
    out: torch.Tensor,
    page_size: int,
    fp8_fnuz: bool,
    valid_count: torch.Tensor,
) -> None:
    """Dequantize only a GPU-counted prefix of V4-layout C1/C2 KV rows.

    Unlike the original C4-specific API, any positive page size is accepted.
    E4M3FN and E4M3FNUZ are explicit encodings. Rows beyond ``valid_count``
    are neither read nor written. This is a same-stream operation with no
    device-to-host count transfer.
    """
    from .topk_workspace import _get_workspace_native

    native = _get_workspace_native()
    if not hasattr(native, "dequantize_k_cache_paged_hcu_counted"):
        raise RuntimeError("Rebuild LightOp with counted C1/C2 KV dequantization")
    native.dequantize_k_cache_paged_hcu_counted(
        cache_u8, token_ids, out, page_size, fp8_fnuz, valid_count
    )


DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI = getattr(
    lightop_native, "DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI", 0
)


def dequantize_paged_kv_dedup_out(
    pages: torch.Tensor,
    indices: torch.Tensor,
    owners: torch.Tensor,
    out: torch.Tensor,
    compact: torch.Tensor,
    variant: int = 0,
) -> None:
    """Gather unique physical KV slots and preserve each query's validity mask.

    Args:
        pages: UINT8 [P, 149760]. Each page holds 256 rows of 448 E4M3FN
            values and 64 BF16 values, followed by eight exponent bytes per
            row. Seven exponents scale groups of 64 E4M3FN values.
        indices: INT32 [Q, 1, K] with 1 <= Q <= 80 and K in
            {128, 640, 1152, 2176}. Encode padding and causal masks as -1.
        owners: INT32 scratch [256 * P]. Reuse in stream order across calls
            and graph replays. The chosen owner may vary between launches.
        out: BF16 [Q * K // 128, 128, 1, 512]. Only referenced rows are written.
        compact: INT32 output matching indices. Each valid slot maps to a
            flattened row of out. Duplicates share a row. Invalid slots map to -1.

    All tensors must be contiguous on one device. Writable buffers must be
    disjoint from all other tensors. Pages and out require 16-byte alignment.
    """
    if variant != 0:
        if DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI < 1:
            raise RuntimeError(
                "Installed lightop.op extension predates dequantize_paged_kv_dedup_out variant support"
            )
        lightop_native.dequantize_paged_kv_dedup_out(
            pages, indices, owners, out, compact, variant
        )
        return
    lightop_native.dequantize_paged_kv_dedup_out(pages, indices, owners, out, compact)


__all__ = [
    "DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI",
    "dequantize_k_cache_paged_hcu_counted",
    "dequantize_paged_kv_dedup_out",
    "dsv4_dequantize_k_cache_paged_out",
]


def dsv4_store_masked_fp8_rows(src, cache, slots, valid):
    lightop_native.dsv4_store_masked_fp8_rows(src, cache, slots, valid)


def dsv4_pack_cp_kv_out(src, packet):
    lightop_native.dsv4_pack_cp_kv_out(src, packet)


def dsv4_commit_cp_kv_out(wire, cache, start, out, valid=None):
    lightop_native.dsv4_commit_cp_kv_out(wire, cache, start, out, valid)


def dsv4_scatter_cp_kv_out(wire, cache, slots, valid):
    lightop_native.dsv4_scatter_cp_kv_out(wire, cache, slots, valid)


def dequantize_selected_attention_rows(
    buffer, positions, requests, prefixes, valid, floors, selection, table,
    ratio, window, ring, swa_offset, main_offset, scratch_offset, direct_ring,
    alignment=64,
):
    """Gather SWA and selected main rows from page256 FP8 KV into BF16 and compact IDs."""
    return lightop_native.dequantize_selected_attention_rows(
        buffer, positions, requests, prefixes, valid, floors, selection, table,
        ratio, window, ring, swa_offset, main_offset, scratch_offset, direct_ring, alignment,
    )
