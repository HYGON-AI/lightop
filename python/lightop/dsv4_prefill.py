# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""V4 packed KV dequantization and sparse-prefill index combination on HCU."""

import torch

from . import op

COMBINE_TOPK_SWA_INDICES_ABI = getattr(op, "COMBINE_TOPK_SWA_INDICES_ABI", 1)


def dsv41_pool_pairs_norm(previous, current, previous_score, score, weight, eps):
    """Pair softmax pooling, BF16 rounding and FP32 RMSNorm for CP Prefill.

    Pair inputs are finite FP32 [N,512] with contiguous columns; row-strided
    projection views are supported. Weight is contiguous FP32/BF16 [512].
    Returns a new BF16 pre-RoPE latent; no input or ring state is modified.
    """
    return op.dsv41_pool_pairs_norm(previous, current, previous_score, score, weight, eps)


def dsv41_rope_fake_quant_store(
    input: torch.Tensor,
    freqs: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    page_size: int,
) -> None:
    """RoPE64 + per-16 E4M3/FP4 round-trip + V4 cache store in one launch.

    Input is contiguous BF16 [N,512]; freqs is complex64 [N,32] or
    interleaved FP32 [N,64]. Indices are valid contiguous int32/int64 slots.
    The V4 uint8 cache keeps FP8 nope and BF16 rope with per-64 UE8M0
    scales. Input is not modified. Negative indices suppress writes.
    """
    if freqs.is_complex():
        freqs = torch.view_as_real(freqs).flatten(-2)
    op.dsv41_rope_fake_quant_store(input, freqs, cache, indices, page_size)


def dequantize_k_cache_paged_hcu(
    cache: torch.Tensor,
    token_ids: torch.Tensor,
    output: torch.Tensor,
    page_size: int,
    fp8_fnuz: bool = False,
) -> None:
    """Gather valid token IDs from V4 packed KV into BF16 [N, 1, 512].

    The contiguous uint8 cache has 448 FP8 + 64 BF16 data per token,
    followed by 8 scale bytes per token at page_size * 576 in each page.
    IDs must be nonnegative and within the cache; no GPU-to-host validation.
    Output rows may be strided, but columns must be contiguous. V4.1 FP4
    and 512-dimensional FP8 cache layouts are not supported by this API.
    """
    op.dequantize_k_cache_paged_hcu(cache, token_ids, output, page_size, fp8_fnuz)


def build_interleaved_prefill_indices(
    selection, positions, request, prefix, valid, floor, table,
    main_base, swa_base, scratch_base, cp_rank, cp_size, saved=None,
):
    return op.build_interleaved_prefill_indices(
        selection, positions, request, prefix, valid, floor, table, saved,
        main_base, swa_base, scratch_base, cp_rank, cp_size,
    )


def build_interleaved_swa_prefill_indices(
    positions, request, prefix, valid, floor, table, swa_base, scratch_base, cp_rank, cp_size,
):
    return build_interleaved_prefill_indices(
        positions.new_empty((len(positions), 0)), positions, request, prefix, valid,
        floor, table, 0, swa_base, scratch_base, cp_rank, cp_size,
    )


def combine_topk_swa_indices_hcu(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    query_pos: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    compressed_base: torch.Tensor,
    swa_base: torch.Tensor,
    out_indices: torch.Tensor,
    out_lens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    swa_indices: torch.Tensor | None = None,
    swa_lengths: torch.Tensor | None = None,
) -> None:
    """Rebase selected TopK indices and append positional or explicit SWA.

    All tensors are device INT32. Request starts must be nondecreasing,
    cover every output row and may include a cross-chunk offset. Query
    positions are absolute. Negative TopK entries remain -1. Only the
    scanned prefix is written; initialize unused output padding to -1.
    Out lengths count the prefix including holes, as in the Triton path.

    Optional ``swa_indices`` INT32 [rows, window_size] and ``swa_lengths``
    INT32 [rows] must be supplied together. Indices are relative to each
    request's ``swa_base``; lengths must be in [0, window_size]. Row strides
    (including CP-interleaved views) are supported; columns must be contiguous.
    Explicit mode preserves negative holes, writes all output padding to -1,
    and emits empty rows for negative query positions or rows past request end.
    Explicit outputs cannot alias inputs. No host readback or copies occur.
    Omitting the pair retains the legacy scanned-prefix-write behavior.
    """
    if swa_indices is not None or swa_lengths is not None:
        if COMBINE_TOPK_SWA_INDICES_ABI < 2:
            raise RuntimeError("Explicit SWA requires a rebuilt LightOp native extension")
        op.combine_topk_swa_indices_hcu(
            topk_indices, query_start_loc, query_pos, seq_lens, gather_lens,
            compressed_base, swa_base, out_indices, out_lens,
            window_size, compress_ratio, topk, swa_indices, swa_lengths,
        )
        return
    op.combine_topk_swa_indices_hcu(
        topk_indices, query_start_loc, query_pos, seq_lens, gather_lens,
        compressed_base, swa_base, out_indices, out_lens,
        window_size, compress_ratio, topk,
    )
