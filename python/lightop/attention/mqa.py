# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""LightOp MQA APIs and optional paged-MQA backend selection."""

import os
from functools import lru_cache

import torch
from .. import op
from ..kvcache.native import dsv41_gather_index_k_int8

from ..gemmopt import (
    fp8_fp4_mqa_logits,
    get_paged_mqa_logits_metadata,
    mqa_logits,
    paged_mqa_logits as _paged_mqa_logits_nonpersistent,
    paged_mqa_logits_grouped_int8,
    paged_mqa_logits_grouped_int8_fused_tail,
    page_mqa_logits_sparse_mask,
)


def spec_indexer_logits(
    q, summary, block_table, weights, nscore, query_start_loc, out, weight_scale=1.0
):
    """Compute FP8 indexer scores for up to four queries per request on gfx938.

    ``q`` holds E4M3-rounded values in BF16 [T, 1, 4, 256]. The contiguous
    E4M3FN ``summary`` has shape [physical_rows, 1, 256], with eight rows per
    page. BF16 ``weights`` have shape [T, 1, 4]. The row strides of ``q`` and
    ``weights`` must be multiples of 16 and 4 elements, respectively. The base
    addresses of ``q``, ``summary`` and ``weights`` require 32-, 16- and 8-byte
    alignment, respectively.

    The caller supplies valid INT32 metadata in ``block_table``, ``nscore[T]``
    and ``query_start_loc[R + 1]``. Each request owns zero to four consecutive
    queries. Metadata values are not scanned on the host.

    The kernel applies ReLU, multiplies by the scaled weights and sums heads
    in order in FP32. It returns the caller's FP32 ``out[T, width]``, writing
    only where ``key < nscore[token]``. Output rows must not overlap each
    other or any input.
    """
    from .. import op

    if not hasattr(op, "spec_indexer_logits"):
        raise RuntimeError("spec_indexer_logits requires a rebuilt LightOp extension")
    op.spec_indexer_logits(
        q, summary, block_table, weights, nscore, query_start_loc, out, weight_scale
    )
    return out


def get_paged_mqa_logits_fp4_metadata(
    context_lens, block_kv, num_sms, rows_per_request=1
):
    """Plan the FP4 paged-MQA schedule, including paired route lengths."""
    from .. import op

    if not hasattr(op, "get_paged_mqa_logits_fp4_metadata"):
        raise RuntimeError(
            "get_paged_mqa_logits_fp4_metadata unavailable: rebuild/install "
            "LightOp with the FP4 schedule planner"
        )
    return op.get_paged_mqa_logits_fp4_metadata(
        context_lens, block_kv, num_sms, rows_per_request
    )


def get_paged_sparse_mqa_logits_metadata(
    context_lens, block_table, indices, page_kv, sparse_kv_block_indices,
    qk_dtype, sparse_block_kv, num_sms=None,
):
    """DeepGEMM `get_paged_sparse_mqa_logits_metadata` on HCU.

    Plans `fp8_fp4_paged_sparse_mqa_logits`: per request-aligned pair of query
    tokens, the first min(M, ceil(context_len / sparse_block_kv)) entries of
    each row of sparse_kv_block_indices int32 [Q,M] (unique, ascending logical
    blocks, M % 4 == 0, M <= 4096) are merged, mapped through block_table int32
    [Q,pages] at page_kv and cut into KV splits of 640 (packed FP4 qk_dtype,
    int8/uint8) or 512 (FP8 E4M3) positions, followed by a persistent schedule
    of num_sms (default: the CU count) entries per wave. indices int32 [Q] is
    the request of each token; a request's tokens are consecutive and paired
    tokens share their block_table row. The uint8 result has DeepGEMM's byte
    layout. Call once per stream before CUDA graph capture.
    """
    from .. import op

    if not hasattr(op, "get_paged_sparse_mqa_logits_metadata"):
        raise RuntimeError(
            "get_paged_sparse_mqa_logits_metadata unavailable: rebuild/install "
            "LightOp with the paged sparse MQA metadata planner"
        )
    return op.get_paged_sparse_mqa_logits_metadata(
        context_lens, block_table, indices, page_kv, sparse_kv_block_indices,
        qk_dtype, sparse_block_kv, num_sms,
    )


def paged_mqa_logits_persisten(
    q, fused_kv_cache, weights, context_lens, block_table,
    max_context_len, *, group_size=1, persistent_ctas=0, clean_logits=True,
):
    """Dense paged MQA for group sizes 1 through 5.

    Equal physical KV pages in one group are loaded once. Different pages
    are handled independently, and a final partial group is valid. INT8 is
    supported on gfx936/gfx938; FP8 requires gfx938. With clean_logits=False,
    only the per-row valid prefix is defined; this requires gfx936 INT8
    [18,1,32,128] and group_size=3. Consumers must mask by context_lens.
    """
    from .. import op

    if not hasattr(op, "paged_mqa_logits_persisten"):
        raise RuntimeError(
            "paged_mqa_logits_persisten requires a rebuilt LightOp extension"
        )
    return op.paged_mqa_logits_persisten(
        q, fused_kv_cache, weights, context_lens, block_table, None,
        max_context_len, clean_logits, 4, persistent_ctas, group_size,
    )


def _persistent_supported(q, fused_kv_cache, weights, context_lens,
                          block_table, schedule_meta, max_context_len,
                          clean_logits, is_prefill):
    if (schedule_meta is not None or not clean_logits or is_prefill
            or q.ndim != 4 or q.shape[0] == 0 or q.shape[1] != 1
            or q.shape[2] not in (8, 16, 32, 64) or q.shape[3] != 128
            or not q.is_contiguous() or weights.dtype != torch.float32
            or context_lens.dtype != torch.int32
            or block_table.dtype != torch.int32
            or block_table.ndim != 2 or block_table.shape[0] != q.shape[0]
            or max_context_len <= 0
            or max_context_len > block_table.shape[1] * 64):
        return False
    props = torch.cuda.get_device_properties(q.device)
    arch = props.gcnArchName.split(":")[0]
    if arch == "gfx936":
        return (props.multi_processor_count == 80
                and q.dtype == torch.int8
                and fused_kv_cache.dtype == torch.int8)
    if arch == "gfx938" and props.multi_processor_count in (64, 72):
        return ((q.dtype == torch.int8
                 and fused_kv_cache.dtype == torch.int8)
                or (q.dtype == torch.float8_e4m3fn
                    and fused_kv_cache.dtype == torch.uint8))
    return False


def paged_mqa_logits(
    q, fused_kv_cache, weights, context_lens, block_table,
    schedule_meta, max_context_len, clean_logits=True, is_prefill=False,
):
    """Select paged-MQA backend in LightOp, without changing SGLang.

    LIGHTOP_PAGED_MQA_LOGITS_BACKEND=0 selects the original kernel (default);
    1 selects the persistent kernel for supported inputs. Set
    LIGHTOP_PAGED_MQA_LOGITS_GROUP_SIZE to 1..5 (default 1). Unsupported
    inputs use the original kernel.
    """
    backend = os.getenv("LIGHTOP_PAGED_MQA_LOGITS_BACKEND", "0")
    if backend not in ("0", "1"):
        raise ValueError("LIGHTOP_PAGED_MQA_LOGITS_BACKEND must be 0 or 1")
    if backend == "1" and _persistent_supported(
        q, fused_kv_cache, weights, context_lens, block_table,
        schedule_meta, max_context_len, clean_logits, is_prefill,
    ):
        group_size = int(os.getenv("LIGHTOP_PAGED_MQA_LOGITS_GROUP_SIZE", "1"))
        if not 1 <= group_size <= 5:
            raise ValueError("LIGHTOP_PAGED_MQA_LOGITS_GROUP_SIZE must be 1..5")
        return paged_mqa_logits_persisten(
            q, fused_kv_cache, weights, context_lens, block_table,
            max_context_len, group_size=group_size,
        )
    return _paged_mqa_logits_nonpersistent(
        q, fused_kv_cache, weights, context_lens, block_table,
        schedule_meta, max_context_len, clean_logits, is_prefill,
    )


def ordered_mqa_logits_bf16(q, k, weights, lengths, width, *, slots=None, blocks=None):
    """Score BF16 index keys using ordered FP32 dot and 32-head reductions.

    Optional int32 slots map logical positions to physical keys independently
    per query. Optional sorted logical block IDs select groups of eight keys.
    Invalid positions are filled with negative infinity.
    """
    from .. import op

    return op.ordered_mqa_logits_bf16(q, k, weights, lengths, width, slots, blocks)


def paged_mqa_logits_fp4(q, q_sf, kv_cache, weights, context_lens, block_table,
                         schedule_meta=None, max_context_len=None,
                         table_block_size=64, out=None, rows_per_request=1):
    """DeepGEMM `fp8_fp4_paged_mqa_logits` with clean_logits false, on HCU.

    q is packed E2M1 (int8/uint8) plus q_sf int32 UE8M0, laid out per head as
    [B,1,H,64] and [B,1,H]. kv_cache is the fused FP4 index-K pool
    [pages,64,1,68] uint8, weights fp32 [B,H], context_lens int32 [B]. Column j
    of row b scores pool slot block_table[b, j // table_block_size] *
    table_block_size + j % table_block_size, for a block table already at
    table_block_size (64 dense, 8 when the table holds candidate blocks).
    Columns at or past context_lens[b] are left unwritten. Returns FP32
    [B,max_context_len] with a row stride rounded up to the split size, so
    callers must respect stride(0). schedule_meta comes from
    get_paged_mqa_logits_metadata(context_lens, 64, CUs) and may be None.

    rows_per_request n > 1 (table_block_size 64, H <= 32 only) declares every
    n rows one request's draft tokens sharing physical pages over their common
    visible prefix. Each row only needs its visible table entries filled.
    With at least PAGED_MQA_LOGITS_FP4_PAIR_MIN_REQUESTS requests the
    schedule uses paired routes; fewer requests use individual row routes.
    On gfx938, long dense H=32 inputs with six rows per request can reuse
    a KV tile across all six rows. This path partitions the work on device
    independently of schedule_meta and the physical CU count. Pass the
    actual CU count when building metadata with get_paged_mqa_logits_fp4_metadata.
    Other long dense inputs can use the existing row-reuse path on gfx936
    (80 CUs) and gfx938 (64 CUs). gfx936 uses BF16 MMAC and 320 or 640 CTAs
    depending on batch and live split count. A legacy schedule must be planned
    on paged_mqa_logits_route_lens(context_lens, n) instead of context_lens.
    """
    from .. import op
    if not hasattr(op, "paged_mqa_logits_fp4"):
        raise RuntimeError(
            "paged_mqa_logits_fp4 unavailable: the installed LightOp native "
            "extension does not provide this operator; rebuild/install a version "
            "with FP4 paged MQA support"
        )
    if max_context_len is None:
        max_context_len = int(block_table.shape[1]) * table_block_size
    return op.paged_mqa_logits_fp4(
        q, q_sf, kv_cache, weights, context_lens, block_table, schedule_meta,
        max_context_len, table_block_size, out, rows_per_request,
    )


def paged_mqa_logits_route_lens(context_lens, rows_per_request):
    """int32 lengths of the routes paged_mqa_logits_fp4 scores with
    rows_per_request n, the schedule's input: when it pairs rows (enough
    requests), per request the max of rows (2 j, 2 j + 1), an odd n's last row
    alone, [B / n * ceil(n / 2)]; otherwise context_lens itself, [B]."""
    from .. import op

    # Read the native gate so this helper agrees with the planner and kernel.
    lens = context_lens.reshape(-1)
    if (rows_per_request > 1 and lens.numel() // rows_per_request
            >= op.PAGED_MQA_LOGITS_FP4_PAIR_MIN_REQUESTS):
        lens = lens.reshape(-1, rows_per_request)
        if rows_per_request % 2:
            lens = torch.nn.functional.pad(lens, (0, 1))
        lens = lens.unflatten(1, (-1, 2)).amax(-1).flatten()
    return lens.to(torch.int32).contiguous()


def dsv41_candidate_block_table(logits, seq_lens, page_table, page_size,
                                block_size, out_phys_blocks, out_valid_lens):
    """Level one of the DSV4.1 two-level indexer: keeps the topk best blocks of
    `block_size` (must be 8) positions by block max, always including the block
    holding the row's newest position.

    logits is the FP32 [B,W] dense logits, seq_lens int32 [B] the live width of
    each row, page_table int32 [B,pages] at page_size. Writes out_phys_blocks
    [B,topk] int32, the kept blocks ascending as pool slots / block_size with
    zeros past min(n, topk), and out_valid_lens [B] int32, the sparse row
    length 8 (kept - 1) + (len - 1) % 8 + 1.
    """
    from .. import op
    if not hasattr(op, "dsv41_candidate_block_table"):
        raise RuntimeError(
            "dsv41_candidate_block_table unavailable: rebuild or upgrade the "
            "LightOp native extension"
        )
    return op.dsv41_candidate_block_table(
        logits, seq_lens, page_table, page_size, block_size, out_phys_blocks,
        out_valid_lens,
    )


def dsv41_select_candidate_blocks(logits, seq_lens, topk_blocks, block_size=8, *,
                                 return_mask=True):
    """Select logical blocks and expand their mask in one HCU kernel.

    Returns bool [B,W] and ascending int32 [B,topk_blocks] with -1 padding.
    Selected blocks expand all eight positions, clipped at W, not seq_lens.
    Inputs have the same FP32 aligned-row and int32 length contract as the
    candidate block-table operator; no physical page table is needed.

    With return_mask=False the [B,W] mask is neither allocated nor written and
    only the block ids are returned, which keeps the mask's B*W bytes off the
    device for callers that consume the ids alone. That needs a native build
    exposing the output_mask argument; see supports_mask_free.

    An installed extension may predate the output_mask argument while this
    Python module is newer (mixed wheel install). The default path therefore
    falls back to the five-argument call on such a build, so return_mask=True
    keeps working; only return_mask=False requires the rebuilt native.
    """
    from .. import op
    if not hasattr(op, "dsv41_select_candidate_blocks"):
        raise RuntimeError(
            "dsv41_select_candidate_blocks unavailable: rebuild or upgrade "
            "the LightOp native extension"
        )
    if not return_mask:
        if not dsv41_select_candidate_blocks.supports_mask_free:
            raise RuntimeError(
                "dsv41_select_candidate_blocks(return_mask=False) requires a "
                "rebuilt LightOp native extension"
            )
        out_block_ids = torch.empty(
            (logits.shape[0], topk_blocks), dtype=torch.int32, device=logits.device
        )
        op.dsv41_select_candidate_blocks(
            logits, seq_lens, block_size, None, out_block_ids, False
        )
        return out_block_ids
    out_block_ids = torch.empty(
        (logits.shape[0], topk_blocks), dtype=torch.int32, device=logits.device
    )
    out_mask = torch.empty(logits.shape, dtype=torch.bool, device=logits.device)
    if dsv41_select_candidate_blocks.supports_mask_free:
        op.dsv41_select_candidate_blocks(
            logits, seq_lens, block_size, out_mask, out_block_ids, True
        )
    else:
        # The old binding takes five arguments and always writes the mask.
        op.dsv41_select_candidate_blocks(
            logits, seq_lens, block_size, out_mask, out_block_ids
        )
    return out_mask, out_block_ids


dsv41_select_candidate_blocks.supports_mask_free = getattr(
    op, "_dsv41_select_candidate_blocks_supports_mask_free", False
)


def adaptive_top256_logical_ids(scores, lengths, *, sort_indices=False):
    """Return Top256 logical positions, optionally in ascending position order, with -1 for padding."""
    from .. import op

    return op.adaptive_top256_logical_ids(scores, lengths, sort_indices)


def ordered_top256_logical_ids(selected, prefix=0):
    """Return ascending int64 logical IDs, with virtual prefix IDs mapped to -1."""
    from .. import op

    return op.ordered_top256_logical_ids(selected, prefix)


def dsv41_ragged_topk_postprocess(scores, selected, offsets, slots, out_pages,
                                  out_raw=None, mask_scores=False):
    """Filter/sort ragged selections and write physical and optional raw IDs.

    Selection itself is unchanged. Negative IDs and INT_MAX become padding;
    consumer masking keeps scores strictly greater than -inf (NaNs removed,
    +inf retained). Output matrices are int32 and may be strided views.
    Scores are float32, selected/offsets int32, slots int32 or int64. Top-k
    is at most 2048. Inputs are read-only; writes are confined to output views.
    """
    from .. import op

    op.dsv41_ragged_topk_postprocess(
        scores, selected, offsets, slots, out_pages, out_raw, mask_scores,
    )


def dsv41_remap_indices_to_staging(indices, selected_pages, page_size, max_pages,
                                   static_selected_pages=False):
    """Map token IDs to compact staging slots, preserving all negative IDs.

    Selected pages may be unordered; valid destination pages must be unique.
    With static_selected_pages, negative entries are padding. Otherwise normal
    PyTorch negative page-index wrapping applies. Valid token pages must be
    below max_pages. Pages that are missing from the map -- and pages at or
    above max_pages -- map to the explicit sentinel -1 instead of a folded
    -page_size + offset; consumers must skip every negative ID.
    """
    from .. import op

    return op.dsv41_remap_indices_to_staging(
        indices, selected_pages, page_size, max_pages, static_selected_pages,
    )


def dsv41_build_swa_token_ids(seq_lens, extend_seq_lens, req_pool_indices,
                              req_to_token, full_to_swa, swa_window, total_swa):
    """Build SWA IDs and request metadata without host reads.

    Lengths/request IDs/table are device int32; full_to_swa is int64.
    total_swa must equal sum(min(seq, extend + swa_window - 1)), supplied
    from CPU metadata. Table/mapping indices must be valid, as in SGLang.
    """
    from .. import op

    return op.dsv41_build_swa_token_ids(
        seq_lens, extend_seq_lens, req_pool_indices, req_to_token, full_to_swa,
        swa_window, total_swa,
    )


def dsv41_pair_partners(kv, score, req, pos, pad, state, ring_size):
    """Select FP32 compression partners, then update the packed request ring.

    Returns partner KV and score [T,D]. State [S,2D] is updated in place;
    its final row is the padding sentinel. KV/score may be column-slice views.
    Retained writes must have unique live slots, as in SGLang's request batches.
    Two ordered HCU launches preserve all old-state reads before any write.
    """
    from .. import op
    if not hasattr(op, "dsv41_pair_partners"):
        raise RuntimeError("dsv41_pair_partners requires a rebuilt LightOp extension")
    return op.dsv41_pair_partners(kv, score, req, pos, pad, state, ring_size)


__all__ = [
    "dsv41_gather_index_k_int8",
    "dsv41_indexer_rope_int8",
    "sparse_paged_mqa_logits",
    "fp8_fp4_mqa_logits",
    "get_paged_mqa_logits_metadata",
    "get_paged_mqa_logits_fp4_metadata",
    "get_paged_sparse_mqa_logits_metadata",
    "mqa_logits",
    "request_paged_mqa_logits_int8",
    "filter_paged_top256",
    "gather_paged_index_rows",
    "paged_mqa_logits",
    "paged_mqa_logits_grouped_int8",
    "paged_mqa_logits_grouped_int8_fused_tail",
    "paged_mqa_logits_persisten",
    "paged_mqa_logits_fp4",
    "paged_mqa_logits_route_lens",
    "dsv41_candidate_block_table",
    "dsv41_select_candidate_blocks",
    "dsv41_pair_partners",
    "dsv41_build_swa_token_ids",
    "dsv41_remap_indices_to_staging",
    "adaptive_top256_logical_ids",
    "ordered_top256_logical_ids",
    "ordered_mqa_logits_bf16",
    "dsv41_ragged_topk_postprocess",
    "page_mqa_logits_sparse_mask",
]


# Sparse-only native, source-pinned and validated for this package.
@lru_cache(maxsize=1)
def _prefill_current_sparse_backend():
    from importlib import import_module
    module_name = __package__.split(".attention", 1)[0] + "._paged_sparse_mqa"
    try:
        backend = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        # A regular full-wheel build exports the same implementation in op.
        from .. import op as backend
    if backend.PAGED_SPARSE_MQA_LOGITS_ABI != 3:
        raise RuntimeError("Sparse MQA ABI mismatch")
    return backend


_paged_sparse_mqa_backend = _prefill_current_sparse_backend

def get_paged_sparse_mqa_logits_metadata(context_lens, block_table, indices, page_kv, sparse_kv_block_indices, qk_dtype, sparse_block_kv, num_sms=None):
    """DeepGEMM `get_paged_sparse_mqa_logits_metadata` on HCU.

    Plans `fp8_fp4_paged_sparse_mqa_logits`: per request-aligned pair of query
    tokens, the first min(M, ceil(context_len / sparse_block_kv)) entries of
    each row of sparse_kv_block_indices int32 [Q,M] (unique, ascending logical
    blocks, M % 4 == 0, M <= 4096) are merged, mapped through block_table int32
    [Q,pages] at page_kv and cut into KV splits of 640 (packed FP4 qk_dtype,
    int8/uint8) or 512 (FP8 E4M3) positions, followed by a persistent schedule
    of num_sms (default: the CU count) entries per wave. indices int32 [Q] is
    the request of each token; a request's tokens are consecutive and paired
    tokens share their block_table row. The uint8 result has DeepGEMM's byte
    layout. Call once per stream before CUDA graph capture.
    """
    op = _prefill_current_sparse_backend()
    if not hasattr(op, 'get_paged_sparse_mqa_logits_metadata'):
        raise RuntimeError('get_paged_sparse_mqa_logits_metadata unavailable: rebuild/install LightOp with the paged sparse MQA metadata planner')
    return op.get_paged_sparse_mqa_logits_metadata(context_lens, block_table, indices, page_kv, sparse_kv_block_indices, qk_dtype, sparse_block_kv, num_sms)

def sparse_fp8_fp4_paged_mqa_logits(q, fused_kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv, *, context_lens=None, sparse_kv_block_indices=None, output=None, num_sms=None, is_prefill=False):
    """Consume official paged sparse MQA metadata and return FP32 logits.

    q=(payload, packed UE8M0 scales), supporting MXFP4 or MXFP8, D=128 and
    H=4..32 in steps of four. weights is FP32 [R,H]. The result is FP32
    [R,num_max_sparse_blocks*sparse_block_kv] with a padded row stride.
    is_prefill=True selects the rewritten Prefill kernel; False retains decode.
    Metadata records request-aligned query pairs, their KV candidate unions
    and each query's sparse output slots. KV is read directly through those
    physical blocks; no dense logits temporary is formed.

    context_lens and sparse_kv_block_indices may be supplied together to mask
    individual tokens in a partial logical tail block. Without them the
    consumer follows the official metadata's whole-block visibility. They
    do not rebuild metadata or affect its scheduling. Unselected/padded
    output slots are -inf in both modes. num_sms must match the planner.
    """
    if not isinstance(q, (tuple, list)) or len(q) != 2:
        raise TypeError('q must be (payload, packed UE8M0 scales)')
    backend = _prefill_current_sparse_backend()
    if getattr(backend, 'PAGED_SPARSE_MQA_LOGITS_ABI', 0) != 3:
        raise RuntimeError('paged sparse MQA requires a rebuilt LightOp extension')
    return backend.fp8_fp4_paged_sparse_mqa_logits(q[0], q[1], fused_kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv, context_lens, sparse_kv_block_indices, output, num_sms, is_prefill)
fp8_fp4_paged_sparse_mqa_logits = sparse_fp8_fp4_paged_mqa_logits

if "__all__" in globals():
    __all__ = list(dict.fromkeys([*__all__, "get_paged_sparse_mqa_logits_metadata", "sparse_fp8_fp4_paged_mqa_logits", "fp8_fp4_paged_sparse_mqa_logits"]))

# Native sparse Prefill preparation; GPU computation lives in sparse_page_mqa/*.cu.
def _cdiv(a, b):
    return (a + b - 1) // b


@lru_cache(maxsize=1)
def _native_prefill_fusion_backend():
    from importlib import import_module
    name = __package__.split(".attention", 1)[0] + "._prefill_sparse_fusion"
    try:
        backend = import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        from .. import op as backend
    if getattr(backend, "PREFILL_SPARSE_FUSION_ABI", 0) != 1:
        raise RuntimeError("native sparse Prefill fusion requires a rebuilt LightOp extension")
    return backend


def _index_sort_backend():
    return _native_prefill_fusion_backend()


def _index_sort_options(tensor, kind):
    return (_native_prefill_fusion_backend(), 1, 512) if supports_prefill_sparse_fusion(tensor) else None


def supports_prefill_sparse_fusion(tensor):
    if not tensor.is_cuda:
        return False
    arch = torch.cuda.get_device_properties(tensor.device).gcnArchName.split(":")[0]
    return arch in ("gfx92a", "gfx936", "gfx938")



def _prefill_sparse_query_lanes(q):
    """Choose a query layout by row intervals, without device-value reads."""
    arch = torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0]
    rows = q.shape[0]
    if arch == "gfx936" and q.shape[1] == 32:
        if 768 < rows <= 1536 or rows > 2560:
            return 4
    return 8


def prepare_prefill_sparse_query(q, raw_weights, freqs_cis, positions, rope_dim,
                                weight_scale, compress_ratio, width, *, query_tile=None, num_warps=4, native_int8=False):
    """Native RoPE/FP4 packing, BF16 weight scaling and per-row metadata."""
    if not supports_prefill_sparse_fusion(q):
        raise ValueError("native sparse fusion requires gfx92a, gfx936 or gfx938")
    if query_tile is not None and query_tile not in (1, 2, 4, 8, 16, 32):
        raise ValueError("query_tile must be a power of two <=32")
    return tuple((op if native_int8 else _native_prefill_fusion_backend()).prefill_sparse_native_prepare_query(
        q, raw_weights, freqs_cis, positions, rope_dim, weight_scale,
        compress_ratio, width, True,
        None, None, None, 0, 64, None, _prefill_sparse_query_lanes(q),
        *([True] if native_int8 else [])))


def _prepare_prefill_sparse_request(q, raw_weights, freqs_cis, positions, rope_dim,
                                   weight_scale, compress_ratio, width, source,
                                   req_to_token, request_id, context_len, page_size, row_flags=None, native_int8=False):
    """Native combined Q/weights/row/candidate/page preparation for H=32."""
    return tuple((op if native_int8 else _native_prefill_fusion_backend()).prefill_sparse_native_prepare_query(
        q, raw_weights, freqs_cis, positions, rope_dim, weight_scale,
        compress_ratio, width, True, source,
        req_to_token, request_id, context_len, page_size, row_flags,
        _prefill_sparse_query_lanes(q), *([True] if native_int8 else [])))


def prepare_prefill_sparse_candidates(source, width, req_to_token, request_id,
                                      context_len, compress_ratio, page_size, *, num_warps=4, row_flags=None):
    """Native sanitize/sort/pad and request page-table preparation."""
    return tuple(_native_prefill_fusion_backend().prefill_sparse_native_prepare_candidates(
        source, width, req_to_token, request_id, context_len, compress_ratio, page_size, row_flags))


def finalize_prefill_sparse_indices(compact, blocks, lengths, valid_lens, *,
                                    out_logical=None, req_to_token=None, request_id=None,
                                    compress_ratio=1, out_page_indices=None, num_warps=None,
                                    candidate_flags=None):
    """Native exact integer ordering/mapping after the unchanged TopK operator."""
    if out_logical is None:
        out_logical = torch.empty_like(compact)
    _native_prefill_fusion_backend().prefill_sparse_native_finalize(
        compact, blocks, lengths, valid_lens, out_logical, out_page_indices,
        req_to_token if out_page_indices is not None else None,
        request_id if out_page_indices is not None else None, compress_ratio, candidate_flags)
    return out_logical


def prefill_sparse_mqa_fused(
    q,
    raw_weights,
    freqs_cis,
    positions,
    *,
    weight_scale,
    rope_dim,
    k_cache,
    req_to_token,
    request_pool_indices,
    context_lens_per_request,
    rows_per_request,
    request_block_ids,
    compress_ratio,
    page_size,
    num_max_sparse_blocks,
    index_topk,
    out_page_indices,
    out_raw_indices=None,
    budget_bytes=1 << 30,
    combine_preparation=True,
    native_int8=False,
):
    """Paged sparse consumer after the two unchanged projection GEMMs.

    Geometry and metadata are refreshed on each call, including capture/replay;
    no cache of data values survives a forward. K is read in its original
    paged format by the existing gfx936 BF16/gfx938 guarded FP8/BF16 scorer.
    As required by native metadata, warm up once on the capture stream before
    its first Graph capture. Request IDs/positions must reference valid input
    rows/frequencies; this API does not copy device values to the host.
    With native_int8=True, Q is quantized once to INT8, Q scales are absorbed
    into weights, and the native INT8 scorer reads the 132-byte K layout.
    """
    from ..fuse_topk_transform import topk_transform_ragged_v2

    rows, heads, _ = q.shape
    if native_int8 and heads not in (16, 32):
        raise ValueError("native INT8 sparse Prefill requires H=16 or H=32")
    width = num_max_sparse_blocks
    if (
        len(rows_per_request) != len(context_lens_per_request)
        or len(request_block_ids) != len(rows_per_request)
        or sum(rows_per_request) != rows
    ):
        raise ValueError("ragged requests do not match projected queries")
    if budget_bytes <= 0 or index_topk not in (512, 1024, 2048):
        raise ValueError("positive scratch budget and supported TopK required")
    if (
        page_size <= 0
        or page_size % 8
        or any(
            count < 0 or length < 0
            for count, length in zip(rows_per_request, context_lens_per_request)
        )
    ):
        raise ValueError(
            "nonnegative request sizes and a page size divisible by eight required"
        )
    if (
        request_pool_indices.numel() != len(rows_per_request)
        or request_pool_indices.dtype not in (torch.int32, torch.int64)
        or not request_pool_indices.is_contiguous()
    ):
        raise ValueError("one contiguous integer request ID per request is required")
    if (
        req_to_token.ndim != 2
        or req_to_token.stride(1) != 1
        or req_to_token.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("request map must have contiguous integer columns")
    for output in [out_page_indices] + (
        [] if out_raw_indices is None else [out_raw_indices]
    ):
        if (
            output.ndim != 2
            or output.shape[0] < rows
            or output.shape[1] < index_topk
            or output.dtype != torch.int32
            or output.stride(1) != 1
        ):
            raise ValueError(
                "outputs must be int32 matrices with sufficient rows/columns"
            )
    tensors = [
        raw_weights,
        freqs_cis,
        positions,
        k_cache,
        req_to_token,
        request_pool_indices,
        out_page_indices,
    ]
    if out_raw_indices is not None:
        tensors.append(out_raw_indices)
    if any(t.device != q.device for t in tensors):
        raise ValueError("all sparse fusion inputs/outputs must share one device")
    for count, length, source in zip(
        rows_per_request, context_lens_per_request, request_block_ids
    ):
        if source is not None and (
            source.shape[0] != count or source.ndim != 2 or source.dtype != torch.int32
        ):
            raise ValueError("published candidate rows must match requests")
        if count and length and source is None:
            raise ValueError("published block IDs required")
    combined = combine_preparation and heads == 32
    if combined:
        if (
            q.dtype != torch.bfloat16
            or raw_weights.dtype != torch.bfloat16
            or raw_weights.shape != (rows, heads)
        ):
            raise ValueError(
                "query and raw weights must preserve BF16 projection outputs"
            )
        if (
            positions.numel() != rows
            or rope_dim < 0
            or rope_dim > 128
            or rope_dim % 2
            or compress_ratio <= 0
            or width <= 0
            or width % 4
            or width > 4096
        ):
            raise ValueError("invalid fused query geometry")
        if not freqs_cis.is_complex() or not supports_prefill_sparse_fusion(q):
            raise ValueError("complex frequencies and gfx936/gfx938 required")
    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    # Pack only live queries. Keep their original output/request coordinates;
    # a zero-history request must not consume another request's KV pages.
    requests = []
    offset = packed_rows = 0
    max_pages = 0
    for request, (count, length, source) in enumerate(
        zip(rows_per_request, context_lens_per_request, request_block_ids)
    ):
        if not count or not length:
            out_page_indices[offset : offset + count, :index_topk].fill_(-1)
            if out_raw_indices is not None:
                out_raw_indices[offset : offset + count, :index_topk].fill_(-1)
        else:
            if source.stride(1) != 1 or source.device != q.device:
                raise ValueError(
                    "published candidates must have contiguous columns on the query device"
                )
            requests.append((request, offset, packed_rows, count, length, source))
            packed_rows += count
            max_pages = max(max_pages, _cdiv(length, page_size))
        offset += count
    splits = _cdiv(width, 80)
    query_bytes = heads * ((128 if native_int8 else 64) + 4 + 4)
    row_bytes = (
        width * (8 * 4 + 4)
        + max_pages * 4
        + splits * (16 + 80 * 8 + 16)
        + query_bytes
        + index_topk * 16
    )
    # Include temporary preparation/cat buffers and padded per-row page tables,
    # as well as the original scorer/metadata/TopK allowance above.
    row_bytes += query_bytes + width * 4 + max_pages * 4 + 5 * 4
    step = min(65535, max(1, budget_bytes // max(1, row_bytes)))
    sort_options = _index_sort_options(q, "candidate")
    for begin in range(0, packed_rows, step):
        stop = min(begin + step, packed_rows)
        parts, tables, flags, segments = [], [], [], []
        pair_offset = 0
        for request, base, packed_base, count, length, source in requests:
            lo, hi = max(begin, packed_base), min(stop, packed_base + count)
            if lo >= hi:
                continue
            first, last = lo - packed_base, hi - packed_base
            start, finish = base + first, base + last
            request_id = request_pool_indices[request : request + 1]
            row_flags = (
                torch.empty((last - first,), device=q.device, dtype=torch.int32)
                if sort_options is not None
                else None
            )
            if combined:
                data = list(_prepare_prefill_sparse_request(
                    q[start:finish], raw_weights[start:finish], freqs_cis,
                    positions[start:finish], rope_dim, weight_scale,
                    compress_ratio, width, source[first:last], req_to_token,
                    request_id, length, page_size, row_flags=row_flags, native_int8=native_int8,
                ))
                pages = data.pop()
            else:
                data = list(prepare_prefill_sparse_query(
                    q[start:finish], raw_weights[start:finish], freqs_cis,
                    positions[start:finish], rope_dim, weight_scale,
                    compress_ratio, width, native_int8=native_int8,
                ))
                blocks, pages = prepare_prefill_sparse_candidates(
                    source[first:last], width, req_to_token, request_id,
                    length, compress_ratio, page_size, row_flags=row_flags,
                )
                data.append(blocks)
            # The planner may pair two rows only within one request. An odd
            # request tail gets a distinct ID from the following request head.
            if pair_offset:
                data[5].add_(pair_offset)
            pair_offset += _cdiv(last - first, 2)
            parts.append(data)
            tables.append(pages)
            flags.append(row_flags)
            segments.append((request, start, finish))
        payload, sf, weights, lengths, valid_lens, pairs, zeros, blocks = [
            items[0] if len(items) == 1 else torch.cat(items, dim=0)
            for items in zip(*parts)
        ]
        page_columns = max(table.numel() for table in tables)
        page_rows = [
            (table if table.numel() == page_columns else
             torch.nn.functional.pad(table, (0, page_columns - table.numel()), value=-1))
            .unsqueeze(0).expand(part[0].shape[0], -1)
            for table, part in zip(tables, parts)
        ]
        page_table = page_rows[0] if len(page_rows) == 1 else torch.cat(page_rows, dim=0)
        packed_flags = (
            None if flags[0] is None
            else flags[0] if len(flags) == 1
            else torch.cat(flags, dim=0)
        )
        # Do not retain per-request preparation buffers beside the next logits
        # allocation. Single-segment tensors remain owned by the packed fields.
        del parts, tables, flags, page_rows, data, pages, row_flags
        paired_rows = all((finish - start) % 2 == 0 for _, start, finish in segments[:-1])
        logits = sparse_paged_mqa_logits(
            payload if native_int8 else (payload, sf),
            k_cache, weights, lengths, page_table, width * 8,
            is_prefill=True, table_block_size=page_size,
            candidate_blocks=blocks, schedule_meta=pairs,
            num_sms=num_sms, paired_rows=paired_rows,
        )
        compact = torch.empty(
            (stop - begin, index_topk), device=q.device, dtype=torch.int32
        )
        topk_transform_ragged_v2(
            logits, valid_lens, out_offsets=zeros, out_indices=compact,
        )
        offset = 0
        for request, start, finish in segments:
            end = offset + finish - start
            finalize_prefill_sparse_indices(
                compact[offset:end], blocks[offset:end], lengths[offset:end],
                valid_lens[offset:end],
                out_logical=None if out_raw_indices is None
                else out_raw_indices[start:finish, :index_topk],
                req_to_token=req_to_token,
                request_id=request_pool_indices[request : request + 1],
                compress_ratio=compress_ratio,
                out_page_indices=out_page_indices[start:finish, :index_topk],
                candidate_flags=None if packed_flags is None else packed_flags[offset:end],
            )
            offset = end
        del logits, compact, payload, sf, weights, lengths, valid_lens
        del pairs, zeros, blocks, page_table, packed_flags



__all__ = list(dict.fromkeys([*__all__, "supports_prefill_sparse_fusion", "prepare_prefill_sparse_query", "prepare_prefill_sparse_candidates", "finalize_prefill_sparse_indices", "prefill_sparse_mqa_fused"]))


def mqa_logits_topk_sampled_int8(
    q, k, weights, kv_scale, starts, ends, offsets,
    sorted_values=None, next_thresholds=None, stats=None,
    parallel_histogram=True, fallback_workspace_rows=0, reuse_full_window=True, sort_topk=True, min_sample_k=131072, direct_candidate_emit=False,
):
    from .. import op

    return op.mqa_logits_topk_sampled_int8(
        q, k, weights, kv_scale, starts, ends, offsets,
        sorted_values, next_thresholds, stats,
        parallel_histogram, fallback_workspace_rows, reuse_full_window, sort_topk, min_sample_k, direct_candidate_emit,
    )


__all__ = list(dict.fromkeys([*__all__, "mqa_logits_topk_sampled_int8", "sampled_mqa_logits_top512_int8"]))


def paged_mqa_topk_sampled_int8(q, kv, weights, lengths, block_table,
                               page_table_1, cu_seqlens_q, max_context_len,
                               *, enabled=False):
    if not enabled:
        return None
    rows = q.shape[0] if q.dim() == 4 else 0
    if (not q.is_cuda or q.dtype != torch.int8 or not 0 < rows <= 288 or tuple(q.shape[1:]) != (1, 32, 128)
            or not q.is_contiguous() or kv.dtype != torch.int8
            or kv.dim() != 4 or tuple(kv.shape[1:]) != (64, 1, 132)
            or not kv.is_contiguous() or weights.dtype != torch.float32
            or tuple(weights.shape) != (rows, 32) or not weights.is_contiguous()
            or lengths.dtype != torch.int32 or lengths.numel() != rows
            or not lengths.is_contiguous() or block_table.dtype != torch.int32
            or block_table.dim() != 2 or block_table.shape[0] != rows
            or not block_table.is_contiguous() or page_table_1 is None
            or page_table_1.dtype != torch.int32 or page_table_1.dim() != 2
            or page_table_1.shape[0] != rows or not page_table_1.is_contiguous()
            or cu_seqlens_q is None or cu_seqlens_q.dtype != torch.int32
            or cu_seqlens_q.numel() != rows + 1 or not cu_seqlens_q.is_contiguous()
            or not 262272 < max_context_len <= 1052672
            or block_table.shape[1] * 64 < max_context_len
            or not 0 < page_table_1.shape[1] <= max_context_len):
        return None
    from .. import op
    if not hasattr(op, "paged_mqa_topk_sampled_int8"):
        return None
    properties = torch.cuda.get_device_properties(q.device)
    if getattr(properties, "gcnArchName", "").split(":")[0] != "gfx936" or properties.multi_processor_count != 80:
        return None
    return op.paged_mqa_topk_sampled_int8(
        q, kv, weights, lengths, block_table, page_table_1,
        cu_seqlens_q, max_context_len,
    )


def sampled_mqa_logits_top512_int8(q, k, weights, kv_scale, ends, target, capacity=0):
    """Exact position-ordered causal Top-512 INT8 MQA selection with sampled gating.

    Returns ``(indices, retry_rows, retry_count, candidate_counts)``:
      - ``indices`` (``int32[M, 512]``): ascending Top-512 causal key indices for
        succeeded rows (padded with ``-1`` when ``ends[r] < 512``); filled with
        ``-1`` for rows recorded in ``retry_rows[:retry_count[0]]``.
      - ``retry_rows`` (``int32[M]``): first ``retry_count[0]`` entries list row
        indices whose candidate count was ``< 512`` or ``> capacity`` and require
        dense fallback.
      - ``retry_count`` (``int32[1]``): number of rows requiring fallback.
      - ``candidate_counts`` (``int32[M]``): emitted candidate count per row.
    """
    from .. import op

    return op.sampled_mqa_logits_top512_int8(
        q, k, weights, kv_scale, ends, target, capacity,
    )


def request_paged_mqa_logits_int8(
    query, keys, scales, weights, positions, requests, valid, table, width,
    persistent_group_size=0, persistent_blocks=0,
):
    """Score paged INT8 index keys and return FP32 logits and per-query lengths.

    Keys and scales may be views of packed storage with independent row strides.
    Only the prefix below each returned length is initialized.
    """
    from .. import op

    return op.request_paged_mqa_logits_int8(
        query, keys, scales, weights, positions, requests, valid, table, width,
        persistent_group_size, persistent_blocks,
    )


def filter_paged_top256(indices, scores, lengths):
    """Remove invalid indices from sorted Top256 selections and left-pad with -1."""
    from .. import op

    return op.filter_paged_top256(indices, scores, lengths)


def gather_paged_index_rows(keys, scales, table, requests, lengths, first, count):
    """Gather and dequantize a logical slice of paged INT8 index keys to BF16."""
    from .. import op

    return op.gather_paged_index_rows(keys, scales, table, requests, lengths, first, count)


def dsv41_indexer_rope_int8(
    input, frequencies, positions, raw_weights=None, weight_scale=1.0,
    cache=None, locations=None, page_size=64, ratio=1, norm_weight=None,
    epsilon=1e-6,
):
    """Prepare BF16 [T,H,128] queries or store one-head Indexer keys as INT8.

    All tensors are contiguous and on the input device. ``frequencies`` is
    complex64 [P,32]; int32/int64 ``positions`` has T elements, each selecting
    a valid frequency row after alignment to ``ratio`` (1 or 2).

    Query mode returns INT8 [T,H,128], FP32 scales [T,H], and FP32 weights
    [T,H] when BF16 ``raw_weights`` is supplied (otherwise an empty tensor).
    Weights include BF16(raw_weights * weight_scale) times the Q scale.

    K mode requires H=1, ``cache`` [pages,page_size*132] int8/uint8 and
    int32/int64 ``locations`` [T]. Each page contains all INT8 payload rows
    followed by all FP32 scales; it is not an interleaved 132-byte structure.
    Locations <=0 or outside the cache are skipped. Outputs are empty and
    the cache is updated in place. Optional BF16 ``norm_weight`` [128] applies
    K RMSNorm before RoPE. RoPE rounds to BF16, then quantizes once to INT8
    with scale max(amax,1e-6)/127 and round-to-nearest-even in [-127,127].
    """
    return op.dsv41_indexer_rope_int8(
        input, frequencies, positions, raw_weights, weight_scale, cache,
        locations, page_size, ratio, norm_weight, epsilon,
    )


def sparse_paged_mqa_logits(
    q, k_cache, weights, context_lens, block_table, max_context_len, *,
    is_prefill=False, table_block_size=None, candidate_blocks=None,
    candidate_block_size=8, request_indices=None, cand_lens=None,
    schedule_meta=None, num_sms=None, paired_rows=False, clean_logits=False,
):
    """Score candidate blocks directly from a paged FP4 or INT8 Indexer cache.

    Native INT8 Q is a tensor [R,1,H,128] (or [R,H,128]); its FP32 Q scale
    is already folded into weights. MXFP4 Q is (packed payload, UE8M0 scales),
    with payload [R,1,H,64]. K stores page-planar payload followed by scales:
    68 bytes/token for MXFP4, 132 for INT8. No format flag or conversion is used.

    Decode supplies physical candidate block IDs and compact valid lengths;
    table_block_size defaults to 8 independently of the K storage page size.
    Prefill supplies a physical page table plus logical eight-token
    candidate_blocks [R,M]; lengths bound original logical tokens. Its table
    block size defaults to the storage page size and output width is M*8.
    schedule_meta is the existing FP4 schedule (Decode) or query-pair vector
    (Prefill); INT8 does not consume a schedule. num_sms/paired_rows preserve
    the existing FP4 Prefill launch contract. No tensor values are read on CPU.

    Returns FP32 logits with potentially padded row stride. By default only
    each valid prefix is defined, as in the existing FP4 paged API. Setting
    clean_logits=True fills invalid columns with -inf; FP4 Decode needs an
    additional mask for this optional guarantee. No tensor values are read on
    CPU. All original public APIs stay available.
    """
    if isinstance(k_cache, (tuple, list)):
        if len(k_cache) != 2:
            raise ValueError("separated K cache must be a (k_int8, k_scales) pair")
        k_int8, k_scales = k_cache
        if not isinstance(q, torch.Tensor) or q.dtype != torch.int8:
            raise ValueError("separated K cache requires INT8 Q tensor")
        if k_int8.ndim != 2 or k_int8.shape[1] != 128 or k_int8.dtype not in (torch.int8, torch.uint8):
            raise ValueError("separated k_int8 must be INT8 [N, 128]")
        if k_scales.ndim != 1 or k_scales.shape[0] != k_int8.shape[0] or k_scales.dtype != torch.float32:
            raise ValueError("separated k_scales must be FP32 [N]")
        block_size = 1 if table_block_size is None else table_block_size
        if block_size != 1:
            raise ValueError("separated K cache requires table_block_size == 1")
        if candidate_block_size not in (4, 8):
            raise ValueError("candidate_block_size must be 4 or 8")
        if not hasattr(op, "_indexer_logits_paged_int8"):
            raise RuntimeError("sparse INT8 Indexer requires a rebuilt LightOp extension")
        if q.ndim == 3:
            q = q.unsqueeze(1)
        req_idx = None
        if request_indices is not None:
            req_idx = request_indices if request_indices.dtype == torch.int32 else request_indices.to(torch.int32)
        c_lens = None
        if cand_lens is not None:
            c_lens = cand_lens if cand_lens.dtype == torch.int32 else cand_lens.to(torch.int32)
        return op._indexer_logits_paged_int8(
            q, k_int8, weights, context_lens, block_table, max_context_len,
            block_size, candidate_blocks, candidate_block_size, clean_logits,
            k_scales, req_idx, c_lens,
        )

    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("K cache must be [pages,page_size,1,packed_width]")
    block_size = (k_cache.shape[1] if is_prefill else 8) if table_block_size is None else table_block_size
    if not isinstance(block_size, int) or block_size <= 0 or block_size % 8:
        raise ValueError("table_block_size must be a positive multiple of eight")
    if is_prefill and candidate_blocks is None:
        raise ValueError("sparse Prefill requires logical candidate_blocks")

    if isinstance(q, torch.Tensor):
        if q.dtype != torch.int8 or k_cache.dtype not in (torch.int8, torch.uint8) or k_cache.shape[3] != 132:
            raise ValueError("native sparse INT8 requires INT8 Q and a 132-byte K cache")
        if not hasattr(op, "_indexer_logits_paged_int8"):
            raise RuntimeError("sparse INT8 Indexer requires a rebuilt LightOp extension")
        if q.ndim == 3:
            q = q.unsqueeze(1)
        req_idx = None
        if request_indices is not None:
            req_idx = request_indices if request_indices.dtype == torch.int32 else request_indices.to(torch.int32)
        c_lens = None
        if cand_lens is not None:
            c_lens = cand_lens if cand_lens.dtype == torch.int32 else cand_lens.to(torch.int32)
        return op._indexer_logits_paged_int8(
            q, k_cache, weights, context_lens, block_table, max_context_len,
            block_size, candidate_blocks, candidate_block_size, clean_logits,
            None, req_idx, c_lens,
        )

    if not isinstance(q, (tuple, list)) or len(q) != 2:
        raise TypeError("Q must be an INT8 tensor or an MXFP4 (payload, scales) pair")
    payload, scales = q
    if (payload.dtype not in (torch.int8, torch.uint8) or payload.shape[-1] != 64
            or scales.dtype != torch.int32 or k_cache.shape[3] != 68
            or k_cache.dtype != torch.uint8):
        raise ValueError("sparse MXFP4 requires packed Q, INT32 UE8M0 scales and a 68-byte K cache")
    if payload.ndim == 3:
        payload = payload.unsqueeze(1)
    if scales.ndim == 2:
        scales = scales.unsqueeze(1)
    if is_prefill:
        if max_context_len != candidate_blocks.shape[1] * 8:
            raise ValueError("Prefill output width must match the eight-token candidates")
        if block_size != k_cache.shape[1]:
            raise ValueError("FP4 Prefill page table must address physical storage pages")
        if schedule_meta is None:
            raise ValueError("FP4 Prefill requires the existing query-pair metadata")
        if num_sms is None:
            num_sms = torch.cuda.get_device_properties(payload.device).multi_processor_count
        return _prefill_current_sparse_backend().prefill_sparse_fp8_fp4_paged_mqa_logits(
            payload, scales, k_cache, weights, context_lens, block_table,
            schedule_meta, candidate_blocks, max_context_len // 8, 8,
            num_sms, paired_rows, 0,
        )
    if candidate_blocks is not None:
        raise ValueError("FP4 Decode expects its existing physical candidate block table")
    logits = paged_mqa_logits_fp4(
        payload, scales, k_cache, weights, context_lens, block_table,
        schedule_meta, max_context_len, table_block_size=block_size,
    )
    if clean_logits:
        columns = torch.arange(max_context_len, device=logits.device)
        logits.masked_fill_(columns[None, :] >= context_lens.reshape(-1, 1), -torch.inf)
    return logits
def sampled_fp4_mqa_top512_plan(width, dense_rows):
    sample_cols = ((width + 63) // 64 + 3) // 4 * 4
    bytes_per_row = sample_cols * 4 + 2048 * 8 + 512 * 4 + 256
    half_budget = max(1, dense_rows * width * 4 // 2)
    sample_rows = max(1, min(8192, half_budget // bytes_per_row))
    fallback_rows = max(1, dense_rows // 2)
    return sample_rows, fallback_rows


def sampled_fp4_mqa_top512(q, k, k_scale, weights, starts, ends, width, *, fallback_rows=None):
    from .. import op
    from ..fuse_topk_transform import topk_transform_ragged_v2

    stride = 64
    sample_width = ((width + stride - 1) // stride + 3) // 4 * 4
    sample_starts = (starts + stride - 1) // stride
    sample_ends = (ends + stride - 1) // stride
    sample_scores = fp8_fp4_mqa_logits(
        (q, None), (k[::stride].contiguous(), k_scale[::stride].contiguous()),
        weights, sample_starts, sample_ends, False, sample_width,
    )
    rank = min(16, sample_width)
    thresholds = sample_scores.topk(rank, dim=1).values[:, -1].contiguous()
    retry_mask = torch.empty_like(starts, dtype=torch.bool)
    indices, counts = op.fp4_mqa_emit_top512(
        q, k, k_scale, weights, starts, ends, thresholds, width, retry_mask,
    )
    retry = torch.nonzero(retry_mask, as_tuple=True)[0]
    if fallback_rows is None:
        fallback_rows = max(1, retry.numel())
    if fallback_rows < 1:
        raise ValueError("fallback_rows must be positive")
    for start in range(0, retry.numel(), fallback_rows):
        rows = retry[start : start + fallback_rows]
        retry_starts = starts.index_select(0, rows)
        retry_ends = ends.index_select(0, rows)
        logits = fp8_fp4_mqa_logits(
            (q.index_select(0, rows), None), (k, k_scale),
            weights.index_select(0, rows), retry_starts, retry_ends, False, width,
        )
        selected = torch.empty((rows.numel(), 512), device=q.device, dtype=torch.int32)
        topk_transform_ragged_v2(
            logits, retry_ends - retry_starts, out_offsets=retry_starts, out_indices=selected,
        )
        indices.index_copy_(0, rows, selected)
        del logits
    return indices, sample_scores, counts


__all__.append("sampled_fp4_mqa_top512")


def flat_paged_mqa_top256_int8(query, kv_cache, weights, positions, requests, valid, table, width):
    """Compute sorted logical Top256 over the full visible ratio-4 sequence.

    kv_cache accepts (signed INT8 keys [slots,128], FP32 scales [slots]) with
    independent row strides, or the packed signed INT8 tensor [slots,132].
    """
    from .flat_index import select_flat_int8

    return select_flat_int8(query, kv_cache, weights, positions, requests, valid, table, width)


__all__.append("flat_paged_mqa_top256_int8")
