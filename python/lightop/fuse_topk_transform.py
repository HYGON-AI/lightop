# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from typing import Optional
from lightop import op
import torch


def topk2048_workspace_size(rows: int, width: int) -> int:
    """Bytes to reserve in one contiguous uint8 tensor per concurrent graph."""
    return op.topk2048_workspace_size(rows, width)


def topk_transform_2048(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_indices: torch.Tensor,
    workspace: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    out_offsets: Optional[torch.Tensor] = None,
    page_tables: Optional[torch.Tensor] = None,
    page_size: int = 1,
    request_indices: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    out_raw_indices: Optional[torch.Tensor] = None,
    counts: Optional[torch.Tensor] = None,
) -> None:
    """Graph-safe Top2048 over FP32 windows with preallocated int32 outputs.

    Winners are emitted in ascending window-local column order, breaking
    ties by smaller column. Signed zeros tie, NaNs rank below -inf. Short
    rows retain every column and end in -1. Supply either additive offsets
    or a physical page table, or neither for local IDs. Table rows default
    to query rows. Use request_indices or cu_seqlens_q for packed queries.

    Segmented fallback runs at widths >= 262144 or at widths >= 131072
    with at most 128 rows. Other shapes use the ordinary selection path.
    Reserve topk2048_workspace_size(*scores.shape) bytes before capture.
    The contiguous uint8 workspace (8-byte aligned), outputs and optional
    int32 candidate counts must be disjoint from each other and all inputs.
    Counts report the untruncated shortlist size, or length for short rows.
    No device allocation, synchronization or host read of tensor values.
    """
    if workspace is None or out_indices.ndim != 2 or out_indices.shape[1] != 2048:
        raise ValueError("Top2048 requires workspace and a [rows, 2048] output")
    op.topk_transform_v2_interface(
        scores,
        seq_lens,
        out_indices,
        starts=row_starts,
        offsets=out_offsets,
        pages=page_tables,
        page_size=page_size,
        requests=request_indices,
        cu=cu_seqlens_q,
        raw=out_raw_indices,
        workspace=workspace,
        counts=counts,
    )


def fast_topk_v2(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    *,
    out_indices: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return local columns for fully materialized windows, including -inf.

    Numeric order and padding match topk_transform_2048. Supply out_indices
    before graph capture. K=2048 with width > 6144 also requires workspace
    during capture.
    """
    if topk not in (512, 1024, 2048):
        raise ValueError("expected topk=512, 1024 or 2048")
    if out_indices is None:
        with torch.cuda.device(score.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("provide out_indices before TopK graph capture")
            out_indices = score.new_empty((score.shape[0], topk), dtype=torch.int32)
    elif out_indices.shape != (score.shape[0], topk):
        raise ValueError("out_indices must have shape [rows, topk]")
    op.topk_transform_v2_interface(
        score, lengths, out_indices, starts=row_starts, workspace=workspace
    )
    return out_indices


def topk_transform_paged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata=None,
    out_raw_indices: Optional[torch.Tensor] = None,
    *,
    workspace: Optional[torch.Tensor] = None,
    row_starts: Optional[torch.Tensor] = None,
    request_indices: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
) -> None:
    """Map Top512/1024/2048 to physical token slots in logical column order.

    With page_tables=None and page_size=1, return window-local columns.
    The positional metadata argument is accepted for SGLang compatibility.
    HIP plans directly from tensor shapes and the current device, without
    reading a JIT plan. Floating-point order matches topk_transform_2048.
    For K=2048 with width > 6144, graph capture requires a workspace of
    topk2048_workspace_size(*scores.shape) bytes allocated beforehand.
    """
    op.topk_transform_v2_interface(
        scores,
        seq_lens,
        out_page_indices,
        starts=row_starts,
        pages=page_tables,
        page_size=page_size,
        requests=request_indices,
        cu=cu_seqlens_q,
        raw=out_raw_indices,
        workspace=workspace,
    )


def topk_transform_512(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """Paged Top512 (or Top1024 by output width), with optional logical IDs.

    On wave64 HIP, SGL_USE_LIGHTOP_TOPK_BACKAND=0 (also the default) selects
    exact adaptive TopK. Its output IDs are sorted by logical position.
    Backends 1 and 2 retain their previous behavior and supported K values.
    """
    topk = out_page_indices.shape[1]
    if topk == 512:
        op.topk_transform_512(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )
    elif topk == 1024:
        op.topk_transform_1024(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )
    else:
        raise ValueError(f"unsupported topk={topk}; expected 512 or 1024")

def topk_transform_1024(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """Paged Top1024; backend 0/default uses native adaptive selection on HIP."""
    op.topk_transform_1024(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
    )

def fast_topk_transform_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    page_table_size_1: torch.Tensor,  # NOTE: page size should be 1
    cu_seqlens_q: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    parallel_candidates: bool = False,
    long_parallel_candidates: bool = False,
) -> torch.Tensor:
    """
    Get the topk indices of the score tensor and then transform the topk indices
    to indices to the page table (page_size = 1)
    On wave64 HIP, SGL_USE_LIGHTOP_TOPK_BACKAND=0 or unset selects the exact
    adaptive Top2048 implementation. It reads valid FP32 scores according to lengths,
    leaves output ordering unspecified, and breaks equal ordered-FP32-key ties by smaller
    logical ID. Set the environment variable before the first call.
    Top512/1024 and ragged Top2048 share the adaptive selection core;
    backend 1 retains the previous implementation; backend 2 requires Top512.
    Args:
        score: The score tensor of shape (B, L). The score tensor is the logits
            between the query and the key whose layout is either ragged or paged.
            row_starts is only required when the key is ragged.
        lengths: The lengths tensor of shape (B)
        page_table_size_1: The page table tensor of shape (Batch, topk)
        cu_seqlens_q: The cumulative sequence lengths tensor of shape (Batch + 1)
        topk: The number of topk indices to get
        row_starts: The start index of each row in the score tensor of shape (B).
            For each row i, topk only applies to section [row_starts[i], row_starts[i] + lengths[i]]
            of the score tensor. It's only used for cases where the key is
            ragged, i.e. during extend and draft extend.
        parallel_candidates: Use bounded parallel candidate compaction for supported
            paged geometry. Underfilled or overflowing candidates fall back to exact
            full-row selection; unsupported geometry retains the original path.
        long_parallel_candidates: Opt into parallel Top2048 selection for 18-row
            paged graph buffers with long context. Score pitch may include speculative
            headroom; unsupported geometry uses the original path. Full FP32 scans
            certify candidates and underfill/overflow use exact selection.
    Returns:
        The topk indices tensor of shape (B, topk)
    """
    assert (
        topk == 2048
    ), "fast_topk_transform_fused is only optimized for deepseek v3.2 model, where topk=2048"
    assert score.dim() == 2
    src_page_table = page_table_size_1
    dst_page_table = score.new_empty((score.shape[0], topk), dtype=torch.int32)
    extra_args = {"long_parallel_candidates": True} if long_parallel_candidates else {}
    op.fast_topk_transform_interface(
        score, lengths, dst_page_table, src_page_table, cu_seqlens_q, row_starts,
        parallel_candidates, **extra_args
    )
    return dst_page_table


def fast_topk_transform_sparse_mask_fused(
    score: torch.Tensor,
    nonzero_mask: torch.Tensor,
    lengths: torch.Tensor,
    page_table_size_1: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Exact TopK over sparse paged-MQA output.

    ``nonzero_mask`` packs 16 score positions into every int16 element.
    Masked-out positions are reconstructed as positive zero without reading
    the corresponding uninitialized score storage.
    """

    if topk != 2048:
        raise ValueError("sparse-mask TopK requires topk=2048")
    if score.dim() != 2 or score.dtype != torch.float32:
        raise ValueError("score must be float32 [rows, width]")
    expected_mask_width = (score.shape[1] + 15) // 16
    if (nonzero_mask.dtype != torch.int16 or nonzero_mask.dim() != 2 or
            nonzero_mask.shape != (score.shape[0], expected_mask_width)):
        raise ValueError(
            "nonzero_mask must be int16 [rows, ceil(width/16)]")
    dst_page_table = score.new_empty(
        (score.shape[0], topk), dtype=torch.int32)
    op.fast_topk_transform_sparse_mask_interface(
        score,
        nonzero_mask,
        lengths,
        dst_page_table,
        page_table_size_1,
        cu_seqlens_q,
    )
    return dst_page_table

def topk_transform_ragged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_offsets: torch.Tensor,
    out_indices: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
) -> None:
    """Fuse exact wave64 HIP ragged Top256/512/1024/2048 and index remapping.

    Select from each row's ``[start:start + seq_lens[row]]`` window, then
    write window-local indices plus ``out_offsets[row]`` into the preallocated
    int32 output. ``start`` is zero when ``row_starts`` is absent. Underfilled
    rows are padded with -1; output ordering is unspecified. Scores remain
    unchanged. Unlike the legacy ragged API, this always uses the exact HIP
    core, independently of SGL_USE_LIGHTOP_TOPK_BACKAND.

    Scores must be FP32 with contiguous columns and non-overlapping rows;
    metadata/output must be contiguous int32 on the same device. Callers must
    provide nonnegative lengths/starts within each row, nonnegative offsets
    whose mapped IDs fit int32, and no NaN scores. Tensor metadata values are
    not copied to the host, so current-stream and graph replay remain async.
    For K=2048 the ordered FP32 bit convention is retained. An explicit
    workspace enables split filtering during capture, as in paged v2.
    """
    if workspace is not None:
        if out_indices.ndim != 2 or out_indices.shape[1] != 2048 or out_offsets is None:
            raise ValueError("ragged workspace requires Top2048 and out_offsets")
        op.topk_transform_v2_interface(
            scores,
            seq_lens,
            out_indices,
            starts=row_starts,
            offsets=out_offsets,
            workspace=workspace,
            ordered=True,
        )
        return
    op.topk_transform_ragged_v2_interface(
        scores, seq_lens, out_indices, out_offsets, row_starts
    )


def fast_topk_transform_ragged_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk_indices_offset: torch.Tensor,  # ragged kv
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Get the topk indices of the score tensor and then transform the topk indices to
    indices to ragged kv (non-paged). This function is only used for extend,
    not including draft extend.
    On HIP, backend 0/default uses the same exact adaptive selection as the
    paged interface, then adds each row's topk_indices_offset.
    Args:
        score: The score tensor of shape (B, L). The score tensor is the logits
            between the query and the key which can be ragged or paged.
            row_starts is only required when the key is ragged.
        lengths: The lengths tensor of shape (B)
        topk_indices_offset: The offset of topk indices in ragged kv of shape (B)
        topk: The number of topk indices to get
        row_starts: The start index of each row in the score tensor of shape (B).
            For each row i, topk only applies to section [row_starts[i], row_starts[i] + lengths[i]]
            of the score tensor. It can be None if only the fast path is triggered,
            in the case of all values in lengths <= topk (not checked in the kernel,
            guaranteed by the caller).
    Returns:
        The topk indices tensor of shape (B, topk)
    """
    assert (
        topk == 2048
    ), "fast_topk_transform_ragged_fused is only optimized for deepseek v3.2 model, where topk=2048"
    assert score.dim() == 2
    topk_indices_ragged = score.new_empty((score.shape[0], topk), dtype=torch.int32)
    op.fast_topk_transform_ragged_interface(
        score, lengths, topk_indices_ragged, topk_indices_offset, row_starts
    )
    return topk_indices_ragged


def fast_kpool_topk_transform_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    pool_size: int,
    topk: int,
    page_table: Optional[torch.Tensor] = None,
    topk_indices_offset: Optional[torch.Tensor] = None,
    row_starts: Optional[torch.Tensor] = None,
    seq_lens: Optional[torch.Tensor] = None,
    out_rows: Optional[int] = None,
    page_table_row_index: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fuse deterministic pooled TopK, token expansion, mapping, and tail append.

    History groups are ordered by descending ordered-FP32 score key, then by
    ascending window-local group ID for equal keys. Boundary ties also choose
    the smaller group IDs. Each selected group expands in token order; tail
    tokens follow the history and unused output slots remain -1. The ordering
    is fixed before page-table/offset mapping, so physical allocation does not
    affect it. Selection and ordering stay in the same current-stream kernel
    for pool sizes 4 and 16, including short rows and Graph replay.

    Signed zeros and NaN payloads retain the selector's ordered-FP32-bit
    semantics. This defines a stable tie rule; it does not promise the same
    tie order as torch.topk, whose tied indices are not generally stable.
    """
    if pool_size not in (4, 16) or topk != 2048:
        raise ValueError(
            "fast_kpool_topk_transform_fused requires pool_size=4 or 16 "
            "and topk=2048"
        )
    if seq_lens is None:
        raise ValueError("seq_lens is required for the kpool tail")
    if page_table is not None and topk_indices_offset is not None:
        raise ValueError("page_table and topk_indices_offset are mutually exclusive")
    if topk_indices_offset is not None and topk_indices_offset.ndim == 2:
        topk_indices_offset = topk_indices_offset.squeeze(1)

    output_rows = score.shape[0] if out_rows is None else out_rows
    output = torch.empty(
        (output_rows, topk + pool_size - 1),
        dtype=torch.int32,
        device=score.device,
    )
    op.fast_kpool_topk_transform_interface(
        score,
        lengths,
        output,
        pool_size,
        seq_lens,
        page_table,
        topk_indices_offset,
        row_starts,
        page_table_row_index,
    )
    return output
