# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from . import op


def hcu_alloc_decode_kernel(
    seq_lens_ptr,
    last_loc_ptr,
    free_page_ptr,
    out_indices,
    bs: int,
    page_size: int,
):
    """Append one KV slot per request, preserving free-page order.

    Positive sequence lengths include the new token. Sequence lengths and
    previous locations accept contiguous INT32 or INT64; free-page IDs and
    caller-owned output are INT64. The caller supplies enough free pages.
    Runs on the current stream, including graph capture; no CPU tensor reads.
    """
    return op.hcu_alloc_decode_kernel(
        seq_lens_ptr, last_loc_ptr, free_page_ptr, out_indices, bs, page_size
    )


def hcu_alloc_extend_kernel(
    pre_lens_ptr,
    seq_lens_ptr,
    last_loc_ptr,
    free_page_ptr,
    out_indices,
    bs: int,
    page_size: int,
):
    """Allocate KV slots for the first ``bs`` requests in metadata order.

    All tensors must be contiguous INT64 on the same GPU. The caller supplies
    enough free pages and a flat output buffer sized for the total extension.
    """
    return op.hcu_alloc_extend_kernel(
        pre_lens_ptr,
        seq_lens_ptr,
        last_loc_ptr,
        free_page_ptr,
        out_indices,
        bs,
        page_size,
    )
