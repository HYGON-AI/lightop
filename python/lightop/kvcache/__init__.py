# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""KV-cache and sequence-metadata APIs."""

from .. import op as _op
from ..fused_metadata import (
    dsa_cp_prefill_metadata_plan,
    fused_dsa_cp_prefill_metadata,
    fused_metadata_kernel_general,
)
from ..gather_and_maybe_dequant_cache import gather_and_maybe_dequant_cache
from ..kvcacheio import hcu_alloc_decode_kernel, hcu_alloc_extend_kernel
from ..minimax_cp_cache_scatter import minimax_cp_cache_scatter
from ..reshape_and_cache_cuda import reshape_and_cache_cuda
from . import native as _native
from .dequantize_k_cache_paged import (
    dequantize_k_cache_paged_hcu_counted,
    dequantize_selected_attention_rows,
    dsv4_dequantize_k_cache_paged_out,
)
from .native import (
    dsv4_gather_upconvert_compact_k_cache_paged,
    dsv41_gather_index_k_int8,
    fuse_act_quant_and_store_index_k_cache,
    fuse_qk_quant_and_store_index_k_cache,
    fused_concat_and_store_mla_kv_cache,
    fused_quantize_and_store_mla_kv_cache,
    quantize_nope_fp8_rope_bf16_pack_store,
)
from .topk_workspace import (
    dsv4_dequantize_sparse_topk_out,
    dsv4_pack_c4_topk_workspace,
    dsv4_pack_sparse_topk_workspace,
    prefill_gather_physical_kv,
)

__all__ = [
    "dsv41_gather_index_k_int8",
    "dsv4_gather_upconvert_compact_k_cache_paged",
    "minimax_cp_cache_scatter",
    "prefill_gather_physical_kv",
    "dsv4_pack_c4_topk_workspace",
    "dsv4_pack_sparse_topk_workspace",
    "dsv4_dequantize_sparse_topk_out",
    "dsv4_dequantize_k_cache_paged_out",
    "dequantize_selected_attention_rows",
    "dequantize_k_cache_paged_hcu_counted",
    "hcu_alloc_extend_kernel",
    "hcu_alloc_decode_kernel",
    "fuse_act_quant_and_store_index_k_cache",
    "fuse_qk_quant_and_store_index_k_cache",
    "fused_metadata_kernel_general",
    "fused_dsa_cp_prefill_metadata",
    "dsa_cp_prefill_metadata_plan",
    "fused_quantize_and_store_mla_kv_cache",
    "quantize_nope_fp8_rope_bf16_pack_store",
    "reshape_and_cache_cuda",
    "fused_concat_and_store_mla_kv_cache",
    "gather_and_maybe_dequant_cache",
]

for _name in (
    "fused_quantize_and_store_mla_kv_cache_dual",
    "main_kv_loc_to_compact",
    "indexer_k_norm_rope_hadamard_store",
    "fill_swa_ring_mapping",
):
    if hasattr(_native, _name):
        globals()[_name] = getattr(_native, _name)
        __all__.append(_name)

# Native extensions predating these optional paged-cache operators still import.
if callable(getattr(_op, "dequantize_paged_kv_dedup_out", None)):
    from .dequantize_k_cache_paged import (
        DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI as DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI,
        dequantize_paged_kv_dedup_out as dequantize_paged_kv_dedup_out,
    )

    __all__.extend(
        ("DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI", "dequantize_paged_kv_dedup_out")
    )

for _name in (
    "dsv4_refresh_compact_swa_k_cache_paged",
    "compact_page_writes",
    "append_paged_index_history",
    "gather_and_update_paged_history",
):
    if hasattr(_op, _name):
        globals()[_name] = getattr(_op, _name)
        __all__.append(_name)
