# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""KV-cache and sequence-metadata APIs."""

from importlib import import_module

from ..minimax_cp_cache_scatter import minimax_cp_cache_scatter

from ..fused_metadata import fused_metadata_kernel_general, fused_dsa_cp_prefill_metadata, dsa_cp_prefill_metadata_plan
from ..gather_and_maybe_dequant_cache import gather_and_maybe_dequant_cache
from ..kvcacheio import hcu_alloc_decode_kernel, hcu_alloc_extend_kernel
from ..reshape_and_cache_cuda import reshape_and_cache_cuda
from .dequantize_k_cache_paged import (
    dequantize_k_cache_paged_hcu_counted,
    dsv4_dequantize_k_cache_paged_out,
    x3_dequantize_attention_rows,
)
from .topk_workspace import (
    prefill_gather_physical_kv,
    dsv4_dequantize_sparse_topk_out,
    dsv4_pack_c4_topk_workspace,
    dsv4_pack_sparse_topk_workspace,
)
_LAZY_NATIVE_EXPORTS = (
    "dsv41_gather_index_k_int8",
    "fuse_act_quant_and_store_index_k_cache",
    "fuse_qk_quant_and_store_index_k_cache",
    "fused_quantize_and_store_mla_kv_cache",
    "quantize_nope_fp8_rope_bf16_pack_store",
    "fused_concat_and_store_mla_kv_cache",
)


def __getattr__(name):
    if name in _LAZY_NATIVE_EXPORTS:
        value = getattr(import_module(".native", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "dsv41_gather_index_k_int8",
    "minimax_cp_cache_scatter",

    "prefill_gather_physical_kv",
    "dsv4_pack_c4_topk_workspace",
    "dsv4_pack_sparse_topk_workspace",
    "dsv4_dequantize_sparse_topk_out",
    "dsv4_dequantize_k_cache_paged_out",
    "x3_dequantize_attention_rows",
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

from . import native as _native

for _name in ("fused_quantize_and_store_mla_kv_cache_dual", "main_kv_loc_to_compact", "indexer_k_norm_rope_hadamard_store", "fill_swa_ring_mapping"):
    if hasattr(_native, _name):
        globals()[_name] = getattr(_native, _name)
        __all__.append(_name)

from .native import dsv4_gather_upconvert_compact_k_cache_paged
__all__.append("dsv4_gather_upconvert_compact_k_cache_paged")

# Native extensions predating these optional paged-cache operators still import.
from .. import op as _native

for _name in ("compact_page_writes", "append_paged_index_history", "gather_and_update_paged_history"):
    if hasattr(_native, _name):
        globals()[_name] = getattr(_native, _name)
        __all__.append(_name)
