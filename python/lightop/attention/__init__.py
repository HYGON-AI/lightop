# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Attention APIs."""

# Bumped when the paged_mqa_logits_fp4 signature changes; consumers feature-detect
# on it because an installed extension may predate the current ABI.
PAGED_MQA_LOGITS_FP4_ABI = 3

# dsv41_select_candidate_blocks has its own native contract change (the
# output_mask argument) and is therefore not covered by the marker above.
# Feature-detect it with dsv41_select_candidate_blocks.supports_mask_free;
# the default return_mask=True path still works against a build that predates
# the switch, only return_mask=False requires the rebuilt extension.

from ..minimax31_decode_lt import minimax31_project_qkv
from ..minimax_qk_norm_rope import (
    minimax_qk_norm_rope,
    minimax_qk_norm_rope_fp8_cache,
    supports_minimax_qk_norm_rope,
)

from ..dsv4_prefill import (
    COMBINE_TOPK_SWA_INDICES_ABI,
    combine_topk_swa_indices_hcu,
    dsv41_rope_fake_quant_store,
)
from .dsa_sparse_attention import dsa_sparse_attention
from .fused_infer_attention import fused_infer_attention
from .mhc import (fuse_mhc, mhc_combine_rmsnorm, mhc_repeat_cp_sglang,
                  prepare_fuse_mhc_weight, supports_mhc_repeat_cp_sglang)
from .mqa import (
    dsv41_gather_index_k_int8,
    dsv41_indexer_rope_int8,
    flat_paged_mqa_top256_int8,
    spec_indexer_logits,
    fp8_fp4_paged_sparse_mqa_logits,
    prefill_sparse_mqa_fused,
    sparse_fp8_fp4_paged_mqa_logits,
    fp8_fp4_mqa_logits,
    get_paged_mqa_logits_metadata,
    get_paged_mqa_logits_fp4_metadata,
    get_paged_sparse_mqa_logits_metadata,
    gather_paged_index_rows,
    mqa_logits,
    filter_paged_top256,
    request_paged_mqa_logits_int8,
    mqa_logits_topk_sampled_int8,
    sampled_mqa_logits_top512_int8,
    sampled_fp4_mqa_top512,
    paged_mqa_logits,
    paged_mqa_logits_grouped_int8,
    paged_mqa_logits_grouped_int8_fused_tail,
    paged_mqa_logits_persisten,
    paged_mqa_topk_sampled_int8,
    ordered_mqa_logits_bf16,
    paged_mqa_logits_fp4,
    sparse_paged_mqa_logits,
    paged_mqa_logits_route_lens,
    page_mqa_logits_sparse_mask,
    dsv41_candidate_block_table,
    dsv41_select_candidate_blocks,
    dsv41_pair_partners,
    dsv41_build_swa_token_ids,
    dsv41_remap_indices_to_staging,
    adaptive_top256_logical_ids,
    ordered_top256_logical_ids,
    dsv41_ragged_topk_postprocess,
)
from .qkv import (
    fuse_layernorm_rotary_embedding,
    fuse_rmsnorm_rope_quant_qkv,
    fused_deepseek_v4_qnorm_rope_kvnorm_rope,
    fused_deepseek_v4_qnorm_rope_kvnorm_rope_quant_insert_int32,
    fused_rms_norm_rope_contiguous,
    gemma_qkv_split_rms_rotary_embedding_fuse,
    gammarms_rotary_embedding_fuse_with_kv_store,
    gammarms_rotary_embedding_fuse_with_kv_store_fake,
    mimo_v2_split_rope_vscale_kv_store,
    rms_rotary_embedding_fuse,
    rms_rotary_embedding_fuse_with_kv_store,
    rms_rotary_embedding_fuse_with_kv_store_fake,
    split_qkv_rms_rotary_embedding_fuse_with_kv_store_quant,
)
from .sparse import (
    convert_req_index_to_global_index,
    fast_topk_transform_fused,
    fast_topk_transform_sparse_mask_fused,
    fast_topk_transform_ragged_fused,
    top_k_per_row_decode,
    top_k_per_row_prefill,
    topk_transform_512,
    topk_transform_1024,
    topk_transform_ragged_v2,
    fast_kpool_topk_transform_fused,
)
from .softmax import (
    FusedScaleMaskSoftmax,
    FusedScaleMaskSoftmaxDropout,
    FuseLogSoftmax,
    FuseSoftmax,
)
from .rope import (
    RotaryEmbedding,
    apply_rotary_pos_emb_index_fused,
    fuse_rms_mrope_cuda,
    INVERSE_ROPE_TAIL_QUANT_LAYOUT_ABI,
    inverse_rope_tail_quant_int8,
    rotary_embedding_deepseek_fuse,
    rotary_embedding_fuse,
)
from .swa_attention import (
    swa_attention_gate_quant,
    swa_qk_norm_rope_cache,
    swa_window_ranges,
)

__all__ = [
    "dsa_sparse_attention",
    "swa_attention_gate_quant",
    "swa_qk_norm_rope_cache",
    "swa_window_ranges",
    "fused_infer_attention",
    "dsv41_gather_index_k_int8",
    "dsv41_indexer_rope_int8",
    "sparse_paged_mqa_logits",
    "COMBINE_TOPK_SWA_INDICES_ABI",
    "combine_topk_swa_indices_hcu",
    "minimax31_project_qkv",
    "spec_indexer_logits",
    "minimax_qk_norm_rope",
    "minimax_qk_norm_rope_fp8_cache",
    "supports_minimax_qk_norm_rope",
    "fp8_fp4_paged_sparse_mqa_logits",
    "prefill_sparse_mqa_fused",
    "sparse_fp8_fp4_paged_mqa_logits",
    "topk_transform_1024",
    "topk_transform_ragged_v2",
    "fast_kpool_topk_transform_fused",
    "FusedScaleMaskSoftmax",
    "FusedScaleMaskSoftmaxDropout",
    "FuseLogSoftmax",
    "FuseSoftmax",
    "apply_rotary_pos_emb_index_fused",
    "convert_req_index_to_global_index",
    "fast_topk_transform_fused",
    "fast_topk_transform_sparse_mask_fused",
    "fast_topk_transform_ragged_fused",
    "fp8_fp4_mqa_logits",
    "fuse_layernorm_rotary_embedding",
    "fuse_rms_mrope_cuda",
    "fuse_rmsnorm_rope_quant_qkv",
    "fused_deepseek_v4_qnorm_rope_kvnorm_rope",
    "fused_deepseek_v4_qnorm_rope_kvnorm_rope_quant_insert_int32",
    "fused_rms_norm_rope_contiguous",
    "gemma_qkv_split_rms_rotary_embedding_fuse",
    "get_paged_mqa_logits_metadata",
    "get_paged_mqa_logits_fp4_metadata",
    "get_paged_sparse_mqa_logits_metadata",
    "gammarms_rotary_embedding_fuse_with_kv_store",
    "gammarms_rotary_embedding_fuse_with_kv_store_fake",
    "fuse_mhc",
    "mhc_combine_rmsnorm",
    "prepare_fuse_mhc_weight",
    "inverse_rope_tail_quant_int8",
    "INVERSE_ROPE_TAIL_QUANT_LAYOUT_ABI",
    "mhc_repeat_cp_sglang",
    "mimo_v2_split_rope_vscale_kv_store",
    "gather_paged_index_rows",
    "mqa_logits",
    "filter_paged_top256",
    "request_paged_mqa_logits_int8",
    "mqa_logits_topk_sampled_int8",
    "sampled_mqa_logits_top512_int8",
    "sampled_fp4_mqa_top512",
    "paged_mqa_logits",
    "paged_mqa_logits_grouped_int8",
    "paged_mqa_logits_grouped_int8_fused_tail",
    "paged_mqa_logits_persisten",
    "ordered_mqa_logits_bf16",
    "paged_mqa_logits_fp4",
    "paged_mqa_logits_route_lens",
    "dsv41_candidate_block_table",
    "dsv41_select_candidate_blocks",
    "dsv41_pair_partners",
    "dsv41_build_swa_token_ids",
    "dsv41_remap_indices_to_staging",
    "adaptive_top256_logical_ids",
    "ordered_top256_logical_ids",
    "dsv41_ragged_topk_postprocess",
    "dsv41_rope_fake_quant_store",
    "page_mqa_logits_sparse_mask",
    "rms_rotary_embedding_fuse",
    "rms_rotary_embedding_fuse_with_kv_store",
    "rms_rotary_embedding_fuse_with_kv_store_fake",
    "RotaryEmbedding",
    "rotary_embedding_deepseek_fuse",
    "rotary_embedding_fuse",
    "split_qkv_rms_rotary_embedding_fuse_with_kv_store_quant",
    "supports_mhc_repeat_cp_sglang",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
    "topk_transform_512",
]


# Older runtime op wheels may predate these optional, unrelated helpers.
from .. import op as _attention_native
if hasattr(_attention_native, "swa_ring_slots"):
    swa_ring_slots = _attention_native.swa_ring_slots
    __all__.append("swa_ring_slots")
for _helper in ("mhc_combine_rmsnorm", "inverse_rope_tail_quant_int8", "adaptive_top256_logical_ids", "ordered_top256_logical_ids", "ordered_mqa_logits_bf16", "dsv41_build_swa_token_ids", "dsv41_remap_indices_to_staging", "dsv41_ragged_topk_postprocess"):
    if not hasattr(_attention_native, _helper):
        globals().pop(_helper, None)
        __all__ = [name for name in __all__ if name != _helper]
del _helper, _attention_native

# Keep the rest of attention importable with installations lacking this extension.
try:
    from ..dsv41_indexer_prep import dsv41_indexer_rope_fake_quant
except ModuleNotFoundError as exc:
    if exc.name != "lightop._dsv41_prep":
        raise
else:
    __all__.append("dsv41_indexer_rope_fake_quant")

from . import qkv as _qkv

for _name in ('spark_mla_rope_cat_store', 'indexer_q_rope_hadamard_quant', 'mla_q_absorb_rope_concat'):
    if hasattr(_qkv, _name):
        globals()[_name] = getattr(_qkv, _name)
        __all__.append(_name)

__all__.append("flat_paged_mqa_top256_int8")

from .kda import (
    kda_causal_conv1d_varlen,
    kda_decode,
    kda_decode_verify,
    kda_prefill,
    kda_prefill_build_plan,
    kda_prefill_workspace_bytes,
    kda_rms_norm_gated,
    kda_rms_norm_gated_mxfp8,
    supports_kda,
)

__all__.extend([
    "supports_kda",
    "kda_causal_conv1d_varlen",
    "kda_prefill_workspace_bytes",
    "kda_prefill_build_plan",
    "kda_prefill",
    "kda_decode_verify",
    "kda_decode",
    "kda_rms_norm_gated",
    "kda_rms_norm_gated_mxfp8",
])
