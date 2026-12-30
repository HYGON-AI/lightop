# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility checks for existing LightOp attention exports."""

import pytest
from importlib.util import find_spec

import lightop
from lightop.attention import mqa
from lightop import op as lightop_native
import lightop.attention


EXISTING_ATTENTION_APIS = [
    "FusedScaleMaskSoftmax",
    "FusedScaleMaskSoftmaxDropout",
    "FuseLogSoftmax",
    "FuseSoftmax",
    "apply_rotary_pos_emb_index_fused",
    "fast_topk_transform_fused",
    "fast_topk_transform_ragged_fused",
    "fuse_rms_mrope_cuda",
    "fuse_rmsnorm_rope_quant_qkv",
    "fused_rms_norm_rope_contiguous",
    "gammarms_rotary_embedding_fuse_with_kv_store",
    "gammarms_rotary_embedding_fuse_with_kv_store_fake",
    "mimo_v2_split_rope_vscale_kv_store",
    "mqa_logits",
    "rms_rotary_embedding_fuse",
    "rms_rotary_embedding_fuse_with_kv_store",
    "rms_rotary_embedding_fuse_with_kv_store_fake",
    "RotaryEmbedding",
    "split_qkv_rms_rotary_embedding_fuse_with_kv_store_quant",
    "topk_transform_512",
]

PREEXISTING_CATEGORY_ONLY_APIS = [
    "rotary_embedding_deepseek_fuse",
]

NEW_ATTENTION_APIS = [
    "fuse_layernorm_rotary_embedding",
    "fused_deepseek_v4_qnorm_rope_kvnorm_rope",
    "fused_deepseek_v4_qnorm_rope_kvnorm_rope_quant_insert_int32",
    "get_paged_mqa_logits_metadata",
    "paged_mqa_logits",
    "fp8_fp4_mqa_logits",
    "convert_req_index_to_global_index",
    "dsv41_build_swa_token_ids",
    "dsv41_candidate_block_table",
    "dsv41_pair_partners",
    "dsv41_ragged_topk_postprocess",
    "dsv41_remap_indices_to_staging",
    "dsv41_rope_fake_quant_store",
    "dsv41_select_candidate_blocks",
    "fast_topk_transform_sparse_mask_fused",
    "fp8_fp4_paged_sparse_mqa_logits",
    "gemma_qkv_split_rms_rotary_embedding_fuse",
    "get_paged_mqa_logits_fp4_metadata",
    "get_paged_sparse_mqa_logits_metadata",
    "mhc_repeat_cp_sglang",
    "minimax_qk_norm_rope",
    "page_mqa_logits_sparse_mask",
    "paged_mqa_logits_fp4",
    "paged_mqa_logits_persisten",
    "paged_mqa_logits_route_lens",
    "prefill_sparse_mqa_fused",
    "rotary_embedding_fuse",
    "sparse_fp8_fp4_paged_mqa_logits",
    "supports_mhc_repeat_cp_sglang",
    "supports_minimax_qk_norm_rope",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
]

# These exports predate the direct INT8 Indexer path. Keep the inventory
# explicit so a missing API is not hidden by deriving it from __all__.
ADDITIONAL_ATTENTION_APIS = [
    "spec_indexer_logits",
    "dsa_sparse_attention",
    "swa_window_ranges",
    "swa_attention_gate_quant",
    "swa_qk_norm_rope_cache",
    "fuse_mhc",
    "prepare_fuse_mhc_weight",
    "INVERSE_ROPE_TAIL_QUANT_LAYOUT_ABI",
    "sampled_mqa_logits_top512_int8",
    "sampled_fp4_mqa_top512",
    "flat_paged_mqa_top256_int8",
    "paged_mqa_logits_grouped_int8",
    "paged_mqa_logits_grouped_int8_fused_tail",
    "COMBINE_TOPK_SWA_INDICES_ABI",
    "combine_topk_swa_indices_hcu",
    "fast_kpool_topk_transform_fused",
    "mqa_logits_topk_sampled_int8",
    "topk_transform_1024",
    "topk_transform_ragged_v2",
    "adaptive_top256_logical_ids",
    "fused_infer_attention",
    "gather_paged_index_rows",
    "minimax31_project_qkv",
    "minimax_qk_norm_rope_fp8_cache",
    "ordered_mqa_logits_bf16",
    "ordered_top256_logical_ids",
    "filter_paged_top256",
    "request_paged_mqa_logits_int8",
]

DIRECT_INT8_INDEXER_APIS = [
    "dsv41_indexer_rope_int8",
    "dsv41_gather_index_k_int8",
    "sparse_paged_mqa_logits",
]


@pytest.mark.parametrize("name", EXISTING_ATTENTION_APIS)
def test_existing_attention_api_is_direct_reexport(name):
    assert getattr(lightop.attention, name) is getattr(lightop, name)


def test_preexisting_native_attention_api_is_direct_binding():
    assert lightop.attention.rotary_embedding_deepseek_fuse is (
        lightop_native.rotary_embedding_deepseek_fuse
    )


@pytest.mark.parametrize(
    "name", ["get_paged_mqa_logits_metadata", "paged_mqa_logits"]
)
def test_paged_mqa_api_reuses_existing_wrapper(name):
    assert getattr(lightop.attention, name) is getattr(mqa, name)


@pytest.mark.parametrize("name", NEW_ATTENTION_APIS[:3])
def test_new_native_attention_api_is_direct_binding(name):
    assert getattr(lightop.attention, name) is getattr(lightop_native, name)


def test_packed_attention_reexports():
    from lightop.attention.dsa_sparse_attention import dsa_sparse_attention
    from lightop.attention.swa_attention import (
        swa_attention_gate_quant,
        swa_qk_norm_rope_cache,
        swa_window_ranges,
    )

    for fn in (
        dsa_sparse_attention,
        swa_window_ranges,
        swa_attention_gate_quant,
        swa_qk_norm_rope_cache,
    ):
        assert getattr(lightop.attention, fn.__name__) is fn
        assert callable(getattr(lightop_native, fn.__name__))


def test_attention_public_api_inventory():
    expected = set(
        EXISTING_ATTENTION_APIS
        + PREEXISTING_CATEGORY_ONLY_APIS
        + NEW_ATTENTION_APIS
        + ADDITIONAL_ATTENTION_APIS
        + DIRECT_INT8_INDEXER_APIS
    )
    for name in ("swa_ring_slots", "mhc_combine_rmsnorm", "inverse_rope_tail_quant_int8"):
        if hasattr(lightop_native, name):
            expected.add(name)
    for name in (
        "adaptive_top256_logical_ids", "ordered_top256_logical_ids", "ordered_mqa_logits_bf16",
        "dsv41_build_swa_token_ids", "dsv41_remap_indices_to_staging",
        "dsv41_ragged_topk_postprocess",
    ):
        if not hasattr(lightop_native, name):
            expected.discard(name)
    if find_spec("lightop._dsv41_prep") is not None:
        expected.add("dsv41_indexer_rope_fake_quant")
    from lightop.attention import qkv
    for name in (
        "spark_mla_rope_cat_store", "indexer_q_rope_hadamard_quant",
        "mla_q_absorb_rope_concat",
    ):
        if hasattr(qkv, name):
            expected.add(name)
    assert set(lightop.attention.__all__) == expected
