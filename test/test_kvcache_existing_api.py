# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility and correctness checks for LightOp KV-cache exports."""

import inspect

import pytest
import torch

import lightop
from lightop import op as lightop_native
import lightop.kvcache


EXISTING_KVCACHE_APIS = [
    "hcu_alloc_extend_kernel",
    "fused_metadata_kernel_general",
    "reshape_and_cache_cuda",
]

NATIVE_KVCACHE_APIS = [
    "fuse_act_quant_and_store_index_k_cache",
    "fuse_qk_quant_and_store_index_k_cache",
    "fused_quantize_and_store_mla_kv_cache",
    "quantize_nope_fp8_rope_bf16_pack_store",
    "fused_concat_and_store_mla_kv_cache",
]

WRAPPED_KVCACHE_APIS = [
    "hcu_alloc_decode_kernel",
    "dsa_cp_prefill_metadata_plan",
    "fused_dsa_cp_prefill_metadata",
    "prefill_gather_physical_kv",
    "dequantize_selected_attention_rows",
    "dsv41_gather_index_k_int8",
    "dsv4_gather_upconvert_compact_k_cache_paged",
    "gather_and_maybe_dequant_cache",
    "minimax_cp_cache_scatter",
    "dequantize_k_cache_paged_hcu_counted",
    "dsv4_dequantize_k_cache_paged_out",
    "dsv4_dequantize_sparse_topk_out",
    "dsv4_pack_c4_topk_workspace",
    "dsv4_pack_sparse_topk_workspace",
]

OPTIONAL_NATIVE_KVCACHE_APIS = [
    "fused_quantize_and_store_mla_kv_cache_dual",
    "main_kv_loc_to_compact",
    "indexer_k_norm_rope_hadamard_store",
    "fill_swa_ring_mapping",
    "dsv4_refresh_compact_swa_k_cache_paged",
    "compact_page_writes",
    "append_paged_index_history",
    "gather_and_update_paged_history",
]


@pytest.mark.parametrize("name", EXISTING_KVCACHE_APIS)
def test_existing_kvcache_api_is_direct_reexport(name):
    assert getattr(lightop.kvcache, name) is getattr(lightop, name)


@pytest.mark.parametrize("name", NATIVE_KVCACHE_APIS)
def test_native_kvcache_api_is_direct_binding(name):
    assert getattr(lightop.kvcache, name) is getattr(lightop_native, name)


def test_gather_cache_public_wrapper_and_native_entry_are_available():
    public_api = lightop.kvcache.gather_and_maybe_dequant_cache
    native_api = lightop_native.gather_and_maybe_dequant_cache

    assert callable(public_api)
    assert callable(native_api)
    assert public_api is not native_api
    assert public_api is lightop.gather_and_maybe_dequant_cache
    assert public_api.__module__ == "lightop.gather_and_maybe_dequant_cache"


def test_gather_cache_public_signature_matches_vllm():
    signature = inspect.signature(
        lightop.kvcache.gather_and_maybe_dequant_cache
    )
    assert list(signature.parameters) == [
        "src_cache",
        "dst",
        "block_table",
        "cu_seq_lens",
        "token_to_seq",
        "num_tokens",
        "kv_cache_dtype",
        "scale",
        "seq_starts",
    ]
    assert signature.parameters["seq_starts"].default is None
    assert signature.return_annotation in (None, "None")


def test_kvcache_public_api_inventory():
    expected = set(
        EXISTING_KVCACHE_APIS + NATIVE_KVCACHE_APIS + WRAPPED_KVCACHE_APIS
    )
    for name in OPTIONAL_NATIVE_KVCACHE_APIS:
        if hasattr(lightop_native, name):
            assert getattr(lightop.kvcache, name) is getattr(lightop_native, name)
            expected.add(name)
    if callable(getattr(lightop_native, "dequantize_paged_kv_dedup_out", None)):
        expected.update(
            {"dequantize_paged_kv_dedup_out", "DEQUANTIZE_PAGED_KV_DEDUP_VARIANT_ABI"}
        )
    assert set(lightop.kvcache.__all__) == expected


def test_hcu_alloc_extend_kernel_page_mapping():
    device = "cuda"
    pre_lens = torch.tensor([3, 4], dtype=torch.int64, device=device)
    seq_lens = torch.tensor([6, 7], dtype=torch.int64, device=device)
    last_locs = torch.tensor([10, 20], dtype=torch.int64, device=device)
    free_pages = torch.tensor([100, 101], dtype=torch.int64, device=device)
    output = torch.empty(6, dtype=torch.int64, device=device)

    lightop.kvcache.hcu_alloc_extend_kernel(
        pre_lens,
        seq_lens,
        last_locs,
        free_pages,
        output,
        bs=2,
        page_size=4,
    )

    expected = torch.tensor(
        [11, 400, 401, 404, 405, 406],
        dtype=torch.int64,
        device=device,
    )
    assert torch.equal(output, expected)
