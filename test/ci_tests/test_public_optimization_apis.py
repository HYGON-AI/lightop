import subprocess
import sys


def test_category_exports_preserve_aliases():
    import lightop
    from lightop import attention, kvcache, norm
    from lightop.attention.mqa import mqa_logits_topk_sampled_int8
    from lightop.fused_metadata import dsa_cp_prefill_metadata_plan

    assert attention.mqa_logits_topk_sampled_int8 is mqa_logits_topk_sampled_int8
    assert kvcache.dsa_cp_prefill_metadata_plan is dsa_cp_prefill_metadata_plan
    for name in ("rms_norm_dynamic_per_token_quant_sglang",
                 "mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang",
                 "add_rms_norm_dynamic_quant",
                 "addrmsnormdynamicquant"):
        assert getattr(norm, name) is getattr(lightop, name)
        assert name in norm.__all__
    for category, names in (
        (attention, ("spark_mla_rope_cat_store", "indexer_q_rope_hadamard_quant",
                     "mla_q_absorb_rope_concat")),
        (kvcache, ("indexer_k_norm_rope_hadamard_store", "fill_swa_ring_mapping")),
    ):
        for name in names:
            assert getattr(category, name) is getattr(lightop.op, name)
            assert name in category.__all__
    for name in ("topk_transform_ragged_v2", "topk_transform_1024",
                 "fast_kpool_topk_transform_fused"):
        assert getattr(attention, name) is getattr(lightop, name)


def test_older_native_optional_symbols_do_not_break_imports():
    script = '''
import lightop
names = ("spark_mla_rope_cat_store", "indexer_q_rope_hadamard_quant",
         "mla_q_absorb_rope_concat", "indexer_k_norm_rope_hadamard_store",
         "fill_swa_ring_mapping")
for name in names:
    if hasattr(lightop.op, name):
        delattr(lightop.op, name)
from lightop import attention, kvcache, norm, quant
assert callable(attention.mqa_logits)
assert callable(norm.rms_norm)
assert callable(quant.per_token_dynamic_quant_int8)
assert not hasattr(kvcache, "fill_swa_ring_mapping")
'''
    subprocess.run([sys.executable, "-c", script], check=True)


def test_phase3a_registry_and_module_routing():
    from pathlib import Path
    import lightop
    from lightop.core import MODULES, owner_binary

    expected_modules = {
        "rmsnorm",
        "mqa_logits",
        "marlin_w4a16",
        "marlin_w4a8",
        "marlin_w4fp8",
        "layernorm",
        "groupnorm",
        "moe",
        "asm_gemm",
        "lmslim_gemm",
        "kvcache",
        "quant",
        "attention_prep",
        "topk_sampling",
    }
    assert expected_modules.issubset(MODULES.keys())

    routed_symbols = (
        ("asm_gemm", "gemm_w8a8_smooth_asm"),
        ("asm_gemm", "moe_w8a8_asm"),
        ("lmslim_gemm", "_lmslimquant_rocblas_gemm_fp16"),
        ("lmslim_gemm", "gemm_awq_w4a16"),
        ("kvcache", "store_kv_cache_paged"),
        ("kvcache", "dsv4_pack_c4_topk_workspace"),
        ("kvcache", "PREFILL_GATHER_TRITON_NAN_COMPAT_VERSION"),
        ("quant", "per_token_quant_fp8"),
        ("quant", "PER_TOKEN_QUANT_FP8_VERSION"),
        ("quant", "per_token_quant_int8_out_supports_gate"),
        ("attention_prep", "rotary_embedding_deepseek_fuse"),
        ("attention_prep", "dsv41_build_swa_token_ids"),
        ("attention_prep", "ROTARY_EMBEDDING_BF16_ROUNDED_OUT_ABI"),
        ("topk_sampling", "topk_transform_1024"),
        ("topk_sampling", "dsv41_ragged_topk_postprocess"),
        ("topk_sampling", "markov_gemv_add_argmax"),
    )
    for group, symbol in routed_symbols:
        assert hasattr(lightop.op, symbol), f"missing Phase 3A export: {symbol}"
        binary_name = Path(owner_binary(symbol)).name
        assert binary_name.startswith(f"module_{group}."), (
            f"{symbol} routed to {binary_name!r} instead of module_{group}"
        )


def test_selective_lmslim_gemm_import_without_rmsnorm():
    script = '''
import lightop
if hasattr(lightop.op, "rms_norm_dynamic_per_token_quant"):
    delattr(lightop.op, "rms_norm_dynamic_per_token_quant")
from lightop.gemm_ops import hipblaslt_w8a8_gemm, rocblas_scaled_mm_nn
assert callable(hipblaslt_w8a8_gemm)
assert callable(rocblas_scaled_mm_nn)
'''
    subprocess.run([sys.executable, "-c", script], check=True)


def test_phase3b_registry_and_module_routing():
    from pathlib import Path
    import lightop
    from lightop.core import MODULES, owner_binary

    expected_modules = {
        "rmsnorm",
        "mqa_logits",
        "marlin_w4a16",
        "marlin_w4a8",
        "marlin_w4fp8",
        "layernorm",
        "groupnorm",
        "moe",
        "asm_gemm",
        "lmslim_gemm",
        "kvcache",
        "quant",
        "attention_prep",
        "topk_sampling",
        "activation",
        "dense_gemm",
        "softmax",
    }
    assert expected_modules.issubset(MODULES.keys())

    routed_symbols = (
        ("activation", "droppath_forward_autograd"),
        ("activation", "fuse_silu_mul_clamp_quant"),
        ("activation", "SILU_CLAMP_QUANT_ROUNDING_VERSION"),
        ("activation", "swiglu_oai_int8_quant_contiguous_tables"),
        ("activation", "silu_and_mul_opt"),
        ("dense_gemm", "fused_linear_bias_forward_autograd"),
        ("dense_gemm", "create_gemmbias_handle"),
        ("dense_gemm", "fused_bmm"),
        ("dense_gemm", "gemm_w4_a16"),
        ("dense_gemm", "hc_mix_stats_sinkhorn_bf16x3"),
        ("dense_gemm", "dpskv4_hc_head_fused"),
        ("softmax", "softmax_forward_autograd"),
        ("softmax", "scaled_masked_softmax_forward_autograd"),
        ("softmax", "get_batch_per_block"),
        ("softmax", "topk_softmax"),
    )
    for group, symbol in routed_symbols:
        assert hasattr(lightop.op, symbol), f"missing Phase 3B export: {symbol}"
        binary_name = Path(owner_binary(symbol)).name
        assert binary_name.startswith(f"module_{group}."), (
            f"{symbol} routed to {binary_name!r} instead of module_{group}"
        )


def test_selective_phase3b_module_imports():
    script = '''
import lightop
for name in ("rms_norm_dynamic_per_token_quant", "fused_clamp_smooth"):
    if hasattr(lightop.op, name):
        delattr(lightop.op, name)
from lightop.activation import fuse_silu_mul_clamp_quant, DropPath
from lightop.gemm_ops import gemm_w4a16, fused_bmm
from lightop.attention import FuseSoftmax, FusedScaleMaskSoftmax
assert callable(fuse_silu_mul_clamp_quant)
assert DropPath is not None
assert callable(gemm_w4a16)
assert callable(fused_bmm)
assert FuseSoftmax is not None
assert FusedScaleMaskSoftmax is not None
'''
    subprocess.run([sys.executable, "-c", script], check=True)


def test_phase4_registry_module_routing_and_c_shell():
    from pathlib import Path
    import importlib
    import lightop
    from lightop.core import MODULES, native_binaries, owner_binary

    expected_modules = {
        "rmsnorm",
        "mqa_logits",
        "marlin_w4a16",
        "marlin_w4a8",
        "marlin_w4fp8",
        "layernorm",
        "groupnorm",
        "moe",
        "asm_gemm",
        "lmslim_gemm",
        "kvcache",
        "quant",
        "attention_prep",
        "topk_sampling",
        "activation",
        "dense_gemm",
        "softmax",
        "tensor_cp",
        "vision_loss",
    }
    assert expected_modules == set(MODULES.keys())

    routed_symbols = (
        ("tensor_cp", "sum_opt"),
        ("tensor_cp", "mean_opt"),
        ("tensor_cp", "ds_concat"),
        ("tensor_cp", "batch_linear_assignment"),
        ("tensor_cp", "fill_zeros"),
        ("tensor_cp", "reshape_to_float"),
        ("tensor_cp", "add_int8"),
        ("tensor_cp", "sub_int8"),
        ("tensor_cp", "pack_padded_sequence_custom"),
        ("tensor_cp", "engram_hash_ids_hcu"),
        ("tensor_cp", "interleave_rows_"),
        ("tensor_cp", "make_interleave_plan_"),
        ("vision_loss", "grid_sample_forward_autograd"),
        ("vision_loss", "grid_sample_forward"),
        ("vision_loss", "grid_sample_backward"),
        ("vision_loss", "accelerate_rnnt_loss"),
        ("vision_loss", "accelerate_ctc_loss"),
        ("vision_loss", "bilinear_upsample"),
        ("vision_loss", "bilinear_upsample_backward"),
        ("vision_loss", "ms_deform_attn_forward"),
        ("vision_loss", "ms_deform_attn_backward"),
        ("vision_loss", "box_cost"),
        ("vision_loss", "encode_reg_t"),
        ("vision_loss", "forward_polyfill_cuda"),
        ("vision_loss", "backward_polyfill_cuda"),
        ("vision_loss", "forward_polyfill_lightop"),
        ("vision_loss", "backward_polyfill_lightop"),
    )
    for group, symbol in routed_symbols:
        assert hasattr(lightop.op, symbol), f"missing Phase 4 export: {symbol}"
        binary_name = Path(owner_binary(symbol)).name
        assert binary_name.startswith(f"module_{group}."), (
            f"{symbol} routed to {binary_name!r} instead of module_{group}"
        )

    # Verify lightop._C is retained as a minimal compatibility shell.
    c_mod = importlib.import_module("lightop._C")
    public_c_exports = [n for n in dir(c_mod) if not n.startswith("__")]
    assert public_c_exports == [], f"Unexpected exports left in lightop._C: {public_c_exports}"
    binaries = native_binaries()
    assert "lightop._C" in binaries and Path(binaries["lightop._C"]).name.startswith("_C.")


def test_selective_phase4_module_imports():
    script = '''
import lightop
for name in ("rms_norm_dynamic_per_token_quant", "fused_clamp_smooth"):
    if hasattr(lightop.op, name):
        delattr(lightop.op, name)
from lightop.tensor import batch_linear_assignment, ds_cat, fill_zeros, mean, reshape_to_float, sum as lop_sum
from lightop.vision import GridSample, bilinear_upsample, bilinear_upsample_backward
from lightop.loss import CTCLoss, RNNTLoss
from lightop.engram import engram_hash_ids_hcu
assert callable(batch_linear_assignment)
assert callable(ds_cat)
assert callable(fill_zeros)
assert callable(mean)
assert callable(reshape_to_float)
assert callable(lop_sum)
assert GridSample is not None
assert callable(bilinear_upsample)
assert callable(bilinear_upsample_backward)
assert CTCLoss is not None
assert RNNTLoss is not None
assert callable(engram_hash_ids_hcu)
'''
    subprocess.run([sys.executable, "-c", script], check=True)
