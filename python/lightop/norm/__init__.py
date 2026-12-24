# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Normalization and residual-fusion APIs."""

from importlib import import_module

from .existing import (
    AddLn,
    add_rms_norm_dynamic_quant,
    addrmsnormdynamicquant,
    CeluGN,
    GroupNorm,
    LayerNorm,
    LayerNormMixedFp32Weight,
    layer_norm_fwd_1pass_opt,
    layer_norm_opt,
    layer_norm,
    RMSNorm,
    RMSNormAdd,
    RMSNormAddDropout,
    RMSNormAddDropoutBias,
    RMSNormDropout,
    RMSNormTorch,
    fuse_fill_rms_x2_concat,
    fused_add_rms_norm,
    fused_add_rms_norm_opt,
    fused_add_layer_norm_opt,
    fused_add_layer_norm,
    fused_rms_norm_contiguous,
    gemma_fused_add_rmsnorm,
    gemma_rms_norm_per_token_fp8_quant,
    gemma_rmsnorm,
    rms_norm_dynamic_per_token_quant,
    rms_norm_dynamic_per_token_quant_sglang,
    mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang,
    rms_norm,
    rms_norm_no_weight,
    rms_norm_per_token_fp8_quant,
    rms_norm_per_token_quant,
    rms_norm_opt,
    rmsnorm_backward,
    rmsnorm_forward,
    rmsnorm_forward_autograd,
)

_NATIVE_APIS = {"lm_faster_rmsquant"}

from .ihc_finish_rms_quant import (
    can_use_ihc_finish_rms_quant_int8,
    ihc_finish_rms_quant_int8,
    is_ihc_finish_rms_quant_int8_prepared,
    prepare_ihc_finish_rms_quant_int8,
)
from .ihc_reduce import (
    can_use_ihc_post_reduce,
    ihc_post_reduce,
    is_ihc_post_reduce_prepared,
    prepare_ihc_post_reduce,
)
from .rms_norm_gated_quant import (
    can_use_rms_norm_gated_sigmoid_quant_int8,
    prepare_rms_norm_gated_sigmoid_quant_int8,
    rms_norm_gated_sigmoid_quant_int8,
)
from .rms_norm_no_weight_hip import (
    can_use_rms_norm_no_weight_hip,
    is_rms_norm_no_weight_hip_prepared,
    prepare_rms_norm_no_weight_hip,
    rms_norm_no_weight_hip,
)
from .glm_xt_ihc import (
    glm_xt_ihc_pre,
    glm_xt_ihc_post,
    prepare_glm_xt_ihc_weight,
)


def __getattr__(name):
    if name not in _NATIVE_APIS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.native"), name)
    globals()[name] = value
    return value


__all__ = [
    "glm_xt_ihc_pre",
    "glm_xt_ihc_post",
    "prepare_glm_xt_ihc_weight",
    "can_use_ihc_finish_rms_quant_int8",
    "ihc_finish_rms_quant_int8",
    "is_ihc_finish_rms_quant_int8_prepared",
    "prepare_ihc_finish_rms_quant_int8",
    "can_use_ihc_post_reduce",
    "ihc_post_reduce",
    "is_ihc_post_reduce_prepared",
    "prepare_ihc_post_reduce",
    "can_use_rms_norm_gated_sigmoid_quant_int8",
    "prepare_rms_norm_gated_sigmoid_quant_int8",
    "rms_norm_gated_sigmoid_quant_int8",
    "can_use_rms_norm_no_weight_hip",
    "is_rms_norm_no_weight_hip_prepared",
    "prepare_rms_norm_no_weight_hip",
    "rms_norm_no_weight_hip",
    "add_rms_norm_dynamic_quant",
    "addrmsnormdynamicquant",
    "rms_norm_dynamic_per_token_quant_sglang",
    "mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang",
    "AddLn",
    "CeluGN",
    "fuse_fill_rms_x2_concat",
    "fused_add_rms_norm",
    "fused_add_rms_norm_opt",
    "fused_add_layer_norm_opt",
    "fused_add_layer_norm",
    "fused_rms_norm_contiguous",
    "gemma_fused_add_rmsnorm",
    "gemma_rms_norm_per_token_fp8_quant",
    "gemma_rmsnorm",
    "GroupNorm",
    "LayerNorm",
    "LayerNormMixedFp32Weight",
    "layer_norm_fwd_1pass_opt",
    "layer_norm_opt",
    "layer_norm",
    "lm_faster_rmsquant",
    "rms_norm_dynamic_per_token_quant",
    "rms_norm",
    "rms_norm_no_weight",
    "rms_norm_per_token_fp8_quant",
    "rms_norm_per_token_quant",
    "rms_norm_opt",
    "RMSNorm",
    "rmsnorm_backward",
    "rmsnorm_forward",
    "rmsnorm_forward_autograd",
    "RMSNormAdd",
    "RMSNormAddDropout",
    "RMSNormAddDropoutBias",
    "RMSNormDropout",
    "RMSNormTorch",
]

from .. import op as _native

for _name in ("dsv41_pool_adjacent_rows", "index_max4_norm", "exact_rms_norm"):
    if hasattr(_native, _name):
        globals()[_name] = getattr(_native, _name)
        __all__.append(_name)
