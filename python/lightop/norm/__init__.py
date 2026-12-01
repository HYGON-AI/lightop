# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Normalization and residual-fusion APIs."""

from importlib import import_module

from .existing import (
    AddLn,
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

_LAZY_APIS = {
    "lm_faster_rmsquant": ".native",
    "gated_rms_norm_per_token_int8_quant": "._gated_rms_norm_int8",
}


def __getattr__(name):
    module = _LAZY_APIS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = [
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
    "gated_rms_norm_per_token_int8_quant",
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

for _name in ("dsv41_pool_adjacent_rows", "index_max4_norm", "x3_index_rms"):
    if hasattr(_native, _name):
        globals()[_name] = getattr(_native, _name)
        __all__.append(_name)
