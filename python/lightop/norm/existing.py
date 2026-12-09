# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Direct bindings for existing LightOp normalization APIs."""

from .. import op as lightop_native
from ..groupnorm import CeluGN, GroupNorm
from ..layernorm import (
    AddLn,
    LayerNorm,
    LayerNormMixedFp32Weight,
    fused_add_layer_norm,
    layer_norm,
)
from ..rmsnorm import (
    RMSNorm,
    RMSNormAdd,
    RMSNormAddDropout,
    RMSNormAddDropoutBias,
    RMSNormDropout,
    RMSNormTorch,
    add_rms_norm_dynamic_quant,
    addrmsnormdynamicquant,
    fuse_fill_rms_x2_concat,
    fused_add_rms_norm,
    fused_rms_norm_contiguous,
    gemma_fused_add_rmsnorm,
    gemma_rms_norm_per_token_fp8_quant,
    gemma_rmsnorm,
    rms_norm_dynamic_per_token_quant,
    rms_norm_dynamic_per_token_quant_sglang,
    mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang,
    rms_norm,
    rms_norm_per_token_fp8_quant,
    rms_norm_per_token_quant,
    rmsnorm_backward,
    rmsnorm_forward,
)

# RMSNorm / LayerNorm native ops may be absent in selective builds.
_LAZY_OP_ALIASES = (
    "rms_norm_opt",
    "fused_add_rms_norm_opt",
    "rms_norm_no_weight",
    "rmsnorm_forward_autograd",
    "layer_norm_opt",
    "fused_add_layer_norm_opt",
    "layer_norm_fwd_1pass_opt",
)


def __getattr__(name):
    if name in _LAZY_OP_ALIASES:
        return getattr(lightop_native, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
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
    "rms_norm_dynamic_per_token_quant",
    "rms_norm",
    "rms_norm_no_weight",
    "rms_norm_per_token_fp8_quant",
    "rms_norm_opt",
    "rms_norm_per_token_quant",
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
