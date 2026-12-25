# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Mixture-of-Experts APIs."""

from importlib import import_module

from .mega_gate import bf16_mega_gate_hcu
from .router import bf16_router_gemm

from .config import (
    get_moe_cuda_config,
    get_moe_cuda_config_w16a16,
    get_moe_cuda_config_w4a8,
    get_moe_cuda_marlin_config,
    get_moe_cuda_marlin_config_w16a16,
    get_moe_cuda_marlin_config_w4a16,
    get_moe_cuda_marlin_config_w4a8,
    get_moe_groupgemm_config_w4a8,
    get_moe_groupgemm_marlin_config_w4a8,
)
from .expert_parallel import (
    ep_build_m_indices,
    ep_gather,
    ep_scatter,
    moe_gather,
    moe_gather_build_inv_perm,
    moe_gather_sp_res_range,
    moe_gather_should_apply_residual,
)
from .gemm import (
    moe_gemm_w16a16,
    moe_gemm_w4a8,
    moe_gemm_w8a8,
    moe_groupgemm_w4a8,
)
from .marlin import (
    moe_gemm_marlin_w16a16,
    moe_gemm_marlin_w4a8,
    moe_gemm_marlin_w8a8,
    moe_gemm_marlin_w8a8_blockwise_fp8,
    moe_gemm_marlin_w8a8_fp8,
    moe_groupgemm_marlin_w4a8,
    moe_marlin_w4a16,
)
from .group_matmul_gelu_quant import (
    group_matmul_gelu_quant,
    group_matmul_gelu_quant_fp8,
    group_matmul_gelu_quant_int8,
)
from .group_matmul import group_matmul
from .group_matmul_swiglu_quant import group_matmul_swiglu_quant
from .moe_finalize_routing import build_src_to_dst, moe_finalize_routing
from .moe_init_routing import moe_init_routing
from .permutation import (
    fuse_groupgemm_permute_quant,
    groupgemm_permute,
    groupgemm_unpermute,
)
from .routing import (
    kimi_k2_moe_fused_gate,
    moe_align_block_size,
    moe_align_block_size_out,
    moe_fused_gate,
    moe_fused_gate_sqrtsoftplus,
    moe_fused_gate_sqrtsoftplus_v41_hcu,
    moe_fused_gate_sqrtsoftplus_v41_hcu_fused,
    moe_fused_gate_sqrtsoftplus_v41_hcu_deepep,
    moe_sum,
    topk_ids_postprocess,
    topk_softmax,
)

_LMSLIM_NATIVE_APIS = {
    "fused_experts_cuda",
    "fused_experts_impl_fp8_marlin",
    "fused_experts_impl_cuda",
    "fused_experts_impl_int4",
    "fused_experts_impl_int8",
    "fused_experts_impl_int8_marlin",
    "fused_experts_impl_w4a16",
    "fused_experts_impl_w4a8",
    "fused_experts_impl_w4a8_marlin",
    "fused_experts_w4a16",
    "groupgemm_impl_w4a8",
    "groupgemm_impl_w4a8_marlin",
}


def __getattr__(name):
    if name not in _LMSLIM_NATIVE_APIS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.native"), name)
    globals()[name] = value
    return value


__all__ = [
    "group_matmul",
    "group_matmul_swiglu_quant",
    "build_src_to_dst",
    "bf16_router_gemm",
    "bf16_mega_gate_hcu",
    "ep_build_m_indices",
    "ep_gather",
    "ep_scatter",
    "moe_gather",
    "moe_gather_build_inv_perm",
    "moe_gather_sp_res_range",
    "moe_gather_should_apply_residual",
    "fused_experts_cuda",
    "fused_experts_impl_fp8_marlin",
    "fused_experts_impl_cuda",
    "fused_experts_impl_int4",
    "fused_experts_impl_int8",
    "fused_experts_impl_int8_marlin",
    "fused_experts_impl_w4a16",
    "fused_experts_impl_w4a8",
    "fused_experts_impl_w4a8_marlin",
    "fused_experts_w4a16",
    "groupgemm_impl_w4a8",
    "groupgemm_impl_w4a8_marlin",
    "kimi_k2_moe_fused_gate",
    "fuse_groupgemm_permute_quant",
    "get_moe_cuda_config",
    "get_moe_cuda_config_w16a16",
    "get_moe_cuda_config_w4a8",
    "get_moe_cuda_marlin_config",
    "get_moe_cuda_marlin_config_w16a16",
    "get_moe_cuda_marlin_config_w4a16",
    "get_moe_cuda_marlin_config_w4a8",
    "get_moe_groupgemm_config_w4a8",
    "get_moe_groupgemm_marlin_config_w4a8",
    "group_matmul_gelu_quant",
    "group_matmul_gelu_quant_fp8",
    "group_matmul_gelu_quant_int8",
    "groupgemm_permute",
    "groupgemm_unpermute",
    "moe_align_block_size",
    "moe_align_block_size_out",
    "moe_finalize_routing",
    "moe_init_routing",
    "moe_fused_gate",
    "moe_fused_gate_sqrtsoftplus",
    "moe_fused_gate_sqrtsoftplus_v41_hcu",
    "moe_fused_gate_sqrtsoftplus_v41_hcu_fused",
    "moe_fused_gate_sqrtsoftplus_v41_hcu_deepep",
    "moe_gemm_marlin_w16a16",
    "moe_gemm_marlin_w4a8",
    "moe_gemm_marlin_w8a8",
    "moe_gemm_marlin_w8a8_blockwise_fp8",
    "moe_gemm_marlin_w8a8_fp8",
    "moe_gemm_w16a16",
    "moe_gemm_w4a8",
    "moe_gemm_w8a8",
    "moe_groupgemm_marlin_w4a8",
    "moe_groupgemm_w4a8",
    "moe_marlin_w4a16",
    "moe_sum",
    "topk_ids_postprocess",
    "topk_softmax",
]

from .minimax31_shared_w8a8 import minimax31_shared_gate_up_w8a8

__all__.append("minimax31_shared_gate_up_w8a8")

from .eplb_postprocess import (
    can_use_eplb_dynamic_postprocess,
    eplb_dynamic_postprocess,
    is_eplb_dynamic_postprocess_prepared,
    prepare_eplb_dynamic_postprocess,
)
from .soft_clamp_swiglu_quant import (
    can_use_soft_clamp_swiglu_quant_int8,
    is_soft_clamp_swiglu_quant_int8_prepared,
    prepare_soft_clamp_swiglu_quant_int8,
    soft_clamp_swiglu_quant_int8,
)
from .stable_routing import (
    can_use_stable_sigmoid_topk,
    is_stable_sigmoid_topk_prepared,
    prepare_stable_sigmoid_topk,
    stable_sigmoid_topk,
)

__all__.extend(
    [
        "can_use_eplb_dynamic_postprocess",
        "eplb_dynamic_postprocess",
        "is_eplb_dynamic_postprocess_prepared",
        "prepare_eplb_dynamic_postprocess",
        "can_use_soft_clamp_swiglu_quant_int8",
        "is_soft_clamp_swiglu_quant_int8_prepared",
        "prepare_soft_clamp_swiglu_quant_int8",
        "soft_clamp_swiglu_quant_int8",
        "can_use_stable_sigmoid_topk",
        "is_stable_sigmoid_topk_prepared",
        "prepare_stable_sigmoid_topk",
        "stable_sigmoid_topk",
    ]
)
