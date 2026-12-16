# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Activation public-API inventory guard.

Mirrors ``test/test_activation_existing_api.py``; the pr-test workflow only
collects ``test/ci_tests``, so the same inventory assertions live here as well.
"""

import pytest

import lightop
import lightop.activation
from lightop import op as lightop_native


EXISTING_ACTIVATION_APIS = [
    "AddDropout",
    "DropPath",
    "fuse_silu_and_mul",
    "fuse_silu_and_mul_ep",
    "fuse_silu_mul_fp8_quant",
    "fuse_silu_mul_fp8_quant_ep",
    "fuse_silu_mul_per_token_quant",
    "fuse_silu_mul_quant",
    "fuse_silu_mul_quant_ep",
    "FuseBiasDropoutAdd",
    "FuseBiasGelu",
    "FuseBiasSwiGLU",
    "GNSilu",
    "LnAddDropout",
    "LnAddDropoutBias",
    "LnDropout",
    "LnDropPath",
    "relu2",
    "ReluDropout",
    "fuse_situ_mul_fp8_quant",
    "fuse_situ_mul_fp8_quant_ep",
    "fuse_situ_mul_quant_contiguous",
    "fuse_situ_mul_quant_ep",
    "swiglu_oai_fp8_quant_contiguous",
]


CATEGORY_ONLY_ACTIVATION_APIS = [
    "gelu_and_mul_opt",
    "gelu_tanh_and_mul_opt",
    "silu_and_mul_opt",
]

ELEMENTWISE_ACTIVATION_APIS = [
    "gelu",
    "gelu_out",
    "silu",
    "silu_out",
    "log",
    "log_out",
]


@pytest.mark.parametrize("name", EXISTING_ACTIVATION_APIS)
def test_existing_activation_api_is_direct_reexport(name):
    assert getattr(lightop.activation, name) is getattr(lightop, name)


def test_activation_public_api_inventory():
    assert set(lightop.activation.__all__) == set(
        EXISTING_ACTIVATION_APIS
        + CATEGORY_ONLY_ACTIVATION_APIS
        + ELEMENTWISE_ACTIVATION_APIS
    ) | {"lm_fuse_silu_mul_quant"}

    for name in CATEGORY_ONLY_ACTIVATION_APIS:
        assert getattr(lightop.activation, name) is getattr(lightop_native, name)

    for name in ELEMENTWISE_ACTIVATION_APIS:
        assert getattr(lightop.activation, name) is getattr(lightop, name)
