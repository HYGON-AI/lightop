# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Preallocated gfx938 mHC operations for 6–192 rows in multiples of six."""

from . import op


def hc_boundary_partial_wave4_out(
    x, residual, post, comb, pre, weight, residual_out, y, part_mix, part_sq
) -> bool:
    """Project BF16 residuals [M, 4, 5120] into 80 partial mix and square sums.

    Pass None for x/post/comb/residual_out together to skip the post stage,
    or for pre/y together to skip combining. False leaves outputs untouched.
    """
    return op.hc_boundary_partial_wave4_out(
        x, residual, post, comb, pre, weight, residual_out, y, part_mix, part_sq
    )


def rmsnorm_int8_sinkhorn_out(
    x, weight, part_mix, part_sq, hc_scale, hc_base, out_norm, out_q,
    out_scale, pre, post, comb, eps, rms_eps, hc_eps,
) -> bool:
    """Write BF16 RMSNorm, per-row INT8 values/scales and mHC coefficients.

    Expects BF16 x [M, 5120] and FP32 partials [80, M, 24] and [80, M].
    Returns False without launching for unsupported inputs.
    """
    return op.rmsnorm_int8_sinkhorn_out(
        x, weight, part_mix, part_sq, hc_scale, hc_base, out_norm, out_q,
        out_scale, pre, post, comb, eps, rms_eps, hc_eps,
    )
