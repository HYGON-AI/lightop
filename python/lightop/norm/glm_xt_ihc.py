# SPDX-License-Identifier: Apache-2.0
"""GLM-XT identity residual fusion; native gfx938 execution is opt-in.

Pack the eight FP32 gate rows once with prepare_glm_xt_ihc_weight, outside the
timed forward/graph. These operators do not use the mHC combination matrix.
"""

import math
from functools import lru_cache

import torch
from .. import op


@lru_cache(maxsize=None)
def _gfx938(device):
    return (
        torch.version.hip is not None
        and getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(
            ":"
        )[0]
        == "gfx938"
    )


def _same_device(*tensors):
    if any(t.device != tensors[0].device for t in tensors):
        raise ValueError("iHC tensors must share one device")


def _native_ready(*tensors):
    return (
        tensors[0].is_cuda
        and all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in tensors)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        and _gfx938(tensors[0].device)
    )


def prepare_glm_xt_ihc_weight(weight):
    """Pack the first eight [pre, post] FP32 gate rows as [4*hidden, 8]."""
    if weight.ndim != 2 or weight.shape[0] < 8 or weight.dtype != torch.float32:
        raise ValueError("weight must contain at least eight FP32 gate rows")
    if weight.shape[1] == 0 or weight.shape[1] % 4:
        raise ValueError("weight width must be positive and divisible by four")
    return weight[:8].t().contiguous()


def glm_xt_ihc_pre(
    residual,
    packed_weight,
    scale,
    bias,
    *,
    rms_eps=1e-5,
    hc_eps=1e-6,
    post_mult=2.0,
    native=False
):
    """Return BF16 [T,D] readout and FP32 [T,4] write gates.

    residual is BF16/FP32 [T,4D], packed_weight FP32 [4D,8], scale FP32
    [>=2], bias FP32 [>=8]. native=True uses the gfx938 HIP kernel for
    contiguous/aligned BF16 D=7168 inputs; other supported inputs use Torch.
    """
    if residual.ndim != 2 or residual.shape[1] == 0 or residual.shape[1] % 4:
        raise ValueError("residual must be [tokens, 4*hidden]")
    if residual.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("residual must be BF16 or FP32")
    if packed_weight.shape != (residual.shape[1], 8):
        raise ValueError("packed_weight must be [4*hidden, 8]")
    if scale.ndim != 1 or scale.numel() < 2 or bias.ndim != 1 or bias.numel() < 8:
        raise ValueError("scale/bias must contain two/eight gate values")
    if any(t.dtype != torch.float32 for t in (packed_weight, scale, bias)):
        raise ValueError("gate parameters must be FP32")
    _same_device(residual, packed_weight, scale, bias)
    for value, positive in ((rms_eps, True), (hc_eps, False), (post_mult, False)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or (value <= 0 if positive else value < 0)
        ):
            raise ValueError("invalid iHC epsilon or post multiplier")
    if (
        native
        and residual.shape[0] > 0
        and residual.shape[0] <= 2147483647 // 4
        and residual.shape[1] == 28672
        and residual.dtype == torch.bfloat16
        and max(rms_eps, hc_eps, post_mult) <= torch.finfo(torch.float32).max
        and _native_ready(residual, packed_weight, scale, bias)
    ):
        fn = getattr(op, "glm_xt_ihc_pre", None)
        if fn is None:
            raise RuntimeError("rebuild LightOp to enable GLM-XT iHC native operators")
        return tuple(
            fn(residual, packed_weight, scale, bias, rms_eps, hc_eps, post_mult)
        )
    x = residual.float()
    inverse_rms = torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
    logits = (x @ packed_weight) * inverse_rms
    pre = torch.sigmoid(logits[:, :4] * scale[0] + bias[:4]) + hc_eps
    post = post_mult * torch.sigmoid(logits[:, 4:] * scale[1] + bias[4:8])
    output = (x.unflatten(1, (4, -1)) * pre.unsqueeze(-1)).sum(1).bfloat16()
    return output, post


def glm_xt_ihc_post(hidden, residual, gates, *, limit=None, native=False):
    """Write BF16 [T,D] to four streams, round, then optionally soft clamp.

    Returns a new tensor; inputs are not mutated. native=True has the same
    gfx938/BF16/contiguous/aligned/inference envelope as the pre operator.
    """
    if residual.ndim != 2 or residual.shape[1] == 0 or residual.shape[1] % 4:
        raise ValueError("residual must be [tokens, 4*hidden]")
    if hidden.shape != (residual.shape[0], residual.shape[1] // 4):
        raise ValueError("hidden must be [tokens, hidden]")
    if hidden.dtype != torch.bfloat16 or residual.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("hidden must be BF16 and residual BF16/FP32")
    if gates.shape != (residual.shape[0], 4) or gates.dtype != torch.float32:
        raise ValueError("gates must be FP32 [tokens,4]")
    if limit is not None and (
        isinstance(limit, bool)
        or not isinstance(limit, (int, float))
        or not math.isfinite(limit)
        or limit <= 0
    ):
        raise ValueError("limit must be finite and positive")
    _same_device(hidden, residual, gates)
    if (
        native
        and residual.shape[0] > 0
        and residual.shape[0] <= 65535  # Post launches tokens in HIP grid.y.
        and hidden.shape[1] == 7168
        and residual.dtype == torch.bfloat16
        and (limit is None or limit <= torch.finfo(torch.float32).max)
        and _native_ready(hidden, residual, gates)
    ):
        fn = getattr(op, "glm_xt_ihc_post", None)
        if fn is None:
            raise RuntimeError("rebuild LightOp to enable GLM-XT iHC native operators")
        return fn(hidden, residual, gates, 0.0 if limit is None else limit)
    result = (
        (
            residual.float().unflatten(1, (4, -1))
            + gates.unsqueeze(-1) * hidden.float().unsqueeze(1)
        )
        .flatten(1)
        .to(residual.dtype)
    )
    if limit is not None:
        result = (limit * torch.tanh(result.float() / limit)).to(residual.dtype)
    return result
