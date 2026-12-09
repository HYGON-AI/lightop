# SPDX-License-Identifier: Apache-2.0
"""Dense BF16 KDA K1/K2 forward; opt-in native execution with FP32 state."""

import math
import torch

from .. import op
from ..norm.glm_xt_ihc import _native_ready


def glm_xt_kda(
    q,
    k,
    v,
    g,
    beta,
    a_log,
    dt_bias,
    initial_state=None,
    *,
    scale=None,
    lower_bound=-5.0,
    native=False
):
    """Return (output [B,T,H,128], FP32 state [B,H,V,K]).

    Q/K/V/G are BF16 or FP32; beta is a raw same-dtype [B,T,H] logit.
    Q/K are L2 normalized with epsilon=1e-6. The bounded log decay is
    lower_bound*sigmoid(exp(a_log)*(g+dt_bias)); beta is sigmoid activated.
    Native uses FlashKDA K1 plus BV64 K2, BF16 compute, FP32 state, RNE,
    fixed dense sequences and -5<=lower_bound<0. Packed/CP sequences and
    stochastic state writeback are outside this API. State buffers are fresh;
    the caller's initial_state is preserved. No zero_allocator is required.
    """
    if (
        q.ndim != 4
        or q.shape[-1] != 128
        or q.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("KDA Q must be BF16/FP32 [B,T,H,128]")
    b, t, h, d = q.shape
    if not h or any(x.shape != q.shape or x.dtype != q.dtype for x in (k, v, g)):
        raise ValueError("KDA Q/K/V/G dimensions and dtypes must match")
    if (
        beta.shape != (b, t, h)
        or beta.dtype != q.dtype
        or a_log.shape != (h,)
        or dt_bias.shape != (h, d)
        or a_log.dtype != torch.float32
        or dt_bias.dtype != torch.float32
    ):
        raise ValueError("KDA beta/A_log/dt_bias metadata mismatch")
    tensors = (q, k, v, g, beta, a_log, dt_bias)
    if any(x.device != q.device for x in tensors):
        raise ValueError("KDA tensors must share one device")
    if scale is None:
        scale = d**-0.5
    if (
        any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            for x in (scale, lower_bound)
        )
        or lower_bound >= 0
    ):
        raise ValueError("KDA requires finite scale and a negative bounded gate")
    if initial_state is None:
        state = torch.zeros(b, h, d, d, device=q.device, dtype=torch.float32)
    else:
        state = initial_state
        if (
            state.shape != (b, h, d, d)
            or state.dtype != torch.float32
            or state.device != q.device
        ):
            raise ValueError("KDA state must be same-device FP32 [B,H,V,K]")
    if not b or not t:
        return v.clone(), state.clone()
    if (
        native
        and q.dtype == torch.bfloat16
        and b <= 65535
        and h <= 65535
        and lower_bound >= -5
        and abs(scale) <= torch.finfo(torch.float32).max
        and b * t * h * d * 2 <= 2147483647
        and _native_ready(*tensors, state)
    ):
        fn = getattr(op, "glm_xt_kda", None)
        if fn is None:
            raise RuntimeError("rebuild LightOp to enable GLM-XT native KDA")
        return tuple(fn(*tensors, state, scale, lower_bound))
    qf = q.float()
    kf = k.float()
    qn = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + 1e-6)
    kn = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + 1e-6)
    gate = (
        lower_bound
        * torch.sigmoid(a_log.exp()[None, None, :, None] * (g.float() + dt_bias))
    ).exp()
    strength = beta.float().sigmoid()
    current = state.clone()
    out = []
    for i in range(t):
        current = current * gate[:, i, :, None, :]
        delta = v[:, i].float() - (current * kn[:, i, :, None, :]).sum(-1)
        current = (
            current
            + strength[:, i, :, None, None]
            * delta[:, :, :, None]
            * kn[:, i, :, None, :]
        )
        out.append((current * qn[:, i, :, None, :]).sum(-1) * scale)
    return torch.stack(out, 1).to(v.dtype), current
