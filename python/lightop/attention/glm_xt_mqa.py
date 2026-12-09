# SPDX-License-Identifier: Apache-2.0
"""GLM-XT FP8 MQA scorer using the existing LightOp FP8 primitives."""

import torch

from .. import op
from ..norm.glm_xt_ihc import _native_ready


def glm_xt_mqa_prefill_logits(
    q, keys, weights, key_scale, *, prefix=0, tail=None, native=False
):
    """Return FP32 [B,tail,N] ratio-2 causal logits from quantized Q/K.

    Q [B,M,H,128], K [B,N,128], head weights [B,M,H], per-key scale [B,N].
    Computes sum_h(relu(Q dot K) * weight_h) * key_scale; the caller has
    already folded Q scales into weights. Only columns <(prefix+i+1)//2
    are defined. Outside that causal range the output is unspecified.
    Native accepts E4M3FN, H=64, M%64=N%256=0 and uses a padded physical
    row stride N+512. The 128K shape uses the original compact scheduling.
    No on-disk binaries or SGLang/FlashMLA dependencies are required.
    """
    if q.ndim != 4 or keys.ndim != 3 or q.shape[-1] != 128 or keys.shape[-1] != 128:
        raise ValueError("Q/K must be [B,M,H,128] and [B,N,128]")
    b, m, h, _ = q.shape
    n = keys.shape[1]
    if keys.shape[0] != b or weights.shape != (b, m, h) or key_scale.shape != (b, n):
        raise ValueError("MQA batch/weights/key scale dimensions mismatch")
    if q.dtype != keys.dtype or q.dtype not in (
        torch.float8_e4m3fn,
        torch.float32,
        torch.bfloat16,
    ):
        raise ValueError("Q/K must share E4M3FN, BF16 or FP32 dtype")
    if weights.dtype != torch.float32 or key_scale.dtype != torch.float32:
        raise ValueError("MQA weights/scales must be FP32")
    if any(t.device != q.device for t in (keys, weights, key_scale)):
        raise ValueError("MQA tensors must share one device")
    if tail is None:
        tail = m
    if (
        type(prefix) is not int
        or prefix < 0
        or type(tail) is not int
        or not 0 <= tail <= m
    ):
        raise ValueError("prefix must be nonnegative and tail must lie in [0,M]")
    if not b or not tail or not n:
        return weights.new_empty((b, tail, n))
    if (
        native
        and q.dtype == torch.float8_e4m3fn
        and h == 64
        and 1 <= b <= 8
        and m % 64 == 0
        and n % 256 == 0
        and prefix <= 2147483647
        and b * m * (n + 512) <= 2147483647
        and not (m == 6592 and n == 65536 and prefix == 124518 and tail > 6554)
        and _native_ready(q, keys, weights, key_scale)
    ):
        fn = getattr(op, "glm_xt_mqa_prefill_logits", None)
        if fn is None:
            raise RuntimeError("rebuild LightOp to enable GLM-XT native MQA")
        return fn(q, keys, weights, key_scale, prefix, tail)
    # Bound temporary storage by row/key tiles; no [B,M,H,N] allocation.
    output = weights.new_empty((b, tail, n))
    k = keys.float()
    for start in range(0, tail, 16):
        query = q[:, start : min(start + 16, tail)].float()
        w = weights[:, start : min(start + 16, tail)]
        for col in range(0, n, 1024):
            dot = torch.einsum("bmhd,bnd->bmhn", query, k[:, col : col + 1024])
            result = (dot.relu() * w[:, :, :, None]).sum(2) * key_scale[
                :, None, col : col + 1024
            ]
            output[:, start : start + 16, col : col + 1024] = result
    return output
