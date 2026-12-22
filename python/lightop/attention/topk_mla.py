# SPDX-License-Identifier: Apache-2.0
"""128K verify on gfx938 and gfx946."""

import torch


def _validate(ref, *inputs):
    if (
        not ref.is_cuda
        or not torch.version.hip
        or torch.cuda.get_device_properties(ref.device).gcnArchName.split(":")[0]
        not in ("gfx938", "gfx946")
    ):
        raise ValueError("verify requires gfx938 or gfx946")
    if any(
        x.device != ref.device
        or not x.is_contiguous()
        or x.dtype != dtype
        or tuple(x.shape) != shape
        for x, dtype, shape in inputs
    ):
        raise ValueError("input shape, type, layout or device mismatch")
    if torch.is_grad_enabled() and any(x.requires_grad for x, _, _ in inputs):
        raise ValueError("verify is inference only")


def topk_prepare_mla(scores, lengths, q, positions, origins, *, variant=3):
    """Select finite scores and prepare four splits for a 65547-slot MLA cache.

    Inputs are contiguous FP32 [6B,65600], int32 [6B], BF16 [B,6,16,512],
    int32 [B,6] absolute positions and int32 [B] origins of the eight raw slots.
    Lengths specify the visible compressed score prefix. Break ties by smaller id.
    Return sorted ids [6B,1024], raw then compressed local slots [6B,1027],
    bucketed flat ids [6,4,B,256], Q replicas [6,4,B,16,512] and candidate
    counts [6B]. Missing indices are -1. Variant bits enable partitioned storage
    and histogram ranking independently.
    """
    from lightop import _topk_mla

    b = q.shape[0]
    _validate(
        q,
        (q, torch.bfloat16, (b, 6, 16, 512)),
        (scores, torch.float32, (6 * b, 65600)),
        (lengths, torch.int32, (6 * b,)),
        (positions, torch.int32, (b, 6)),
        (origins, torch.int32, (b,)),
    )
    return tuple(_topk_mla.prepare(scores, lengths, q, positions, origins, variant))
