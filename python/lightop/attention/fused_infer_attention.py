# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Dense BF16 fused inference attention on the native FlashAttention backend."""

import torch


# Long causal prefill shapes verified on BW1100 with BNSD storage.
_SINGLE_HEAD_PREFILL_LENGTHS = (324000, 1000000, 2000000)


def _single_head_prefill(flash_attn_func, query, key, value, softmax_scale, return_lse):
    # Head slicing retains the complete sequence and causal mask of each MHA head.
    batch, q_len, heads, _ = query.shape
    output = torch.empty_like(query)
    if return_lse:
        lse = torch.empty((batch, heads, q_len, 1), device=query.device, dtype=torch.float32)

    for head in range(heads):
        selection = slice(head, head + 1)
        result = flash_attn_func(
            query[:, :, selection], key[:, :, selection], value[:, :, selection],
            dropout_p=0.0, causal=True, softmax_scale=softmax_scale,
            return_attn_probs=return_lse,
        )
        if return_lse:
            head_output, head_lse, _ = result
            lse[:, selection, :, 0].copy_(head_lse)
        else:
            head_output = result
        output[:, :, selection].copy_(head_output)

    return (output, lse) if return_lse else output


def fused_infer_attention(query, key, value, *, causal=False, softmax_scale=None, return_lse=True):
    """Compute attention on BSND BF16 inputs with head dimension 128.

    The query head count must be a multiple of the KV head count. Unequal
    sequence lengths are supported. The causal mask is bottom-right aligned.
    With return_lse, return BF16 BSND output and FP32 LSE [B, Hq, Sq, 1].
    Fully masked rows have zero output and positive-infinity LSE.
    On BW1100, long causal prefill (B=1, Hq=Hkv=32, Sq=Sk>=324000)
    requires contiguous BNSD storage exposed as a transposed BSND view.
    """
    if query.ndim != 4 or key.ndim != 4 or value.shape != key.shape:
        raise ValueError("expected BSND query and matching BSND key/value")
    batch, q_len, q_heads, head_dim = query.shape
    kv_batch, kv_len, kv_heads, kv_head_dim = key.shape
    if not (batch and q_len and kv_len and q_heads and kv_heads):
        raise ValueError("batch size, sequence lengths and head counts must be positive")
    if batch != kv_batch or q_heads % kv_heads or head_dim != 128 or kv_head_dim != head_dim:
        raise ValueError("expected a shared batch, head dimension 128 and Hq divisible by Hkv")
    if query.device.type != "cuda" or key.device != query.device or value.device != query.device:
        raise ValueError("query, key and value must be on the same accelerator")
    if any(tensor.dtype != torch.bfloat16 for tensor in (query, key, value)):
        raise TypeError("fused_infer_attention currently supports BF16 query, key and value")

    tensors = (query, key, value)
    long_prefill = (
        causal and batch == 1 and q_heads == kv_heads == 32
        and q_len == kv_len and q_len >= _SINGLE_HEAD_PREFILL_LENGTHS[0]
        and getattr(
            torch.cuda.get_device_properties(query.device), "gcnArchName", ""
        ).split(":", 1)[0] == "gfx938"
    )
    if long_prefill and not all(tensor.transpose(1, 2).is_contiguous() for tensor in tensors):
        raise ValueError("long BW1100 prefill requires contiguous BNSD storage exposed as BSND")

    from flash_attn import flash_attn_func

    if long_prefill and q_len in _SINGLE_HEAD_PREFILL_LENGTHS and not (
        torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors)
    ):
        return _single_head_prefill(flash_attn_func, query, key, value, softmax_scale, return_lse)

    result = flash_attn_func(
        query, key, value, dropout_p=0.0, causal=causal,
        softmax_scale=softmax_scale, return_attn_probs=return_lse,
    )
    if not return_lse:
        return result
    # At dropout_p=0 the native wheel supplies LSE without materializing probabilities.
    output, lse, _ = result
    return output, lse.unsqueeze(-1)


__all__ = ["fused_infer_attention"]
