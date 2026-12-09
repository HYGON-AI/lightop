# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""MoE grouped matrix multiplication for expert-contiguous inputs."""

from itertools import groupby

import torch
import torch.nn.functional as F

from .group_matmul_gelu_quant import _BK, _BN, _grouped_mm_quantized


_BATCHED_MAX_N = 2048
_FORMAT_DTYPES = {
    "bf16": (torch.bfloat16, torch.bfloat16),
    "w8a8": (torch.int8, torch.int8),
}


def _read_counts(group_list, experts, rows, device):
    if (group_list is None or group_list.device != device
            or group_list.shape != (experts,)
            or group_list.dtype not in (torch.int32, torch.int64)):
        raise ValueError("group_list must hold one device integer row count per expert")
    counts = group_list.tolist()
    if any(count < 0 for count in counts) or sum(counts) != rows:
        raise ValueError("group_list counts must be nonnegative and sum to M")
    return counts


def _activate(y, activation):
    if activation == "relu":
        y.relu_()
    elif activation == "silu":
        F.silu(y, inplace=True)
    return y


def _matmul_equal_row_groups(x, weight, counts, y):
    """Batch consecutive experts with the same row count without padding."""
    expert = offset = 0
    for rows, group in groupby(counts):
        batch = sum(1 for _ in group)
        next_expert = expert + batch
        end = offset + batch * rows
        if rows:
            if batch > 1:
                left = x[offset:end].view(batch, rows, x.shape[1])
                out = y[offset:end].view(batch, rows, weight.shape[2])
                torch.bmm(left, weight[expert:next_expert], out=out)
            else:
                torch.mm(x[offset:end], weight[expert], out=y[offset:end])
        expert, offset = next_expert, end


def _bf16_matmul(x, weight, counts, bias, activation):
    n = weight.shape[2]
    y = x.new_empty((x.shape[0], n))
    if n <= _BATCHED_MAX_N and bias is None and activation is None:
        _matmul_equal_row_groups(x, weight, counts, y)
        return y
    start = 0
    for expert, count in enumerate(counts):
        if count:
            end = start + count
            if bias is None:
                torch.mm(x[start:end], weight[expert], out=y[start:end])
            elif bias.dtype == torch.float32:
                y[start:end].copy_(torch.addmm(
                    bias[expert], x[start:end], weight[expert], out_dtype=torch.float32,
                ))
            else:
                torch.addmm(bias[expert], x[start:end], weight[expert], out=y[start:end])
            start = end
    return _activate(y, activation)


def _tensorlist_matmul(x, weight, group_list, bias, activation, output_list):
    weights = tuple(weight) if isinstance(weight, (list, tuple)) else weight.unbind()
    if not weights:
        raise ValueError("TensorList must contain at least one expert")
    if isinstance(x, (list, tuple)):
        inputs = x
        sizes = [item.shape[0] for item in inputs]
        if (
            group_list is not None
            and _read_counts(group_list, len(inputs), sum(sizes), weights[0].device) != sizes
        ):
            raise ValueError("group_list must match the TensorList row sizes")
    else:
        inputs = x.split(_read_counts(group_list, len(weights), x.shape[0], x.device))
    if len(inputs) != len(weights):
        raise ValueError("TensorList x and weight must specify the same number of experts")
    biases = [None] * len(weights) if bias is None else tuple(bias)
    if len(biases) != len(weights):
        raise ValueError("TensorList bias must specify one entry per expert")
    outputs = []
    device = weights[0].device
    for left, right, offset in zip(inputs, weights, biases):
        if left.dtype != torch.bfloat16 or right.dtype != torch.bfloat16:
            raise TypeError("TensorList requires BF16 x and weight")
        if not left.is_cuda or left.device != device or right.device != device:
            raise ValueError("TensorList inputs must be on the same accelerator")
        if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
            raise ValueError("each TensorList group requires [M, K] and [K, N]")
        if offset is not None:
            if (offset.shape != (right.shape[1],)
                    or offset.dtype not in (torch.bfloat16, torch.float32)
                    or offset.device != device):
                raise ValueError(
                    "each TensorList bias must be BF16 or FP32 [N] on the same accelerator"
                )
            if offset.dtype == torch.float32:
                y = torch.addmm(offset, left, right, out_dtype=torch.float32).to(left.dtype)
            else:
                y = torch.addmm(offset, left, right)
        else:
            y = torch.mm(left, right)
        outputs.append(_activate(y, activation))
    if output_list:
        return tuple(outputs)
    if any(item.shape[1] != outputs[0].shape[1] for item in outputs):
        raise ValueError("concatenated TensorList output requires a common N")
    return torch.cat(outputs, dim=0)


def _quantized_matmul(
    x, weight, group_list, x_scale, weight_scale, bias, activation, *, tile=None,
):
    k = x.shape[1]
    _, _, n = weight.shape
    block_n, block_k = (_BN, _BK) if tile is None else tile[1:3]
    pad_k = (-k) % block_k if k else block_k
    pad_n = (-n) % block_n
    if pad_k:
        x = F.pad(x, (0, pad_k))
    if pad_k or pad_n:
        weight = F.pad(weight, (0, pad_n, 0, pad_k))
    if pad_n:
        weight_scale = F.pad(weight_scale, (0, pad_n))
        if bias is not None:
            bias = F.pad(bias, (0, pad_n))
    y = _grouped_mm_quantized(
        x, weight, group_list, x_scale.contiguous(), weight_scale.contiguous(),
        bias=bias, tile=tile,
    )
    return _activate(y[:, :n], activation)


def group_matmul(
    x, weight, group_list=None, *, bias=None, activation=None, fmt="bf16",
    x_scale=None, weight_scale=None, output_tensorlist=False, _quantized_tile=None,
):
    """Compute expert-grouped GEMM with ND inputs and BF16 output.

    Single-tensor x is [M, K], with weights [E, K, N]. group_list holds row
    counts in expert order. For BF16, x and weight may also be sequences of
    per-expert tensors. Pass output_tensorlist=True to keep per-expert outputs.
    BF16 GEMM also accepts FP32 bias and adds it before casting the result.
    W4A4 consumes signed INT4 packed in uint8 tensors [M, K/2] and
    [E, K, N/2], with FP32 [M] and [E, N] scales and BF16 output.
    W8A8 uses signed INT8 operands and FP32 [M] and [E, N] scales. INT32 bias
    is added before scaling. Floating bias is added after scaling and before
    the BF16 cast. ReLU or SiLU applies elementwise to the GEMM output.
    """
    if activation not in (None, "relu", "silu"):
        raise ValueError(f"unsupported activation: {activation!r}")
    if fmt == "w4a4":
        if bias is not None or activation is not None or output_tensorlist:
            raise ValueError(
                "W4A4 requires one tensor per operand and has no fused bias or activation"
            )
        if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
            raise ValueError(
                "W4A4 requires one packed activation tensor and one packed weight tensor"
            )
        from ._packed_w4a4 import packed_group_matmul_w4a4

        return packed_group_matmul_w4a4(x, weight, group_list, x_scale, weight_scale)
    if fmt not in _FORMAT_DTYPES:
        raise ValueError(f"unsupported group_matmul precision: {fmt!r}")
    if fmt == "bf16" and (x_scale is not None or weight_scale is not None):
        raise ValueError("BF16 group_matmul does not use quantization scales")
    if isinstance(x, (list, tuple)) or isinstance(weight, (list, tuple)) or output_tensorlist:
        if fmt != "bf16":
            raise ValueError("multi-TensorList is supported for BF16 only")
        return _tensorlist_matmul(x, weight, group_list, bias, activation, output_tensorlist)

    if (x.dtype, weight.dtype) != _FORMAT_DTYPES[fmt]:
        raise TypeError(f"incorrect storage dtypes for {fmt}: x={x.dtype}, weight={weight.dtype}")
    if not x.is_cuda or weight.device != x.device:
        raise ValueError("x and weight must be on the same accelerator")
    if x.ndim != 2 or weight.ndim != 3 or x.shape[1] != weight.shape[1]:
        raise ValueError("expected ND x [M, K] and weight [E, K, N] with the same K")
    experts, _, n = weight.shape
    counts = _read_counts(group_list, experts, x.shape[0], x.device)
    bias_types = (torch.bfloat16, torch.float32)
    if fmt == "w8a8":
        bias_types += (torch.float16, torch.int32)
    if bias is not None and (
        bias.shape != (experts, n) or bias.dtype not in bias_types or bias.device != x.device
    ):
        raise ValueError("bias must be [E, N], with a supported dtype on the same accelerator")
    if fmt == "bf16":
        return _bf16_matmul(x, weight, counts, bias, activation)
    for scale, shape in ((x_scale, (x.shape[0],)), (weight_scale, (experts, n))):
        if (
            scale is None
            or scale.shape != shape or scale.dtype != torch.float32 or scale.device != x.device
        ):
            raise ValueError("quantized group_matmul requires device FP32 scales [M] and [E, N]")
    if x.shape[0] == 0 or n == 0:
        return torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    return _quantized_matmul(
        x, weight, group_list, x_scale, weight_scale, bias, activation, tile=_quantized_tile,
    )
