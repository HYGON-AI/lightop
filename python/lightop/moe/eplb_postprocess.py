# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused EPLB dynamic logical->physical expert remap + pad-mask + int64 cast on gfx938.

Collapses pad masking, rank-invariant dynamic EPLB logical-to-physical expert
remapping, padded-row weight zeroing (in-place on ``topk_weights``), and
``int64`` casting into a single HIP kernel launch.

Call ``prepare_eplb_dynamic_postprocess()`` once before CUDA graph capture so
JIT compilation and library loading happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
from pathlib import Path
from typing import Optional

import torch

_INT_DTYPES = (torch.int32, torch.int64)


@functools.cache
def _is_gfx938_device(device_index: int) -> bool:
    if not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device_index)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


def _resolve_device_index(device=None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"Expected a CUDA/HIP device, got {device!r}")
    return torch.cuda.current_device() if dev.index is None else dev.index


@functools.cache
def _launch_fn():
    source = Path(__file__).with_name("_eplb_dynamic_postprocess_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("eplb_dynamic_postprocess requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("eplb_dynamic_postprocess requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_eplb_dynamic_postprocess() "
            "before CUDA graph capture"
        )

    from torch.utils.cpp_extension import load

    options = [
        "-O3",
        "--offload-arch=gfx938",
    ]
    digest = hashlib.sha256(repr((options, torch.version.hip)).encode())
    digest.update(source.read_bytes())
    binary = load(
        name=f"lightop_eplb_dynamic_postprocess_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_eplb_dynamic_postprocess
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int64,
        ct.c_int,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.c_int,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_eplb_dynamic_postprocess_prepared() -> bool:
    """Return True once the HIP library has been compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_eplb_dynamic_postprocess(device=None) -> None:
    """Compile and load the EPLB dynamic postprocess HIP library before capture."""
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("eplb_dynamic_postprocess requires a HIP device")
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _launch_fn()


def _valid_tensor_base(t, device: torch.device, dtypes) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_neg()
        and t.is_cuda
        and t.device == device
        and t.dtype in dtypes
        and t.is_contiguous()
    )


def can_use_eplb_dynamic_postprocess(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
    log2phy_map: torch.Tensor,
    num_valid_map: torch.Tensor,
    source_rank_offset: int,
    fill_value: int = 0,
) -> bool:
    if not (
        isinstance(topk_ids, torch.Tensor)
        and topk_ids.is_cuda
        and _is_gfx938_device(topk_ids.device.index)
    ):
        return False
    dev = topk_ids.device
    if not (
        _valid_tensor_base(topk_ids, dev, _INT_DTYPES)
        and _valid_tensor_base(topk_weights, dev, (torch.float32,))
        and _valid_tensor_base(log2phy_map, dev, _INT_DTYPES)
        and _valid_tensor_base(num_valid_map, dev, _INT_DTYPES)
        and topk_ids.ndim == 2
        and topk_weights.ndim == 2
        and topk_ids.shape == topk_weights.shape
        and topk_ids.shape[1] > 0
        and topk_ids.shape[1] <= 32
        and log2phy_map.ndim == 2
        and num_valid_map.ndim == 1
        and log2phy_map.shape[0] > 0
        and log2phy_map.shape[1] > 0
        and log2phy_map.shape[0] == num_valid_map.shape[0]
        and isinstance(source_rank_offset, int)
        and not isinstance(source_rank_offset, bool)
        and isinstance(fill_value, int)
        and not isinstance(fill_value, bool)
        and (fill_value < 0 or fill_value < log2phy_map.shape[0])
    ):
        return False
    if num_token_non_padded is not None and not (
        _valid_tensor_base(num_token_non_padded, dev, _INT_DTYPES)
        and num_token_non_padded.numel() == 1
    ):
        return False
    if torch.is_grad_enabled():
        tensors = (topk_ids, topk_weights, log2phy_map, num_valid_map) + (
            (num_token_non_padded,) if num_token_non_padded is not None else ()
        )
        if any(t.requires_grad for t in tensors):
            return False
    return True


def eplb_dynamic_postprocess(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
    log2phy_map: torch.Tensor,
    num_valid_map: torch.Tensor,
    source_rank_offset: int,
    fill_value: int = 0,
) -> torch.Tensor:
    """Fuse pad-mask, rank-invariant dynamic EPLB remap, in-place pad weight zeroing, and int64 cast.

    Contract for padded and invalid routes:
      - Padded rows (``row >= num_token_non_padded[0]``, including negative
        ``num_token_non_padded[0]`` which masks all rows): ``topk_weights[row]``
        is zeroed in-place; if ``fill_value < 0``, ``out_ids64[row] = fill_value``;
        otherwise ``lid = fill_value`` is remapped through ``log2phy_map``.
      - Invalid routes (``lid < 0``, ``lid >= log2phy_map.shape[0]``,
        ``num_valid_map[lid] <= 0``, or ``num_valid_map[lid] > log2phy_map.shape[1]``):
        neither mapping tensor is read out of bounds; ``topk_weights[row, k]`` is
        zeroed in-place and ``out_ids64[row, k]`` is set to ``fill_value`` (when
        ``fill_value < 0``) or ``-1``.

    Returns ``out_ids64`` of shape ``(M, K)`` with dtype ``torch.int64``.
    """
    if not can_use_eplb_dynamic_postprocess(
        topk_ids,
        topk_weights,
        num_token_non_padded,
        log2phy_map,
        num_valid_map,
        source_rank_offset,
        fill_value=fill_value,
    ):
        raise ValueError(
            "eplb_dynamic_postprocess requires contiguous tensors on one gfx938 "
            "device with matching 2D topk_ids (int32/int64) and topk_weights "
            "(fp32) with 1 <= K <= 32, 2D log2phy_map and matching 1D "
            "num_valid_map (int32/int64), optional 1-element num_token_non_padded "
            "(int32/int64), and integer source_rank_offset / fill_value"
        )

    rows, k = topk_ids.shape
    ids64 = torch.empty((rows, k), device=topk_ids.device, dtype=torch.int64)
    if rows:
        dtype_flags = (
            (1 if topk_ids.dtype == torch.int64 else 0)
            | (2 if log2phy_map.dtype == torch.int64 else 0)
            | (4 if num_valid_map.dtype == torch.int64 else 0)
            | (
                8
                if num_token_non_padded is not None
                and num_token_non_padded.dtype == torch.int64
                else 0
            )
        )
        with torch.cuda.device(topk_ids.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(topk_ids.device).cuda_stream
            status = fn(
                topk_ids.data_ptr(),
                topk_weights.data_ptr(),
                ids64.data_ptr(),
                num_valid_map.data_ptr(),
                log2phy_map.data_ptr(),
                0 if num_token_non_padded is None else num_token_non_padded.data_ptr(),
                int(rows),
                int(k),
                int(log2phy_map.shape[0]),
                int(log2phy_map.shape[1]),
                int(log2phy_map.stride(0)),
                int(source_rank_offset),
                int(fill_value),
                int(dtype_flags),
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_eplb_dynamic_postprocess failed with HIP status {status}"
                )
    return ids64
