# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused 4-token gather + softmax pool + RMSNorm + direct FP8 store on gfx938.

Eliminates the temporary ``[num_blocks * 4, 4 * D]`` gather tensor and reads
only the active ``2 * D`` slice of each token (``half = 0`` for tokens 0..1,
``half = D`` for tokens 2..3). Supports:
  - ``head_dim == 512``: flat FP8 E4M3FN KV cache ``[cache_rows, 512]``
  - ``head_dim == 128``: orthonormal Hadamard + paged FP8 E4M3FN key/scale
    cache ``[num_pages, page_size * 132]`` (``page_size in (32, 64)``)

Call ``prepare_csa_gather_compress_fp8()`` before CUDA graph capture.
"""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path

import torch

_SUPPORTED_DIMS = (128, 512)
_FP32_MAX = 3.4028234663852886e38
_MAX_BLOCKS = 2**31 - 1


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


def _valid_positive_eps(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    val = float(value)
    if not math.isfinite(val) or abs(val) > _FP32_MAX:
        return False
    f32 = ct.c_float(val).value
    return math.isfinite(f32) and f32 > 0.0


def _valid_contig_tensor(t, dev: torch.device, dtypes, align: int = 1) -> bool:
    if not (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_neg()
        and t.is_cuda
        and t.device == dev
        and t.dtype in dtypes
        and t.is_contiguous()
    ):
        return False
    req_align = max(align, t.element_size())
    return req_align <= 1 or t.data_ptr() % req_align == 0


def _tensor_byte_span(t: torch.Tensor):
    if t.numel() == 0:
        return None
    elem = t.element_size()
    base = t.data_ptr()
    min_off = 0
    max_off = 0
    for size, stride in zip(t.shape, t.stride()):
        span = (size - 1) * stride
        if span < 0:
            min_off += span
        else:
            max_off += span
    return base + min_off * elem, base + (max_off + 1) * elem


def _byte_ranges_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


@functools.cache
def _launch_fn():
    source = Path(__file__).with_name("_csa_gather_compress_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("csa_gather_compress_fp8 requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("csa_gather_compress_fp8 requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_csa_gather_compress_fp8() "
            "before CUDA graph capture"
        )

    from torch.utils.cpp_extension import load

    options = [
        "-O3",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fhip-fp32-correctly-rounded-divide-sqrt",
        "--offload-arch=gfx938",
    ]
    digest = hashlib.sha256(repr((options, torch.version.hip)).encode())
    digest.update(source.read_bytes())
    binary = load(
        name=f"lightop_csa_gather_compress_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_csa_gather_compress_fp8
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.c_int,
        ct.c_float,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_csa_gather_compress_fp8_prepared() -> bool:
    """Return True once the HIP library has been compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_csa_gather_compress_fp8(device=None) -> None:
    """Compile and load the fused CSA gather+compress HIP library."""
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("csa_gather_compress_fp8 requires a HIP device")
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _launch_fn()


def can_use_csa_gather_compress_fp8(
    block_last_positions: torch.Tensor,
    block_batch_rows: torch.Tensor,
    position_start: torch.Tensor,
    input_start: torch.Tensor,
    request_slots: torch.Tensor,
    inputs: torch.Tensor,
    ring: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    cache: torch.Tensor,
    dest_rows: torch.Tensor,
    *,
    head_dim: int,
    compress_ratio: int = 2,
) -> bool:
    if not (
        compress_ratio == 2
        and head_dim in _SUPPORTED_DIMS
        and _valid_positive_eps(norm_eps)
        and isinstance(inputs, torch.Tensor)
        and inputs.is_cuda
        and _is_gfx938_device(inputs.device.index)
    ):
        return False
    dev = inputs.device
    idx_dtypes = (torch.int32, torch.int64)
    if not (
        _valid_contig_tensor(block_last_positions, dev, idx_dtypes, 4)
        and block_last_positions.ndim == 1
        and block_last_positions.numel() <= _MAX_BLOCKS
        and _valid_contig_tensor(block_batch_rows, dev, idx_dtypes, 4)
        and block_batch_rows.shape == block_last_positions.shape
        and _valid_contig_tensor(position_start, dev, idx_dtypes, 4)
        and position_start.ndim == 1
        and 0 < position_start.numel() <= _MAX_BLOCKS
        and _valid_contig_tensor(input_start, dev, idx_dtypes, 4)
        and input_start.shape == position_start.shape
        and _valid_contig_tensor(request_slots, dev, idx_dtypes, 4)
        and request_slots.shape == position_start.shape
        and _valid_contig_tensor(dest_rows, dev, idx_dtypes, 4)
        and dest_rows.shape == block_last_positions.shape
    ):
        return False
    width = 4 * head_dim
    if not (
        _valid_contig_tensor(inputs, dev, (torch.bfloat16,), 16)
        and inputs.ndim == 2
        and 0 < inputs.shape[0] <= _MAX_BLOCKS
        and inputs.shape[1] == width
        and isinstance(ring, torch.Tensor)
        and ring.layout == torch.strided
        and not ring.is_nested
        and not ring.is_neg()
        and ring.is_cuda
        and ring.device == dev
        and ring.dtype == torch.bfloat16
        and ring.ndim == 3
        and 0 < ring.shape[0] <= _MAX_BLOCKS
        and ring.shape[1] == 3
        and ring.shape[2] == width
        and ring.stride(2) == 1
        and ring.stride(0) > 0
        and ring.stride(1) > 0
        and (ring.stride(0) % 8 == 0)
        and (ring.stride(1) % 8 == 0)
        and ring.data_ptr() % 16 == 0
        and _valid_contig_tensor(ape, dev, (torch.float32,), 4)
        and ape.shape == (4, head_dim)
        and _valid_contig_tensor(
            norm_weight, dev, (torch.float32, torch.bfloat16), 16
        )
        and norm_weight.shape == (head_dim,)
    ):
        return False
    if head_dim == 512:
        if not (
            _valid_contig_tensor(
                cache, dev, (torch.float8_e4m3fn, torch.uint8), 8
            )
            and cache.ndim == 2
            and cache.shape[0] > 0
            and cache.shape[1] == 512
        ):
            return False
    else:
        if not (
            _valid_contig_tensor(cache, dev, (torch.uint8,), 16)
            and cache.ndim == 2
            and cache.shape[0] > 0
            and cache.shape[1] % 132 == 0
            and (cache.shape[1] // 132) in (32, 64)
        ):
            return False
    for inp in (
        block_last_positions,
        block_batch_rows,
        position_start,
        input_start,
        request_slots,
        inputs,
        ring,
        ape,
        norm_weight,
        dest_rows,
    ):
        if _byte_ranges_overlap(cache, inp):
            return False
    if torch.is_grad_enabled():
        if any(
            t.requires_grad
            for t in (inputs, ring, ape, norm_weight, cache)
        ):
            return False
    return True


def csa_gather_compress_fp8(
    block_last_positions: torch.Tensor,
    block_batch_rows: torch.Tensor,
    position_start: torch.Tensor,
    input_start: torch.Tensor,
    request_slots: torch.Tensor,
    inputs: torch.Tensor,
    ring: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    cache: torch.Tensor,
    dest_rows: torch.Tensor,
    *,
    head_dim: int,
    compress_ratio: int = 2,
) -> torch.Tensor:
    """Gather, softmax-pool, RMSNorm and store FP8 blocks directly into ``cache``.

    Blocks with ``dest_rows[blk] < 0`` or ``dest_rows[blk] >= cache_rows``
    (where ``cache_rows`` is ``cache.shape[0]`` for ``head_dim == 512`` or
    ``cache.shape[0] * page_size`` for ``head_dim == 128``), or with
    out-of-range normalized ``block_batch_rows[blk]``, are safely skipped in
    the device kernel without host synchronization.
    """
    if not can_use_csa_gather_compress_fp8(
        block_last_positions,
        block_batch_rows,
        position_start,
        input_start,
        request_slots,
        inputs,
        ring,
        ape,
        norm_weight,
        norm_eps,
        cache,
        dest_rows,
        head_dim=head_dim,
        compress_ratio=compress_ratio,
    ):
        raise ValueError(
            "csa_gather_compress_fp8 requires gfx938 contiguous 16B-aligned "
            "bf16 inputs/ring, compress_ratio=2, head_dim in (128, 512), "
            "matching int32/int64 metadata, fp32 ape, bf16/fp32 norm_weight, "
            "and valid non-overlapping FP8 cache"
        )

    num_blocks = block_last_positions.numel()
    if num_blocks:
        page_size = (cache.shape[1] // 132) if head_dim == 128 else 0
        cache_rows = (
            cache.shape[0] * page_size if head_dim == 128 else cache.shape[0]
        )
        weight_is_bf16 = 1 if norm_weight.dtype == torch.bfloat16 else 0
        i64_mask = (
            (int(block_last_positions.dtype == torch.int64) << 0)
            | (int(block_batch_rows.dtype == torch.int64) << 1)
            | (int(position_start.dtype == torch.int64) << 2)
            | (int(input_start.dtype == torch.int64) << 3)
            | (int(request_slots.dtype == torch.int64) << 4)
            | (int(dest_rows.dtype == torch.int64) << 5)
        )
        with torch.cuda.device(inputs.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(inputs.device).cuda_stream
            status = fn(
                block_last_positions.data_ptr(),
                block_batch_rows.data_ptr(),
                position_start.data_ptr(),
                input_start.data_ptr(),
                request_slots.data_ptr(),
                inputs.data_ptr(),
                ring.data_ptr(),
                ape.data_ptr(),
                norm_weight.data_ptr(),
                cache.data_ptr(),
                dest_rows.data_ptr(),
                num_blocks,
                head_dim,
                position_start.numel(),
                inputs.shape[0],
                ring.shape[0],
                cache_rows,
                ring.stride(0),
                ring.stride(1),
                page_size,
                float(norm_eps),
                weight_is_bf16,
                i64_mask,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_csa_gather_compress_fp8 failed with HIP status {status}"
                )
    return cache
