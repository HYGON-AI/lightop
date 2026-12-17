# SPDX-License-Identifier: Apache-2.0
"""Fused ratio-2 CSA decode for gfx938. No framework or model imports."""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path
from typing import NamedTuple, Optional

import torch


class CsaChainQueries(NamedTuple):
    """One row per local query head, with preallocated FP8/FP32 outputs."""

    query: torch.Tensor
    weights: torch.Tensor
    score_scale: float
    output: torch.Tensor
    votes: torch.Tensor


class CsaChainIndex(NamedTuple):
    """Indexer compressor state, paged destinations and query buffers."""

    source: torch.Tensor
    ring: torch.Tensor
    ape: torch.Tensor
    weight: torch.Tensor
    eps: float
    pages: torch.Tensor
    stash: Optional[torch.Tensor]
    queries: CsaChainQueries


def _fields(names, typ):
    return [(name, typ) for name in names.split()]


class _Branch(ct.Structure):
    _fields_ = (
        _fields("x ring ape weight stash", ct.c_void_p)
        + _fields("xs rs rr ss", ct.c_int64)
        + [("eps", ct.c_float)]
    )


class _Params(ct.Structure):
    _fields_ = (
        _fields("main index", _Branch)
        + _fields(
            "slots prefix loc track mask keys raw pages query weights output votes",
            ct.c_void_p,
        )
        + _fields("ks rawq raww", ct.c_int64)
        + _fields("count chain rows page flags", ct.c_int)
        + _fields("mult score", ct.c_float)
    )


@functools.cache
def _module(dim, index_dim, chain, page, flags):
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("glm_xt_csa_chain.hip")
    defines = [
        f"-DCSA_{name}={value}"
        for name, value in zip(
            ("DIM", "INDEX_DIM", "CHAIN_LEN", "PAGE_SIZE", "STATIC_FLAGS"),
            (dim, index_dim, chain, page, flags),
        )
    ]
    key = hashlib.sha256(source.read_bytes() + " ".join(defines).encode()).hexdigest()[
        :16
    ]
    path = load(
        name=f"lightop_csa_chain_{key}",
        sources=[str(source)],
        extra_cuda_cflags=[
            "--offload-arch=gfx938",
            "-O3",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-fno-gpu-flush-denormals-to-zero",
            *defines,
        ],
        with_cuda=True,
        is_python_module=False,
    )
    launch = ct.CDLL(path).launch_csa_chain
    launch.argtypes = [ct.POINTER(_Params), ct.c_void_p]
    launch.restype = ct.c_int
    return launch


def _ptr(t):
    return t.data_ptr() if t is not None else None


def _branch(source, ring, ape, weight, stash, eps):
    return _Branch(
        *map(_ptr, (source, ring, ape, weight, stash)),
        source.stride(0),
        *ring.stride()[:2],
        stash.stride(0) if stash is not None else 0,
        eps,
    )


def _aligned(t, width):
    return t is None or (
        t.data_ptr() % (width * t.element_size()) == 0
        and all(s % width == 0 for s in t.stride()[:-1])
    )


def _scalar(x):
    return (
        type(x) in (float, int)
        and abs(x) <= torch.finfo(torch.float32).max
        and math.isfinite(x)
    )


class UnsupportedCsaChainError(ValueError):
    """The CSA chain cannot run on these inputs. No kernel has been launched."""


def supports_glm_xt_csa_chain(
    x,
    ring,
    ape,
    weight,
    eps,
    slots,
    prefix,
    loc,
    *,
    chain_len,
    cache,
    raw_out,
    index: CsaChainIndex,
    write_ring=False,
    track_slots=None,
    track_mask=None,
    stash=None,
    key_scale=1.0,
    round_cache_to_input=False,
) -> bool:
    """Check the inference layout without compiling, launching or writing.

    Device-side index bounds and disjoint destinations remain caller obligations.
    """
    if not (
        torch.version.hip
        and x.is_cuda
        and x.ndim == 2
        and x.size(0)
        and getattr(
            torch.cuda.get_device_properties(x.device), "gcnArchName", ""
        ).split(":")[0]
        == "gfx938"
        and type(chain_len) is int
        and chain_len > 0
        and x.size(0) % chain_len == 0
        and type(write_ring) is bool
        and type(round_cache_to_input) is bool
        and (not write_ring or chain_len == 1)
        and (track_slots is None) == (track_mask is None)
        and index is not None
        and index.queries is not None
        and (index.stash is None) == (stash is None)
        and index.pages.ndim == 2
        and _scalar(key_scale)
        and key_scale > 0
        and _scalar(1.0 / key_scale)
    ):
        return False
    chain, raw, track, mask = chain_len, raw_out, track_slots, track_mask
    q, weights, scale, out, votes = index.queries
    dim, index_dim = weight.numel(), index.weight.numel()
    count, rows = x.size(0), weights.numel()
    batch = count // chain
    width = index_dim // 64
    page, tail = divmod(index.pages.size(1), index_dim + 4)
    bf, fp, f8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn
    ints = (torch.int32, torch.int64)

    def check(t, shape, *dtypes, pitched=False):
        if not (
            t.device == x.device
            and t.layout == torch.strided
            and t.dtype in dtypes
            and t.ndim == len(shape)
            and t.numel()
            and all(n is None or n == s for n, s in zip(shape, t.shape))
            and not (torch.is_grad_enabled() and t.requires_grad)
            and not t.is_neg()
        ):
            return False
        if not pitched:
            return t.is_contiguous()
        return t.stride(-1) == 1 and all(
            t.stride(k) >= t.size(k + 1) * t.stride(k + 1) for k in range(t.ndim - 1)
        )

    def branch(src, state, pos, norm, epsilon, dest, d):
        return (
            d in (128, 256, 512)
            and _scalar(epsilon)
            and epsilon >= 0
            and check(src, (count, 4 * d), bf, pitched=True)
            and check(state, (None, 3, 4 * d), bf, pitched=True)
            and check(pos, (4, d), fp)
            and check(norm, (d,), fp)
            and (dest is None or check(dest, src.shape, bf, pitched=True))
        )

    return (
        branch(x, ring, ape, weight, eps, stash, dim)
        and branch(
            index.source,
            index.ring,
            index.ape,
            index.weight,
            index.eps,
            index.stash,
            index_dim,
        )
        and check(slots, (batch,), *ints)
        and check(prefix, (batch,), *ints)
        and check(loc, (count,), *ints)
        and (
            track is None
            or (check(track, (batch,), *ints) and check(mask, (batch,), torch.bool))
        )
        and check(cache, (None, dim), bf, f8, pitched=True)
        and check(raw, (count, 3, dim), bf, f8, pitched=True)
        and page
        and not tail
        and check(index.pages, (None, None), torch.uint8)
        and check(q, (*weights.shape, index_dim), bf)
        and check(weights, weights.shape, bf, fp)
        and _scalar(scale)
        and check(out, q.shape, f8)
        and check(votes, weights.shape, fp)
        and all(
            _aligned(t, width)
            for t in (index.source, index.ring, index.stash, q, out, index.pages)
        )
        and index.pages.data_ptr() % 4 == 0
        and 2 * count + rows + dim // 64 < 2**31
        and page * (index_dim + 4) < 2**31
    )


def glm_xt_csa_chain_(
    x,
    ring,
    ape,
    weight,
    eps,
    slots,
    prefix,
    loc,
    *,
    chain_len,
    cache,
    raw_out,
    index: CsaChainIndex,
    write_ring=False,
    track_slots=None,
    track_mask=None,
    stash=None,
    key_scale=1.0,
    round_cache_to_input=False,
) -> None:
    """Write two CSA branches, stashes, paged index K and quantized Q in place.

    Raise UnsupportedCsaChainError before any write on unsupported inputs.
    On success return None. Build and launch errors propagate. Warm up each
    specialization before graph capture.

    x is BF16 [B*T, 4*D], ring is BF16 [S, 3, 4*D], ape is FP32 [4,D]
    (A0,A1,B0,B1), weight is FP32 [D]. The index branch uses the same layout
    with width I. slots and prefix are [B], loc is [B*T]. See the CSA chain
    documentation for page layout and the device-side index contract.

    Callers guarantee nonnegative prefix positions, in-bounds positive slots
    and loc//2, disjoint writes and reserved compressed row zero. Device index
    values are not read by the host. This is an inference-only operation.
    """
    if not supports_glm_xt_csa_chain(
        x,
        ring,
        ape,
        weight,
        eps,
        slots,
        prefix,
        loc,
        chain_len=chain_len,
        cache=cache,
        raw_out=raw_out,
        index=index,
        write_ring=write_ring,
        track_slots=track_slots,
        track_mask=track_mask,
        stash=stash,
        key_scale=key_scale,
        round_cache_to_input=round_cache_to_input,
    ):
        raise UnsupportedCsaChainError(
            "Expected a supported gfx938 CSA chain device, dtype, shape and alignment"
        )

    chain, raw, track, mask = chain_len, raw_out, track_slots, track_mask
    q, weights, scale, out, votes = index.queries
    dim, index_dim = weight.numel(), index.weight.numel()
    page = index.pages.size(1) // (index_dim + 4)
    rows = weights.numel()
    mult = 1.0 / key_scale
    # The raw window can be a scratch slice of cache. The caller owns the
    # separation between those rows and compressed device-side locations.
    meta = slots, prefix, loc, track
    flags = sum(
        int(condition) << bit
        for bit, condition in enumerate(
            (
                *(t is not None and t.dtype == torch.int64 for t in meta),
                write_ring,
                weights.dtype == torch.float32,
                cache.dtype == torch.float8_e4m3fn,
                raw.dtype == torch.float8_e4m3fn,
                round_cache_to_input,
            )
        )
    )
    params = _Params(
        _branch(x, ring, ape, weight, stash, eps),
        _branch(
            index.source, index.ring, index.ape, index.weight, index.stash, index.eps
        ),
        *map(_ptr, (*meta, mask, cache, raw, index.pages, q, weights, out, votes)),
        cache.stride(0),
        *raw.stride()[:2],
        x.size(0),
        chain,
        rows,
        page,
        flags,
        mult,
        scale,
    )
    with torch.cuda.device(x.device):
        status = _module(dim, index_dim, chain, page, flags)(
            ct.byref(params), torch.cuda.current_stream().cuda_stream
        )
    if status:
        raise RuntimeError(f"CSA chain launch failed ({status})")
