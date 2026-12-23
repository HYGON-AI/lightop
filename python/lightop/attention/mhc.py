# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4 mHC attention APIs."""

try:
    from .. import _mhc_repeat_cp as lightop_native
except ImportError:
    from .. import op as lightop_native

mhc_repeat_cp_sglang = lightop_native.mhc_repeat_cp_sglang
supports_mhc_repeat_cp_sglang = lightop_native.supports_mhc_repeat_cp_sglang

# The existing public API stays usable with older full-library wheels.
if hasattr(lightop_native, "mhc_repeat_cp_sglang_out"):
    mhc_repeat_cp_sglang_out = lightop_native.mhc_repeat_cp_sglang_out

__all__ = [
    "mhc_repeat_cp_sglang",
    "supports_mhc_repeat_cp_sglang",
]
if hasattr(lightop_native, "mhc_repeat_cp_sglang_out"):
    __all__.append("mhc_repeat_cp_sglang_out")


def prepare_fuse_mhc_weight(fn):
    """Pack FP32 [24,4*H] into MMAC tiles once after a weight update."""
    import torch
    from ..hc_mix_stats import _check_split_weight

    _check_split_weight(fn)
    if tuple(fn.shape) not in ((24, 16384), (24, 20480)):
        raise ValueError("expected FP32 projection weight [24,16384] or [24,20480]")
    with torch.no_grad():
        hi = fn.bfloat16()
        lo = (fn - hi.float()).bfloat16()
        # Three 16-column MMAC tiles contain all 24 high and 24 low rows.
        result = fn.new_empty((96, fn.size(1)), dtype=torch.bfloat16)
        planar = result[48:]
        planar[:24].copy_(hi)
        planar[24:].copy_(lo)
        tiles = planar.view(3, 16, -1, 4, 4).permute(2, 0, 3, 1, 4)
        result[:48].view_as(tiles).copy_(tiles)
        return result


def fuse_mhc(x, residual, pre, post, comb, fn, mix_scales, mix_bases, rmsnorm_weight,
             *, num_sinkhorn_iters=20, hc_norm_eps=1e-6,
             hc_pre_eps=1e-6, hc_post_scale=2.0, sinkhorn_eps=1e-6,
             rmsnorm_eps=1e-6, rmsnorm_scale=1.0, combine_fma=False,
             return_int8=False):
    """Four-route shifted mHC on wave64 devices, H=4096 or 5120.

    x[T,H], residual[T,4,H] and rmsnorm_weight[H] are BF16. pre/post
    are FP32 [T,4] or [T,4,1], comb is [T,4,4] (source, destination).
    fn accepts raw FP32 [24,4*H], a buffer from prepare_fuse_mhc_weight,
    or a flat BF16 hi4/lo4 buffer.
    combine_fma=True matches the original split Triton cross-route sum.
    The default uses DeepGEMM's separate multiply and add.
    mix_scales[3] and mix_bases[24] are FP32. Returns updated residual,
    normalized hidden, next pre, next post and next comb, in that order.
    For H=5120, T<=128, return_int8=True appends the symmetric INT8
    representation of the BF16 normalized hidden and FP32 scales [T,1].
    Use prepare_fuse_mhc_weight once for a fixed weight to enable coalesced
    MMAC loads. Inputs must be contiguous and vector-aligned.
    """
    if hasattr(lightop_native, "fuse_mhc"):
        native = lightop_native
    else:
        from .. import op as native
    from .. import tuning

    solution = -1
    lookup = getattr(tuning, "bf16_mhc_solution", None)
    if lookup is not None and x.ndim == 2:
        solution = lookup(x.size(0), 4 * x.size(1), x.device)
    args = (x, residual, pre, post, comb, fn, mix_scales, mix_bases,
            rmsnorm_weight, num_sinkhorn_iters, hc_norm_eps, hc_pre_eps,
            hc_post_scale, sinkhorn_eps, rmsnorm_eps, rmsnorm_scale,
            solution, combine_fma)
    if return_int8:
        return tuple(native.fuse_mhc(*args, return_int8=True))
    return tuple(native.fuse_mhc(*args))


def mhc_combine_rmsnorm(x_flat, pre, weight, rmsnorm_eps: float = 1e-6):
    """Fused 4-stream BF16 mHC combine and RMSNorm(4096)."""
    if hasattr(lightop_native, "mhc_combine_rmsnorm"):
        native = lightop_native
    else:
        from .. import op as native
    return native.mhc_combine_rmsnorm(x_flat, pre, weight, rmsnorm_eps)


__all__.extend(("fuse_mhc", "prepare_fuse_mhc_weight", "mhc_combine_rmsnorm"))

def _stage2_dual_native():
    from .. import op as native_op

    if hasattr(native_op, "mhc_stage2_dual"):
        return native_op
    return None


def _resolve_hip_device_index(device):
    import torch

    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, str):
        try:
            device = torch.device(device)
        except (TypeError, ValueError, RuntimeError):
            return None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        return torch.cuda.current_device() if device.index is None else device.index
    try:
        return int(device)
    except (TypeError, ValueError, OverflowError):
        return None


def supports_mhc_stage2_dual(device=None):
    """Return True if pre-compiled mhc_stage2_dual is available on gfx938."""
    import torch

    native = _stage2_dual_native()
    if native is None or not hasattr(native, "mhc_stage2_dual"):
        return False
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    device_idx = _resolve_hip_device_index(device)
    if device_idx is None:
        return False
    props = torch.cuda.get_device_properties(device_idx)
    if getattr(props, "gcnArchName", "").split(":", 1)[0] != "gfx938":
        return False
    if hasattr(native, "supports_mhc_stage2_dual"):
        return bool(native.supports_mhc_stage2_dual(device_idx))
    return True


def mhc_stage2_dual(
    part_mix,
    part_sq,
    scale,
    base,
    layer_in=None,
    norm_w=None,
    rms_eps=1e-20,
    hc_eps=1e-6,
    post_mult=2.0,
    norm_eps=1e-6,
    iters=20,
    emit_int8=False,
):
    """gfx938 Dual-CTA mHC Stage-2 partial reduction, DPP4 Sinkhorn, and exact RMSNorm/INT8."""
    import torch

    native = _stage2_dual_native()
    if native is None or not hasattr(native, "mhc_stage2_dual"):
        raise RuntimeError("lightop.attention.mhc_stage2_dual native extension is unavailable")
    if torch.version.hip is None or not getattr(part_mix, "is_cuda", False):
        raise RuntimeError("mhc_stage2_dual requires ROCm/HIP CUDA tensors on gfx938")
    props = torch.cuda.get_device_properties(part_mix.device)
    arch = getattr(props, "gcnArchName", "")
    if arch.split(":", 1)[0] != "gfx938":
        raise RuntimeError(f"mhc_stage2_dual requires gfx938, got {arch!r}")
    return native.mhc_stage2_dual(
        part_mix,
        part_sq,
        scale,
        base,
        layer_in,
        norm_w,
        float(rms_eps),
        float(hc_eps),
        float(post_mult),
        float(norm_eps),
        int(iters),
        bool(emit_int8),
    )


__all__.extend(("mhc_stage2_dual", "supports_mhc_stage2_dual"))
