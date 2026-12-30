# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Key-Decay Delta Attention (KDA) high-performance HCU linear attention operators.

Provides generalized P-side (Prefill / Extend), D-side (Decode & Speculative Verify),
1-pass varlen Causal Conv1D (with fused prefix state tracking), and Per-Head Gated RMSNorm
(+ optional per-token INT8 or OCP MXFP8 E4M3/E8M0 quantization) for D=128 and arbitrary
head counts H across gfx938 (64/72-CU) and gfx946 (96-CU 2-Die) HCU GPUs.
"""

from typing import Optional, Tuple, Union
import torch

from .. import op as _op


def supports_kda(device: Optional[Union[torch.device, int, str]] = None) -> bool:
    """Return True if the compiled LightOp extension exposes KDA native ops and CUDA/HIP is available."""
    has_ops = all(
        hasattr(_op, name)
        for name in (
            "kda_causal_conv1d_varlen_fwd",
            "kda_prefill_workspace_bytes_fwd",
            "kda_prefill_build_plan_fwd",
            "kda_prefill_fwd",
            "kda_decode_verify_fwd",
            "kda_rms_norm_gated_fwd",
            "kda_rms_norm_gated_mxfp8_fwd",
        )
    )
    if not has_ops or not torch.cuda.is_available():
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        if dev.index is not None and not (0 <= dev.index < torch.cuda.device_count()):
            return False
    return True


def kda_causal_conv1d_varlen(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    conv_state: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    max_seq_len: int = 0,
    silu: bool = True,
    split_qkv: bool = False,
    update_conv_state: bool = True,
    skip_zero_slot: bool = True,
    track_conv_indices: Optional[torch.Tensor] = None,
    track_conv_slots: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Single-pass coalesced varlen 4-tap Causal Conv1D (+ optional SiLU, Q/K/V split & fused prefix tracking).

    ``conv_state`` uses contiguous ``[num_slots, >=3, C]`` layout.
    ``track_conv_indices`` supports both 1D ``[M]`` (token positions whose 3-token window ending at
    each index is snapshotted) and 2D ``[M, 3]`` (explicit 3 token indices per tracked slot).
    """
    o0, o1, o2 = _op.kda_causal_conv1d_varlen_fwd(
        x=x,
        weight=weight,
        bias=bias,
        conv_state=conv_state,
        cu_seqlens=cu_seqlens,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        max_seq_len=int(max_seq_len),
        silu=bool(silu),
        split_qkv=bool(split_qkv),
        update_conv_state=bool(update_conv_state),
        skip_zero_slot=bool(skip_zero_slot),
        track_conv_indices=track_conv_indices,
        track_conv_slots=track_conv_slots,
    )
    if split_qkv:
        return o0, o1, o2
    return o0


def kda_prefill_workspace_bytes(
    total_tokens: int,
    num_seqs: int,
    heads: int,
    mode: int = 0,
    cp_seg_chunks: int = 0,
) -> int:
    """Return exact workspace buffer size in bytes needed for ``kda_prefill`` / ``kda_prefill_build_plan``."""
    return int(
        _op.kda_prefill_workspace_bytes_fwd(
            total_tokens=int(total_tokens),
            num_seqs=int(num_seqs),
            heads=int(heads),
            mode=int(mode),
            cp_seg_chunks=int(cp_seg_chunks),
        )
    )


def kda_prefill_build_plan(
    cu_seqlens_cpu: torch.Tensor,
    total_tokens: int,
    heads: int,
    state_ids_cpu: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    mode: int = 0,
    num_cus: int = 0,
    cp_seg_chunks: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a reusable host-side prefill schedule and upload plan metadata into ``workspace`` once per forward pass.

    Returns ``(plan_summary, workspace)``, which can be passed into ``kda_prefill(..., plan_summary=plan_summary, workspace=workspace)``
    across all layers sharing the same batch geometry (zero GPU planner launches and zero empty-exit kernels).
    """
    return _op.kda_prefill_build_plan_fwd(
        cu_seqlens_cpu=cu_seqlens_cpu,
        state_ids_cpu=state_ids_cpu,
        total_tokens=int(total_tokens),
        heads=int(heads),
        workspace=workspace,
        mode=int(mode),
        num_cus=int(num_cus),
        cp_seg_chunks=int(cp_seg_chunks),
    )


def _squeeze_3d(t: Optional[torch.Tensor], name: str) -> Tuple[Optional[torch.Tensor], bool]:
    if t is None:
        return None, False
    if t.dim() == 4:
        if t.size(0) != 1:
            raise ValueError(f"{name} with 4D shape must have batch dim 1 for varlen prefill, got {tuple(t.shape)}")
        return t.squeeze(0), True
    if t.dim() != 3:
        raise ValueError(f"{name} must be 3D [T, H, D] or 4D [1, T, H, D], got {tuple(t.shape)}")
    return t, False


def kda_prefill(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: Optional[torch.Tensor] = None,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    mixed_qkv: Optional[torch.Tensor] = None,
    conv_weights: Optional[torch.Tensor] = None,
    conv_bias: Optional[torch.Tensor] = None,
    conv_state: Optional[torch.Tensor] = None,
    has_initial_conv_state: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    final_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    track_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    state_ids: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    safe_gate: bool = True,
    beta_sigmoid: bool = True,
    silu_conv: bool = True,
    update_conv_state: bool = True,
    skip_zero_slot: bool = True,
    mode: int = 0,
    num_cus: int = 0,
    cp_seg_chunks: int = 0,
    track_chunk_to_slot: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[torch.Tensor] = None,
    state_ids_cpu: Optional[torch.Tensor] = None,
    plan_summary: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Two-stage chunked varlen KDA prefill with zero-sync GPU planner or reusable Host Plan (Direct & Varlen CP).

    Supports both post-conv inputs ``(q, k, v)`` and fused-conv inputs ``(mixed_qkv, conv_weights, ...)``,
    as well as sparse chunk-boundary prefix state snapshots via ``track_chunk_to_slot`` (Direct & CP).
    ``mode``: 0 = auto (64/72-CU gfx938 & 96-CU gfx946 wave/CP planner), 1 = Direct BV128,
    2 = Direct BV64, 3 = Varlen CP BV128, 4 = Varlen CP BV64, 5 = gfx946 0-Workspace Fused (post-conv, no tracking).
    """
    a_3d, was_4d = _squeeze_3d(a, "a")
    b_2d = b.squeeze(0) if (b.dim() == 3 and b.size(0) == 1) else b
    q_3d, _ = _squeeze_3d(q, "q")
    k_3d, _ = _squeeze_3d(k, "k")
    v_3d, _ = _squeeze_3d(v, "v")
    out_3d, _ = _squeeze_3d(out, "out")
    qkv_2d = mixed_qkv.squeeze(0) if (mixed_qkv is not None and mixed_qkv.dim() == 3 and mixed_qkv.size(0) == 1) else mixed_qkv

    if output_final_state and final_state is None:
        if cu_seqlens is not None:
            num_seqs = cu_seqlens.size(0) - 1
        elif cu_seqlens_cpu is not None:
            num_seqs = cu_seqlens_cpu.size(0) - 1
        else:
            num_seqs = 1
        heads = a_3d.size(1)
        if initial_state is not None:
            slots = initial_state.size(0)
        elif state_ids is not None:
            raise ValueError(
                "final_state or initial_state must be provided when output_final_state=True with state_ids"
            )
        else:
            slots = num_seqs
        final_state = torch.zeros((slots, heads, 128, 128), dtype=torch.float32, device=a_3d.device)

    out_t, sf_t = _op.kda_prefill_fwd(
        q=q_3d,
        k=k_3d,
        v=v_3d,
        mixed_qkv=qkv_2d,
        conv_weights=conv_weights,
        conv_bias=conv_bias,
        conv_state=conv_state,
        has_initial_conv_state=has_initial_conv_state,
        a=a_3d,
        b=b_2d,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        final_state=final_state,
        track_state=track_state,
        cu_seqlens=cu_seqlens,
        state_ids=state_ids,
        out=out_3d,
        workspace=workspace,
        q_scale=0.0 if scale is None else float(scale),
        lower_bound=float(lower_bound),
        beta_scale=float(beta_scale),
        safe_gate=bool(safe_gate),
        beta_sigmoid=bool(beta_sigmoid),
        silu_conv=bool(silu_conv),
        update_conv_state=bool(update_conv_state),
        skip_zero_slot=bool(skip_zero_slot),
        mode=int(mode),
        num_cus=int(num_cus),
        cp_seg_chunks=int(cp_seg_chunks),
        track_chunk_to_slot=track_chunk_to_slot,
        cu_seqlens_cpu=cu_seqlens_cpu,
        state_ids_cpu=state_ids_cpu,
        plan_summary=plan_summary,
    )
    if was_4d and out is None:
        out_t = out_t.unsqueeze(0)
    return out_t, sf_t


def kda_decode_verify(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    cache_indices: torch.Tensor,
    q: Optional[torch.Tensor] = None,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    mixed_qkv: Optional[torch.Tensor] = None,
    conv_weights: Optional[torch.Tensor] = None,
    conv_bias: Optional[torch.Tensor] = None,
    conv_state: Optional[torch.Tensor] = None,
    conv_scratch: Optional[torch.Tensor] = None,
    scratch_ids: Optional[torch.Tensor] = None,
    cursor: Optional[torch.Tensor] = None,
    update: Optional[torch.Tensor] = None,
    rawk: Optional[torch.Tensor] = None,
    decay: Optional[torch.Tensor] = None,
    inv_norm: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = None,
    steps: Optional[int] = None,
    banks: int = 0,
    layer: int = 0,
    window: int = 0,
    scale: Optional[float] = None,
    lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    safe_gate: bool = True,
    silu_conv: bool = True,
    update_conv_state: bool = True,
    skip_zero_slot: bool = True,
    is_decode: bool = False,
    bv: int = 0,
    num_cus: int = 0,
    track_dst_slots: Optional[torch.Tensor] = None,
    flush_threshold: int = 1,
    compact_conv_scratch: bool = False,
    use_wy_mmac: bool = False,
) -> torch.Tensor:
    """Unified KDA Decode (S=1) and Speculative Verify (S in 1..16) fused kernel.

    - ``use_wy_mmac=False`` (default) uses single-pass recurrence; ``use_wy_mmac=True`` enables
      two-pass WY-6 / WY-4 FP32 16x16x4 MMAC streaming verify on gfx938 (BV=128, required for
      ``flush_threshold > 1``).
    - ``flush_threshold`` is measured in pending ReplaySSM entries (``count``): default ``1`` flushes
      any ``count > 0`` immediately (drop-in compatible); values ``> 1`` (e.g. ``7`` with ``S=6, W>=12``)
      defer state writeback while ``0 < count < flush_threshold`` and ``count + S <= W`` (requires gfx938 WY-MMAC).
    - ``compact_conv_scratch=True`` writes a compact ``[rows, >=S+2, C]`` sliding-window conv strip instead of
      ``[rows, >=S, >=3, C]``.
    - ``track_dst_slots`` enables fused post-step SSM state snapshotting for ``S=1`` Decode.
    """
    was_4d = (a.dim() == 4)
    if was_4d:
        B, S, H, D = a.shape
        a_3d = a.reshape(B * S, H, D)
        b_2d = b.reshape(B * S, H)
        q_3d = q.reshape(B * S, H, D) if (q is not None and q.dim() == 4) else q
        k_3d = k.reshape(B * S, H, D) if (k is not None and k.dim() == 4) else k
        v_3d = v.reshape(B * S, H, D) if (v is not None and v.dim() == 4) else v
        qkv_2d = mixed_qkv.reshape(B * S, -1) if (mixed_qkv is not None and mixed_qkv.dim() == 3) else mixed_qkv
        if out is not None and out.dim() == 4:
            try:
                out_3d = out.view(B * S, H, D)
            except RuntimeError as exc:
                raise ValueError(
                    "4D `out` must be view-compatible with [B*S, H, 128] so writes occur in-place"
                ) from exc
        else:
            out_3d = out
    else:
        H = a.size(1)
        B = int(cache_indices.size(0)) if batch_size is None else int(batch_size)
        S = int(a.size(0) // B) if (steps is None and B > 0) else (1 if steps is None else int(steps))
        a_3d, b_2d = a, b
        q_3d, k_3d, v_3d = q, k, v
        qkv_2d = mixed_qkv
        out_3d = out

    res = _op.kda_decode_verify_fwd(
        q=q_3d,
        k=k_3d,
        v=v_3d,
        mixed_qkv=qkv_2d,
        conv_weights=conv_weights,
        conv_bias=conv_bias,
        conv_state=conv_state,
        conv_scratch=conv_scratch,
        scratch_ids=scratch_ids,
        a=a_3d,
        b=b_2d,
        A_log=A_log,
        dt_bias=dt_bias,
        state=state,
        cache_indices=cache_indices,
        cursor=cursor,
        update=update,
        rawk=rawk,
        decay=decay,
        inv_norm=inv_norm,
        out=out_3d,
        batch_size=int(B),
        steps=int(S),
        banks=int(banks),
        layer=int(layer),
        window=int(window),
        q_scale=0.0 if scale is None else float(scale),
        lower_bound=float(lower_bound),
        beta_scale=float(beta_scale),
        safe_gate=bool(safe_gate),
        silu_conv=bool(silu_conv),
        update_conv_state=bool(update_conv_state),
        skip_zero_slot=bool(skip_zero_slot),
        is_decode=bool(is_decode),
        forced_bv=int(bv),
        num_cus=int(num_cus),
        track_dst_slots=track_dst_slots,
        flush_threshold=int(flush_threshold),
        compact_conv_scratch=bool(compact_conv_scratch),
        use_wy_mmac=bool(use_wy_mmac),
    )
    if was_4d and out is None:
        return res.view(B, S, H, 128)
    return res


def kda_decode(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    cache_indices: torch.Tensor,
    q: Optional[torch.Tensor] = None,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    mixed_qkv: Optional[torch.Tensor] = None,
    conv_weights: Optional[torch.Tensor] = None,
    conv_bias: Optional[torch.Tensor] = None,
    conv_state: Optional[torch.Tensor] = None,
    cursor: Optional[torch.Tensor] = None,
    update: Optional[torch.Tensor] = None,
    rawk: Optional[torch.Tensor] = None,
    decay: Optional[torch.Tensor] = None,
    inv_norm: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    banks: int = 0,
    layer: int = 0,
    window: int = 0,
    scale: Optional[float] = None,
    lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    safe_gate: bool = True,
    silu_conv: bool = True,
    update_conv_state: bool = True,
    skip_zero_slot: bool = True,
    bv: int = 0,
    num_cus: int = 0,
    track_dst_slots: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Convenience single-step (S=1) KDA Decode wrapper with optional fused ReplaySSM flush & SSM tracking."""
    return kda_decode_verify(
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        state=state,
        cache_indices=cache_indices,
        q=q,
        k=k,
        v=v,
        mixed_qkv=mixed_qkv,
        conv_weights=conv_weights,
        conv_bias=conv_bias,
        conv_state=conv_state,
        cursor=cursor,
        update=update,
        rawk=rawk,
        decay=decay,
        inv_norm=inv_norm,
        out=out,
        batch_size=int(cache_indices.size(0)),
        steps=1,
        banks=int(banks),
        layer=int(layer),
        window=int(window),
        scale=scale,
        lower_bound=lower_bound,
        beta_scale=beta_scale,
        safe_gate=safe_gate,
        silu_conv=silu_conv,
        update_conv_state=update_conv_state,
        skip_zero_slot=skip_zero_slot,
        is_decode=True,
        bv=bv,
        num_cus=num_cus,
        track_dst_slots=track_dst_slots,
    )


def kda_rms_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    scale_floor: float = 1e-6,
    quant_int8: bool = False,
    use_silu: bool = False,
    round_away: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Generalized Per-Head Gated RMSNorm (+ optional Per-Token INT8 Quant) for arbitrary H >= 1."""
    res, scale = _op.kda_rms_norm_gated_fwd(
        x=x,
        gate=gate,
        weight=weight,
        out=out,
        out_scale=out_scale,
        eps=float(eps),
        scale_floor=float(scale_floor),
        quant_int8=bool(quant_int8),
        use_silu=bool(use_silu),
        round_away=bool(round_away),
    )
    if quant_int8:
        return res, scale
    return res


def kda_rms_norm_gated_mxfp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    use_silu: bool = False,
    scale_k_major: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Per-Head Gated RMSNorm + OCP MXFP8 (E4M3FN + E8M0 block-32 scale) epilogue.

    Returns ``(out_fp8, out_scale_e8m0)`` where ``out_fp8`` has shape ``[..., H, 128]``
    and ``out_scale_e8m0`` (uint8) has shape ``[..., H * 4]`` (or ``[H, num_tokens, 4]`` when ``scale_k_major=True``).
    """
    return _op.kda_rms_norm_gated_mxfp8_fwd(
        x=x,
        gate=gate,
        weight=weight,
        out=out,
        out_scale=out_scale,
        eps=float(eps),
        use_silu=bool(use_silu),
        scale_k_major=bool(scale_k_major),
    )


__all__ = [
    "supports_kda",
    "kda_causal_conv1d_varlen",
    "kda_prefill_workspace_bytes",
    "kda_prefill_build_plan",
    "kda_prefill",
    "kda_decode_verify",
    "kda_decode",
    "kda_rms_norm_gated",
    "kda_rms_norm_gated_mxfp8",
]
