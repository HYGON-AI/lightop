# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F

from lightop.attention.kda import (
    supports_kda,
    kda_causal_conv1d_varlen,
    kda_prefill_workspace_bytes,
    kda_prefill_build_plan,
    kda_prefill,
    kda_decode_verify,
    kda_decode,
    kda_rms_norm_gated,
    kda_rms_norm_gated_mxfp8,
)


pytestmark = pytest.mark.skipif(
    not supports_kda(), reason="LightOp KDA native operators unavailable"
)


def _is_gfx938() -> bool:
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "")
    return "938" in str(arch)


def _ref_causal_conv1d_varlen(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    has_init: torch.Tensor,
    silu: bool = True,
    update_conv_state: bool = True,
    skip_zero_slot: bool = True,
):
    T, C = x.shape
    out = torch.zeros_like(x, dtype=torch.float32)
    cs_out = conv_state.clone() if conv_state is not None else None
    cu = cu_seqlens.tolist()
    cids = cache_indices.tolist() if cache_indices is not None else list(range(len(cu) - 1))
    hi = has_init.tolist() if has_init is not None else [0] * (len(cu) - 1)
    xf = x.float()
    wf = w.float()
    bf = b.float() if b is not None else torch.zeros(C, device=x.device)

    for s in range(len(cu) - 1):
        bos, eos = cu[s], cu[s + 1]
        L = eos - bos
        if L <= 0:
            continue
        slot = cids[s]
        valid = (slot > 0 if skip_zero_slot else slot >= 0) and (cs_out is not None and slot < cs_out.size(0))
        if valid and hi[s]:
            prefix = conv_state[slot, :3].float()
        else:
            prefix = torch.zeros(3, C, device=x.device, dtype=torch.float32)
        seq = torch.cat([prefix, xf[bos:eos]], dim=0)  # [3 + L, C]
        acc = (
            seq[0:L] * wf[:, 0]
            + seq[1 : L + 1] * wf[:, 1]
            + seq[2 : L + 2] * wf[:, 2]
            + seq[3 : L + 3] * wf[:, 3]
            + bf
        )
        if silu:
            acc = F.silu(acc)
        out[bos:eos] = acc
        if valid and update_conv_state:
            tail = seq[L : L + 3].to(torch.bfloat16)
            cs_out[slot, :3] = tail
    return out.to(torch.bfloat16), cs_out


def _ref_kda_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    init_state: torch.Tensor,
    state_ids: torch.Tensor,
    scale: float,
    lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    safe_gate: bool = True,
    beta_sigmoid: bool = True,
    skip_zero_slot: bool = True,
    track_chunk0: bool = False,
    track_chunk_to_slot: torch.Tensor = None,
):
    T, H, D = q.shape
    cu = cu_seqlens.tolist()
    N = len(cu) - 1
    sids = state_ids.tolist() if state_ids is not None else list(range(N))
    out = torch.zeros(T, H, D, dtype=torch.float32, device=q.device)
    final_s = init_state.clone().float() if init_state is not None else torch.zeros(N, H, D, D, device=q.device)
    track_s = torch.zeros(N, H, D, D, dtype=torch.float32, device=q.device) if track_chunk0 else None
    tmap = track_chunk_to_slot.tolist() if track_chunk_to_slot is not None else None
    a_exp = torch.exp(A_log.float())

    chunk_idx = 0
    for s in range(N):
        bos, eos = cu[s], cu[s + 1]
        seq_len = eos - bos
        num_chunks = (seq_len + 63) // 64 if seq_len > 0 else 0
        slot = sids[s]
        valid = (slot > 0 if skip_zero_slot else slot >= 0) and (slot < final_s.size(0))
        if not valid and state_ids is not None:
            chunk_idx += num_chunks
            continue
        S = final_s[slot].clone()  # [H, V=128, K=128]
        for t in range(bos, eos):
            qt = q[t].float()
            kt = k[t].float()
            vt = v[t].float()
            qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6) * scale
            kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
            xg = a[t].float() + dt_bias.float()
            if safe_gate:
                g = lower_bound * torch.sigmoid(a_exp[:, None] * xg)
            else:
                g = -a_exp[:, None] * F.softplus(xg)
            dec = torch.exp(g)  # [H, K]
            bt = b[t].float()
            if beta_sigmoid:
                bt = torch.sigmoid(bt)
            bt = bt * beta_scale
            S = S * dec[:, None, :]
            proj = torch.einsum("hvk,hk->hv", S, kt)
            delta = (vt - proj) * bt[:, None]
            S = S + delta[:, :, None] * kt[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, qt)
            rel = t - bos
            if track_chunk0 and (rel == min(64, seq_len) - 1):
                track_s[s] = S.clone()
            if tmap is not None and ((rel + 1) % 64 == 0 or (t + 1 == eos)):
                ck = chunk_idx + (rel // 64)
                tslot = tmap[ck]
                if (tslot > 0 if skip_zero_slot else tslot >= 0) and tslot < final_s.size(0):
                    final_s[tslot] = S.clone()
        final_s[slot] = S
        chunk_idx += num_chunks
    return out.to(torch.bfloat16), final_s, track_s


@pytest.mark.parametrize("H", [12, 16, 20, 24])
@pytest.mark.parametrize("split_qkv", [False, True])
@pytest.mark.parametrize("cu_dtype", [torch.int64, torch.int32])
def test_kda_causal_conv1d_varlen(H, split_qkv, cu_dtype):
    torch.manual_seed(42)
    lens = [1, 2, 3, 15, 64, 65, 130]
    T, C = sum(lens), 3 * H * 128
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()), dtype=cu_dtype, device="cuda")
    slots = len(lens) + 3
    cids = torch.tensor([1, 2, 0, -1, 4, 5, 6], dtype=torch.int32, device="cuda")
    hi = torch.tensor([1, 0, 1, 1, 1, 0, 1], dtype=torch.uint8, device="cuda")

    x = torch.randn(T, C, dtype=torch.bfloat16, device="cuda") * 0.2
    w = torch.randn(C, 4, dtype=torch.float32, device="cuda") * 0.2
    b = torch.randn(C, dtype=torch.float32, device="cuda") * 0.1
    cs = torch.randn(slots, 3, C, dtype=torch.bfloat16, device="cuda") * 0.2
    cs_ref_in = cs.clone()

    ref_out, ref_cs = _ref_causal_conv1d_varlen(x, w, b, cu, cs_ref_in, cids, hi, silu=True, update_conv_state=True, skip_zero_slot=True)
    res = kda_causal_conv1d_varlen(x, w, cu, bias=b, conv_state=cs, cache_indices=cids, has_initial_state=hi, silu=True, split_qkv=split_qkv, update_conv_state=True, skip_zero_slot=True)
    if split_qkv:
        out_got = torch.cat(res, dim=-1)
    else:
        out_got = res

    assert (cs - ref_cs).abs().max().item() == 0.0
    assert (out_got.float() - ref_out.float()).abs().max().item() <= 3e-3


@pytest.mark.parametrize("track_2d", [False, True])
@pytest.mark.parametrize("update_conv_state", [True, False])
def test_kda_causal_conv1d_varlen_fused_track(track_2d, update_conv_state):
    torch.manual_seed(55)
    H = 12
    lens = [130, 64, 2]
    T, C = sum(lens), 3 * H * 128
    cu = torch.tensor([0, 130, 194, 196], dtype=torch.int64, device="cuda")
    slots = 12
    cids = torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda")
    hi = torch.tensor([1, 0, 1], dtype=torch.uint8, device="cuda")

    x = torch.randn(T, C, dtype=torch.bfloat16, device="cuda") * 0.2
    w = torch.randn(C, 4, dtype=torch.float32, device="cuda") * 0.2
    b = torch.randn(C, dtype=torch.float32, device="cuda") * 0.1
    cs = torch.randn(slots, 3, C, dtype=torch.bfloat16, device="cuda") * 0.2
    cs_init = cs.clone()

    track_slots = torch.tensor([6, 7, 8, 9], dtype=torch.int32, device="cuda")
    if track_2d:
        track_idx = torch.tensor(
            [[61, 62, 63], [125, 126, 127], [191, 192, 193], [0, 1, 2]],
            dtype=torch.int64,
            device="cuda",
        )
    else:
        track_idx = torch.tensor([63, 127, 193, 195], dtype=torch.int32, device="cuda")

    ref_out, ref_cs = _ref_causal_conv1d_varlen(
        x, w, b, cu, cs_init, cids, hi, silu=True, update_conv_state=update_conv_state, skip_zero_slot=True
    )
    out_got = kda_causal_conv1d_varlen(
        x, w, cu, bias=b, conv_state=cs, cache_indices=cids, has_initial_state=hi,
        silu=True, split_qkv=False, update_conv_state=update_conv_state, skip_zero_slot=True,
        track_conv_indices=track_idx, track_conv_slots=track_slots,
    )
    assert (out_got.float() - ref_out.float()).abs().max().item() <= 3e-3
    assert (cs[1:4] - ref_cs[1:4]).abs().max().item() == 0.0
    if track_2d:
        for i, dst in enumerate(track_slots.tolist()):
            for j in range(3):
                src_t = int(track_idx[i, j].item())
                assert (cs[dst, j] - x[src_t]).abs().max().item() == 0.0
    else:
        # idx=63, 127, 193 are >=2 past their sequence bos -> direct x[idx-2..idx]
        for idx_val, dst in zip([63, 127, 193], [6, 7, 8]):
            assert (cs[dst, 0] - x[idx_val - 2]).abs().max().item() == 0.0
            assert (cs[dst, 1] - x[idx_val - 1]).abs().max().item() == 0.0
            assert (cs[dst, 2] - x[idx_val]).abs().max().item() == 0.0
        # idx=195 is in seq 2 (bos=194, len=2, has_init=1, slot=3) -> [cs_init[3,2], x[194], x[195]]
        assert (cs[9, 0] - cs_init[3, 2]).abs().max().item() == 0.0
        assert (cs[9, 1] - x[194]).abs().max().item() == 0.0
        assert (cs[9, 2] - x[195]).abs().max().item() == 0.0


@pytest.mark.parametrize("H", [12, 16, 20, 24, 48, 96])
@pytest.mark.parametrize("fused_conv", [False, True])
@pytest.mark.parametrize("mode", [0, 1, 2, 3, 4])
def test_kda_prefill_modes_and_heads(H, fused_conv, mode):
    torch.manual_seed(100 + H + mode)
    lens = [3, 17, 64, 65, 130] if mode in (0, 1, 2) else [256, 70]
    T, N, D = sum(lens), len(lens), 128
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()), dtype=torch.int64, device="cuda")
    slots = N + 3
    sids = torch.tensor(list(range(1, N + 1)), dtype=torch.int32, device="cuda")

    a = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.2
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    s0 = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    sf = s0.clone()

    if fused_conv:
        C = 3 * H * D
        qkv = torch.randn(T, C, dtype=torch.bfloat16, device="cuda") * 0.15
        cw = torch.randn(C, 4, dtype=torch.float32, device="cuda") * 0.2
        cb = torch.randn(C, dtype=torch.float32, device="cuda") * 0.05
        cs = torch.randn(slots, 3, C, dtype=torch.bfloat16, device="cuda") * 0.1
        hi = torch.ones(N, dtype=torch.uint8, device="cuda")
        qkv_ref, cs_ref = _ref_causal_conv1d_varlen(qkv, cw, cb, cu, cs.clone(), sids, hi, silu=True, update_conv_state=True, skip_zero_slot=True)
        qr, kr, vr = qkv_ref.view(T, 3, H, D).unbind(dim=1)
        out_got, sf_got = kda_prefill(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            mixed_qkv=qkv, conv_weights=cw, conv_bias=cb, conv_state=cs, has_initial_conv_state=hi,
            initial_state=s0, final_state=sf, cu_seqlens=cu, state_ids=sids,
            mode=mode, cp_seg_chunks=2 if mode in (3, 4) else 0,
        )
        assert (cs - cs_ref).abs().max().item() == 0.0
    else:
        qr = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
        kr = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
        vr = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
        out_got, sf_got = kda_prefill(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            q=qr, k=kr, v=vr,
            initial_state=s0, final_state=sf, cu_seqlens=cu, state_ids=sids,
            mode=mode, cp_seg_chunks=2 if mode in (3, 4) else 0,
        )

    out_ref, sf_ref, _ = _ref_kda_recurrent(qr, kr, vr, a, b, A_log, dt_bias, cu, s0, sids, D**-0.5)
    o_cos = F.cosine_similarity(out_got.float().flatten(), out_ref.float().flatten(), dim=0).item()
    f_cos = F.cosine_similarity(sf_got[1 : N + 1].flatten(), sf_ref[1 : N + 1].flatten(), dim=0).item()
    assert o_cos >= 0.9998, f"o_cos={o_cos}"
    assert f_cos >= 0.9999, f"f_cos={f_cos}"
    assert (out_got.float() - out_ref.float()).abs().max().item() <= 2e-3


@pytest.mark.parametrize("mode", [1, 2, 3, 4])
@pytest.mark.parametrize("use_reusable_plan", [False, True])
def test_kda_prefill_sparse_track_and_reusable_plan(mode, use_reusable_plan):
    torch.manual_seed(177 + mode)
    lens = [512, 192, 65]  # chunks: 8, 3, 2 -> total 13 chunks
    T, N, H, D = sum(lens), len(lens), 12, 128
    cu_cpu = torch.tensor([0, 512, 704, 769], dtype=torch.int64)
    cu = cu_cpu.to("cuda")
    sids_cpu = torch.tensor([1, 2, 3], dtype=torch.int32)
    sids = sids_cpu.to("cuda")
    slots = 24
    total_chunks = sum((l + 63) // 64 for l in lens)
    # Track chunks across f_seg interior, f_seg tail, r_seg interior, r_seg tail, and final chunk
    tmap = torch.full((total_chunks,), -1, dtype=torch.int32, device="cuda")
    tracked_pairs = [(0, 10), (1, 11), (3, 12), (4, 13), (5, 14), (7, 15), (9, 16), (11, 17)]
    for ck, dst in tracked_pairs:
        tmap[ck] = dst

    q = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.2
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    s0 = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    sf = s0.clone()

    cp_seg_chunks = 2 if mode in (3, 4) else 0
    if use_reusable_plan:
        ws_bytes = kda_prefill_workspace_bytes(T, N, H, mode=mode, cp_seg_chunks=cp_seg_chunks)
        assert ws_bytes > 0
        plan_summary, ws = kda_prefill_build_plan(
            cu_seqlens_cpu=cu_cpu, total_tokens=T, heads=H,
            state_ids_cpu=sids_cpu, mode=mode, cp_seg_chunks=cp_seg_chunks,
        )
        out_got, sf_got = kda_prefill(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v,
            initial_state=s0, final_state=sf, cu_seqlens=cu, state_ids=sids,
            workspace=ws, plan_summary=plan_summary, track_chunk_to_slot=tmap,
            mode=mode, cp_seg_chunks=cp_seg_chunks,
        )
    else:
        out_got, sf_got = kda_prefill(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v,
            initial_state=s0, final_state=sf, cu_seqlens=cu, state_ids=sids,
            cu_seqlens_cpu=cu_cpu, state_ids_cpu=sids_cpu, track_chunk_to_slot=tmap,
            mode=mode, cp_seg_chunks=cp_seg_chunks,
        )

    out_ref, sf_ref, _ = _ref_kda_recurrent(
        q, k, v, a, b, A_log, dt_bias, cu, s0, sids, D**-0.5,
        track_chunk_to_slot=tmap,
    )
    assert F.cosine_similarity(out_got.float().flatten(), out_ref.float().flatten(), dim=0).item() >= 0.9998
    assert F.cosine_similarity(sf_got[1:4].flatten(), sf_ref[1:4].flatten(), dim=0).item() >= 0.9999
    for _, dst in tracked_pairs:
        cos_t = F.cosine_similarity(sf_got[dst].flatten(), sf_ref[dst].flatten(), dim=0).item()
        assert cos_t >= 0.9999, f"tracked slot {dst} cos={cos_t}"


@pytest.mark.parametrize("num_cus", [0, 64, 72])
@pytest.mark.parametrize("safe_gate", [True, False])
@pytest.mark.parametrize("cu_dtype", [torch.int64, torch.int32])
def test_kda_prefill_cu_configs_padding_and_track(num_cus, safe_gate, cu_dtype):
    torch.manual_seed(77)
    lens = [520, 65, 16, 1]
    T, N, H, D = sum(lens), len(lens), 12, 128
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()), dtype=cu_dtype, device="cuda")
    sids = torch.tensor([1, 0, -1, 2], dtype=torch.int32, device="cuda")
    slots = 5
    q = torch.randn(1, T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k = torch.randn(1, T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v = torch.randn(1, T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a = torch.randn(1, T, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(1, T, H, dtype=torch.bfloat16, device="cuda") * 0.2
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    s0 = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    sf = s0.clone()
    trk = torch.zeros(N, H, D, D, dtype=torch.float32, device="cuda")

    out_got, sf_got = kda_prefill(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=s0, final_state=sf, track_state=trk,
        cu_seqlens=cu, state_ids=sids, safe_gate=safe_gate,
        num_cus=num_cus, mode=0,
    )
    out_ref, sf_ref, trk_ref = _ref_kda_recurrent(
        q[0], k[0], v[0], a[0], b[0], A_log, dt_bias, cu, s0, sids, D**-0.5,
        safe_gate=safe_gate, track_chunk0=True,
    )
    assert out_got.shape == (1, T, H, D)
    assert out_got[0, 520 : 520 + 65 + 16].abs().max().item() == 0.0
    o_cos = F.cosine_similarity(out_got[0].float().flatten(), out_ref.float().flatten(), dim=0).item()
    assert o_cos >= 0.9998
    assert F.cosine_similarity(sf_got[[1, 2]].flatten(), sf_ref[[1, 2]].flatten(), dim=0).item() >= 0.9999
    assert F.cosine_similarity(trk[[0, 3]].flatten(), trk_ref[[0, 3]].flatten(), dim=0).item() >= 0.9999


@pytest.mark.parametrize("B,S,H", [(1, 1, 12), (7, 1, 20), (16, 1, 24), (4, 6, 24), (3, 4, 12), (2, 12, 48)])
@pytest.mark.parametrize("fused_conv", [False, True])
@pytest.mark.parametrize("bv,num_cus", [(0, 64), (0, 72), (64, 0), (128, 0)])
def test_kda_decode_verify(B, S, H, fused_conv, bv, num_cus):
    torch.manual_seed(200 + B + S + H)
    D = 128
    slots = B + 4
    cids = torch.tensor([(i + 1) if i % 4 != 3 else (0 if i % 8 == 3 else -1) for i in range(B)], dtype=torch.int32, device="cuda")
    a = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.2
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    st = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    st_ref_in = st.clone()

    cu = torch.arange(0, (B + 1) * S, S, dtype=torch.int64, device="cuda")
    if fused_conv:
        C = 3 * H * D
        qkv = torch.randn(B, S, C, dtype=torch.bfloat16, device="cuda") * 0.15
        cw = torch.randn(C, 4, dtype=torch.float32, device="cuda") * 0.2
        cb = torch.randn(C, dtype=torch.float32, device="cuda") * 0.05
        cs = torch.randn(slots, 3, C, dtype=torch.bfloat16, device="cuda") * 0.1
        hi = torch.ones(B, dtype=torch.uint8, device="cuda")
        qkv_ref, cs_ref = _ref_causal_conv1d_varlen(qkv.view(B * S, C), cw, cb, cu, cs.clone(), cids, hi, silu=True, update_conv_state=True, skip_zero_slot=True)
        qr, kr, vr = qkv_ref.view(B * S, 3, H, D).unbind(dim=1)
        out_got = kda_decode_verify(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=st, cache_indices=cids,
            mixed_qkv=qkv, conv_weights=cw, conv_bias=cb, conv_state=cs,
            is_decode=(S == 1), bv=bv, num_cus=num_cus,
        )
        assert (cs - cs_ref).abs().max().item() == 0.0
    else:
        qr = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
        kr = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
        vr = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
        out_got = kda_decode_verify(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=st, cache_indices=cids,
            q=qr, k=kr, v=vr, is_decode=(S == 1), bv=bv, num_cus=num_cus,
        )
        qr, kr, vr = qr.view(B * S, H, D), kr.view(B * S, H, D), vr.view(B * S, H, D)

    out_ref, st_ref, _ = _ref_kda_recurrent(qr, kr, vr, a.view(B * S, H, D), b.view(B * S, H), A_log, dt_bias, cu, st_ref_in, cids, D**-0.5)
    assert out_got.shape == (B, S, H, D)
    assert (out_got.view(B * S, H, D).float() - out_ref.float()).abs().max().item() <= 2e-3
    if S == 1:
        assert (st - st_ref).abs().max().item() <= 2e-3
    else:
        assert (st - st_ref_in).abs().max().item() == 0.0


def test_kda_decode_convenience_and_track():
    torch.manual_seed(303)
    B, H, D = 8, 24, 128
    slots = 2 * B + 4
    cids = torch.arange(1, B + 1, dtype=torch.int32, device="cuda")
    track_dst = torch.tensor([B + 1 + i if i % 2 == 0 else -1 for i in range(B)], dtype=torch.int32, device="cuda")
    a = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(B, H, dtype=torch.bfloat16, device="cuda") * 0.2
    q = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    st = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    st_ref_in = st.clone()
    out = kda_decode(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=st, cache_indices=cids,
        q=q, k=k, v=v, track_dst_slots=track_dst,
    )
    cu = torch.arange(0, B + 1, dtype=torch.int64, device="cuda")
    out_ref, st_ref, _ = _ref_kda_recurrent(q, k, v, a, b, A_log, dt_bias, cu, st_ref_in, cids, D**-0.5)
    assert (out.float() - out_ref.float()).abs().max().item() <= 1.5e-3
    assert (st[1 : B + 1] - st_ref[1 : B + 1]).abs().max().item() <= 1.5e-3
    for i in range(B):
        dst = int(track_dst[i].item())
        if dst > 0:
            assert (st[dst] - st[int(cids[i].item())]).abs().max().item() == 0.0


@pytest.mark.parametrize("H", [1, 12, 20, 24, 48, 96])
@pytest.mark.parametrize("T", [16, 512])
@pytest.mark.parametrize("quant_int8", [False, True])
@pytest.mark.parametrize("per_head_w", [False, True])
@pytest.mark.parametrize("use_silu", [False, True])
def test_kda_rms_norm_gated(H, T, quant_int8, per_head_w, use_silu):
    torch.manual_seed(500 + H + T)
    x = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.randn((H, 128) if per_head_w else (128,), dtype=torch.bfloat16, device="cuda")

    xf, gf, wf = x.float(), g.float(), w.float()
    wf = wf.view(1, H, 128) if per_head_w else wf.view(1, 1, 128)
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    gv = F.silu(gf) if use_silu else torch.sigmoid(gf)
    y_ref = (xf * inv * wf * gv).to(torch.bfloat16)

    if quant_int8:
        q_got, s_got = kda_rms_norm_gated(x, g, w, quant_int8=True, use_silu=use_silu)
        yf = y_ref.float()
        mx = yf.abs().amax(dim=(1, 2)).clamp(min=1e-6)
        q_ref = torch.round(yf * (127.0 / mx)[:, None, None]).to(torch.int8)
        s_ref = mx / 127.0
        assert (q_got.int() - q_ref.int()).abs().max().item() <= 1
        assert (s_got - s_ref).abs().max().item() <= 2e-2
    else:
        y_got = kda_rms_norm_gated(x, g, w, quant_int8=False, use_silu=use_silu)
        assert (y_got.float() - y_ref.float()).abs().max().item() <= 3.5e-2


@pytest.mark.parametrize("H", [12, 24, 48])
@pytest.mark.parametrize("T", [16, 256])
@pytest.mark.parametrize("scale_k_major", [False, True])
def test_kda_rms_norm_gated_mxfp8(H, T, scale_k_major):
    torch.manual_seed(555 + H + T)
    x = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(128, dtype=torch.bfloat16, device="cuda")

    fp8_got, scale_got = kda_rms_norm_gated_mxfp8(x, g, w, use_silu=False, scale_k_major=scale_k_major)
    assert fp8_got.shape == (T, H, 128)
    expected_s_shape = (H, T, 4) if scale_k_major else (T, H * 4)
    assert scale_got.shape == expected_s_shape

    xf, gf, wf = x.float(), g.float(), w.float().view(1, 1, 128)
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = (xf * inv * wf * torch.sigmoid(gf)).to(torch.bfloat16).float()

    # Dequantize OCP MXFP8 (E4M3FN * 2^(e8m0 - 127)) and verify cosine similarity
    sc_u8 = scale_got.permute(1, 0, 2).contiguous() if scale_k_major else scale_got.view(T, H, 4)
    sc_f32 = torch.pow(2.0, sc_u8.to(torch.int32).float() - 127.0)  # [T, H, 4]
    y_deq = fp8_got.to(torch.float32).view(T, H, 4, 32) * sc_f32.unsqueeze(-1)
    y_deq = y_deq.view(T, H, 128)
    cos = F.cosine_similarity(y_deq.flatten(), y_ref.flatten(), dim=0).item()
    assert cos >= 0.997, f"mxfp8 dequant cos={cos}"


def test_kda_prefill_zero_len_and_workspace_reuse():
    torch.manual_seed(601)
    lens = [65, 0, 17, 0]
    T, N, H, D = sum(lens), len(lens), 12, 128
    cu = torch.tensor([0, 65, 65, 82, 82], dtype=torch.int32, device="cuda")
    sids = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.2
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    s0 = torch.randn(6, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    sf = s0.clone()
    ws = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    out_got, sf_got = kda_prefill(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=s0, final_state=sf, cu_seqlens=cu, state_ids=sids,
        workspace=ws, mode=0,
    )
    out_ref, sf_ref, _ = _ref_kda_recurrent(q, k, v, a, b, A_log, dt_bias, cu, s0, sids, D**-0.5)
    assert F.cosine_similarity(out_got.float().flatten(), out_ref.float().flatten(), dim=0).item() >= 0.9998
    assert F.cosine_similarity(sf_got[[1, 3]].flatten(), sf_ref[[1, 3]].flatten(), dim=0).item() >= 0.9999
    assert (sf_got[2] - s0[2]).abs().max().item() == 0.0
    assert (sf_got[4] - s0[4]).abs().max().item() == 0.0


@pytest.mark.parametrize("banks", [0, 2])
@pytest.mark.parametrize("compact_scratch", [False, True])
@pytest.mark.parametrize("use_wy_mmac", [True, False])
def test_kda_decode_verify_replay_and_scratch(banks, compact_scratch, use_wy_mmac):
    torch.manual_seed(707 + banks)
    B, S, H, D, W = 4, 6, 12, 128, 6
    slots = B + 4
    C = 3 * H * D
    cids = torch.tensor([1, 2, 3, 0], dtype=torch.int32, device="cuda")
    sids_sc = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    qkv = torch.randn(B, S, C, dtype=torch.bfloat16, device="cuda") * 0.15
    cw = torch.randn(C, 4, dtype=torch.float32, device="cuda") * 0.2
    cb = torch.randn(C, dtype=torch.float32, device="cuda") * 0.05
    cs = torch.randn(slots, 3, C, dtype=torch.bfloat16, device="cuda") * 0.1
    sc = (
        torch.zeros(B, S + 2, C, dtype=torch.bfloat16, device="cuda")
        if compact_scratch
        else torch.zeros(B, S, 3, C, dtype=torch.bfloat16, device="cuda")
    )
    a = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.2
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    st = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    cursor = torch.tensor([0, 0, 0, 0], dtype=torch.int32, device="cuda")
    upd = torch.zeros(slots, H, W, D, dtype=torch.float32, device="cuda")
    if banks > 0:
        rk = torch.zeros(banks, slots, H, W, D, dtype=torch.bfloat16, device="cuda")
        dec = torch.zeros(banks, slots, H, W, D, dtype=torch.float32, device="cuda")
        inv = torch.zeros(banks, slots, H, W, dtype=torch.float32, device="cuda")
    else:
        rk = torch.zeros(slots, H, 2, W, D, dtype=torch.bfloat16, device="cuda")
        dec = torch.zeros(slots, H, 2, W, D, dtype=torch.float32, device="cuda")
        inv = torch.zeros(slots, H, 2, W, dtype=torch.float32, device="cuda")

    st_before = st.clone()
    out = kda_decode_verify(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=st, cache_indices=cids,
        mixed_qkv=qkv, conv_weights=cw, conv_bias=cb, conv_state=cs,
        conv_scratch=sc, scratch_ids=sids_sc,
        cursor=cursor, update=upd, rawk=rk, decay=dec, inv_norm=inv,
        banks=banks, layer=0, window=W, update_conv_state=False,
        compact_conv_scratch=compact_scratch, use_wy_mmac=use_wy_mmac,
    )
    assert out.shape == (B, S, H, D)
    assert torch.isfinite(out).all()
    assert out[3].abs().max().item() == 0.0  # slot 0 skipped
    assert (st[1:4] - st_before[1:4]).abs().max().item() == 0.0
    assert upd[1:4].abs().max().item() > 0.0
    assert sc[0:3].abs().max().item() > 0.0
    if compact_scratch:
        # Verify compact [B, S+2, C] matches [cs[:, 1:3], qkv]
        assert (sc[0, 0] - cs[1, 1]).abs().max().item() == 0.0
        assert (sc[0, 1] - cs[1, 2]).abs().max().item() == 0.0
        assert (sc[0, 2:] - qkv[0]).abs().max().item() == 0.0


@pytest.mark.skipif(not _is_gfx938(), reason="WY-MMAC lazy multi-step commit targets gfx938")
def test_kda_decode_verify_wy_mmac_lazy_commit_vs_scalar():
    torch.manual_seed(808)
    B, S, H, D, W, banks = 4, 6, 12, 128, 12, 2
    slots = B + 2
    cids = torch.arange(1, B + 1, dtype=torch.int32, device="cuda")
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    st_wy = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    st_sc = st_wy.clone()

    upd_wy = torch.zeros(slots, H, W, D, dtype=torch.float32, device="cuda")
    rk_wy = torch.zeros(banks, slots, H, W, D, dtype=torch.bfloat16, device="cuda")
    dec_wy = torch.zeros(banks, slots, H, W, D, dtype=torch.float32, device="cuda")
    inv_wy = torch.zeros(banks, slots, H, W, dtype=torch.float32, device="cuda")

    upd_sc, rk_sc, dec_sc, inv_sc = upd_wy.clone(), rk_wy.clone(), dec_wy.clone(), inv_wy.clone()

    # Step 1 (count=0): both defer 4 accepted tokens into bank 1
    q1 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k1 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v1 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a1 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b1 = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.2
    cur1 = torch.zeros(B, dtype=torch.int32, device="cuda")

    o1_wy = kda_decode_verify(
        a=a1, b=b1, A_log=A_log, dt_bias=dt_bias, state=st_wy, cache_indices=cids,
        q=q1, k=k1, v=v1, cursor=cur1, update=upd_wy, rawk=rk_wy, decay=dec_wy, inv_norm=inv_wy,
        banks=banks, layer=0, window=W, flush_threshold=7, use_wy_mmac=True,
    )
    o1_sc = kda_decode_verify(
        a=a1, b=b1, A_log=A_log, dt_bias=dt_bias, state=st_sc, cache_indices=cids,
        q=q1, k=k1, v=v1, cursor=cur1, update=upd_sc, rawk=rk_sc, decay=dec_sc, inv_norm=inv_sc,
        banks=banks, layer=0, window=W, flush_threshold=1, use_wy_mmac=False,
    )
    assert (o1_wy.float() - o1_sc.float()).abs().max().item() <= 1.5e-3

    # Step 2 (count=4 accepted from bank 1): WY with flush_threshold=7 appends in-place (no state writeback!),
    # while scalar with flush_threshold=1 commits count=4 into st_sc immediately. Outputs must match!
    q2 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k2 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v2 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a2 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b2 = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.2
    cur2 = torch.full((B,), 4 * banks + 1, dtype=torch.int32, device="cuda")
    st_wy_before_step2 = st_wy.clone()

    o2_wy = kda_decode_verify(
        a=a2, b=b2, A_log=A_log, dt_bias=dt_bias, state=st_wy, cache_indices=cids,
        q=q2, k=k2, v=v2, cursor=cur2, update=upd_wy, rawk=rk_wy, decay=dec_wy, inv_norm=inv_wy,
        banks=banks, layer=0, window=W, flush_threshold=7, use_wy_mmac=True,
    )
    o2_sc = kda_decode_verify(
        a=a2, b=b2, A_log=A_log, dt_bias=dt_bias, state=st_sc, cache_indices=cids,
        q=q2, k=k2, v=v2, cursor=cur2, update=upd_sc, rawk=rk_sc, decay=dec_sc, inv_norm=inv_sc,
        banks=banks, layer=0, window=W, flush_threshold=1, use_wy_mmac=False,
    )
    # Lazy commit kept st_wy untouched in step 2 while producing identical output!
    assert (st_wy - st_wy_before_step2).abs().max().item() == 0.0
    assert (o2_wy.float() - o2_sc.float()).abs().max().item() <= 2e-3

    # Step 3: 3 more tokens accepted -> WY now has count=7 >= 7 in bank 1 (triggers flush!),
    # scalar has count=3 in bank 0 (flushes 3). Both outputs AND committed states must match!
    q3 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k3 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v3 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a3 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b3 = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.2
    cur3_wy = torch.full((B,), 7 * banks + 1, dtype=torch.int32, device="cuda")
    cur3_sc = torch.full((B,), 3 * banks + 0, dtype=torch.int32, device="cuda")

    o3_wy = kda_decode_verify(
        a=a3, b=b3, A_log=A_log, dt_bias=dt_bias, state=st_wy, cache_indices=cids,
        q=q3, k=k3, v=v3, cursor=cur3_wy, update=upd_wy, rawk=rk_wy, decay=dec_wy, inv_norm=inv_wy,
        banks=banks, layer=0, window=W, flush_threshold=7, use_wy_mmac=True,
    )
    o3_sc = kda_decode_verify(
        a=a3, b=b3, A_log=A_log, dt_bias=dt_bias, state=st_sc, cache_indices=cids,
        q=q3, k=k3, v=v3, cursor=cur3_sc, update=upd_sc, rawk=rk_sc, decay=dec_sc, inv_norm=inv_sc,
        banks=banks, layer=0, window=W, flush_threshold=1, use_wy_mmac=False,
    )
    assert (o3_wy.float() - o3_sc.float()).abs().max().item() <= 2e-3
    assert (st_wy[1 : B + 1] - st_sc[1 : B + 1]).abs().max().item() <= 2e-3


def test_kda_edge_cases_and_validation():
    torch.manual_seed(909)
    H, D = 12, 128

    # 1. Empty batch / zero tokens must return cleanly without launching kernels
    empty_a = torch.empty(0, H, D, dtype=torch.bfloat16, device="cuda")
    empty_b = torch.empty(0, H, dtype=torch.bfloat16, device="cuda")
    A_log = torch.zeros(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, D, dtype=torch.float32, device="cuda")
    cu0 = torch.tensor([0, 0], dtype=torch.int64, device="cuda")
    o0, sf0 = kda_prefill(
        a=empty_a, b=empty_b, A_log=A_log, dt_bias=dt_bias,
        q=empty_a, k=empty_a, v=empty_a, cu_seqlens=cu0, output_final_state=True,
    )
    assert o0.shape == (0, H, D) and sf0.shape == (1, H, D, D)

    st_empty = torch.zeros(2, H, D, D, dtype=torch.float32, device="cuda")
    cid_empty = torch.empty(0, dtype=torch.int32, device="cuda")
    od0 = kda_decode_verify(
        a=empty_a, b=empty_b, A_log=A_log, dt_bias=dt_bias,
        state=st_empty, cache_indices=cid_empty, q=empty_a, k=empty_a, v=empty_a,
        batch_size=0, steps=1, is_decode=True,
    )
    assert od0.shape == (0, H, D)

    # 2. output_final_state=True with state_ids and no initial_state raises ValueError
    a1 = torch.randn(4, H, D, dtype=torch.bfloat16, device="cuda") * 0.1
    b1 = torch.randn(4, H, dtype=torch.bfloat16, device="cuda") * 0.1
    cu1 = torch.tensor([0, 4], dtype=torch.int64, device="cuda")
    sids1 = torch.tensor([2], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        kda_prefill(
            a=a1, b=b1, A_log=A_log, dt_bias=dt_bias, q=a1, k=a1, v=a1,
            cu_seqlens=cu1, state_ids=sids1, output_final_state=True,
        )

    # 3. Mismatched initial_state vs final_state slot count raises RuntimeError
    s_small = torch.zeros(3, H, D, D, dtype=torch.float32, device="cuda")
    s_large = torch.zeros(5, H, D, D, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError):
        kda_prefill(
            a=a1, b=b1, A_log=A_log, dt_bias=dt_bias, q=a1, k=a1, v=a1,
            initial_state=s_small, final_state=s_large, cu_seqlens=cu1, state_ids=sids1,
        )

    # 4. plan_summary geometry mismatch raises RuntimeError
    cu_cpu = torch.tensor([0, 4], dtype=torch.int64)
    ps, ws = kda_prefill_build_plan(cu_cpu, total_tokens=4, heads=H, mode=1)
    a_wrong = torch.randn(8, H, D, dtype=torch.bfloat16, device="cuda") * 0.1
    b_wrong = torch.randn(8, H, dtype=torch.bfloat16, device="cuda") * 0.1
    with pytest.raises(RuntimeError):
        kda_prefill(
            a=a_wrong, b=b_wrong, A_log=A_log, dt_bias=dt_bias,
            q=a_wrong, k=a_wrong, v=a_wrong,
            cu_seqlens=torch.tensor([0, 8], dtype=torch.int64, device="cuda"),
            workspace=ws, plan_summary=ps, mode=1,
        )

    # 5. heads=0 in rms_norm_gated raises RuntimeError (no divide-by-zero)
    x0 = torch.empty(4, 0, D, dtype=torch.bfloat16, device="cuda")
    w0 = torch.ones(D, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError):
        kda_rms_norm_gated(x0, x0, w0)

    # 6. mxfp8 out_scale layout mismatch raises RuntimeError
    x_ok = torch.randn(4, H, D, dtype=torch.bfloat16, device="cuda")
    bad_scale = torch.empty(4, H * 4, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError):
        kda_rms_norm_gated_mxfp8(x_ok, x_ok, w0, out_scale=bad_scale, scale_k_major=True)


@pytest.mark.parametrize("num_cus", [64, 72])
@pytest.mark.parametrize("lens", [[1024, 200, 150], [512, 180, 130, 90]])
def test_kda_prefill_auto_varlen_cu_folding_and_gpu_plan(num_cus, lens):
    torch.manual_seed(911 + num_cus + len(lens))
    T, N, H, D = sum(lens), len(lens), 12, 128
    cu_vals = [0]
    for ln in lens:
        cu_vals.append(cu_vals[-1] + ln)
    cu_cpu = torch.tensor(cu_vals, dtype=torch.int64)
    cu = cu_cpu.to("cuda")
    sids_cpu = torch.arange(1, N + 1, dtype=torch.int32)
    sids = sids_cpu.to("cuda")

    q = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.25
    b = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.25
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2 - 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    s0 = torch.randn(N + 2, H, D, D, dtype=torch.float32, device="cuda") * 0.05

    out_ref, sf_ref, _ = _ref_kda_recurrent(q, k, v, a, b, A_log, dt_bias, cu, s0, sids, D**-0.5)

    # 1. Host-planned AUTO (mode=0)
    ps, ws = kda_prefill_build_plan(cu_cpu, state_ids_cpu=sids_cpu, total_tokens=T, heads=H, mode=0, num_cus=num_cus)
    sf_host = s0.clone()
    out_host, sf_host = kda_prefill(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=s0, final_state=sf_host, cu_seqlens=cu, state_ids=sids,
        mode=0, num_cus=num_cus, workspace=ws, plan_summary=ps,
    )
    # 2. Device-only GPU-planned AUTO (mode=0, no plan_summary)
    sf_gpu = s0.clone()
    out_gpu, sf_gpu = kda_prefill(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=s0, final_state=sf_gpu, cu_seqlens=cu, state_ids=sids,
        mode=0, num_cus=num_cus,
    )

    for tag, o_got, s_got in [("host_plan", out_host, sf_host), ("gpu_plan", out_gpu, sf_gpu)]:
        o_cos = F.cosine_similarity(o_got.float().flatten(), out_ref.float().flatten(), dim=0).item()
        f_cos = F.cosine_similarity(s_got[1 : N + 1].flatten(), sf_ref[1 : N + 1].flatten(), dim=0).item()
        assert o_cos >= 0.9998, f"{tag} o_cos={o_cos}"
        assert f_cos >= 0.9999, f"{tag} f_cos={f_cos}"
        assert (o_got.float() - out_ref.float()).abs().max().item() <= 2e-3


def test_kda_prefill_coarse_cp_and_odd_segments():
    # Part A: Odd segment chunk count (cp_seg_chunks=3) + partial last chunk vs FP32 reference
    torch.manual_seed(917)
    H, D = 12, 128
    T_odd = 600  # 10 chunks (9 full + 24-token tail)
    cu_odd = torch.tensor([0, T_odd], dtype=torch.int64, device="cuda")
    sids_odd = torch.tensor([1], dtype=torch.int32, device="cuda")
    q = torch.randn(T_odd, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k = torch.randn(T_odd, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v = torch.randn(T_odd, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a = torch.randn(T_odd, H, D, dtype=torch.bfloat16, device="cuda") * 0.25
    b = torch.randn(T_odd, H, dtype=torch.bfloat16, device="cuda") * 0.25
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2 - 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    s0 = torch.randn(2, H, D, D, dtype=torch.float32, device="cuda") * 0.05

    out_ref, sf_ref, _ = _ref_kda_recurrent(q, k, v, a, b, A_log, dt_bias, cu_odd, s0, sids_odd, D**-0.5)
    sf_got = s0.clone()
    out_got, sf_got = kda_prefill(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=s0, final_state=sf_got, cu_seqlens=cu_odd, state_ids=sids_odd,
        mode=3, cp_seg_chunks=3,
    )
    assert F.cosine_similarity(out_got.float().flatten(), out_ref.float().flatten(), dim=0).item() >= 0.9998
    assert F.cosine_similarity(sf_got[1].flatten(), sf_ref[1].flatten(), dim=0).item() >= 0.9999

    # Part B: Long single sequence (513 chunks, partial tail L=20) exercising coarse CP (seg_c > 64 on gfx938)
    torch.manual_seed(919)
    T_long = 32788
    cu_long_cpu = torch.tensor([0, T_long], dtype=torch.int64)
    cu_long = cu_long_cpu.to("cuda")
    sids_long_cpu = torch.tensor([1], dtype=torch.int32)
    sids_long = sids_long_cpu.to("cuda")
    ql = torch.randn(T_long, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    kl = torch.randn(T_long, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    vl = torch.randn(T_long, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    al = torch.randn(T_long, H, D, dtype=torch.bfloat16, device="cuda") * 0.25
    bl = torch.randn(T_long, H, dtype=torch.bfloat16, device="cuda") * 0.25

    sf_dir = s0.clone()
    out_dir, sf_dir = kda_prefill(
        a=al, b=bl, A_log=A_log, dt_bias=dt_bias, q=ql, k=kl, v=vl,
        initial_state=s0, final_state=sf_dir, cu_seqlens=cu_long, state_ids=sids_long,
        mode=1,
    )
    ps, ws = kda_prefill_build_plan(cu_long_cpu, state_ids_cpu=sids_long_cpu, total_tokens=T_long, heads=H, mode=0)
    if _is_gfx938():
        assert int(ps[1].item()) == 1, "expected CP on long single-seq gfx938"
        assert int(ps[7].item()) > 64, f"expected coarse seg_c > 64, got {int(ps[7].item())}"

    sf_cp_h = s0.clone()
    out_cp_h, sf_cp_h = kda_prefill(
        a=al, b=bl, A_log=A_log, dt_bias=dt_bias, q=ql, k=kl, v=vl,
        initial_state=s0, final_state=sf_cp_h, cu_seqlens=cu_long, state_ids=sids_long,
        mode=0, workspace=ws, plan_summary=ps,
    )
    sf_cp_g = s0.clone()
    out_cp_g, sf_cp_g = kda_prefill(
        a=al, b=bl, A_log=A_log, dt_bias=dt_bias, q=ql, k=kl, v=vl,
        initial_state=s0, final_state=sf_cp_g, cu_seqlens=cu_long, state_ids=sids_long,
        mode=0,
    )
    for tag, o_cp, s_cp in [("cp_host", out_cp_h, sf_cp_h), ("cp_gpu", out_cp_g, sf_cp_g)]:
        assert F.cosine_similarity(o_cp.float().flatten(), out_dir.float().flatten(), dim=0).item() >= 0.9999
        assert F.cosine_similarity(s_cp[1].flatten(), sf_dir[1].flatten(), dim=0).item() >= 0.9999
        assert (o_cp.float() - out_dir.float()).abs().max().item() <= 2e-3, f"{tag} output diff too large"


def test_kda_decode_verify_default_single_pass():
    torch.manual_seed(923)
    B, S, H, D = 4, 6, 12, 128
    banks, W = 2, 12
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.2
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2 - 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    st0 = torch.randn(B + 2, H, D, D, dtype=torch.float32, device="cuda") * 0.05
    cids = torch.arange(1, B + 1, dtype=torch.int32, device="cuda")
    cur = torch.zeros(B, dtype=torch.int32, device="cuda")

    slots = B + 2
    def _mk_replay():
        return (
            torch.zeros(slots, H, W, D, dtype=torch.float32, device="cuda"),
            torch.zeros(banks, slots, H, W, D, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(banks, slots, H, W, D, dtype=torch.float32, device="cuda"),
            torch.zeros(banks, slots, H, W, dtype=torch.float32, device="cuda"),
        )

    st_def, st_sc, st_wy = st0.clone(), st0.clone(), st0.clone()
    r_def, r_sc, r_wy = _mk_replay(), _mk_replay(), _mk_replay()

    o_def = kda_decode_verify(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=st_def, cache_indices=cids,
        q=q, k=k, v=v, cursor=cur, update=r_def[0], rawk=r_def[1], decay=r_def[2], inv_norm=r_def[3],
        banks=banks, layer=0, window=W,
    )
    o_sc = kda_decode_verify(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=st_sc, cache_indices=cids,
        q=q, k=k, v=v, cursor=cur, update=r_sc[0], rawk=r_sc[1], decay=r_sc[2], inv_norm=r_sc[3],
        banks=banks, layer=0, window=W, use_wy_mmac=False,
    )
    o_wy = kda_decode_verify(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=st_wy, cache_indices=cids,
        q=q, k=k, v=v, cursor=cur, update=r_wy[0], rawk=r_wy[1], decay=r_wy[2], inv_norm=r_wy[3],
        banks=banks, layer=0, window=W, use_wy_mmac=True,
    )
    # Default must match explicit single-pass bit-for-bit and WY-MMAC within BF16 tolerance
    assert (o_def - o_sc).abs().max().item() == 0.0
    assert (o_def.float() - o_wy.float()).abs().max().item() <= 2e-3


@pytest.mark.parametrize("T", [512, 4096])
@pytest.mark.parametrize("quant_int8", [False, True])
def test_kda_rms_norm_gated_h24_dispatch_thresholds(T, quant_int8):
    torch.manual_seed(929 + T + int(quant_int8))
    H = 24
    x = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(128, dtype=torch.bfloat16, device="cuda")

    xf, gf, wf = x.float(), g.float(), w.float().view(1, 1, 128)
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = (xf * inv * wf * torch.sigmoid(gf)).to(torch.bfloat16)

    if quant_int8:
        q_got, s_got = kda_rms_norm_gated(x, g, w, quant_int8=True, use_silu=False)
        yf = y_ref.float()
        mx = yf.abs().amax(dim=(1, 2)).clamp(min=1e-6)
        q_ref = torch.round(yf * (127.0 / mx)[:, None, None]).to(torch.int8)
        s_ref = mx / 127.0
        assert (q_got.int() - q_ref.int()).abs().max().item() <= 1
        assert (s_got - s_ref).abs().max().item() <= 2e-2
    else:
        y_got = kda_rms_norm_gated(x, g, w, quant_int8=False, use_silu=False)
        assert (y_got.float() - y_ref.float()).abs().max().item() <= 3e-2


def test_kda_decode_verify_s8_full_window_and_track_slots():
    # Part A: S=8 speculative verify with full window=8 replay (count=8 -> exercises kMaxWindow=8)
    torch.manual_seed(937)
    B, S, H, D = 4, 8, 12, 128
    banks, W = 2, 8
    slots = B + 2
    cids = torch.arange(1, B + 1, dtype=torch.int32, device="cuda")
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2 - 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    st0 = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05

    q1 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k1 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v1 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a1 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b1 = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.2

    q2 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k2 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v2 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a2 = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b2 = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.2

    st = st0.clone()
    upd = torch.zeros(slots, H, W, D, dtype=torch.float32, device="cuda")
    rawk = torch.zeros(banks, slots, H, W, D, dtype=torch.bfloat16, device="cuda")
    dec = torch.zeros(banks, slots, H, W, D, dtype=torch.float32, device="cuda")
    invn = torch.zeros(banks, slots, H, W, dtype=torch.float32, device="cuda")

    cur0 = torch.zeros(B, dtype=torch.int32, device="cuda")
    o1 = kda_decode_verify(
        a=a1, b=b1, A_log=A_log, dt_bias=dt_bias, state=st, cache_indices=cids,
        q=q1, k=k1, v=v1, cursor=cur0, update=upd, rawk=rawk, decay=dec, inv_norm=invn,
        banks=banks, layer=0, window=W,
    )
    # Call 1 wrote bank dst = (0 + banks - 1) % banks = 1; set cursor so src=1 and count=8
    cur1 = torch.full((B,), 8 * banks + 1, dtype=torch.int32, device="cuda")
    o2 = kda_decode_verify(
        a=a2, b=b2, A_log=A_log, dt_bias=dt_bias, state=st, cache_indices=cids,
        q=q2, k=k2, v=v2, cursor=cur1, update=upd, rawk=rawk, decay=dec, inv_norm=invn,
        banks=banks, layer=0, window=W,
    )

    q_all = torch.cat([q1, q2], dim=1).reshape(B * 2 * S, H, D)
    k_all = torch.cat([k1, k2], dim=1).reshape(B * 2 * S, H, D)
    v_all = torch.cat([v1, v2], dim=1).reshape(B * 2 * S, H, D)
    a_all = torch.cat([a1, a2], dim=1).reshape(B * 2 * S, H, D)
    b_all = torch.cat([b1, b2], dim=1).reshape(B * 2 * S, H)
    cu_all = torch.arange(0, (B + 1) * 2 * S, 2 * S, dtype=torch.int64, device="cuda")
    out_ref, _, _ = _ref_kda_recurrent(
        q_all, k_all, v_all, a_all, b_all, A_log, dt_bias, cu_all, st0, cids, D**-0.5
    )
    out_ref = out_ref.view(B, 2 * S, H, D)
    assert F.cosine_similarity(o1.float().flatten(), out_ref[:, :S].float().flatten(), dim=0).item() >= 0.9998
    assert F.cosine_similarity(o2.float().flatten(), out_ref[:, S:].float().flatten(), dim=0).item() >= 0.9998
    assert (o2.float() - out_ref[:, S:].float()).abs().max().item() <= 2e-3

    # Part B: S=1 decode with B=16, H=24 and track_dst_slots (exercises 2-pass decode + track write)
    torch.manual_seed(941)
    Bd, Hd = 16, 24
    slots_d = 2 * Bd + 4
    cids_d = torch.arange(1, Bd + 1, dtype=torch.int32, device="cuda")
    track_d = torch.tensor([Bd + 2 + i if (i % 3 != 0) else 0 for i in range(Bd)], dtype=torch.int32, device="cuda")
    qd = torch.randn(Bd, Hd, D, dtype=torch.bfloat16, device="cuda") * 0.15
    kd = torch.randn(Bd, Hd, D, dtype=torch.bfloat16, device="cuda") * 0.15
    vd = torch.randn(Bd, Hd, D, dtype=torch.bfloat16, device="cuda") * 0.15
    ad = torch.randn(Bd, Hd, D, dtype=torch.bfloat16, device="cuda") * 0.2
    bd = torch.randn(Bd, Hd, dtype=torch.bfloat16, device="cuda") * 0.2
    Al_d = torch.randn(Hd, dtype=torch.float32, device="cuda") * 0.2 - 0.5
    dt_d = torch.randn(Hd, D, dtype=torch.float32, device="cuda") * 0.1
    st_d = torch.randn(slots_d, Hd, D, D, dtype=torch.float32, device="cuda") * 0.05
    st_d_ref_in = st_d.clone()

    od = kda_decode(
        a=ad, b=bd, A_log=Al_d, dt_bias=dt_d, state=st_d, cache_indices=cids_d,
        q=qd, k=kd, v=vd, track_dst_slots=track_d,
    )
    cu_d = torch.arange(0, Bd + 1, dtype=torch.int64, device="cuda")
    od_ref, st_d_ref, _ = _ref_kda_recurrent(
        qd, kd, vd, ad, bd, Al_d, dt_d, cu_d, st_d_ref_in, cids_d, D**-0.5
    )
    assert (od.float() - od_ref.float()).abs().max().item() <= 1.5e-3
    assert (st_d[1 : Bd + 1] - st_d_ref[1 : Bd + 1]).abs().max().item() <= 1.5e-3
    for i in range(Bd):
        dst = int(track_d[i].item())
        if dst > 0:
            assert (st_d[dst] - st_d[int(cids_d[i].item())]).abs().max().item() == 0.0


def test_kda_prefill_cp_multi_segment_scan_and_track_chunks():
    torch.manual_seed(947)
    H, D = 12, 128
    lens = [2048, 1088]  # 32 chunks (G=4 at seg_c=8) + 17 chunks (G=3 at seg_c=8)
    T = sum(lens)
    cu_cpu = torch.tensor([0, lens[0], T], dtype=torch.int64)
    cu = cu_cpu.to("cuda")
    sids_cpu = torch.tensor([1, 2], dtype=torch.int32)
    sids = sids_cpu.to("cuda")
    total_chunks = sum((l + 63) // 64 for l in lens)  # 49 chunks

    # Track interior chunks AND right-segment exit chunks (indices 7, 15, 23, 31 in seq0; 37, 42, 48 in seq1)
    tracked_chunks = [0, 7, 10, 15, 23, 31, 32, 37, 42, 48]
    num_slots = 4 + len(tracked_chunks)
    tmap = torch.full((total_chunks,), -1, dtype=torch.int32, device="cuda")
    for idx, ck in enumerate(tracked_chunks):
        tmap[ck] = 4 + idx

    q = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    k = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    v = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.15
    a = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.25
    b = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.25
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2 - 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    s0 = torch.randn(num_slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05

    out_ref, sf_ref, _ = _ref_kda_recurrent(
        q, k, v, a, b, A_log, dt_bias, cu, s0, sids, D**-0.5,
        track_chunk_to_slot=tmap,
    )
    ps, ws = kda_prefill_build_plan(
        cu_cpu, state_ids_cpu=sids_cpu, total_tokens=T, heads=H, mode=3, cp_seg_chunks=8
    )

    for tag, use_plan in [("cp_gpu", False), ("cp_host", True)]:
        sf_got = s0.clone()
        kwargs = {"workspace": ws, "plan_summary": ps} if use_plan else {}
        out_got, sf_got = kda_prefill(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v,
            initial_state=s0, final_state=sf_got, cu_seqlens=cu, state_ids=sids,
            mode=3, cp_seg_chunks=8, track_chunk_to_slot=tmap, **kwargs,
        )
        assert F.cosine_similarity(out_got.float().flatten(), out_ref.float().flatten(), dim=0).item() >= 0.9998, tag
        for slot_id in [1, 2] + [4 + idx for idx in range(len(tracked_chunks))]:
            cos = F.cosine_similarity(sf_got[slot_id].flatten(), sf_ref[slot_id].flatten(), dim=0).item()
            assert cos >= 0.9998, f"{tag} slot {slot_id} cos={cos}"


@pytest.mark.parametrize("H", [12, 24, 48])
def test_kda_epilogue_large_tokens_int8_aligned_and_unaligned(H):
    torch.manual_seed(953 + H)
    T = 1024
    x = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(128, dtype=torch.bfloat16, device="cuda")

    xf, gf, wf = x.float(), g.float(), w.float().view(1, 1, 128)
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = (xf * inv * wf * torch.sigmoid(gf)).to(torch.bfloat16).float()
    mx = y_ref.abs().amax(dim=(1, 2)).clamp(min=1e-6)
    q_ref = torch.round(y_ref * (127.0 / mx)[:, None, None]).to(torch.int8)
    s_ref = mx / 127.0

    # Contiguous 16B-aligned output (exercises U4 fast path on gfx946)
    q_aligned, s_aligned = kda_rms_norm_gated(x, g, w, quant_int8=True, use_silu=False)
    assert (q_aligned.int() - q_ref.int()).abs().max().item() <= 1
    assert (s_aligned - s_ref).abs().max().item() <= 2e-2

    # Non-16B-aligned pre-allocated int8 buffer (offset by 4 bytes -> verifies alignment guard fallback)
    raw_buf = torch.empty(T * H * 128 + 16, dtype=torch.int8, device="cuda")
    out_unaligned = raw_buf[4 : 4 + T * H * 128].view(T, H, 128)
    assert (out_unaligned.data_ptr() & 15) != 0
    s_unaligned = torch.empty(T, dtype=torch.float32, device="cuda")
    q_u, s_u = kda_rms_norm_gated(
        x, g, w, out=out_unaligned, out_scale=s_unaligned, quant_int8=True, use_silu=False
    )
    assert (q_u.int() - q_ref.int()).abs().max().item() <= 1
    assert (s_u - s_ref).abs().max().item() <= 2e-2


@pytest.mark.parametrize("scale_k_major", [False, True])
def test_kda_epilogue_large_tokens_mxfp8(scale_k_major):
    torch.manual_seed(967 + int(scale_k_major))
    T, H = 1024, 12
    x = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(T, H, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(128, dtype=torch.bfloat16, device="cuda")

    fp8_got, scale_got = kda_rms_norm_gated_mxfp8(x, g, w, use_silu=False, scale_k_major=scale_k_major)
    xf, gf, wf = x.float(), g.float(), w.float().view(1, 1, 128)
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = (xf * inv * wf * torch.sigmoid(gf)).to(torch.bfloat16).float()
    sc_u8 = scale_got.permute(1, 0, 2).contiguous() if scale_k_major else scale_got.view(T, H, 4)
    sc_f32 = torch.pow(2.0, sc_u8.to(torch.int32).float() - 127.0)
    y_deq = (fp8_got.to(torch.float32).view(T, H, 4, 32) * sc_f32.unsqueeze(-1)).view(T, H, 128)
    assert F.cosine_similarity(y_deq.flatten(), y_ref.flatten(), dim=0).item() >= 0.997


@pytest.mark.parametrize(
    "B,S,H,W,p,banks,has_bias,safe_gate",
    [
        (4, 4, 24, 6, 2, 2, False, True),
        (4, 6, 24, 6, 3, 2, False, True),
        (4, 8, 24, 8, 4, 2, False, True),
        (4, 6, 24, 6, 0, 2, True, False),
        (4, 6, 24, 6, 3, 0, False, True),
        (4, 6, 96, 6, 3, 2, False, True),
        (4, 8, 96, 8, 8, 2, False, True),
    ],
)
def test_kda_decode_verify_wy946_vs_split_v_and_ref(B, S, H, W, p, banks, has_bias, safe_gate):
    """Verify gfx946 WY-MMAC V6.2 fused Conv1D+Replay+Verify (BV=128) against forced_bv=64 1-Pass fallback."""
    torch.manual_seed(971 + B + S * 7 + H + p * 13 + banks + int(has_bias) * 3 + int(safe_gate) * 5)
    D = 128
    C = 3 * H * D
    slots = B + 2
    cids = torch.arange(1, B + 1, dtype=torch.int32, device="cuda")
    sids = torch.arange(1, B + 1, dtype=torch.int32, device="cuda")
    qkv = torch.randn(B, S, C, dtype=torch.bfloat16, device="cuda") * 0.35
    cw = torch.randn(C, 4, dtype=torch.float32, device="cuda") * 0.2
    cb = torch.randn(C, dtype=torch.float32, device="cuda") * 0.05 if has_bias else None
    cs0 = torch.randn(slots, 3, C, dtype=torch.bfloat16, device="cuda") * 0.35
    a = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda") * 0.35
    b = torch.randn(B, S, H, dtype=torch.bfloat16, device="cuda") * 0.35
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2 - 1.0
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.2 - 1.0
    st0 = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.1
    cursor = torch.full((B,), p * (banks if banks > 0 else 2), dtype=torch.int32, device="cuda")
    upd0 = torch.randn(slots, H, W, D, dtype=torch.float32, device="cuda") * 0.1
    if banks > 0:
        rk0 = torch.randn(banks, slots, H, W, D, dtype=torch.bfloat16, device="cuda") * 0.35
        dec0 = torch.rand(banks, slots, H, W, D, dtype=torch.float32, device="cuda") * 0.5 + 0.4
        inv0 = torch.rand(banks, slots, H, W, dtype=torch.float32, device="cuda") * 0.2 + 0.05
    else:
        rk0 = torch.randn(slots, H, 2, W, D, dtype=torch.bfloat16, device="cuda") * 0.35
        dec0 = torch.rand(slots, H, 2, W, D, dtype=torch.float32, device="cuda") * 0.5 + 0.4
        inv0 = torch.rand(slots, H, 2, W, dtype=torch.float32, device="cuda") * 0.2 + 0.05

    def _run(forced_bv):
        cs = cs0.clone()
        st = st0.clone()
        upd = upd0.clone()
        rk = rk0.clone()
        dec = dec0.clone()
        inv = inv0.clone()
        scr = torch.zeros(slots, S, 3, C, dtype=torch.bfloat16, device="cuda")
        out = kda_decode_verify(
            a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=st, cache_indices=cids,
            mixed_qkv=qkv, conv_weights=cw, conv_bias=cb, conv_state=cs,
            conv_scratch=scr, scratch_ids=sids,
            cursor=cursor, update=upd, rawk=rk, decay=dec, inv_norm=inv,
            banks=banks, layer=0, window=W,
            safe_gate=safe_gate, silu_conv=True, update_conv_state=True,
            skip_zero_slot=True, bv=forced_bv,
        )
        return out, st, upd, cs, scr, rk, dec, inv

    o_v6, st_v6, u_v6, cs_v6, scr_v6, rk_v6, dec_v6, inv_v6 = _run(0)
    o_ref, st_ref, u_ref, cs_ref, scr_ref, rk_ref, dec_ref, inv_ref = _run(64)

    assert torch.isfinite(o_v6).all() and torch.isfinite(st_v6).all()
    assert F.cosine_similarity(o_v6.float().flatten(), o_ref.float().flatten(), dim=0).item() >= 0.9999
    assert F.cosine_similarity(st_v6[1 : B + 1].flatten(), st_ref[1 : B + 1].flatten(), dim=0).item() >= 0.999999
    assert (st_v6[1 : B + 1] - st_ref[1 : B + 1]).abs().max().item() <= 1e-5
    assert (u_v6[1 : B + 1, :, :S, :] - u_ref[1 : B + 1, :, :S, :]).abs().max().item() <= 2e-2
    assert (cs_v6[1 : B + 1].float() - cs_ref[1 : B + 1].float()).abs().max().item() == 0.0
    assert (scr_v6[1 : B + 1].float() - scr_ref[1 : B + 1].float()).abs().max().item() == 0.0
    assert F.cosine_similarity(rk_v6.float().flatten(), rk_ref.float().flatten(), dim=0).item() >= 0.99999
    assert (rk_v6.float() - rk_ref.float()).abs().max().item() <= 2e-2
    assert (dec_v6 - dec_ref).abs().max().item() <= 2e-5
    assert (inv_v6 - inv_ref).abs().max().item() <= 5e-4


@pytest.mark.parametrize(
    "lens,sids_list,has_init_list,has_bias,safe_gate,pass_cpu_cu",
    [
        ([1, 2, 17, 37, 113, 257], [1, 2, 0, -1, 4, 5], [1, 1, 1, 1, 0, 1], False, True, True),
        ([1, 2, 17, 37, 113, 257], [1, 2, 3, 4, 5, 6], [1, 0, 1, 0, 1, 1], True, False, False),
        ([1029, 773, 519], [1, 2, 3], [1, 0, 1], False, True, True),
        ([1029, 773, 519], [1, 0, 3], [1, 1, 0], True, True, False),
    ],
)
def test_kda_prefill_fused_conv_v4_946_varlen_and_cp(
    lens, sids_list, has_init_list, has_bias, safe_gate, pass_cpu_cu
):
    """Verify fused Conv1D + K1 + K2 prefill (gfx946 V4.3 WDRA pipeline in mode=0) vs FP32 ref & mode=1."""
    torch.manual_seed(983 + sum(lens) + int(has_bias) * 7 + int(safe_gate) * 13)
    H, D = 12, 128
    C = 3 * H * D
    T, N = sum(lens), len(lens)
    cu_vals = [0]
    for ln in lens:
        cu_vals.append(cu_vals[-1] + ln)
    cu_cpu = torch.tensor(cu_vals, dtype=torch.int64)
    cu = cu_cpu.to("cuda")
    sids = torch.tensor(sids_list, dtype=torch.int32, device="cuda")
    slots = max(max(sids_list), N) + 3

    qkv = torch.randn(T, C, dtype=torch.bfloat16, device="cuda") * 0.15
    cw = torch.randn(C, 4, dtype=torch.float32, device="cuda") * 0.2
    cb = torch.randn(C, dtype=torch.float32, device="cuda") * 0.05 if has_bias else None
    cs0 = torch.randn(slots, 3, C, dtype=torch.bfloat16, device="cuda") * 0.15
    hi = torch.tensor(has_init_list, dtype=torch.uint8, device="cuda")
    a = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") * 0.2
    b = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.2
    A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.2 - 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device="cuda") * 0.1
    s0 = torch.randn(slots, H, D, D, dtype=torch.float32, device="cuda") * 0.05

    cs_got = cs0.clone()
    sf_got = s0.clone()
    out_got, sf_got = kda_prefill(
        a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        mixed_qkv=qkv, conv_weights=cw, conv_bias=cb,
        conv_state=cs_got, has_initial_conv_state=hi,
        initial_state=s0, final_state=sf_got,
        cu_seqlens=cu, state_ids=sids,
        cu_seqlens_cpu=cu_cpu if pass_cpu_cu else None,
        safe_gate=safe_gate, silu_conv=True,
        update_conv_state=True, skip_zero_slot=True, mode=0,
    )

    qkv_ref, cs_ref = _ref_causal_conv1d_varlen(
        qkv, cw, cb, cu, cs0.clone(), sids, hi,
        silu=True, update_conv_state=True, skip_zero_slot=True,
    )
    qr, kr, vr = qkv_ref.view(T, 3, H, D).unbind(dim=1)
    out_ref, sf_ref, _ = _ref_kda_recurrent(
        qr, kr, vr, a, b, A_log, dt_bias, cu, s0, sids, D**-0.5,
        safe_gate=safe_gate, skip_zero_slot=True,
    )

    assert torch.isfinite(out_got).all() and torch.isfinite(sf_got).all()
    assert (cs_got - cs_ref).abs().max().item() == 0.0
    valid_slots = [s for s in sids_list if s > 0]
    for s_idx, slot in enumerate(sids_list):
        if slot <= 0:
            bos, eos = cu_vals[s_idx], cu_vals[s_idx + 1]
            assert out_got[bos:eos].abs().max().item() == 0.0
    o_cos = F.cosine_similarity(out_got.float().flatten(), out_ref.float().flatten(), dim=0).item()
    f_cos = F.cosine_similarity(sf_got[valid_slots].flatten(), sf_ref[valid_slots].flatten(), dim=0).item()
    assert o_cos >= 0.9997, f"o_cos={o_cos}"
    assert f_cos >= 0.9999, f"f_cos={f_cos}"
    assert (out_got.float() - out_ref.float()).abs().max().item() <= 3e-3


