#!/usr/bin/env python3
"""Accuracy tests for lightop.moe_gather vs torch reference (not custom_ops).

The wrapper reuses the existing ep_gather HIP kernel; these cases cover the
empty-dispatch zero-fill, accumulator output, dropped/out-of-range ids, residual
broadcast, and the dense inv_perm adapter.
"""

from __future__ import annotations

import torch

from lightop.moe import ep_gather, moe_gather, moe_gather_build_inv_perm


def _torch_moe_gather(
    scatter_tokens: torch.Tensor,
    scatter_token_id: torch.Tensor,
    scatter_token_weight: torch.Tensor,
    num_tokens: int,
    residual_tokens: torch.Tensor | None = None,
    res_token_start: int = 0,
    res_token_end: int | None = None,
    res_scale: float = 0.0,
) -> torch.Tensor:
    """Torch reference: weighted scatter-add in float32, then cast to bf16."""
    device = scatter_tokens.device
    hidden = scatter_tokens.size(1)
    out = torch.zeros(num_tokens, hidden, device=device, dtype=torch.float32)

    if residual_tokens is not None and res_scale != 0.0:
        if res_token_end is None:
            res_token_end = num_tokens
        n = res_token_end - res_token_start
        out[res_token_start:res_token_end] = residual_tokens[:n].float() * float(res_scale)

    ids = scatter_token_id.to(torch.int64)
    valid = (ids >= 0) & (ids < num_tokens)
    if valid.any():
        ids_v = ids[valid]
        # [N, H] * [N, 1]
        contrib = scatter_tokens[valid].float() * scatter_token_weight[valid].float().unsqueeze(-1)
        out.index_add_(0, ids_v, contrib)

    return out.to(torch.bfloat16)


def _make_ep_direct_case(num_tokens: int, hidden: int, seed: int = 0):
    torch.manual_seed(seed)
    device = "cuda"
    scatter = torch.randn(num_tokens, hidden, device=device, dtype=torch.bfloat16)
    ids = torch.arange(num_tokens, device=device, dtype=torch.int32)
    weights = torch.rand(num_tokens, device=device, dtype=torch.float32) * 0.5 + 0.5
    return scatter, ids, weights


def _make_topk_case(num_tokens: int, topk: int, hidden: int, seed: int = 0, shuffle: bool = True):
    torch.manual_seed(seed)
    device = "cuda"
    dispatch = num_tokens * topk
    scatter = torch.randn(dispatch, hidden, device=device, dtype=torch.bfloat16)
    ids = torch.arange(num_tokens, device=device, dtype=torch.int32).repeat_interleave(topk)
    weights = torch.rand(dispatch, device=device, dtype=torch.float32) * 0.5 + 0.25
    if shuffle:
        perm = torch.randperm(dispatch, device=device)
        scatter = scatter[perm].contiguous()
        ids = ids[perm].contiguous()
        weights = weights[perm].contiguous()
    return scatter, ids, weights, topk


def _check(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    topk: int = 1,
    rtol: float = 2e-2,
):
    # Kernel accumulates in bf16; vs float32 torch, error grows with #adds (topk).
    atol = max(2e-2, 1.5e-2 * topk)
    diff = (got.float() - ref.float()).abs()
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    ok = torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol)
    print(
        f"[{'PASS' if ok else 'FAIL'}] {name}: max_abs_err={max_err:.6f} "
        f"mean_abs_err={mean_err:.6f} atol={atol:.3g} (vs torch)"
    )
    assert ok, f"{name} failed vs torch: max_abs_err={max_err} atol={atol}"


def test_ep_direct():
    scatter, ids, weights = _make_ep_direct_case(256, 1536, seed=1)
    out = torch.zeros(256, 1536, device="cuda", dtype=torch.bfloat16)
    got = moe_gather(scatter, ids, weights, 256, convergent_tokens=out, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, 256)
    _check("ep_direct_256x1536", got, ref, topk=1)


def test_ep_direct_with_residual():
    scatter, ids, weights = _make_ep_direct_case(128, 1024, seed=2)
    residual = torch.randn(128, 1024, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(128, 1024, device="cuda", dtype=torch.bfloat16)
    got = moe_gather(
        scatter,
        ids,
        weights,
        128,
        convergent_tokens=out,
        residual_tokens=residual,
        res_token_start=0,
        res_token_end=128,
        res_scale=1.0,
    )
    ref = _torch_moe_gather(scatter, ids, weights, 128, residual, 0, 128, 1.0)
    _check("ep_direct_residual", got, ref, topk=1)


def test_topk_inv_perm():
    scatter, ids, weights, topk = _make_topk_case(64, 4, 1536, seed=3, shuffle=True)
    out = torch.zeros(64, 1536, device="cuda", dtype=torch.bfloat16)
    got = moe_gather(scatter, ids, weights, 64, convergent_tokens=out, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, 64)
    _check("topk4_inv_perm_64x1536", got, ref, topk=topk)


def test_topk_dense_layout():
    """Contiguous top-k rows should produce the same result as shuffled rows."""
    scatter, ids, weights, topk = _make_topk_case(32, 8, 2048, seed=4, shuffle=False)
    out = torch.zeros(32, 2048, device="cuda", dtype=torch.bfloat16)
    got = moe_gather(scatter, ids, weights, 32, convergent_tokens=out, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, 32)
    _check("topk8_dense_32x2048", got, ref, topk=topk)


def test_topk8_inv_perm_large():
    scatter, ids, weights, topk = _make_topk_case(128, 8, 1536, seed=5, shuffle=True)
    out = torch.zeros(128, 1536, device="cuda", dtype=torch.bfloat16)
    got = moe_gather(scatter, ids, weights, 128, convergent_tokens=out, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, 128)
    _check("topk8_inv_perm_128x1536", got, ref, topk=topk)


def _empty_case(hidden: int):
    device = "cuda"
    return (
        torch.empty(0, hidden, device=device, dtype=torch.bfloat16),
        torch.empty(0, device=device, dtype=torch.int32),
        torch.empty(0, device=device, dtype=torch.float32),
    )


def test_empty_dispatch_returns_zeroed_output():
    """No dispatch rows: the wrapper must not return uninitialized memory."""
    num_tokens, hidden = 16, 256
    scatter, ids, weights = _empty_case(hidden)
    # Poison the allocator so a plain torch.empty() would expose stale bytes.
    poison = torch.full((num_tokens, hidden), 17.0, device="cuda", dtype=torch.bfloat16)
    del poison

    got = moe_gather(scatter, ids, weights, num_tokens, res_scale=0.0)
    assert tuple(got.shape) == (num_tokens, hidden)
    assert torch.count_nonzero(got).item() == 0, "empty dispatch must produce an all-zero output"


def test_empty_dispatch_residual_only_keeps_other_rows_zero():
    """Residual-only path writes its slice; every other row must stay zero."""
    num_tokens, hidden = 16, 256
    res_start, res_end, res_scale = 4, 12, 0.5
    scatter, ids, weights = _empty_case(hidden)
    # residual_tokens is the SP-local slice (res_token_end - res_token_start rows),
    # not a full [num_tokens, hidden] tensor. This matches the custom_ops contract
    # and the torch reference below.
    residual = torch.randn(
        res_end - res_start, hidden, device="cuda", dtype=torch.bfloat16
    )

    got = moe_gather(
        scatter,
        ids,
        weights,
        num_tokens,
        residual_tokens=residual,
        res_token_start=res_start,
        res_token_end=res_end,
        res_scale=res_scale,
    )
    expected = torch.zeros(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    expected[res_start:res_end] = (residual.float() * res_scale).to(torch.bfloat16)
    _check("empty_dispatch_residual", got, expected, topk=1)
    assert torch.count_nonzero(got[:res_start]).item() == 0
    assert torch.count_nonzero(got[res_end:]).item() == 0


def test_empty_dispatch_non_vec8_hidden_returns_zeroed_output():
    """The aten fallback (hidden % 8 != 0) must also initialize its output."""
    num_tokens, hidden = 8, 12
    scatter, ids, weights = _empty_case(hidden)
    got = moe_gather(scatter, ids, weights, num_tokens, res_scale=0.0)
    assert tuple(got.shape) == (num_tokens, hidden)
    assert torch.count_nonzero(got).item() == 0


def test_empty_dispatch_preserves_provided_output():
    """A caller-provided output is an accumulator and must not be clobbered."""
    num_tokens, hidden = 8, 64
    scatter, ids, weights = _empty_case(hidden)
    prior = torch.full((num_tokens, hidden), 3.25, device="cuda", dtype=torch.bfloat16)

    got = moe_gather(
        scatter, ids, weights, num_tokens, convergent_tokens=prior, res_scale=0.0
    )
    assert got.data_ptr() == prior.data_ptr()
    assert torch.equal(got, prior)


def test_provided_output_accumulates_weighted_rows():
    """Reusing ep_gather's accumulate mode keeps the historical accumulator contract."""
    num_tokens, hidden = 16, 128
    scatter, ids, weights = _make_ep_direct_case(num_tokens, hidden, seed=6)
    prior = torch.full((num_tokens, hidden), 1.5, device="cuda", dtype=torch.bfloat16)

    # moe_gather accumulates into `prior` in place, so build the reference from
    # the original values before the call rather than from the mutated buffer.
    ref = prior.float() + _torch_moe_gather(scatter, ids, weights, num_tokens).float()
    got = moe_gather(
        scatter, ids, weights, num_tokens, convergent_tokens=prior, res_scale=0.0
    )
    assert got.data_ptr() == prior.data_ptr()
    _check("provided_output_accumulate", got, ref.to(torch.bfloat16), topk=1)


def test_ep_gather_accumulate_option():
    """The optional ep_gather flag preserves the old assign default."""
    num_tokens, topk, hidden = 4, 2, 64
    source = torch.randn(8, hidden, device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [3, 0]], device="cuda", dtype=torch.int32
    )
    weights = torch.rand(num_tokens, topk, device="cuda", dtype=torch.float32)
    inv_perm = torch.tensor(
        [[0, 1], [2, 3], [4, 5], [6, 7]], device="cuda", dtype=torch.int32
    )
    expected = (
        source[inv_perm.long()].float() * weights.unsqueeze(-1)
    ).sum(dim=1)

    assigned = torch.full(
        (num_tokens, hidden), 7.0, device="cuda", dtype=torch.bfloat16
    )
    ep_gather(source, topk_ids, weights, inv_perm, None, assigned)
    _check("ep_gather_default_assign", assigned, expected, topk=topk)

    accumulated = torch.full(
        (num_tokens, hidden), 7.0, device="cuda", dtype=torch.bfloat16
    )
    ep_gather(source, topk_ids, weights, inv_perm, None, accumulated, False, True)
    _check("ep_gather_accumulate", accumulated, expected + 7.0, topk=topk)


def test_build_inv_perm_dense_layout():
    """The dense-layout adapter assigns rows in order and skips invalid ids."""
    ids = torch.tensor([2, -1, 0, 2, 1, 3, 2, 0], device="cuda", dtype=torch.int32)
    inv = moe_gather_build_inv_perm(ids, 4, 2)
    expected = torch.tensor(
        [[2, 7], [4, -1], [0, 3], [5, -1]], device="cuda", dtype=torch.int32
    )
    assert torch.equal(inv, expected), f"unexpected inv_perm: {inv.tolist()}"


def test_invalid_token_ids_are_skipped():
    """Dropped / stale ids must not contribute to any output row."""
    num_tokens, hidden = 16, 256
    scatter, ids, weights = _make_ep_direct_case(num_tokens, hidden, seed=7)
    ids = ids.clone()
    ids[3] = -1
    ids[11] = num_tokens + 5
    weights = weights.clone()
    weights[3] = 1000.0
    weights[11] = 1000.0

    got = moe_gather(scatter, ids, weights, num_tokens, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, num_tokens)
    _check("invalid_token_ids_skipped", got, ref)
    assert torch.count_nonzero(got[[3, 11]]).item() == 0


def test_invalid_token_ids_are_skipped_in_aten_fallback():
    """The non-vec8 fallback filters invalid ids instead of indexing OOB."""
    num_tokens, hidden = 12, 12
    scatter, ids, weights = _make_ep_direct_case(num_tokens, hidden, seed=8)
    ids = ids.clone()
    ids[2] = -1
    ids[9] = num_tokens
    weights = weights.clone()
    weights[2] = 1000.0
    weights[9] = 1000.0

    got = moe_gather(scatter, ids, weights, num_tokens, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, num_tokens)
    _check("invalid_token_ids_aten_fallback", got, ref)
    assert torch.count_nonzero(got[[2, 9]]).item() == 0


def test_residual_broadcast_row():
    """A single residual row may cover the whole residual token range."""
    num_tokens, hidden = 16, 128
    scatter, ids, weights = _make_ep_direct_case(num_tokens, hidden, seed=9)
    residual = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    res_start, res_end, res_scale = 4, 12, 0.25

    got = moe_gather(
        scatter,
        ids,
        weights,
        num_tokens,
        residual_tokens=residual,
        res_token_start=res_start,
        res_token_end=res_end,
        res_scale=res_scale,
    )
    ref = _torch_moe_gather(
        scatter, ids, weights, num_tokens, residual, res_start, res_end, res_scale
    )
    _check("residual_broadcast_row", got, ref)


def test_explicit_inv_perm_matches_derived():
    """A caller-supplied inv_perm must reuse the same weighted-gather path."""
    scatter, ids, weights, topk = _make_topk_case(48, 4, 512, seed=10, shuffle=True)
    inv_perm = moe_gather_build_inv_perm(ids, 48, topk)

    got = moe_gather(scatter, ids, weights, 48, inv_perm=inv_perm, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, 48)
    _check("explicit_inv_perm", got, ref, topk=topk)


def test_empty_dispatch_zero_hidden():
    """A zero-width output must not launch a zero-block gather kernel."""
    scatter, ids, weights = _empty_case(0)
    got = moe_gather(scatter, ids, weights, 4, res_scale=0.0)
    assert tuple(got.shape) == (4, 0)


def test_non_uniform_routing_preserves_all_contributions():
    """Omitted inv_perm must infer capacity from actual max multiplicity, not average."""
    num_tokens, hidden = 4, 64
    torch.manual_seed(11)
    scatter = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([0, 0, 1, 2], device="cuda", dtype=torch.int32)
    weights = torch.tensor([0.6, 0.4, 1.0, 0.5], device="cuda", dtype=torch.float32)

    got = moe_gather(scatter, ids, weights, num_tokens, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, num_tokens)
    _check("non_uniform_routing_ep_gather", got, ref, topk=2)
    assert torch.count_nonzero(got[3]).item() == 0


def test_non_uniform_routing_above_max_topk_uses_full_accumulation():
    """When one token exceeds _MOE_GATHER_MAX_TOPK, fallback must keep all contributions."""
    num_tokens, hidden = 4, 64
    torch.manual_seed(12)
    # 18 rows routed to token 0, 1 to token 1, 1 to token 2 (average = 5 <= 16, max = 18 > 16).
    ids_list = [0] * 18 + [1, 2]
    dispatch = len(ids_list)
    scatter = torch.randn(dispatch, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor(ids_list, device="cuda", dtype=torch.int32)
    weights = torch.full((dispatch,), 0.25, device="cuda", dtype=torch.float32)

    got = moe_gather(scatter, ids, weights, num_tokens, res_scale=0.0)
    ref = _torch_moe_gather(scatter, ids, weights, num_tokens)
    _check("non_uniform_routing_above_max_topk", got, ref, topk=18)
    assert torch.count_nonzero(got[3]).item() == 0


if __name__ == "__main__":
    assert torch.cuda.is_available()
    test_ep_direct()
    test_ep_direct_with_residual()
    test_topk_inv_perm()
    test_topk_dense_layout()
    test_topk8_inv_perm_large()
    test_empty_dispatch_returns_zeroed_output()
    test_empty_dispatch_residual_only_keeps_other_rows_zero()
    test_empty_dispatch_non_vec8_hidden_returns_zeroed_output()
    test_empty_dispatch_preserves_provided_output()
    test_provided_output_accumulates_weighted_rows()
    test_ep_gather_accumulate_option()
    test_build_inv_perm_dense_layout()
    test_invalid_token_ids_are_skipped()
    test_invalid_token_ids_are_skipped_in_aten_fallback()
    test_residual_broadcast_row()
    test_explicit_inv_perm_matches_derived()
    test_empty_dispatch_zero_hidden()
    print("All moe_gather accuracy checks passed (vs torch).")
