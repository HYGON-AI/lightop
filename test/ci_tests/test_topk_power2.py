"""Correctness tests for the power-of-two lightop.topk fast path.

The fast path must agree with ``torch.topk(largest=True)`` not only on finite
random data but also on the values that used to be mistaken for empty slots:
``-inf`` (mask padding) and ``NaN`` (torch ranks NaN above ``+inf``).  Every
returned index must be a real in-range index, never the ``-1`` empty-slot
sentinel.  The public indices dtype must also stay compatible with the branch
the fast path replaces (``op.topk_opt`` returns int32, ``torch.topk`` int64).

Dispatch: k=2/4 always use the power-of-two kernel.  k=8 uses it only for
bfloat16 rows inside ``op.topk_opt``'s range, because on the NMZ shape matrix
the kernel is slower than ``op.topk_opt`` at every float16/float32 width, while
``op.topk_opt`` builds its radix keys from the raw 16-bit payload read as
float16, which mis-orders bfloat16 ``+-inf``/``NaN`` rows.  The k=8 kernel is
therefore covered through the binding as well as through bfloat16.
"""

from __future__ import annotations

import pytest
import torch

from lightop import op, topk

NEG_INF = float("-inf")
POS_INF = float("inf")
NAN = float("nan")


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    return 1e-2, 1e-2


def _assert_valid_indices(indices: torch.Tensor, dim: int, tag: str) -> None:
    assert indices.dtype in (torch.int32, torch.int64), f"{tag}: {indices.dtype}"
    assert indices.numel() == 0 or int(indices.min()) >= 0, f"{tag}: negative index"
    assert indices.numel() == 0 or int(indices.max()) < dim, f"{tag}: index >= dim"


def _check_topk(x: torch.Tensor, k: int, tag: str) -> None:
    values, indices = topk(x, k, dim=-1, largest=True, sorted=False)
    ref_values, _ = torch.topk(x, k, dim=-1, largest=True, sorted=True)

    assert values.shape == ref_values.shape, tag
    assert values.dtype == x.dtype, tag
    _assert_valid_indices(indices, x.size(-1), tag)

    atol, rtol = _tolerances(x.dtype)
    gathered = torch.gather(x, -1, indices.long())
    torch.testing.assert_close(
        gathered.float(), values.float(), atol=atol, rtol=rtol, equal_nan=True, msg=tag
    )
    torch.testing.assert_close(
        torch.sort(values.float(), dim=-1, descending=True).values,
        ref_values.float(),
        atol=atol,
        rtol=rtol,
        equal_nan=True,
        msg=f"{tag} sorted values",
    )


def test_topk_power2_random() -> None:
    assert torch.cuda.is_available()
    torch.manual_seed(13)

    # k=2 dedicated, multi-wave, and XL multi-wave dispatches.
    cases = {
        torch.float32: (1024, 16384, 65536),
        torch.float16: (1024, 32768, 131072),
        torch.bfloat16: (1024, 32768, 131072),
    }
    for dtype, dims in cases.items():
        for dim in dims:
            x = torch.randn(4, dim, device="cuda", dtype=dtype)
            _check_topk(x, 2, f"k2 dtype={dtype} dim={dim}")

    # k=4 and k=8 cover the regular and unrolled dispatches.
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for k, dim in ((4, 2048), (4, 65536), (8, 2048), (8, 65536)):
            x = torch.randn(4, dim, device="cuda", dtype=dtype)
            _check_topk(x, k, f"k{k} dtype={dtype} dim={dim}")

    # k=16 intentionally uses the existing topk fallback from Python dispatch.
    x = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16)
    _check_topk(x, 16, "k16 fallback")


@pytest.mark.parametrize("k", [2, 4, 8])
def test_topk_power2_dim_equals_k(k: int) -> None:
    """Exactly k elements: every output slot must hold a real index."""
    assert torch.cuda.is_available()
    torch.manual_seed(k)
    x = torch.randn(8, k, device="cuda")
    _check_topk(x, k, f"dim==k k={k}")


def test_topk_power2_1d_input() -> None:
    assert torch.cuda.is_available()
    x = torch.randn(2048, device="cuda")
    _check_topk(x, 4, "1d input")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k", [2, 4, 8])
def test_topk_power2_all_neg_inf(dtype: torch.dtype, k: int) -> None:
    """All -inf rows must return -inf values and k real indices."""
    dim = 4096
    x = torch.full((8, dim), NEG_INF, device="cuda", dtype=dtype)
    _check_topk(x, k, f"all -inf dtype={dtype} k={k}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_topk_power2_partial_neg_inf(dtype: torch.dtype) -> None:
    """Fewer than k finite values: the remaining slots are real -inf entries."""
    dim = 4096
    x = torch.full((4, dim), NEG_INF, device="cuda", dtype=dtype)
    x[:, 17] = 3.0
    x[:, 2049] = 1.5
    for k in (2, 4, 8):
        values, indices = topk(x, k, dim=-1, largest=True, sorted=False)
        _assert_valid_indices(indices, dim, f"partial -inf dtype={dtype} k={k}")
        assert torch.equal(
            torch.sort(values, dim=-1, descending=True).values[:, :2],
            torch.tensor([[3.0, 1.5]], device="cuda", dtype=dtype).expand(4, 2),
        )
        assert bool((values[:, 2:] == NEG_INF).all())
        torch.testing.assert_close(
            torch.gather(x, -1, indices.long()), values, atol=0, rtol=0, equal_nan=True
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_topk_power2_nan_and_inf(dtype: torch.dtype) -> None:
    """NaN ranks above +inf; +inf and -inf keep their usual order."""
    dim = 4096
    x = torch.randn(8, dim, device="cuda", dtype=dtype)
    x[0, 3] = NAN
    x[1, 7] = NAN
    x[1, 4000] = NAN
    x[2, :] = NAN
    x[3, 5] = POS_INF
    x[3, 6] = NAN
    x[3, 7] = NEG_INF
    x[4, :] = NEG_INF
    x[4, 100] = POS_INF
    x[5, 11] = NAN
    x[5, 12] = POS_INF
    x[6, 13] = NEG_INF
    x[7, 14] = NAN
    for k in (2, 4, 8):
        _check_topk(x, k, f"nan/inf dtype={dtype} k={k}")


def test_topk_power2_large_non_finite_dispatches() -> None:
    """Exercise the public unrolled/XL dispatch with non-finite values."""
    x = torch.full((2, 65536), NEG_INF, device="cuda", dtype=torch.float32)
    x[:, 33] = NAN
    _check_topk(x, 4, "f32 k4 dim=65536 non-finite")
    # k=8 float32 now falls through to torch.topk here (see the dispatch note);
    # the power-of-two k=8 kernel keeps its own binding coverage below.
    _check_topk(x, 8, "f32 k8 dim=65536 non-finite")

    x = torch.full((2, 131072), NEG_INF, device="cuda", dtype=torch.bfloat16)
    x[:, 65] = NAN
    _check_topk(x, 2, "bf16 k2 dim=131072 non-finite")


def test_topk_power2_invalid_k_raises() -> None:
    assert torch.cuda.is_available()
    x = torch.randn(2, 4, device="cuda")

    # The public wrapper must not launch the fast path when it cannot fill k
    # slots; torch.topk keeps the canonical error.
    with pytest.raises(RuntimeError):
        topk(x, 5, dim=-1, largest=True, sorted=False)
    with pytest.raises(RuntimeError):
        topk(x, -1, dim=-1, largest=True, sorted=False)

    # Direct binding callers get the same protection before any kernel runs.
    value = torch.empty(2, 8, device="cuda")
    indice = torch.empty(2, 8, device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="k must be <= input.size"):
        op.topk_power2_opt(value, indice, x, 8)


def test_topk_power2_index_dtype_contract() -> None:
    assert torch.cuda.is_available()

    # The old int32 branch (k <= 100, dim <= 32768) must stay int32.
    x_small = torch.randn(2, 2048, device="cuda")
    _, idx_small = topk(x_small, 4, dim=-1, largest=True, sorted=False)
    assert idx_small.dtype == torch.int32

    # Inputs that used to fall through to torch.topk stay int64.
    x_large = torch.randn(1, 65536, device="cuda")
    _, idx_large = topk(x_large, 4, dim=-1, largest=True, sorted=False)
    assert idx_large.dtype == torch.int64


def test_topk_power2_k8_dispatch(monkeypatch) -> None:
    """k=8 reaches the power-of-two kernel inside 32768 for unsupported legacy cases."""
    assert torch.cuda.is_available()
    seen = []
    real = op.topk_power2_opt

    def record(value, indice, src, k):
        seen.append((src.dtype, src.size(-1), int(k)))
        return real(value, indice, src, k)

    monkeypatch.setattr(op, "topk_power2_opt", record)

    for dtype in (torch.float16, torch.float32, torch.bfloat16):
        x = torch.randn(4, 2048, device="cuda", dtype=dtype)
        topk(x, 8, dim=-1, largest=True, sorted=False)
    assert seen == [
        (torch.float16, 2048, 8), (torch.float32, 2048, 8), (torch.bfloat16, 2048, 8)
    ]

    seen.clear()
    x = torch.randn(4, 65536, device="cuda", dtype=torch.bfloat16)
    topk(x, 8, dim=-1, largest=True, sorted=False)
    # Above topk_opt's 32768 limit torch.topk is faster than the kernel.
    assert seen == []


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_topk_power2_binding_supports_both_index_dtypes(
    index_dtype: torch.dtype,
) -> None:
    assert torch.cuda.is_available()
    x = torch.randn(4, 2048, device="cuda", dtype=torch.float32)
    value = torch.empty(4, 4, device="cuda", dtype=torch.float32)
    indice = torch.empty(4, 4, device="cuda", dtype=index_dtype)

    ret_value, ret_indice = op.topk_power2_opt(value, indice, x, 4)
    assert ret_value.data_ptr() == value.data_ptr()
    assert ret_indice.data_ptr() == indice.data_ptr()
    assert ret_indice.dtype == index_dtype
    _assert_valid_indices(ret_indice, x.size(-1), f"binding {index_dtype}")
    torch.testing.assert_close(
        torch.gather(x, -1, ret_indice.long()),
        ret_value,
        atol=0,
        rtol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dim", [31, 64, 65, 128, 65536])
def test_topk_power2_binding_k8_non_finite(
    index_dtype: torch.dtype, dim: int
) -> None:
    """Exercise short and wide kernels with NaN, infinities and repeated values."""
    assert torch.cuda.is_available()
    x = torch.full((2, dim), NEG_INF, device="cuda", dtype=torch.float32)
    x[0, 0] = NAN
    x[1, 1] = POS_INF
    x[1, 2] = 7.0
    x[1, 3:11] = torch.arange(1, 9, device="cuda", dtype=torch.float32)
    value = torch.empty(2, 8, device="cuda", dtype=torch.float32)
    indice = torch.empty(2, 8, device="cuda", dtype=index_dtype)

    op.topk_power2_opt(value, indice, x, 8)
    _assert_valid_indices(indice, dim, f"k8 {index_dtype} dim={dim}")
    torch.testing.assert_close(
        torch.gather(x, -1, indice.long()), value, atol=0, rtol=0, equal_nan=True
    )
    torch.testing.assert_close(
        torch.sort(value, dim=-1, descending=True).values,
        torch.topk(x, 8, dim=-1, largest=True, sorted=True).values,
        atol=0,
        rtol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dim", [32, 4096])
def test_topk_power2_binding_k16_non_finite(
    index_dtype: torch.dtype, dim: int
) -> None:
    """k=16 is direct-binding only; cover its small/large paths and merge."""
    assert torch.cuda.is_available()
    x = torch.full((2, dim), NEG_INF, device="cuda", dtype=torch.float32)
    x[0, 0] = NAN
    x[1, 1] = POS_INF
    x[1, 2] = 7.0
    value = torch.empty(2, 16, device="cuda", dtype=torch.float32)
    indice = torch.empty(2, 16, device="cuda", dtype=index_dtype)

    op.topk_power2_opt(value, indice, x, 16)
    _assert_valid_indices(indice, dim, f"k16 {index_dtype} dim={dim}")
    torch.testing.assert_close(
        torch.gather(x, -1, indice.long()), value, atol=0, rtol=0, equal_nan=True
    )
    torch.testing.assert_close(
        torch.sort(value, dim=-1, descending=True).values,
        torch.topk(x, 16, dim=-1, largest=True, sorted=True).values,
        atol=0,
        rtol=0,
        equal_nan=True,
    )


def test_topk_power2_binding_rejects_bad_outputs() -> None:
    assert torch.cuda.is_available()
    x = torch.randn(4, 2048, device="cuda", dtype=torch.float32)

    bad_dtype = torch.empty(4, 4, device="cuda", dtype=torch.int16)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        op.topk_power2_opt(
            torch.empty(4, 4, device="cuda", dtype=torch.float32), bad_dtype, x, 4
        )

    bad_value_dtype = torch.empty(4, 4, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="value dtype"):
        op.topk_power2_opt(
            bad_value_dtype,
            torch.empty(4, 4, device="cuda", dtype=torch.int64),
            x,
            4,
        )

    bad_shape = torch.empty(3, 4, device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="shape"):
        op.topk_power2_opt(
            torch.empty(4, 4, device="cuda", dtype=torch.float32), bad_shape, x, 4
        )


def test_topk_power2_empty_batch() -> None:
    assert torch.cuda.is_available()
    x = torch.empty(0, 4096, device="cuda")
    values, indices = topk(x, 4, dim=-1, largest=True, sorted=False)
    assert values.shape == (0, 4)
    assert indices.shape == (0, 4)
    _assert_valid_indices(indices, 4096, "empty batch")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
