# SPDX-License-Identifier: Apache-2.0
import csv
from types import SimpleNamespace

import pytest
import torch

from lightop import tuning


@pytest.fixture
def devices(monkeypatch, tmp_path):
    monkeypatch.delenv("LIGHTOP_GEMM_CONFIG", raising=False)
    monkeypatch.delenv("LIGHTOP_GFX936_GEMM_CONFIG", raising=False)
    profiles = [("gfx936", 80), ("gfx938", 64), ("gfx938", 72), ("gfx90a", 64),
                ("gfx946", 64), ("gfx946", 80)]
    def props(i):
        arch, cu = profiles[i]
        return SimpleNamespace(gcnArchName=arch + ":xnack-", multi_processor_count=cu)
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    tuning._table.cache_clear()
    tuning._device_profile.cache_clear()
    yield tmp_path
    tuning._table.cache_clear()
    tuning._device_profile.cache_clear()


def test_arch_cu_and_contract(devices, monkeypatch):
    original = tuning.gemm_config_path(0)
    with original.open(newline="") as f:
        source = csv.DictReader(f)
        fields = source.fieldnames
        rows = list(source)
    base = next(r for r in rows if r["op"] == "w8a8_outer_nobias")
    for arch, rows in (
        ("gfx936", [base, dict(base, lda="1", solution="99")]),
        ("gfx938", [dict(base, arch="gfx938", cu_count=str(cu), solution=str(cu))
                    for cu in (64, 72)]),
    ):
        with (devices / f"{arch}_gemm.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
    monkeypatch.setattr(tuning, "resource_path", lambda *parts: devices / parts[-1])
    tuning._table.cache_clear()
    get = tuning.scaled_w8a8_solution
    assert get(20, 4096, 2048, 0) == ("lt", 11751)
    assert get(20, 4096, 2048, 1) == ("lt", 64)
    assert get(20, 4096, 2048, 2) == ("lt", 72)
    assert get(20, 4096, 2048, 3) is None
    for device in (4, 5):
        assert get(20, 4096, 2048, device) is None
    assert get(21, 4096, 2048, 0) is None
    assert tuning.bf16_mhc_solution(20, 2048, 0) == -1


def test_packaged_lightop_solutions(devices):
    with tuning.gemm_config_path(0).open(newline="") as source:
        assert all(row["backend"] in ("lightop_lt", "lightop_asm") for row in csv.DictReader(source))
    assert tuning.scaled_w8a8_solution(20, 4096, 2048, 0) == ("lt", 11751)
    assert tuning.scaled_w8a8_solution(20, 28672, 4096, 0) == ("lt", 11765)
    assert tuning.bf16_mhc_solution(2048, 20480) == 9610
    assert tuning.bf16_mhc_solution(4096, 20480, 0) == 9610
    assert tuning.scaled_w8a8_solution(2048, 48, 20480, 0) is None


def test_legacy_override_is_hardware_scoped(devices, monkeypatch):
    old = devices / "legacy.csv"
    old.write_text("backend,m,n,k,solution\nrocblas,1,2,3,99\nlightop_lt,1,2,3,17\n")
    monkeypatch.setenv("LIGHTOP_GFX936_GEMM_CONFIG", str(old))
    assert tuning.scaled_w8a8_solution(1, 2, 3, 0) == ("lt", 17)
    assert tuning.scaled_w8a8_solution(1, 2, 3, 1) is None


def test_gfx946_no_smooth_asm(devices, monkeypatch):
    from lightop import gemmopt

    monkeypatch.setenv("LIGHTOP_GEMM_W8A8_SMOOTH", "1")
    monkeypatch.setattr(gemmopt, "isNOt_exist_co_dir", lambda: False)
    # Avoid carrying mocked device properties into other tests.
    monkeypatch.setattr(gemmopt, "_smooth_asm_unsupported", gemmopt._smooth_asm_unsupported.__wrapped__)
    a = SimpleNamespace(shape=(17, 128), ndim=2, dim=lambda: 2, is_contiguous=lambda: True,
                        is_cuda=True, device=4, dtype=torch.int8)
    b = SimpleNamespace(shape=(128, 64), ndim=2, dtype=torch.int8, dim=lambda: 2, is_contiguous=lambda: False)
    assert gemmopt.gemm_w8a8_smooth(a, b, None, None, None, torch.float16) == (False, None)
