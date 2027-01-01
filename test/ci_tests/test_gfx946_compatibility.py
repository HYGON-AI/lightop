# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Architecture identity and numerical smoke tests for the explicit gfx946 build."""
import runpy
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def lightop_dir():
    source = Path(__file__).resolve().parents[2] / "python" / "lightop"
    if source.is_dir():
        return source
    # PR CI checks out only test/. Locate the wheel without importing the native extension.
    return Path(distribution("lightop").locate_file("lightop"))


@pytest.mark.parametrize("cu", [48, 64, 72, 128])
def test_gfx946_identity_and_geometry(monkeypatch, lightop_dir, cu):
    props = SimpleNamespace(gcnArchName="gfx946:sramecc+:xnack-", multi_processor_count=cu)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.delenv("LMSLIM_USE_LIGHTOP", raising=False)
    envs = runpy.run_path(str(lightop_dir / "envs.py"))
    assert envs["LMSLIM_GPU_NAME"] == f"gfx946_{cu}cu"
    assert envs["LMSLIM_USE_LIGHTOP"] == 0
    monkeypatch.setenv("LMSLIM_USE_LIGHTOP", "1")
    assert runpy.run_path(str(lightop_dir / "envs.py"))["LMSLIM_USE_LIGHTOP"] == 1

    config = runpy.run_path(str(lightop_dir / "config_smooth_gemm.py"))["gemm_w8a8_smooth_config"]
    monkeypatch.setenv("LIGHTOP_GPU_CUS", str(cu))
    monkeypatch.setenv("LIGHTOP_GPU_TARGET", "gfx946")
    geometry = config.get_w8a8_smooth_quant_config_dict()
    monkeypatch.setenv("LIGHTOP_GPU_TARGET", "gfx92a")
    assert geometry and geometry == config.get_w8a8_smooth_quant_config_dict()


@pytest.fixture
def arch():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HIP hardware")
    target = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if target not in ("gfx928", "gfx936", "gfx92a", "gfx938", "gfx946"):
        pytest.skip("requires MMAC")
    return target


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("transpose_in", [False, True])
@pytest.mark.parametrize("transpose_out", [False, True])
def test_bmm_accumulation(arch, dtype, transpose_in, transpose_out):
    from lightop import fused_bmm

    rng = torch.Generator().manual_seed(946)
    x = torch.randint(-3, 4, (17, 2, 128), generator=rng).to(dtype)
    w = torch.randint(-3, 4, (2, 64, 128), generator=rng).to(dtype)
    ref = torch.bmm(x.float().transpose(0, 1), w.float().transpose(1, 2))
    if transpose_in:
        x = x.transpose(0, 1).contiguous()
    if not transpose_out:
        ref = ref.transpose(0, 1)
    sx = torch.ones(*x.shape[:2], 1, device="cuda", dtype=torch.float32)
    sw = torch.ones(2, 64, 1, device="cuda", dtype=torch.float32)
    args = (x.cuda(), w.cuda(), sx, sw)
    kwargs = dict(dtype=torch.bfloat16, transpose_bm=transpose_out, transpose_bm_in=transpose_in)
    if dtype == torch.float8_e4m3fn and arch not in ("gfx938", "gfx946"):
        with pytest.raises(RuntimeError, match="FP8 E4M3 fused BMM requires"):
            fused_bmm(*args, **kwargs)
        return
    result = fused_bmm(*args, **kwargs)
    torch.testing.assert_close(result.cpu(), ref.bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_basic_gemm_tail(arch, dtype):
    from lightop import gemm

    rng = torch.Generator().manual_seed(946)
    x = torch.randint(-3, 4, (17, 128), generator=rng).to(dtype)
    w = torch.randint(-3, 4, (33, 128), generator=rng).to(dtype)
    result = gemm(x.cuda(), w.cuda(), out_dtype=torch.float32)
    torch.testing.assert_close(result.cpu(), x.float() @ w.float().T, atol=0, rtol=0)


def test_gfx946_w8a8_small_m(arch, monkeypatch):
    if arch != "gfx946":
        pytest.skip("requires gfx946")
    from lightop import gemmopt

    monkeypatch.setenv("LIGHTOP_GEMM_W8A8_SMOOTH", "1")
    rng = torch.Generator().manual_seed(946)
    x = torch.randint(-3, 4, (7, 5120), generator=rng, dtype=torch.int8)
    w = torch.randint(-3, 4, (512, 5120), generator=rng, dtype=torch.int8)
    sx = torch.ones(7, 1, device="cuda", dtype=torch.float32)
    sw = torch.ones(512, 1, device="cuda", dtype=torch.float32)
    supported, result = gemmopt.gemm_w8a8_smooth(x.cuda(), w.cuda().T, sx, sw, None, torch.bfloat16)
    assert supported
    torch.testing.assert_close(result.cpu(), (x.float() @ w.float().T).bfloat16(), atol=0, rtol=0)
