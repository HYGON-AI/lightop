# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check the real setup helpers without invoking setuptools or hipifying sources."""
import ast
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

import pytest
from packaging import version


def _setup_source(setup):
    if setup.is_file():
        return setup.read_text(encoding="utf-8")

    # A sparse test/ checkout may still have the build script in its local Git objects.
    # Never fetch code or substitute a different revision for the one under test.
    root = setup.parent
    if (root / ".git").exists() and shutil.which("git"):
        result = subprocess.run(
            ["git", "cat-file", "blob", "HEAD:setup.py"], cwd=root,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
            capture_output=True, encoding="utf-8",
        )
        if result.returncode == 0:
            return result.stdout
    pytest.skip("HIPCC build tests require setup.py, which is not part of the installed wheel")


@pytest.fixture(scope="module")
def build():
    setup = Path(__file__).resolve().parents[2] / "setup.py"
    tree = ast.parse(_setup_source(setup), filename=str(setup))
    names = {"_offload_arch_flags", "_write_ninja_file", "_is_cuda_file",
             "_join_rocm_home", "_get_pytorch_version_int"}
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and (node.name in names or node.name.startswith("_get_rocm_arch_flags"))]
    scope = dict(os=os, List=List, Optional=Optional, version=version, IS_HIP_EXTENSION=True,
                 ROCM_HOME="/opt/dtk", torch=SimpleNamespace(__version__="2.13.0+hip",
                                                             version=SimpleNamespace(cuda=None)))
    exec(compile(tree, str(setup), "exec"), scope)
    return scope


GROUPS = [("_get_rocm_arch_flags", 1024), ("_get_rocm_arch_flags_marlin_w4a8", 512),
          ("_get_rocm_arch_flags_marlin_w4a16", 256)]


@pytest.mark.parametrize("dtk", [25042, 2604, 2610, 2704])
def test_defaults(build, monkeypatch, dtk):
    monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
    monkeypatch.setitem(build, "dtk_version", dtk)
    for name, threads in GROUPS:
        targets = ["gfx928", "gfx936"]
        if threads != 1024 or dtk == 25042:
            targets = ["gfx906", "gfx926"] + targets
        if dtk != 25042:
            targets.append("gfx938")
        if dtk in (2610, 2704):
            targets.append("gfx92a")
        flags = build[name]()
        assert [f for f in flags if f.startswith("--offload-arch=")] == [
            f"--offload-arch={t}" for t in targets]
        assert f"--gpu-max-threads-per-block={threads}" in flags


@pytest.mark.parametrize("targets", ["gfx946", "gfx936; gfx946"])
@pytest.mark.parametrize("name,threads", GROUPS)
def test_explicit_ninja(build, monkeypatch, tmp_path, targets, name, threads):
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", targets)
    monkeypatch.setitem(build, "dtk_version", 27041)
    assert build["_get_pytorch_version_int"]() == 330
    ninja = tmp_path / "build.ninja"
    build["_write_ninja_file"](ninja, [], [], [], build[name](), ["probe.hip"],
                               ["probe.o"], None, None, True)
    text = ninja.read_text()
    assert "nvcc = /opt/dtk/bin/hipcc" in text and "build probe.o: cuda_compile" in text
    assert [f for f in text.split() if f.startswith("--offload-arch=")] == [
        f"--offload-arch={t.strip()}" for t in targets.split(";")]
    assert f"--gpu-max-threads-per-block={threads}" in text


@pytest.mark.parametrize("targets", ["gfx946", "gfx936;gfx946:xnack-", "gfx936;", ""])
def test_invalid_request(build, monkeypatch, targets):
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", targets)
    monkeypatch.setitem(build, "dtk_version", 26101)
    for name, _ in GROUPS:
        with pytest.raises(ValueError):
            build[name]()
