# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression coverage for per-source AICC routing in setup.py.

Load the actual writer AST without executing setup() or compiling unrelated
extensions. This checks the compiler commands subsequently consumed by Ninja.
"""

import ast
import os
from pathlib import Path
import shlex
import types

from packaging import version
import pytest


def writer(tmp_path, aicc=True):
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "setup.py").read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_write_ninja_file"
    )
    namespace = {
        "os": os,
        "shlex": shlex,
        "version": version,
        "torch": types.SimpleNamespace(version=types.SimpleNamespace(cuda=None)),
        "IS_HIP_EXTENSION": True,
        "_join_rocm_home": lambda *parts: str(tmp_path.joinpath(*parts)),
        "_is_cuda_file": lambda path: Path(path).suffix in (".cu", ".hip"),
    }
    if aicc:
        binary = tmp_path / "bin/aicc"
        binary.parent.mkdir()
        binary.write_text("stub executable for command-generation checks")
        binary.chmod(0o755)
    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]), str(root / "setup.py"), "exec"
        ),
        namespace,
    )
    return namespace["_write_ninja_file"]


@pytest.mark.parametrize("name", [
    "glm_xt_kda", "glm_xt_mqa", "glm_xt_sparse", "paged_mqa_logits_verify_fp8",
])
def test_compiler_routing_and_llvm_argv(tmp_path, name):
    write = writer(tmp_path)
    target = tmp_path / "build.ninja"
    write(
        str(target),
        [],
        [],
        [],
        ["'-mllvm -enable-num-vgprs-512=true'", "'-I/a path'"],
        [f"{name}.hip", "paged_mqa_logits.hip"],
        ["new.o", "old.o"],
        [],
        None,
        True,
    )
    text = target.read_text()
    assert "build new.o: cuda_compile_aicc " in text
    assert "build old.o: cuda_compile " in text
    flags = dict(
        line.split(" = ", 1)
        for line in text.splitlines()
        if " = " in line and not line.startswith(" ")
    )
    assert shlex.split(flags["aicc_post_cflags"]) == [
        "-mllvm",
        "-enable-num-vgprs-512=true",
        "-I/a path",
    ]
    assert (
        shlex.split(flags["cuda_post_cflags"])[0] == "-mllvm -enable-num-vgprs-512=true"
    )


def test_missing_aicc_fails_before_build(tmp_path):
    write = writer(tmp_path, aicc=False)
    with pytest.raises(RuntimeError, match="require AICC"):
        write(
            str(tmp_path / "build.ninja"),
            [],
            [],
            [],
            [],
            ["glm_xt_kda.cu"],
            ["x.o"],
            [],
            None,
            True,
        )


def test_unrelated_cpu_build_does_not_require_aicc(tmp_path):
    write = writer(tmp_path, aicc=False)
    target = tmp_path / "build.ninja"
    write(str(target), [], [], None, None, ["ordinary.cpp"], ["x.o"], [], None, False)
    assert "cuda_compile_aicc" not in target.read_text()
