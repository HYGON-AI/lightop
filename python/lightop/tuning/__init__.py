# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Select measured GEMM configurations for the GPU executing the operation."""

import csv
import os
from functools import lru_cache
from pathlib import Path

from ..utils import resource_path


_LIGHTOP_TYPES = {"w8a8_outer_nobias": ("i8_r", "bf16_r", "i32_r"),
                  "mhc_projection": ("bf16_r", "f32_r", "f32_r")}


@lru_cache(maxsize=128)
def _device_profile(index):
    import torch

    props = torch.cuda.get_device_properties(index)
    return props.gcnArchName.partition(":")[0], props.multi_processor_count


def _profile(device):
    import torch

    if device is None:
        index = torch.cuda.current_device()
    elif isinstance(device, int):
        index = device
    else:
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
    return _device_profile(index)


@lru_cache(maxsize=32)
def _table(arch, cu):
    override = os.getenv("LIGHTOP_GEMM_CONFIG")
    if not override and (arch, cu) == ("gfx936", 80):
        override = os.getenv("LIGHTOP_GFX936_GEMM_CONFIG")
    path = Path(override or resource_path("configs", "GEMM_Tunning", f"{arch}_gemm.csv"))
    if not override and not path.is_file():
        return None, {}
    choices = {}
    with path.open(newline="") as source:
        reader = csv.DictReader(source, strict=True)
        header = set(reader.fieldnames or ())
        legacy = not ({"arch", "cu_count"} & header)
        if legacy and not override:
            raise ValueError(f"Missing architecture and CU count in {path}")
        for row in reader:
            if legacy:
                # The old unqualified X3 table was tuned exclusively on this device.
                if (arch, cu) != ("gfx936", 80):
                    continue
            elif row["arch"] != arch or int(row["cu_count"]) != cu:
                continue
            # Consumer-specific qualifiers must be implemented before they can be selected.
            if any(row.get(field) for field in (
                "lib_build", "weight_type", "c_type", "d_type", "ldd", "stride_a",
                "stride_b", "stride_c", "stride_d", "scale_mode", "epilogue", "workspace_bytes",
            )):
                continue
            backend = row["backend"]
            if backend == "rocblas":
                # Older externally supplied tables may contain native rocBLAS rows.
                continue
            if backend not in ("lightop_lt", "lightop_asm"):
                raise ValueError(f"Unknown GEMM backend {backend!r} in {path}")
            m, n, k = (int(row[x]) for x in ("m", "n", "k"))
            if legacy:
                dtype = row.get("input_type") or "i8_r"
                if dtype not in ("i8_r", "bf16_r"):
                    continue
                op = "mhc_projection" if dtype == "bf16_r" else "w8a8_outer_nobias"
            else:
                op = row["op"]
                if op not in _LIGHTOP_TYPES:
                    continue
                if (row["input_type"], row["output_type"], row["compute_type"]) != _LIGHTOP_TYPES[op]:
                    continue
                # Both call sites use a single packed TN GEMM in native BLAS order.
                if (row["transA"], row["transB"]) != ("T", "N") or (
                    int(row["batch_count"]), float(row["alpha"]), float(row["beta"]),
                    int(row["lda"]), int(row["ldb"]), int(row["ldc"])
                ) != (1, 1, 0, k, k, n):
                    continue
            key = op, m, n, k
            if key in choices:
                raise ValueError(f"Duplicate GEMM configuration for {arch}/{cu} {key} in {path}")
            choices[key] = ("lt" if backend == "lightop_lt" else "asm", int(row["solution"]))
    return path, choices


def gemm_config_path(device=None):
    return _table(*_profile(device))[0]


def scaled_w8a8_solution(m, n, k, device):
    return _table(*_profile(device))[1].get(("w8a8_outer_nobias", m, n, k))


def bf16_mhc_solution(rows, k, device=None):
    entry = _table(*_profile(device))[1].get(("mhc_projection", rows, 48, k))
    return entry[1] if entry and entry[0] == "lt" else -1
