#!/usr/bin/env python3
"""Merge measured LightOP GEMM winners into one architecture table."""
import argparse
import csv
from decimal import Decimal
import fcntl
import os
from pathlib import Path
import re
import tempfile


# backend and solution are results. op describes semantics, including scaling/epilogue.
KEY = ("cu_count", "op", "m", "n", "k", "input_type", "output_type",
       "compute_type", "transA", "transB", "batch_count", "alpha", "beta",
       "lda", "ldb", "ldc")
REQUIRED = {"arch", "backend", "solution", *KEY}
OPTIONAL_CONTRACT = ("weight_type", "c_type", "d_type", "ldd", "stride_a", "stride_b",
                     "stride_c", "stride_d", "scale_mode", "epilogue", "workspace_bytes", "lib_build")
INTEGERS = {"cu_count", "m", "n", "k", "batch_count", "lda", "ldb", "ldc", "ldd",
            "stride_a", "stride_b", "stride_c", "stride_d", "workspace_bytes"}


def key_value(row, field):
    value = row[field].strip()
    if field in INTEGERS:
        return int(value)
    if field in ("alpha", "beta"):
        number = Decimal(value)
        if not number.is_finite():
            raise ValueError("alpha and beta must be finite")
        return number
    return value


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not REQUIRED.issubset(fields):
            raise ValueError(f"{path}: invalid header, required columns: {sorted(REQUIRED)}")
        rows = list(reader)
        for row in rows:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}: row length differs from header")
        return fields, rows


def index_rows(rows, arch, key):
    result = {}
    for row in rows:
        if row["backend"].strip() == "rocblas":
            raise ValueError("store native rocBLAS overrides next to the service launch script")
        if row["arch"] != arch or any(not row[k].strip() for k in REQUIRED):
            raise ValueError(f"incomplete row or different architecture: {row}")
        if any(int(row[k]) <= 0 for k in ("cu_count", "m", "n", "k", "batch_count", "lda", "ldb", "ldc")):
            raise ValueError("dimensions, leading dimensions and CU count must be positive")
        if int(row["solution"]) < 0 or any(not row[k].strip() for k in key):
            raise ValueError("invalid solution or incomplete dispatch key")
        if int(row["batch_count"]) > 1 and not all(s in key for s in ("stride_a", "stride_b", "stride_c", "stride_d")):
            raise ValueError("batched GEMM needs all four operand strides in the key")
        signature = tuple(key_value(row, k) for k in key)
        if signature in result:
            raise ValueError(f"duplicate dispatch key: {signature}")
        result[signature] = row
    return result


def merge(root, winners, arch, replace, apply, extra_keys):
    if not re.fullmatch(r"gfx[0-9][a-z0-9]*", arch):
        raise ValueError(f"invalid architecture: {arch}")
    fields, incoming = read_rows(winners)
    key = (*KEY, *(k for k in OPTIONAL_CONTRACT if k in fields), *extra_keys)
    if any(k not in fields or k in ("backend", "solution") for k in extra_keys):
        raise ValueError("extra key must be an operand/contract field in the CSV")
    candidates = index_rows(incoming, arch, key)
    if not candidates:
        raise ValueError("no measured rows")
    folder = root / "configs" / "GEMM_Tunning"
    dest = folder / f"{arch}_gemm.csv"
    def update():
        columns, existing = read_rows(dest) if dest.exists() else (fields, [])
        if set(columns) != set(fields):
            raise ValueError("headers differ; migrate the schema explicitly")
        table = index_rows(existing, arch, key)
        added = changed = same = 0
        for signature, row in candidates.items():
            previous = table.get(signature)
            if previous == row:
                same += 1
                continue
            if previous is None:
                added += 1
            elif not replace:
                raise ValueError(f"existing winner for {signature}; review evidence before --replace")
            else:
                changed += 1
            table[signature] = row
        if apply and (added or changed):
            with tempfile.NamedTemporaryFile(dir=folder, mode="w", newline="", encoding="utf-8", delete=False) as tmp:
                pending = Path(tmp.name)
                try:
                    writer = csv.DictWriter(tmp, columns, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(table.values())
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    mode = dest.stat().st_mode if dest.exists() else winners.stat().st_mode
                    pending.chmod(mode & 0o666)
                    os.replace(pending, dest)
                finally:
                    pending.unlink(missing_ok=True)
        print(f"{dest}: add={added} replace={changed} identical={same} apply={apply}")
    if not apply:
        return update()
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        update()
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--winners", required=True, type=Path)
    parser.add_argument("--extra-key", action="append", default=[], help="additional dispatch column (repeatable)")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--apply", action="store_true", help="write the table; default is preview only")
    args = parser.parse_args()
    merge(args.repo, args.winners, args.arch, args.replace, args.apply, args.extra_key)
