#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rank GPU kernel time in per-worker Chrome/Kineto traces; emit JSON lines."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re


def gpu_windows(events, step):
    by_track = defaultdict(list)
    for event in events:
        if event.get("cat") == "gpu_user_annotation" and step.search(event["name"]):
            by_track[event["pid"], event["tid"]].append((event["ts"], event["ts"] + event["dur"]))
    # The furthest end among ranges starting before a kernel handles nested ranges.
    windows = {}
    for track, intervals in by_track.items():
        starts, ends = [], []
        for start, end in sorted(intervals):
            starts.append(start)
            ends.append(max(end, ends[-1]) if ends else end)
        windows[track] = starts, ends
    return windows


def hotspots(path, kernel, step):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        trace = json.load(source)
    events = [e for e in (trace["traceEvents"] if isinstance(trace, dict) else trace)
              if e.get("ph") == "X"]
    windows = gpu_windows(events, step) if step else {}
    if step and not windows:
        raise ValueError(f"{path}: no matching GPU annotation; inspect the full trace without --step")
    totals = {}
    for e in events:
        if e.get("cat") != "kernel" or not kernel.search(e["name"]):
            continue
        track = e["pid"], e["tid"]
        if step:
            starts, ends = windows.get(track, ((), ()))
            i = bisect_right(starts, e["ts"]) - 1
            if i < 0 or e["ts"] + e["dur"] > ends[i]:
                continue
        key = e.get("args", {}).get("device", e["pid"]), e["name"]
        if key not in totals:
            totals[key] = dict(device=key[0], kernel=e["name"], calls=0, total_us=0,
                               example=dict(ts_us=e["ts"], track=track,
                                            correlation=e.get("args", {}).get("correlation")))
        row = totals[key]
        row["calls"] += 1
        row["total_us"] += e["dur"]
    for row in totals.values():
        row["mean_us"] = row["total_us"] / row["calls"]
    return sorted(totals.values(), key=lambda row: row["total_us"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="one worker per .json or .json.gz")
    parser.add_argument("--kernel", type=re.compile, default=re.compile(""), help="kernel name regex")
    parser.add_argument("--step", type=re.compile, help="GPU annotation regex; same-track kernels only")
    parser.add_argument("--limit", type=int, default=20, help="maximum families per trace")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    for path in args.traces:
        try:
            rows = hotspots(path, args.kernel, args.step)
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(dict(trace=str(path), hotspots=rows[:args.limit]), ensure_ascii=False))


if __name__ == "__main__":
    main()
