#!/usr/bin/env python3
# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0
"""Summarize results/val_bpb.csv: mean +/- sd val BPB per solution (lower is
better), sorted best-first. Reproduces the table in the README. Stdlib only."""
import argparse
import collections
import csv
import statistics
from pathlib import Path

# Display order + which labels are "ours" (code shipped in solutions/).
OURS = {"vanilla_transformer", "optimized_from_vanilla", "optimized_from_karpathy"}
DEFAULT_CSV = Path(__file__).resolve().parent / "results" / "val_bpb.csv"


def load(path):
    by_label = collections.defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_label[row["label"]].append(float(row["val_bpb"]))
    return by_label


def summarize(by_label):
    rows = []
    for label, vals in by_label.items():
        n = len(vals)
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if n > 1 else 0.0
        rows.append((mean, sd, n, label))
    rows.sort()  # ascending mean = best first (lower BPB is better)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV, help="Path to val_bpb.csv")
    args = ap.parse_args()
    rows = summarize(load(args.csv))
    print(f"{'solution':30s} {'src':5s} {'n':>2s}  {'mean BPB':>9s}  {'sd':>7s}")
    for mean, sd, n, label in rows:
        src = "ours" if label in OURS else "ref"
        print(f"{label:30s} {src:5s} {n:2d}  {mean:9.4f}  {sd:7.4f}")


def _selfcheck():
    """One runnable check: the three README numbers reproduce from the CSV."""
    by_label = load(DEFAULT_CSV)
    expected = {
        "vanilla_transformer": 1.0587,
        "optimized_from_vanilla": 0.9344,
        "optimized_from_karpathy": 0.9109,
    }
    for label, want in expected.items():
        got = round(statistics.mean(by_label[label]), 4)
        assert got == want, f"{label}: got {got}, README says {want}"
    print("selfcheck OK:", expected)


if __name__ == "__main__":
    import sys
    if "--selfcheck" in sys.argv:
        _selfcheck()
    else:
        main()
