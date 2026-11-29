"""Summarize calibration result files into comparison tables.

Usage: python summarize.py local
Compares the local scaled re-run against the original deployment-budget run.
"""

import json
import glob
import sys


def load(path):
    return [json.loads(line) for line in open(path)]


def table(recs, title):
    print(f"\n{title}")
    by_config = {}
    for r in recs:
        if "error" in r:
            print(f"  {r['spec']:14s} {r['config']:18s} ERROR {r['error']}")
            continue
        by_config.setdefault(r["config"], []).append(r)
    for c, rs in sorted(by_config.items()):
        match = sum(1 for r in rs if r["match"])
        total = len(rs)
        tot = sum(r["time"] for r in rs)
        mb = max(r["build"] for r in rs)
        mbin = max(r["bins"] for r in rs)
        caps = sum(r["bound_caps"] for r in rs)
        print(
            f"  {c:18s} {match:3d}/{total:<3d} time={tot:7.1f}s "
            f"max_build={mb:6.1f}s max_bins={mbin:4d} caps={caps}"
        )


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "local"
    if which == "local":
        table(load("experiments/gelu_calibration/results/local-final-b75-h8.jsonl"),
              "Local scaled re-run: final config, 21 specs, budgets x 0.8")
        table(load("experiments/gelu_calibration/results/local-sweep.jsonl"),
              "Local scaled re-run: 11 config sweep, 9 GELU specs, budgets x 0.8")
        table(load("experiments/gelu_calibration/results/local-relu-baseline.jsonl"),
              "Local scaled re-run: ReLU anchor, 12 specs, budgets x 0.8")
        table(load("experiments/gelu_calibration/results/local-budget-floor.jsonl"),
              "Local scaled re-run: budget floor probe, budgets x 0.8")
    else:
        table(load("experiments/gelu_calibration/results/final-b75-h8.jsonl"),
              "Original run: final config, 21 specs, deployment budgets")


if __name__ == "__main__":
    main()
