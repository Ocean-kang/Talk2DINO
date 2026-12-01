#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

PATTERN = re.compile(r"^subset20k_(10k|12k|14k|16k|18k|20k)_(raw|rich)_seed(\d+)_pamr([01])\.json$")
BENCHMARKS = ("voc20", "context59", "coco_stuff", "ade20k")


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="segmentation_results")
    ap.add_argument("--output-dir", default="outputs/subset20k_scale_sensitivity/summary")
    args = ap.parse_args()
    result_dir, out_dir = Path(args.results_dir), Path(args.output_dir)
    rows = []
    if result_dir.is_dir():
        for path in sorted(result_dir.glob("subset20k_*.json")):
            m = PATTERN.match(path.name)
            if not m:
                continue
            scale, arm, seed, pamr = m.groups()
            data = json.loads(path.read_text(encoding="utf-8"))
            for benchmark in BENCHMARKS:
                if benchmark in data and isinstance(data[benchmark], (int, float)):
                    rows.append({"scale": scale, "scale_k": int(scale[:-1]), "arm": arm, "seed": int(seed), "pamr": int(pamr), "benchmark": benchmark, "miou": float(data[benchmark]), "source_file": path.name})
    if not rows:
        raise SystemExit(f"No matching result JSON found in {result_dir}. Run 06_seg_eval.sh first.")

    fields = ["scale", "scale_k", "arm", "seed", "pamr", "benchmark", "miou", "source_file"]
    write_csv(out_dir / "metrics_per_seed.csv", rows, fields)

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["scale"], r["scale_k"], r["arm"], r["pamr"], r["benchmark"])].append(r["miou"])
    summary = []
    for key, values in sorted(grouped.items()):
        scale, scale_k, arm, pamr, benchmark = key
        summary.append({"scale": scale, "scale_k": scale_k, "arm": arm, "pamr": pamr, "benchmark": benchmark, "n": len(values), "mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0})
    write_csv(out_dir / "metrics_mean_std.csv", summary, ["scale", "scale_k", "arm", "pamr", "benchmark", "n", "mean", "std"])

    by_pair = {}
    for r in rows:
        by_pair[(r["scale"], r["seed"], r["pamr"], r["benchmark"], r["arm"])] = r["miou"]
    delta_rows = []
    for scale in ("10k", "12k", "14k", "16k", "18k", "20k"):
        for seed in sorted({r["seed"] for r in rows}):
            for pamr in sorted({r["pamr"] for r in rows}):
                for benchmark in BENCHMARKS:
                    raw = by_pair.get((scale, seed, pamr, benchmark, "raw"))
                    rich = by_pair.get((scale, seed, pamr, benchmark, "rich"))
                    if raw is not None and rich is not None:
                        delta_rows.append({"scale": scale, "scale_k": int(scale[:-1]), "seed": seed, "pamr": pamr, "benchmark": benchmark, "raw_miou": raw, "rich_miou": rich, "delta_rich_minus_raw": rich - raw})
    write_csv(out_dir / "delta_per_seed.csv", delta_rows, ["scale", "scale_k", "seed", "pamr", "benchmark", "raw_miou", "rich_miou", "delta_rich_minus_raw"])

    delta_group = defaultdict(list)
    for r in delta_rows:
        delta_group[(r["scale"], r["scale_k"], r["pamr"], r["benchmark"])].append(r["delta_rich_minus_raw"])
    delta_summary = []
    for key, values in sorted(delta_group.items()):
        scale, scale_k, pamr, benchmark = key
        delta_summary.append({"scale": scale, "scale_k": scale_k, "pamr": pamr, "benchmark": benchmark, "n": len(values), "mean_delta": statistics.mean(values), "std_delta": statistics.stdev(values) if len(values) > 1 else 0.0})
    write_csv(out_dir / "delta_mean_std.csv", delta_summary, ["scale", "scale_k", "pamr", "benchmark", "n", "mean_delta", "std_delta"])

    print(f"[SAVED] {out_dir / 'metrics_per_seed.csv'} ({len(rows)} rows)")
    print(f"[SAVED] {out_dir / 'metrics_mean_std.csv'} ({len(summary)} groups)")
    print(f"[SAVED] {out_dir / 'delta_mean_std.csv'} ({len(delta_summary)} groups)")


if __name__ == "__main__":
    main()
