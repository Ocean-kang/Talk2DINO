#!/usr/bin/env python3
"""Collect segmentation result snapshots from this experiment's isolated output tree."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    root = Path(args.output_dir) / "segmentation"
    rows = []
    if root.exists():
        for path in sorted(root.glob("pamr*/seed_*/*/*/result.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append({
                "pamr": int(data["pamr"]),
                "seed": int(data["seed"]),
                "arm": data["arm"],
                "benchmark": data["benchmark"],
                "miou": float(data["miou"]),
                "result_file": str(path),
            })
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_seed = out / "seg_per_seed.csv"
    with per_seed.open("w", newline="", encoding="utf-8") as f:
        fields = ["pamr", "seed", "arm", "benchmark", "miou", "result_file"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}
    for row in rows:
        key = (row["pamr"], row["arm"], row["benchmark"])
        grouped.setdefault(key, []).append(row["miou"])
    summaries = []
    for (pamr, arm, benchmark), values in sorted(grouped.items()):
        summaries.append({
            "pamr": pamr,
            "arm": arm,
            "benchmark": benchmark,
            "n": len(values),
            "mean_miou": statistics.mean(values),
            "std_miou": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min_miou": min(values),
            "max_miou": max(values),
        })
    summary_path = out / "seg_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["pamr", "arm", "benchmark", "n", "mean_miou", "std_miou", "min_miou", "max_miou"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print("[collect] {} segmentation results -> {} and {}".format(len(rows), per_seed, summary_path))


if __name__ == "__main__":
    main()
