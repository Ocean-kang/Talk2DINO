#!/usr/bin/env python3
"""Collect paired full-MSCOCO14 Raw Baseline vs Hybrid OVSS results."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def read_json(path: Path):
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="outputs/full_mscoco14_ocagrp")
    p.add_argument("--weights-dir", default="weights")
    p.add_argument("--seg-results-dir", default="segmentation_results")
    p.add_argument("--seeds", default="123")
    p.add_argument("--arms", default="raw hybrid")
    p.add_argument("--benchmarks", default="voc20 context59 coco_stuff ade20k")
    p.add_argument("--pamr", default="0")
    args = p.parse_args()

    root = Path(args.root)
    weights_dir = Path(args.weights_dir)
    seg_dir = Path(args.seg_results_dir)
    seeds = args.seeds.split()
    arms = args.arms.split()
    benchmarks = ["context59" if x == "pc59" else x for x in args.benchmarks.split()]

    per_run = []
    metrics = {}
    for seed in seeds:
        for arm in arms:
            weight_name = f"vitb_mlp_infonce_full14_s{seed}_{arm}"
            result = read_json(seg_dir / f"{weight_name}.json")
            row = {
                "seed": seed,
                "arm": arm,
                "weight_name": weight_name,
                "weight_exists": (weights_dir / f"{weight_name}.pth").is_file(),
                "pamr": args.pamr,
            }
            for benchmark in benchmarks:
                value = as_float(result.get(benchmark))
                row[benchmark + "_mIoU"] = "" if value is None else value
                metrics[(seed, arm, benchmark)] = value
            per_run.append(row)

    per_fields = ["seed", "arm", "weight_name", "weight_exists", "pamr"] + [x + "_mIoU" for x in benchmarks]
    write_csv(root / "summary" / "per_seed_results.csv", per_run, per_fields)

    paired = []
    for seed in seeds:
        row = {"seed": seed}
        for benchmark in benchmarks:
            raw = metrics.get((seed, "raw", benchmark))
            hybrid = metrics.get((seed, "hybrid", benchmark))
            row[benchmark + "_raw_mIoU"] = "" if raw is None else raw
            row[benchmark + "_hybrid_mIoU"] = "" if hybrid is None else hybrid
            row[benchmark + "_delta_hybrid_minus_raw"] = "" if raw is None or hybrid is None else hybrid - raw
        paired.append(row)
    paired_fields = ["seed"]
    for benchmark in benchmarks:
        paired_fields.extend([
            benchmark + "_raw_mIoU",
            benchmark + "_hybrid_mIoU",
            benchmark + "_delta_hybrid_minus_raw",
        ])
    write_csv(root / "summary" / "paired_seed_delta.csv", paired, paired_fields)

    aggregate = []
    for arm in arms:
        row = {"arm": arm}
        for benchmark in benchmarks:
            values = [metrics.get((seed, arm, benchmark)) for seed in seeds]
            values = [x for x in values if x is not None]
            row[benchmark + "_mean_mIoU"] = statistics.mean(values) if values else ""
            row[benchmark + "_std_mIoU"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
            row[benchmark + "_n"] = len(values)
        aggregate.append(row)

    delta = {"arm": "hybrid_minus_raw"}
    for benchmark in benchmarks:
        values = []
        for seed in seeds:
            raw = metrics.get((seed, "raw", benchmark))
            hybrid = metrics.get((seed, "hybrid", benchmark))
            if raw is not None and hybrid is not None:
                values.append(hybrid - raw)
        delta[benchmark + "_mean_mIoU"] = statistics.mean(values) if values else ""
        delta[benchmark + "_std_mIoU"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
        delta[benchmark + "_n"] = len(values)
    aggregate.append(delta)

    agg_fields = ["arm"]
    for benchmark in benchmarks:
        agg_fields.extend([benchmark + "_mean_mIoU", benchmark + "_std_mIoU", benchmark + "_n"])
    write_csv(root / "summary" / "aggregate_results.csv", aggregate, agg_fields)

    print(f"[DONE] {root / 'summary' / 'per_seed_results.csv'}")
    print(f"[DONE] {root / 'summary' / 'paired_seed_delta.csv'}")
    print(f"[DONE] {root / 'summary' / 'aggregate_results.csv'}")


if __name__ == "__main__":
    main()
