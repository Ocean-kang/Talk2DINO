#!/usr/bin/env python3
"""Collect per-seed OVSS results and paired ablation deltas."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ARMS = ["raw", "ecsd", "cocu_no_gate", "clip_t022", "clip_t024", "clip_t026"]
BENCHMARKS = ["voc20", "context59", "coco_stuff", "ade20k"]
SEEDS = [123, 456, 789]

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--require-three-seeds", action="store_true")
    args = p.parse_args()
    out = Path(args.output_dir).resolve()
    seg_root = out / "segmentation" / "pamr0"
    records = []
    missing = []
    for seed in SEEDS:
        for arm in ARMS:
            for bench in BENCHMARKS:
                path = seg_root / f"seed_{seed}" / arm / bench / "result.json"
                if not path.is_file():
                    missing.append(str(path))
                    continue
                d = json.loads(path.read_text(encoding="utf-8"))
                if int(d["seed"]) != seed or d["arm"] != arm or d["benchmark"] != bench or int(d["pamr"]) != 0:
                    raise SystemExit(f"Metadata mismatch in {path}: {d}")
                value = float(d["miou"])
                if not math.isfinite(value):
                    raise SystemExit(f"Non-finite mIoU in {path}")
                records.append({"pamr": 0, "seed": seed, "arm": arm,
                                "benchmark": bench, "miou": value, "result_file": str(path)})

    write_csv(out / "seg_per_seed.csv", records,
              ["pamr", "seed", "arm", "benchmark", "miou", "result_file"])

    summary = []
    paired = []
    lookup = {(r["seed"], r["arm"], r["benchmark"]): r["miou"] for r in records}
    for arm in ARMS:
        for bench in BENCHMARKS:
            vals = [lookup[(s, arm, bench)] for s in SEEDS if (s, arm, bench) in lookup]
            row = {
                "arm": arm, "benchmark": bench, "n": len(vals),
                "mean_miou": statistics.mean(vals) if vals else "",
                "std_miou": statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else ""),
                "min_miou": min(vals) if vals else "",
                "max_miou": max(vals) if vals else "",
            }
            for control in ["ecsd", "cocu_no_gate", "raw"]:
                deltas = [
                    lookup[(s, arm, bench)] - lookup[(s, control, bench)]
                    for s in SEEDS
                    if (s, arm, bench) in lookup and (s, control, bench) in lookup
                ] if arm != control else [0.0 for s in SEEDS if (s, arm, bench) in lookup]
                row[f"delta_vs_{control}_mean"] = statistics.mean(deltas) if deltas else ""
                row[f"delta_vs_{control}_std"] = statistics.stdev(deltas) if len(deltas) > 1 else (0.0 if deltas else "")
            summary.append(row)

    write_csv(out / "three_seed_summary.csv", summary,
              ["arm", "benchmark", "n", "mean_miou", "std_miou", "min_miou", "max_miou",
               "delta_vs_ecsd_mean", "delta_vs_ecsd_std",
               "delta_vs_cocu_no_gate_mean", "delta_vs_cocu_no_gate_std",
               "delta_vs_raw_mean", "delta_vs_raw_std"])

    for arm in ARMS:
        if arm in ["ecsd", "cocu_no_gate", "raw"]:
            continue
        for bench in BENCHMARKS:
            for seed in SEEDS:
                key = (seed, arm, bench)
                if key not in lookup:
                    continue
                for control in ["ecsd", "cocu_no_gate", "raw"]:
                    ckey = (seed, control, bench)
                    if ckey in lookup:
                        paired.append({
                            "seed": seed, "benchmark": bench, "arm": arm,
                            "control": control, "miou": lookup[key],
                            "control_miou": lookup[ckey],
                            "delta": lookup[key] - lookup[ckey],
                        })
    write_csv(out / "paired_seed_deltas.csv", paired,
              ["seed", "benchmark", "arm", "control", "miou", "control_miou", "delta"])

    if missing:
        print(f"[collect] {len(records)} results present; {len(missing)} missing")
        for m in missing[:20]:
            print("[MISSING]", m)
        if args.require_three_seeds:
            raise SystemExit("Three-seed result set is incomplete.")
    else:
        print(f"[collect] complete: {len(records)} results, 6 arms x 3 seeds x 4 benchmarks")
    print(f"[collect] {out / 'three_seed_summary.csv'}")

if __name__ == "__main__":
    main()
