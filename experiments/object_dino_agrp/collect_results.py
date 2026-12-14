#!/usr/bin/env python3
"""Collect per-seed losses and segmentation mIoU for OC-AGRP runs."""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
EPOCH_PATTERN = re.compile(
    r"Epoch\s+(\d+):\s*train_loss=(?:tensor\()?\s*(" + FLOAT +
    r")\)?\s*-\s*val_loss=(?:tensor\()?\s*(" + FLOAT + r")\)?"
)


def parse_final_losses(path):
    path = Path(path)
    if not path.is_file():
        return "", "", ""
    matches = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = EPOCH_PATTERN.search(line)
        if m:
            matches.append((int(m.group(1)) + 1, float(m.group(2)), float(m.group(3))))
    return matches[-1] if matches else ("", "", "")


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def find_miou(value, benchmark):
    """Find a benchmark-specific mIoU without mistaking another dataset's score."""
    if not isinstance(value, dict):
        return ""
    benchmark_aliases = {benchmark.lower(), benchmark.replace("_", "").lower()}
    for key, item in value.items():
        if str(key).lower() in benchmark_aliases:
            if isinstance(item, (int, float)):
                return float(item)
            if isinstance(item, dict):
                for subkey in ("mIoU", "miou", "mean_iou", "meanIoU"):
                    if isinstance(item.get(subkey), (int, float)):
                        return float(item[subkey])
        if isinstance(item, dict):
            result = find_miou(item, benchmark)
            if result != "":
                return result
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/object_dino_agrp")
    parser.add_argument("--weight-tag", default="ocagrp")
    parser.add_argument("--modes", default="baseline distributed_qkv")
    parser.add_argument("--seeds", default="123")
    parser.add_argument("--benchmarks", default="voc20 context59 coco_stuff ade20k")
    parser.add_argument("--pamr", default="0")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--seg-results-dir", default="segmentation_results")
    args = parser.parse_args()

    root = Path(args.root)
    modes = args.modes.split()
    seeds = [int(x) for x in args.seeds.split()]
    benchmarks = ["context59" if x == "pc59" else x for x in args.benchmarks.split()]
    rows = []
    for mode in modes:
        for seed in seeds:
            suffix = "{}_{}_s{}".format(args.weight_tag, mode, seed)
            weight_name = "vitb_mlp_infonce_" + suffix
            log = root / "logs" / "train_{}_s{}.log".format(mode, seed)
            epoch, train_loss, val_loss = parse_final_losses(log)
            weight_path = Path(args.weights_dir) / (weight_name + ".pth")
            metrics_path = Path(args.seg_results_dir) / (weight_name + ".json")
            metrics = load_json(metrics_path)
            row = {
                "mode": mode,
                "seed": seed,
                "weight_name": weight_name,
                "weight_exists": weight_path.is_file(),
                "final_epoch": epoch,
                "final_train_loss": train_loss,
                "final_val_loss": val_loss,
                "pamr": args.pamr,
                "metrics_file": str(metrics_path),
            }
            for benchmark in benchmarks:
                row[benchmark + "_mIoU"] = find_miou(metrics, benchmark)
            rows.append(row)

    root.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["mode", "seed", "weight_name"]
    per_seed_path = root / "per_seed_results.csv"
    with per_seed_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_fields = ["mode", "num_seeds"]
    for benchmark in benchmarks:
        summary_fields.extend([benchmark + "_mean", benchmark + "_std"])
    summary_rows = []
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        row = {"mode": mode, "num_seeds": len(subset)}
        for benchmark in benchmarks:
            values = [float(r[benchmark + "_mIoU"]) for r in subset
                      if r[benchmark + "_mIoU"] not in ("", None)]
            row[benchmark + "_mean"] = statistics.mean(values) if values else ""
            row[benchmark + "_std"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
        summary_rows.append(row)
    summary_path = root / "segmentation_mean_std.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("[SAVED] {}".format(per_seed_path))
    print("[SAVED] {}".format(summary_path))
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
