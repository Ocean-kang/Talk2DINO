#!/usr/bin/env python3
"""Collect per-seed OVSS metrics and report mean/std across training seeds."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

ARMS = ("raw", "rich", "rich_weaken", "rich_diversity", "diversity")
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
        match = EPOCH_PATTERN.search(line)
        if match:
            matches.append((int(match.group(1)) + 1, float(match.group(2)), float(match.group(3))))
    if not matches:
        return "", "", ""
    return matches[-1]


def load_metrics(path):
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric(values):
    out = []
    for value in values:
        try:
            number = float(value)
            if math.isfinite(number):
                out.append(number)
        except (TypeError, ValueError):
            pass
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/subset5k_caption_diversity")
    parser.add_argument("--seg-root", default="outputs/subset5k_caption_diversity/segmentation")
    parser.add_argument("--seg-results-dir", default="segmentation_results",
                        help="Fallback to the repository evaluator's global metrics directory.")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--weight-tag", default="subset5kdiv")
    parser.add_argument("--seeds", default="123 456 789")
    parser.add_argument("--arms", default="raw rich rich_weaken rich_diversity diversity")
    parser.add_argument("--benchmarks", default="voc20 context59 coco_stuff ade20k")
    args = parser.parse_args()

    root = Path(args.root)
    seg_root = Path(args.seg_root)
    seg_results = Path(args.seg_results_dir)
    weights_dir = Path(args.weights_dir)
    seeds = [int(x) for x in args.seeds.split()]
    arms = args.arms.split()
    benchmarks = ["context59" if x == "pc59" else x for x in args.benchmarks.split()]

    per_run = []
    for seed in seeds:
        for arm in arms:
            weight_name = "vitb_mlp_infonce_{}_{}_s{}".format(args.weight_tag, arm, seed)
            weight_path = weights_dir / (weight_name + ".pth")
            log_path = root / "logs" / "train_{}_seed{}.log".format(arm, seed)
            epoch, train_loss, val_loss = parse_final_losses(log_path)
            row = {
                "arm": arm,
                "seed": seed,
                "weight_name": weight_name,
                "weight_exists": weight_path.is_file(),
                "final_epoch": epoch,
                "final_train_loss": train_loss,
                "final_val_loss": val_loss,
            }
            for benchmark in benchmarks:
                metric_path = seg_root / "seed_{}".format(seed) / arm / benchmark / "metrics.json"
                if not metric_path.is_file():
                    metric_path = seg_results / (weight_name + ".json")
                metrics = load_metrics(metric_path)
                row[benchmark + "_mIoU"] = metrics.get(benchmark, "")
                row[benchmark + "_metric_file"] = str(metric_path) if metric_path.is_file() else ""
            per_run.append(row)

    summary = []
    for arm in arms:
        rows = [r for r in per_run if r["arm"] == arm]
        item = {"arm": arm, "num_seeds": len(rows)}
        for benchmark in benchmarks:
            vals = numeric([r[benchmark + "_mIoU"] for r in rows])
            item[benchmark + "_mean"] = statistics.mean(vals) if vals else ""
            item[benchmark + "_std"] = statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else "")
            item[benchmark + "_n"] = len(vals)
        summary.append(item)

    out_dir = root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "per_seed_results.csv", per_run)
    write_csv(out_dir / "segmentation_mean_std.csv", summary)
    (out_dir / "segmentation_summary.json").write_text(
        json.dumps({"per_seed": per_run, "mean_std": summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[DONE] saved:")
    print("  {}".format(out_dir / "per_seed_results.csv"))
    print("  {}".format(out_dir / "segmentation_mean_std.csv"))


if __name__ == "__main__":
    main()
