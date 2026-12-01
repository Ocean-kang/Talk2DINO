#!/usr/bin/env python3
"""Collect per-seed OVSS metrics and paired Raw/Rich deltas."""
import argparse
import csv
import json
from pathlib import Path


def read_metric(path, benchmark):
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    value = obj.get(benchmark)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seg-results-dir", default="segmentation_results")
    p.add_argument("--summary-dir", required=True)
    p.add_argument("--scales", default="1k 2k 3k 4k 5k 6k 7k 8k 9k 10k")
    p.add_argument("--seeds", default="123 456 789")
    p.add_argument("--benchmarks", default="voc20 context59 coco_stuff ade20k")
    args = p.parse_args()
    seg = Path(args.seg_results_dir)
    out = Path(args.summary_dir)
    scales, seeds, benchmarks = args.scales.split(), [int(x) for x in args.seeds.split()], args.benchmarks.split()
    per_seed = []
    for scale in scales:
        n_images = int(scale[:-1]) * 1000 if scale.endswith("k") else int(scale)
        for seed in seeds:
            for arm in ("raw", "rich"):
                proj = "vitb_mlp_infonce_scale{}_s{}_{}".format(scale, seed, arm)
                result_file = seg / (proj + ".json")
                for benchmark in benchmarks:
                    value = read_metric(result_file, benchmark)
                    per_seed.append({"scale": scale, "num_images": n_images, "seed": seed,
                                     "arm": arm, "benchmark": benchmark,
                                     "miou": "" if value is None else value,
                                     "result_file": str(result_file)})
    write_csv(out / "per_seed_results.csv", per_seed,
              ["scale", "num_images", "seed", "arm", "benchmark", "miou", "result_file"])

    index = {(r["scale"], r["seed"], r["arm"], r["benchmark"]): r["miou"] for r in per_seed}
    paired = []
    for scale in scales:
        n_images = int(scale[:-1]) * 1000 if scale.endswith("k") else int(scale)
        for seed in seeds:
            for benchmark in benchmarks:
                raw = index.get((scale, seed, "raw", benchmark), "")
                rich = index.get((scale, seed, "rich", benchmark), "")
                delta = float(rich) - float(raw) if raw != "" and rich != "" else ""
                paired.append({"scale": scale, "num_images": n_images, "seed": seed,
                               "benchmark": benchmark, "raw_miou": raw,
                               "rich_miou": rich, "rich_minus_raw": delta})
    write_csv(out / "paired_seed_delta.csv", paired,
              ["scale", "num_images", "seed", "benchmark", "raw_miou", "rich_miou", "rich_minus_raw"])

    aggregate = []
    for scale in scales:
        n_images = int(scale[:-1]) * 1000 if scale.endswith("k") else int(scale)
        for benchmark in benchmarks:
            for arm in ("raw", "rich"):
                vals = [float(index[(scale, seed, arm, benchmark)]) for seed in seeds
                        if index.get((scale, seed, arm, benchmark), "") != ""]
                if vals:
                    mean = sum(vals) / len(vals)
                    var = sum((x - mean) ** 2 for x in vals) / max(1, len(vals) - 1)
                    std = var ** 0.5
                else:
                    mean = std = ""
                aggregate.append({"scale": scale, "num_images": n_images,
                                  "benchmark": benchmark, "arm": arm,
                                  "n_seeds": len(vals), "mean_miou": mean, "std_miou": std})
            deltas = [float(r["rich_minus_raw"]) for r in paired
                      if r["scale"] == scale and r["benchmark"] == benchmark and r["rich_minus_raw"] != ""]
            if deltas:
                mean = sum(deltas) / len(deltas)
                var = sum((x - mean) ** 2 for x in deltas) / max(1, len(deltas) - 1)
                std = var ** 0.5
            else:
                mean = std = ""
            aggregate.append({"scale": scale, "num_images": n_images,
                              "benchmark": benchmark, "arm": "rich_minus_raw",
                              "n_seeds": len(deltas), "mean_miou": mean, "std_miou": std})
    write_csv(out / "aggregate_results.csv", aggregate,
              ["scale", "num_images", "benchmark", "arm", "n_seeds", "mean_miou", "std_miou"])
    missing = sum(1 for r in per_seed if r["miou"] == "")
    print("[DONE] wrote summaries to {}".format(out))
    print("[INFO] missing benchmark entries: {} / {}".format(missing, len(per_seed)))


if __name__ == "__main__":
    main()
