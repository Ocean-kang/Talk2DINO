#!/usr/bin/env python3
"""Collect per-seed segmentation metrics under this experiment's outputs."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seg-root", default=None)
    p.add_argument("--summary-tag", default="")
    p.add_argument("--seeds", default="123")
    p.add_argument("--arms", default="raw ecsd cocu_no_gate clip_t026")
    p.add_argument("--benchmarks", default="voc20 context59 coco_stuff ade20k")
    p.add_argument("--pamr", type=int, default=0)
    a = p.parse_args()
    root = Path(a.seg_root) if a.seg_root else (Path(a.out_dir) / "segmentation")
    root = root / f"pamr{a.pamr}"
    seeds, arms = a.seeds.split(), a.arms.split()
    benchmarks = ["context59" if x == "pc59" else x for x in a.benchmarks.split()]
    rows, lookup = [], {}
    for seed in seeds:
        for arm in arms:
            row = {"seed": seed, "arm": arm}
            for benchmark in benchmarks:
                path = root / f"seed_{seed}" / arm / benchmark / "result.json"
                if path.is_file():
                    value = json.loads(path.read_text(encoding="utf-8"))
                    miou = float(value["miou"])
                    row[f"{benchmark}_mIoU"] = miou
                    lookup[(seed, arm, benchmark)] = miou
                else:
                    row[f"{benchmark}_mIoU"] = ""
            rows.append(row)
    fields = ["seed", "arm"] + [f"{b}_mIoU" for b in benchmarks]
    summary_dir = Path(a.out_dir) / "summary"
    if a.summary_tag:
        summary_dir = summary_dir / a.summary_tag
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary_dir / f"pamr{a.pamr}_per_seed.csv", rows, fields)
    agg = []
    for arm in arms:
        row = {"arm": arm}
        for b in benchmarks:
            values = [lookup[(s, arm, b)] for s in seeds if (s, arm, b) in lookup]
            row[f"{b}_mean_mIoU"] = statistics.mean(values) if values else ""
            row[f"{b}_std_mIoU"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
            row[f"{b}_n"] = len(values)
        agg.append(row)
    write_csv(summary_dir / f"pamr{a.pamr}_mean_std.csv", agg,
              ["arm"] + [x for b in benchmarks for x in (f"{b}_mean_mIoU", f"{b}_std_mIoU", f"{b}_n")])
    delta_rows = []
    for seed in seeds:
        row = {"seed": seed}
        for b in benchmarks:
            raw, gate = lookup.get((seed, "raw", b)), lookup.get((seed, "clip_t026", b))
            row[f"{b}_raw"] = raw if raw is not None else ""
            row[f"{b}_clip_t026"] = gate if gate is not None else ""
            row[f"{b}_delta_gate_minus_raw"] = gate - raw if gate is not None and raw is not None else ""
        delta_rows.append(row)
    write_csv(summary_dir / f"pamr{a.pamr}_gate_minus_raw.csv", delta_rows,
              ["seed"] + [x for b in benchmarks for x in (f"{b}_raw", f"{b}_clip_t026", f"{b}_delta_gate_minus_raw")])
    print(f"[collect-seg] summaries written under {summary_dir}")


if __name__ == "__main__":
    main()
