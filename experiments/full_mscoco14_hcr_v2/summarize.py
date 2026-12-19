import csv
import json
import os
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for p in sorted(root.glob("seed*/segmentation/*/*/*/result.json")):
    seed, _, arm, pamr, bench, _ = p.relative_to(root).parts
    d = json.loads(p.read_text())
    rows.append({"seed": int(seed[4:]), "arm": arm, "pamr": pamr, "benchmark": bench, "miou": d["miou"]})


def write(name, rows, fields):
    with (root / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


write("per_seed_results.csv", rows, ["seed", "arm", "pamr", "benchmark", "miou"])
keys = sorted({(r["arm"], r["pamr"], r["benchmark"]) for r in rows})
out = []
for arm, pamr, bench in keys:
    vals = [r["miou"] for r in rows if (r["arm"], r["pamr"], r["benchmark"]) == (arm, pamr, bench)]
    out.append(
        {
            "arm": arm,
            "pamr": pamr,
            "benchmark": bench,
            "n": len(vals),
            "mean": statistics.mean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else "",
        }
    )
write("segmentation_mean_std.csv", out, ["arm", "pamr", "benchmark", "n", "mean", "std"])
train = []
for p in sorted(root.glob("seed*/*_training.json")):
    d = json.loads(p.read_text())
    train.append(
        {
            k: d[k]
            for k in ("seed", "arm", "epochs", "samples_per_epoch", "optimizer_steps", "seconds", "init")
        }
    )
write(
    "training_budget.csv",
    train,
    ["seed", "arm", "epochs", "samples_per_epoch", "optimizer_steps", "seconds", "init"],
)
print("Summary:", root, len(rows), "evaluation rows")

# Pair results by seed, postprocessing and benchmark. Never impute a missing score.
old = Path(os.environ.get("HCR_DIR", "outputs/full_mscoco14_hcr")) / "per_seed_results.csv"


def index(records):
    return {(int(r["seed"]), r["pamr"], r["benchmark"], r["arm"]): float(r["miou"]) for r in records}


scores = {}
if old.is_file():
    with old.open(encoding="utf-8-sig", newline="") as stream:
        scores.update(index(csv.DictReader(stream)))
scores.update(index(rows))
comparisons = []
arms = ["teacher", "baseline", "hcr", "hcr_v2"]
benchmarks = ["voc20", "context59", "coco_stuff", "ade20k"]
for seed, pamr in sorted({(r["seed"], r["pamr"]) for r in rows}):
    for bench in benchmarks + ["avg4"]:
        vals = {}
        for arm in arms:
            group = benchmarks if bench == "avg4" else [bench]
            points = [scores.get((seed, pamr, x, arm)) for x in group]
            if None not in points:
                vals[arm] = round(statistics.mean(points), 6)
        if "hcr_v2" not in vals:
            continue
        for arm in arms[:-1]:
            if arm in vals:
                vals["delta_vs_" + arm] = round(vals["hcr_v2"] - vals[arm], 6)
        comparisons.append(dict(seed=seed, pamr=pamr, benchmark=bench, **vals))
write(
    "comparison.csv",
    comparisons,
    ["seed", "pamr", "benchmark", *arms, *["delta_vs_" + arm for arm in arms[:-1]]],
)
