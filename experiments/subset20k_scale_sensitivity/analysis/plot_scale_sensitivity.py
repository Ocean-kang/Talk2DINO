#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCALES = [10, 12, 14, 16, 18, 20]
BENCHMARKS = ["voc20", "context59", "coco_stuff", "ade20k"]


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-dir", default="outputs/subset20k_scale_sensitivity/summary")
    args = ap.parse_args()
    root = Path(args.summary_dir)
    per_seed = read_rows(root / "metrics_per_seed.csv")
    delta = read_rows(root / "delta_per_seed.csv")
    plot_root = root / "plots"
    plot_root.mkdir(parents=True, exist_ok=True)

    for pamr in sorted({int(r["pamr"]) for r in per_seed}):
        out = plot_root / f"pamr{pamr}"
        out.mkdir(parents=True, exist_ok=True)
        for benchmark in BENCHMARKS:
            fig, ax = plt.subplots(figsize=(7.2, 4.8))
            for arm, label, linestyle, marker in (("raw", "RAW", "-", "o"), ("rich", "Rich-Diversity", "--", "s")):
                grouped = defaultdict(list)
                for r in per_seed:
                    if int(r["pamr"]) == pamr and r["benchmark"] == benchmark and r["arm"] == arm:
                        grouped[int(r["scale_k"])].append(float(r["miou"]))
                xs = [x for x in SCALES if x in grouped]
                means = [sum(grouped[x]) / len(grouped[x]) for x in xs]
                stds = [(__import__("statistics").stdev(grouped[x]) if len(grouped[x]) > 1 else 0.0) for x in xs]
                if xs:
                    ax.errorbar(xs, means, yerr=stds, color="black", linestyle=linestyle, marker=marker, linewidth=1.8, capsize=3, label=label)
            ax.set_xlabel("Training images (K)")
            ax.set_ylabel("mIoU (%)")
            ax.set_title(f"{benchmark} | PAMR={pamr}")
            ax.set_xticks(SCALES)
            ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(out / f"{benchmark}_scale_trend.png", dpi=220)
            plt.close(fig)

        for benchmark in BENCHMARKS:
            grouped = defaultdict(list)
            for r in delta:
                if int(r["pamr"]) == pamr and r["benchmark"] == benchmark:
                    grouped[int(r["scale_k"])].append(float(r["delta_rich_minus_raw"]))
            xs = [x for x in SCALES if x in grouped]
            if not xs:
                continue
            means = [sum(grouped[x]) / len(grouped[x]) for x in xs]
            stds = [(__import__("statistics").stdev(grouped[x]) if len(grouped[x]) > 1 else 0.0) for x in xs]
            fig, ax = plt.subplots(figsize=(7.2, 4.8))
            ax.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
            ax.errorbar(xs, means, yerr=stds, color="black", linestyle="-.", marker="D", linewidth=1.8, capsize=3)
            ax.set_xlabel("Training images (K)")
            ax.set_ylabel("Rich-Diversity − RAW (mIoU points)")
            ax.set_title(f"{benchmark} | Caption gain | PAMR={pamr}")
            ax.set_xticks(SCALES)
            ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
            fig.tight_layout()
            fig.savefig(out / f"{benchmark}_rich_minus_raw.png", dpi=220)
            plt.close(fig)
    print(f"[SAVED] plots under {plot_root}")


if __name__ == "__main__":
    main()
