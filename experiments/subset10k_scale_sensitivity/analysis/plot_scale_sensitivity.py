#!/usr/bin/env python3
"""Plot mean OVSS performance and paired Rich-minus-Raw deltas."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary-dir", required=True)
    p.add_argument("--benchmarks", default="voc20 context59 coco_stuff ade20k")
    args = p.parse_args()
    root = Path(args.summary_dir)
    rows = load_rows(root / "aggregate_results.csv")
    scales = sorted({int(r["num_images"]) for r in rows})
    labels = ["{}k".format(x // 1000) if x % 1000 == 0 else str(x) for x in scales]
    for benchmark in args.benchmarks.split():
        fig, ax = plt.subplots(figsize=(8, 5))
        for arm, label, marker, linestyle in [
            ("raw", "Raw", "o", "-"), ("rich", "Rich-Diversity", "s", "--")
        ]:
            subset = [r for r in rows if r["benchmark"] == benchmark and r["arm"] == arm]
            subset.sort(key=lambda x: int(x["num_images"]))
            xs = [int(r["num_images"]) for r in subset if r["mean_miou"] != ""]
            ys = [float(r["mean_miou"]) for r in subset if r["mean_miou"] != ""]
            if xs:
                ax.plot(xs, ys, marker=marker, linestyle=linestyle, color="black" if arm == "raw" else "0.45", label=label)
        ax.set_xlabel("Number of training images")
        ax.set_ylabel("mIoU (%)")
        ax.set_title("{}: OVSS performance vs data scale".format(benchmark))
        ax.set_xticks(scales, labels)
        ax.grid(True, linestyle=":", linewidth=0.6)
        ax.legend()
        fig.tight_layout()
        fig.savefig(root / "scale_sensitivity_{}.png".format(benchmark), dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        subset = [r for r in rows if r["benchmark"] == benchmark and r["arm"] == "rich_minus_raw"]
        subset.sort(key=lambda x: int(x["num_images"]))
        xs = [int(r["num_images"]) for r in subset if r["mean_miou"] != ""]
        ys = [float(r["mean_miou"]) for r in subset if r["mean_miou"] != ""]
        if xs:
            ax.plot(xs, ys, marker="o", color="black", linestyle="-")
        ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Number of training images")
        ax.set_ylabel("Rich-Diversity - Raw (mIoU points)")
        ax.set_title("{}: paired caption effect vs data scale".format(benchmark))
        ax.set_xticks(scales, labels)
        ax.grid(True, linestyle=":", linewidth=0.6)
        fig.tight_layout()
        fig.savefig(root / "scale_delta_{}.png".format(benchmark), dpi=200)
        plt.close(fig)
    print("[DONE] plots saved under {}".format(root))


if __name__ == "__main__":
    main()
