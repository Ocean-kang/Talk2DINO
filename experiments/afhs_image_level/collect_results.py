#!/usr/bin/env python3
"""Collect training, head-analysis and OVSS evaluation summaries."""
from __future__ import annotations
import argparse
import csv
import json
import re
from pathlib import Path


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8"); return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/afhs_image_level"))
    args = p.parse_args(); root = args.root.resolve(); summary = root / "summary"; summary.mkdir(parents=True, exist_ok=True)
    train_rows = []
    for path in sorted((root / "logs").glob("train_E*_seed*.json")):
        obj = json.loads(path.read_text(encoding="utf-8")); hist = obj.get("history", [])
        if hist:
            last = hist[-1]
            train_rows.append({"method": obj["method"], "seed": obj["seed"], "epochs": obj["epochs"],
                               "train_loss": last["train_loss"], "val_loss": last["val_loss"],
                               "val_unique_heads": last.get("val_unique_heads"),
                               "val_head_coverage": last.get("val_head_coverage"),
                               "val_normalized_entropy": last.get("val_normalized_entropy"),
                               "val_duplicate_rate": last.get("val_duplicate_rate"),
                               "val_similarity_drop": last.get("val_similarity_drop"),
                               "checkpoint": obj.get("checkpoint")})
    write_csv(summary / "training_summary.csv", train_rows)

    seg_rows = []
    pattern = re.compile(r"\[(?:voc|context|stuff|ade|[A-Za-z0-9_]+)\] mIoU of .*?:\s*([0-9.]+)%")
    for path in sorted((root / "logs").glob("seg_*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        matches = pattern.findall(text)
        seg_rows.append({"log": str(path.relative_to(root)), "miou_percent": matches[-1] if matches else "",
                         "status": "parsed" if matches else "no_miou_line"})
    write_csv(summary / "segmentation_summary.csv", seg_rows)

    head_path = root / "head_analysis" / "seed_123" / "summary.csv"
    if head_path.is_file():
        (summary / "head_summary_seed123.csv").write_text(head_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[DONE] summaries written under {summary}")


if __name__ == "__main__":
    main()
