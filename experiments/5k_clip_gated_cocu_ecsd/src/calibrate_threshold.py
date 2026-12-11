#!/usr/bin/env python3
"""Calibrate a CLIP threshold from manually labeled audit rows."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--precision-target", type=float, default=0.90)
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.15, 0.17, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.26, 0.28, 0.30])
    args = p.parse_args()
    if not 0.0 < args.precision_target <= 1.0:
        raise ValueError("precision-target must be in (0, 1].")

    rows = []
    with Path(args.audit_csv).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = str(row.get("human_visible", "")).strip()
            if label not in {"0", "1"}:
                continue
            rows.append({
                "score": float(row["clip_similarity"]),
                "label": int(label),
            })
    if not rows:
        raise ValueError("No human labels found. Fill human_visible with 1 (visible) or 0 (not visible).")

    positives = sum(x["label"] == 1 for x in rows)
    negatives = sum(x["label"] == 0 for x in rows)
    curve = []
    for threshold in sorted(set(float(x) for x in args.thresholds)):
        accepted = [x for x in rows if x["score"] >= threshold]
        tp = sum(x["label"] == 1 for x in accepted)
        fp = sum(x["label"] == 0 for x in accepted)
        fn = positives - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / positives if positives else 0.0
        curve.append({
            "threshold": threshold,
            "accepted": len(accepted),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
        })

    feasible = [x for x in curve if x["accepted"] > 0 and x["precision"] >= args.precision_target]
    selected = min(feasible, key=lambda x: x["threshold"]) if feasible else None
    result = {
        "labeled_rows": len(rows),
        "positive_rows": positives,
        "negative_rows": negatives,
        "precision_target": args.precision_target,
        "threshold_curve": curve,
        "selected_threshold": selected["threshold"] if selected else None,
        "selection_rule": "lowest threshold meeting target precision; no selection if target is unmet",
        "warning": "Calibration is only as representative as the manually labeled audit sample.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
