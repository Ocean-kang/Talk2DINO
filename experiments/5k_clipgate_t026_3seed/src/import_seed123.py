#!/usr/bin/env python3
"""Import the already completed Seed-123 PAMR=0 results from clipgate_v1."""
import argparse
import csv
import json
import shutil
from pathlib import Path

ARMS = ["raw", "ecsd", "cocu_no_gate", "clip_t022", "clip_t024", "clip_t026"]
BENCHMARKS = ["voc20", "context59", "coco_stuff", "ade20k"]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-seed-dir", required=True,
                   help=".../outputs/clipgate_v1/segmentation/pamr0/seed_123")
    p.add_argument("--output-dir", required=True,
                   help="New experiment outputs/t026_3seed")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    src_root = Path(args.source_seed_dir).resolve()
    out_root = Path(args.output_dir).resolve() / "segmentation" / "pamr0" / "seed_123"
    if not src_root.is_dir():
        raise SystemExit(f"Missing Seed-123 source result directory: {src_root}")

    imported = []
    for arm in ARMS:
        arm_src = src_root / arm
        if not arm_src.is_dir():
            raise SystemExit(f"Missing Seed-123 arm: {arm_src}")
        for benchmark in BENCHMARKS:
            src = arm_src / benchmark / "result.json"
            if not src.is_file():
                raise SystemExit(f"Missing Seed-123 result: {src}")
            data = json.loads(src.read_text(encoding="utf-8"))
            if (int(data.get("seed", -1)) != 123 or data.get("arm") != arm
                    or int(data.get("pamr", -1)) != 0
                    or data.get("benchmark") != benchmark):
                raise SystemExit(f"Unexpected result metadata in {src}: {data}")
            value = float(data["miou"])
            dst = out_root / arm / benchmark / "result.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                old = json.loads(dst.read_text(encoding="utf-8"))
                if old == data:
                    imported.append((arm, benchmark, value, "already-present"))
                    continue
                if not args.force:
                    raise SystemExit(f"Refusing to overwrite different result: {dst}; use --force only after review")
            dst.write_text(json.dumps(data, indent=2), encoding="utf-8")
            imported.append((arm, benchmark, value, "imported"))

        all_src = arm_src / "all_benchmarks.json"
        if all_src.is_file():
            all_dst = out_root / arm / "all_benchmarks.json"
            all_dst.parent.mkdir(parents=True, exist_ok=True)
            if not all_dst.exists() or args.force:
                shutil.copy2(all_src, all_dst)

    # Copy Seed-123 training logs for provenance, if the original run still has them.
    source_out = src_root.parents[2]  # .../outputs/clipgate_v1
    logs_src = source_out / "logs"
    logs_dst = Path(args.output_dir).resolve() / "logs" / "seed123_imported"
    for arm in ARMS:
        f = logs_src / f"train_s123_{arm}.log"
        if f.is_file():
            logs_dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, logs_dst / f.name)

    manifest = {
        "seed": 123,
        "pamr": 0,
        "source": str(src_root),
        "arms": ARMS,
        "benchmarks": BENCHMARKS,
        "imported_results": len(imported),
        "records": [{"arm": a, "benchmark": b, "miou": v, "status": s}
                    for a, b, v, s in imported],
    }
    out_manifest = Path(args.output_dir).resolve() / "seed123_import_manifest.json"
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[seed123] {len(imported)} result records available; manifest: {out_manifest}")

if __name__ == "__main__":
    main()
