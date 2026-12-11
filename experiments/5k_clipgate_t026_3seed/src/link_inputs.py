#!/usr/bin/env python3
"""Link the verified CLIP-Gated CoCu-ECSD PTH datasets into this ablation's input area."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

DATASETS = [
    "raw_train.pth",
    "ecsd_train.pth",
    "cocu_no_gate_train.pth",
    "clip_t022_train.pth",
    "clip_t024_train.pth",
    "clip_t026_train.pth",
    "raw_val.pth",
]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-out", required=True)
    p.add_argument("--input-dir", required=True)
    args = p.parse_args()

    source = Path(args.source_out).resolve()
    dest = Path(args.input_dir).resolve()
    audit_path = source / "audit_report.json"
    if not audit_path.is_file():
        raise SystemExit(f"Missing source audit report: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "ok":
        raise SystemExit(f"Source audit status is not ok: {audit.get('status')}")

    expected_arms = set(audit.get("dataset_manifest", {}).get("arms", []))
    required_arms = {"raw", "ecsd", "cocu_no_gate", "clip_t022", "clip_t024", "clip_t026"}
    if not required_arms.issubset(expected_arms):
        raise SystemExit(f"Source audit missing required arms: {sorted(required_arms - expected_arms)}")

    source_datasets = source / "datasets"
    dest_datasets = dest / "datasets"
    dest_datasets.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_output": str(source),
        "source_audit_report": str(audit_path),
        "source_status": audit.get("status"),
        "train_images": audit["dataset_manifest"]["train_images"],
        "val_images": audit["dataset_manifest"]["val_images"],
        "captions_per_image": audit["dataset_manifest"]["captions_per_image"],
        "shared_validation": audit["dataset_manifest"]["shared_validation"],
        "datasets": {},
    }

    for name in DATASETS:
        src = source_datasets / name
        if not src.is_file():
            raise SystemExit(f"Missing required source dataset: {src}")
        expected = audit.get("datasets", {}).get(name, {}).get("sha256")
        if not expected:
            raise SystemExit(f"No SHA256 recorded for {name} in source audit report")
        actual = sha256(src)
        if actual != expected:
            raise SystemExit(f"SHA256 mismatch for {src}: expected {expected}, got {actual}")

        dst = dest_datasets / name
        if dst.is_symlink():
            if not dst.exists() or dst.resolve() != src.resolve():
                raise SystemExit(f"Existing symlink points elsewhere: {dst}; remove it manually after inspection")
        elif dst.exists():
            if sha256(dst) != expected:
                raise SystemExit(f"Existing input file has wrong checksum: {dst}")
        else:
            os.symlink(src, dst)

        manifest["datasets"][name] = {
            "source": str(src),
            "linked_path": str(dst),
            "sha256": expected,
            "images": audit["datasets"][name]["images"],
            "annotations": audit["datasets"][name]["annotations"],
        }

    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(audit_path, dest / "source_audit_report.json")
    # Preserve small provenance files, not large generated artifacts.
    for rel in [
        "config_snapshot/vitb_mlp_infonce.yaml",
        "config_snapshot/vitb_mlp_infonce.yaml.sha256",
        "clip_gate/clip_gate_summary.csv",
        "captions/metrics/caption_metrics_summary.csv",
    ]:
        src = source / rel
        if src.is_file():
            target = dest / "provenance" / Path(rel).name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)

    out = dest / "input_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[inputs] linked and verified {len(DATASETS)} datasets")
    print(f"[inputs] manifest: {out}")

if __name__ == "__main__":
    main()
