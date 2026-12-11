#!/usr/bin/env python3
"""Verify linked PTH datasets and training configuration before training."""
import argparse
import hashlib
import json
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", required=True)
    p.add_argument("--config", required=True)
    args = p.parse_args()
    root = Path(args.input_dir).resolve()
    manifest_path = root / "input_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing input manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, item in manifest["datasets"].items():
        path = Path(item["linked_path"])
        if not path.is_file():
            raise SystemExit(f"Missing dataset: {path}")
        actual = sha256(path)
        if actual != item["sha256"]:
            raise SystemExit(f"Dataset checksum mismatch: {path}")
    snapshot = root / "provenance" / "vitb_mlp_infonce.yaml"
    config = Path(args.config).resolve()
    if not snapshot.is_file():
        raise SystemExit(f"Missing source training config snapshot: {snapshot}")
    if snapshot.read_bytes() != config.read_bytes():
        raise SystemExit(
            "Current configs/vitb_mlp_infonce.yaml differs from the Seed-123 source snapshot. "
            "Restore the original config or create a separately controlled experiment."
        )
    print("[check] all linked PTH checksums and training config verified")

if __name__ == "__main__":
    main()
