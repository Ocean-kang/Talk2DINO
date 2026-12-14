#!/usr/bin/env python3
"""Merge official Train2014/Val2014 DINO PTH files into the shared full PTH."""
import argparse
import json
from pathlib import Path
import torch


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    train = load(args.train)
    val = load(args.val)
    split = json.loads((Path(args.input_dir) / "split.json").read_text(encoding="utf-8"))
    train_images, val_images = train.get("images", []), val.get("images", [])
    train_map = {int(x["id"]): x for x in train_images}
    val_map = {int(x["id"]): x for x in val_images}
    if len(train_map) != len(train_images) or len(val_map) != len(val_images):
        raise ValueError("Duplicate image IDs in DINO feature files")
    if set(train_map) != set(map(int, split["train_ids"])):
        raise ValueError("Train DINO IDs do not match official Train2014 IDs")
    if set(val_map) != set(map(int, split["val_ids"])):
        raise ValueError("Val DINO IDs do not match official Val2014 IDs")
    for iid, item in train_map.items():
        if "disentangled_self_attn" not in item:
            raise ValueError(f"Train image {iid} lacks disentangled_self_attn")
    for iid, item in val_map.items():
        if "avg_self_attn_out" not in item:
            raise ValueError(f"Val image {iid} lacks avg_self_attn_out")
    merged = [train_map[i] for i in sorted(train_map)] + [val_map[i] for i in sorted(val_map)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save({"images": merged, "annotations": []}, tmp)
    tmp.replace(out)
    print(f"[merge-dino] PASS: {len(train_map)} train + {len(val_map)} val -> {out}")


if __name__ == "__main__":
    main()
