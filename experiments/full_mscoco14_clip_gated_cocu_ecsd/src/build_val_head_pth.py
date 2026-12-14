#!/usr/bin/env python3
"""Attach cached 12-head Train/Val DINO features to the shared Raw Val PTH."""
import argparse
from pathlib import Path
import torch


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dino-val", required=True)
    p.add_argument("--raw-val", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    dino = load(a.dino_val)
    raw = load(a.raw_val)
    dino_by = {int(x["id"]): x for x in dino.get("images", [])}
    raw_images = raw.get("images", [])
    raw_by = {int(x["id"]): x for x in raw_images}
    if set(dino_by) != set(raw_by):
        raise ValueError("DINO Val IDs and Raw Val PTH IDs differ")
    images = []
    for iid in sorted(raw_by):
        item = dino_by[iid]
        if "disentangled_self_attn" not in item:
            raise ValueError(
                f"Val DINO source lacks disentangled_self_attn for image {iid}. "
                "Re-extract Val2014 with --extract_disentangled_self_attn (set REUSE_DINO=0)."
            )
        heads = torch.as_tensor(item["disentangled_self_attn"]).float()
        if heads.shape != (12, 768) or not torch.isfinite(heads).all():
            raise ValueError(f"Invalid Val head feature for image {iid}: {tuple(heads.shape)}")
        images.append({"id": iid, "file_name": raw_by[iid].get("file_name"), "disentangled_self_attn": heads})
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save({"images": images, "annotations": raw.get("annotations", [])}, tmp)
    tmp.replace(out)
    print(f"[val-head-pth] PASS: {len(images)} official Val2014 images -> {out}")


if __name__ == "__main__":
    main()
