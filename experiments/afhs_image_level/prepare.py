#!/usr/bin/env python3
"""Prepare/audit Raw-Caption-only image-level COCO features under outputs/."""
from __future__ import annotations

import argparse
import filecmp
import json
import random
from pathlib import Path
import torch

RAW_FIELD = "raw_captions"


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_caption_map(path, max_images=0, expected_images=0):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    if isinstance(payload, dict) and isinstance(payload.get("annotations"), list):
        # Standard COCO captions JSON: one annotation row per caption.
        grouped = {}
        for pos, ann in enumerate(payload["annotations"]):
            if "image_id" not in ann or not isinstance(ann.get("caption"), str):
                raise ValueError(f"COCO annotation {pos} must contain image_id and caption")
            grouped.setdefault(int(ann["image_id"]), []).append((int(ann.get("id", pos)), ann["caption"].strip()))
        for iid, values in grouped.items():
            values.sort(key=lambda x: x[0])
            captions = [x[1] for x in values]
            if len(captions) != 5 or not all(captions):
                raise ValueError(f"image_id={iid}: standard COCO annotation JSON must provide exactly five non-empty captions")
            result[iid] = captions
    elif isinstance(payload, list):
        # Existing project subset JSON: one image row with raw_captions[5].
        for pos, row in enumerate(payload):
            if not isinstance(row, dict) or "image_id" not in row:
                raise ValueError(f"Record {pos} has no image_id")
            iid = int(row["image_id"])
            if iid in result:
                raise ValueError(f"Duplicate image_id={iid}")
            captions = row.get(RAW_FIELD)
            if not isinstance(captions, list) or len(captions) != 5:
                raise ValueError(f"image_id={iid}: {RAW_FIELD} must contain exactly five captions")
            if not all(isinstance(x, str) and x.strip() for x in captions):
                raise ValueError(f"image_id={iid}: raw captions contain empty/non-string values")
            result[iid] = [x.strip() for x in captions]
    else:
        raise ValueError("Caption JSON must be image-level records with raw_captions or standard COCO {annotations: [...]} format")
    ordered = sorted(result)
    if max_images and max_images > 0:
        ordered = ordered[:max_images]
    result = {iid: result[iid] for iid in ordered}
    if expected_images and len(result) != expected_images:
        raise ValueError(f"Expected {expected_images} images after filtering, found {len(result)}")
    if len(result) < 2:
        raise ValueError("At least two images are required to create train/validation splits")
    return result


def resolve_image(image_root, image_id):
    root = Path(image_root).resolve()
    names = [f"COCO_train2014_{image_id:012d}.jpg", f"COCO_val2014_{image_id:012d}.jpg"]
    dirs = [root, root / "images", root / "train2014", root / "val2014",
            root / "images" / "train2014", root / "images" / "val2014"]
    for directory in dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve COCO image_id={image_id} under {root}; searched {dirs}")


def init(args):
    captions = load_caption_map(args.captions, args.max_images, args.expected_images)
    work = Path(args.work).resolve()
    staged = work / "images" / "train2014"
    staged.mkdir(parents=True, exist_ok=True)
    images, manifest = [], []
    for iid in captions:
        source = resolve_image(args.images, iid)
        name = f"COCO_train2014_{iid:012d}.jpg"
        target = staged / name
        if target.is_symlink():
            if not target.exists() or target.resolve() != source:
                raise RuntimeError(f"Stale staged symlink: {target}; use a fresh WORK_DIR")
        elif target.exists():
            if not filecmp.cmp(str(target), str(source), shallow=False):
                raise RuntimeError(f"Staged file differs from source: {target}; use a fresh WORK_DIR")
        else:
            target.symlink_to(source)
        images.append({"id": iid, "file_name": name})
        manifest.append({"image_id": iid, "source_file": str(source), "staged_file": str(target)})
    torch.save({"images": images, "annotations": []}, work / "base.pth")
    save_json(manifest, work / "image_manifest.json")
    save_json({"num_images": len(images), "caption_json": str(Path(args.captions).resolve()),
               "image_root": str(Path(args.images).resolve()), "raw_caption_field": RAW_FIELD,
               "captions_per_image": 5, "note": "Only raw_captions are consumed; other JSON fields are ignored."},
              work / "prepare_metadata.json")
    print(f"[init] staged {len(images)} images; base={work / 'base.pth'}", flush=True)


def assemble(args):
    captions = load_caption_map(args.captions, args.max_images, args.expected_images)
    work = Path(args.work).resolve()
    dino_path = work / "dino.pth"
    if not dino_path.is_file():
        raise FileNotFoundError(f"Missing {dino_path}; run original dino_extraction_v2.py first")
    dino = torch_load(dino_path)
    image_map = {}
    for image in dino.get("images", []):
        iid = int(image["id"])
        if iid in image_map:
            raise ValueError(f"Duplicate image_id in DINO PTH: {iid}")
        heads = torch.as_tensor(image.get("disentangled_self_attn", []))
        if heads.ndim != 2 or tuple(heads.shape) != (12, 768):
            raise ValueError(f"image_id={iid}: expected DINO heads [12,768], got {tuple(heads.shape)}")
        image_map[iid] = image
    if set(image_map) != set(captions):
        raise ValueError(f"DINO/Caption image IDs differ: missing={sorted(set(captions)-set(image_map))[:10]}, extra={sorted(set(image_map)-set(captions))[:10]}")
    ids = sorted(captions)
    if args.val_images <= 0 or args.val_images >= len(ids):
        raise ValueError(f"val_images must be in [1,{len(ids)-1}], got {args.val_images}")
    shuffled = ids[:]
    random.Random(args.seed).shuffle(shuffled)
    val_ids = set(shuffled[:args.val_images])
    train_ids = set(ids) - val_ids
    save_json(sorted(val_ids), work / "val_ids.json")
    save_json({"seed": args.seed, "num_images": len(ids), "train_images": len(train_ids),
               "val_images": len(val_ids), "captions_per_image": 5,
               "train_pairs": len(train_ids) * 5, "val_pairs": len(val_ids) * 5,
               "caption_field": RAW_FIELD}, work / "split_metadata.json")
    for split, selected_ids in (("train", train_ids), ("val", val_ids)):
        ordered_ids = sorted(selected_ids)
        annotations = []
        for iid in ordered_ids:
            for ci, caption in enumerate(captions[iid]):
                annotations.append({"id": iid * 10 + ci, "image_id": iid, "caption": caption})
        payload = {"images": [image_map[iid] for iid in ordered_ids], "annotations": annotations}
        out = work / f"raw_{split}.pth"
        torch.save(payload, out)
        print(f"[assemble] raw_{split}: {len(ordered_ids)} images / {len(annotations)} captions -> {out}", flush=True)


def audit(args):
    work = Path(args.work).resolve()
    val_ids = set(int(x) for x in json.loads((work / "val_ids.json").read_text(encoding="utf-8")))
    report = {"work_dir": str(work), "splits": {}, "ok": True}
    all_ids = set()
    for split in ("train", "val"):
        path = work / f"raw_{split}.pth"
        data = torch_load(path)
        groups = {}
        for ann in data["annotations"]:
            groups.setdefault(int(ann["image_id"]), []).append(ann)
        ids = {int(im["id"]) for im in data["images"]}
        if ids != set(groups):
            raise ValueError(f"{split}: image IDs do not match annotation groups")
        for iid, anns in groups.items():
            if len(anns) != 5:
                raise ValueError(f"{split} image_id={iid}: expected five captions, found {len(anns)}")
            for ann in anns:
                if "ann_feats" not in ann or torch.as_tensor(ann["ann_feats"]).numel() != 512:
                    raise ValueError(f"{split} image_id={iid}: missing/invalid CLIP ann_feats")
        for im in data["images"]:
            h = torch.as_tensor(im.get("disentangled_self_attn", []))
            if tuple(h.shape) != (12, 768):
                raise ValueError(f"{split} image_id={im['id']}: invalid head features {tuple(h.shape)}")
        report["splits"][split] = {"images": len(ids), "captions": len(data["annotations"]),
                                    "five_captions_per_image": True, "heads_shape": [12, 768],
                                    "clip_dim": 512}
        all_ids |= ids
    if val_ids != {int(im["id"]) for im in torch_load(work / "raw_val.pth")["images"]}:
        raise ValueError("val_ids.json differs from raw_val.pth")
    if all_ids & val_ids != val_ids:
        raise ValueError("Validation IDs are not a subset of the complete split")
    report["num_images"] = len(all_ids)
    report["ok"] = True
    save_json(report, work / "audit_report.json")
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    pi = sub.add_parser("init")
    pi.add_argument("--captions", required=True); pi.add_argument("--images", required=True); pi.add_argument("--work", required=True)
    pi.add_argument("--max-images", type=int, default=0); pi.add_argument("--expected-images", type=int, default=0)
    pi.set_defaults(func=init)
    pa = sub.add_parser("assemble")
    pa.add_argument("--captions", required=True); pa.add_argument("--work", required=True)
    pa.add_argument("--seed", type=int, default=123); pa.add_argument("--val-images", type=int, default=500)
    pa.add_argument("--max-images", type=int, default=0); pa.add_argument("--expected-images", type=int, default=0)
    pa.set_defaults(func=assemble)
    pu = sub.add_parser("audit")
    pu.add_argument("--work", required=True); pu.set_defaults(func=audit)
    args = p.parse_args(); args.func(args)


if __name__ == "__main__":
    main()
