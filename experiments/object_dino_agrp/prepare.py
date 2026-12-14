#!/usr/bin/env python3
"""Prepare the raw-caption COCO subset, assemble feature arms, and audit them."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch

FEATURE_FIELDS = {
    "baseline": "disentangled_self_attn",
    "qkv_last": "object_qkv_last",
    "final_top6": "object_final_top6",
    "distributed_q": "object_distributed_q",
    "distributed_k": "object_distributed_k",
    "distributed_v": "object_distributed_v",
    "distributed_qkv": "object_distributed_qkv",
    "hybrid": "object_hybrid",
}
DEFAULT_MODES = list(FEATURE_FIELDS)


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_source_image(image_root: Path, image_id: int) -> Path:
    filenames = [
        "COCO_train2014_{:012d}.jpg".format(image_id),
        "COCO_val2014_{:012d}.jpg".format(image_id),
    ]
    directories = [
        image_root,
        image_root / "images",
        image_root / "train2014",
        image_root / "val2014",
        image_root / "images" / "train2014",
        image_root / "images" / "val2014",
    ]
    for directory in directories:
        for filename in filenames:
            candidate = directory / filename
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(
        "Cannot locate image_id={} under {}. Expected one of {}".format(
            image_id, image_root, filenames
        )
    )


def load_raw_captions(path: Path, caption_field: str, expected_images: int, captions_per_image: int):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Caption JSON must be a list of image records")
    result = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "image_id" not in row:
            raise ValueError("Record {} has no image_id".format(index))
        image_id = int(row["image_id"])
        if image_id in result:
            raise ValueError("Duplicate image_id {}".format(image_id))
        captions = row.get(caption_field)
        if not isinstance(captions, list) or len(captions) != captions_per_image:
            raise ValueError(
                "image_id={} field={} must contain exactly {} captions".format(
                    image_id, caption_field, captions_per_image
                )
            )
        if not all(isinstance(c, str) and c.strip() for c in captions):
            raise ValueError("image_id={} has empty/non-string captions".format(image_id))
        result[image_id] = [c.strip() for c in captions]
    if expected_images > 0 and len(result) != expected_images:
        raise ValueError("Expected {} images, found {}".format(expected_images, len(result)))
    return result


def init(args):
    caption_map = load_raw_captions(
        Path(args.captions), args.caption_field, args.expected_images, args.captions_per_image
    )
    work = Path(args.work).resolve()
    image_root = Path(args.images).resolve()
    stage_dir = work / "images" / "train2014"
    stage_dir.mkdir(parents=True, exist_ok=True)

    images, annotations, manifest = [], [], []
    for image_id in sorted(caption_map):
        source = resolve_source_image(image_root, image_id)
        staged_name = "COCO_train2014_{:012d}.jpg".format(image_id)
        target = stage_dir / staged_name
        if target.is_symlink():
            if not target.exists() or target.resolve() != source:
                raise RuntimeError("Stale symlink {} -> {} (expected {})".format(target, target.resolve(), source))
        elif target.exists():
            raise RuntimeError("Refusing to use non-symlink staged file {}; use a fresh WORK_DIR".format(target))
        else:
            target.symlink_to(source)
        images.append({"id": image_id, "file_name": staged_name})
        manifest.append({"image_id": image_id, "source_file": str(source), "staged_file": str(target)})
        for cap_idx, caption in enumerate(caption_map[image_id]):
            annotations.append({
                "id": image_id * 10 + cap_idx,
                "image_id": image_id,
                "caption": caption,
            })

    ids = sorted(caption_map)
    if not 0 < args.val_images < len(ids):
        raise ValueError("val_images must be between 1 and image_count-1")
    shuffled = ids[:]
    random.Random(args.split_seed).shuffle(shuffled)
    val_ids = sorted(shuffled[:args.val_images])
    train_ids = sorted(set(ids) - set(val_ids))

    work.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images, "annotations": annotations}, work / "base.pth")
    save_json(manifest, work / "image_manifest.json")
    save_json(val_ids, work / "val_ids.json")
    save_json({
        "caption_json": str(Path(args.captions).resolve()),
        "caption_field": args.caption_field,
        "num_images": len(images),
        "captions_per_image": args.captions_per_image,
        "num_annotations": len(annotations),
        "split_seed": args.split_seed,
        "num_train_images": len(train_ids),
        "num_val_images": len(val_ids),
        "train_ids_sha256_hint": "IDs are stored in image_manifest.json; val IDs are in val_ids.json",
        "image_root": str(image_root),
    }, work / "prepare_metadata.json")
    print("[INIT] images={} captions={} train={} val={}".format(
        len(images), len(annotations), len(train_ids), len(val_ids)
    ))
    print("[INIT] base: {}".format(work / "base.pth"))


def assemble(args):
    work = Path(args.work).resolve()
    all_path = Path(args.features).resolve()
    data = torch_load(all_path)
    val_ids = set(int(x) for x in json.loads((work / "val_ids.json").read_text(encoding="utf-8")))
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    image_ids = [int(x["id"]) for x in images]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Duplicate image IDs in all_features.pth")
    if set(image_ids) != set(int(x["id"]) for x in torch_load(work / "base_text.pth")["images"]):
        raise ValueError("all_features image IDs differ from base_text.pth")
    annotation_ids = {int(a["image_id"]) for a in annotations}
    if annotation_ids != set(image_ids):
        raise ValueError("Annotation image IDs do not match image IDs")

    modes = args.modes.split()
    for mode in modes:
        if mode not in FEATURE_FIELDS:
            raise ValueError("Unknown mode {}. Valid: {}".format(mode, " ".join(FEATURE_FIELDS)))
        feature_name = FEATURE_FIELDS[mode]
        missing = [int(im["id"]) for im in images if feature_name not in im]
        if missing:
            raise ValueError("Mode {} missing {} for image IDs {}".format(mode, feature_name, missing[:10]))

        for split, chosen_ids in (("train", set(image_ids) - val_ids), ("val", val_ids)):
            selected_images = []
            for im in images:
                iid = int(im["id"])
                if iid not in chosen_ids:
                    continue
                keep = {k: v for k, v in im.items() if k in ("id", "file_name", feature_name)}
                # Baseline validation follows the original Talk2DINO convention:
                # train uses 12 per-head CLS features; validation uses avg_self_attn_out.
                if mode == "baseline" and split == "val":
                    keep["avg_self_attn_out"] = im["avg_self_attn_out"]
                selected_images.append(keep)
            selected_annotations = [a for a in annotations if int(a["image_id"]) in chosen_ids]
            out = {"images": selected_images, "annotations": selected_annotations}
            out_path = work / "arms" / mode / "{}_{}.pth".format(mode, split)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(out, out_path)
            print("[ASSEMBLE] {} {}: {} images / {} captions -> {}".format(
                mode, split, len(selected_images), len(selected_annotations), out_path
            ))


def audit(args):
    work = Path(args.work).resolve()
    val_ids = set(int(x) for x in json.loads((work / "val_ids.json").read_text(encoding="utf-8")))
    rows = []
    for mode in args.modes.split():
        if mode not in FEATURE_FIELDS:
            raise ValueError("Unknown mode: {}".format(mode))
        feature_name = FEATURE_FIELDS[mode]
        mode_rows = {}
        for split in ("train", "val"):
            path = work / "arms" / mode / "{}_{}.pth".format(mode, split)
            data = torch_load(path)
            ids = [int(im["id"]) for im in data["images"]]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate image IDs in {}".format(path))
            expected_ids = val_ids if split == "val" else None
            if expected_ids is not None and set(ids) != expected_ids:
                raise ValueError("Validation split mismatch in {}".format(path))
            for im in data["images"]:
                if feature_name not in im or not torch.is_tensor(im[feature_name]):
                    raise ValueError("{} missing tensor {}".format(path, feature_name))
                if im[feature_name].ndim != 2 or im[feature_name].shape[-1] != 768:
                    raise ValueError("Unexpected {} shape {} in {}".format(
                        feature_name, tuple(im[feature_name].shape), path
                    ))
            if mode == "baseline" and split == "val":
                if not all("avg_self_attn_out" in im for im in data["images"]):
                    raise ValueError("Baseline val file missing avg_self_attn_out")
            if len(data["annotations"]) != len(ids) * args.captions_per_image:
                raise ValueError("Caption count mismatch in {}".format(path))
            if not all(torch.is_tensor(a.get("ann_feats")) for a in data["annotations"]):
                raise ValueError("Missing CLIP ann_feats in {}. Run text_features_extraction.py first.".format(path))
            if not all(isinstance(a.get("caption"), str) and a["caption"].strip() for a in data["annotations"]):
                raise ValueError("Empty caption in {}".format(path))
            mode_rows[split] = len(ids)
        rows.append({"mode": mode, "train_images": mode_rows["train"], "val_images": mode_rows["val"],
                     "feature_field": feature_name})

    out = work / "audit_report.json"
    save_json({"status": "ok", "modes": rows, "same_validation_ids": True}, out)
    print("[AUDIT] PASS -> {}".format(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init")
    p.add_argument("--captions", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--caption-field", default="raw_captions")
    p.add_argument("--expected-images", type=int, default=5000)
    p.add_argument("--captions-per-image", type=int, default=5)
    p.add_argument("--val-images", type=int, default=500)
    p.add_argument("--split-seed", type=int, default=123)
    p.set_defaults(func=init)

    p = sub.add_parser("assemble")
    p.add_argument("--features", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--modes", default=" ".join(DEFAULT_MODES))
    p.set_defaults(func=assemble)

    p = sub.add_parser("audit")
    p.add_argument("--work", required=True)
    p.add_argument("--modes", default=" ".join(DEFAULT_MODES))
    p.add_argument("--captions-per-image", type=int, default=5)
    p.set_defaults(func=audit)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
