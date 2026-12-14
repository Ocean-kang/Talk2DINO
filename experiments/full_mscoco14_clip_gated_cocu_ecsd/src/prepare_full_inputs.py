#!/usr/bin/env python3
"""Prepare official COCO2014 train/val inputs for full CLIP-Gated CoCu-ECSD.

Only raw_captions are read. Train2014 captions build the CoCu gallery; Val2014
is retained as a shared raw-only validation split.
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_raw(rows, label):
    if not isinstance(rows, list):
        raise ValueError(f"{label} raw captions must be a JSON list")
    out, seen = [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "image_id" not in row:
            raise ValueError(f"{label} record {index} has no image_id")
        image_id = int(row["image_id"])
        if image_id in seen:
            raise ValueError(f"Duplicate {label} image_id={image_id}")
        seen.add(image_id)
        captions = row.get("raw_captions")
        if not isinstance(captions, list) or len(captions) != 5:
            raise ValueError(f"{label} image_id={image_id} must have exactly five raw_captions")
        if not all(isinstance(x, str) and x.strip() for x in captions):
            raise ValueError(f"Invalid raw caption at {label} image_id={image_id}")
        out.append({"image_id": image_id, "raw_captions": [x.strip() for x in captions]})
    return sorted(out, key=lambda x: x["image_id"])


def load_annotation_images(path, split):
    obj = read_json(path)
    images = obj.get("images")
    if not isinstance(images, list):
        raise ValueError(f"{path} has no COCO images list")
    by_id = {}
    for image in images:
        iid = int(image["id"])
        if iid in by_id:
            raise ValueError(f"Duplicate image id {iid} in {path}")
        filename = image.get("file_name")
        if not filename or split not in str(filename).lower():
            raise ValueError(f"Invalid {split} filename for image_id={iid}: {filename}")
        by_id[iid] = dict(image)
    return obj, by_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-train", required=True)
    p.add_argument("--raw-val", required=True)
    p.add_argument("--train-annotations", required=True)
    p.add_argument("--val-annotations", required=True)
    p.add_argument("--gallery", required=True)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--expected-train-images", type=int, default=82783)
    p.add_argument("--expected-val-images", type=int, default=40504)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    input_dir = Path(args.input_dir).resolve()
    if input_dir.exists() and any(input_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"Input snapshot already exists: {input_dir}; use a new RUN_TAG or --overwrite")
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)

    train_rows_full = validate_raw(read_json(args.raw_train), "train")
    val_rows_full = validate_raw(read_json(args.raw_val), "val")
    train_ann_obj, train_meta = load_annotation_images(args.train_annotations, "train")
    val_ann_obj, val_meta = load_annotation_images(args.val_annotations, "val")
    train_ids_full = {int(x["image_id"]) for x in train_rows_full}
    val_ids_full = {int(x["image_id"]) for x in val_rows_full}
    if train_ids_full & val_ids_full:
        raise ValueError("Train2014 and Val2014 image IDs overlap")
    if train_ids_full != set(train_meta):
        raise ValueError("Raw Train2014 IDs do not exactly match official annotation image IDs")
    if val_ids_full != set(val_meta):
        raise ValueError("Raw Val2014 IDs do not exactly match official annotation image IDs")
    if args.expected_train_images and len(train_rows_full) != args.expected_train_images:
        raise ValueError(f"Expected {args.expected_train_images} train images, found {len(train_rows_full)}")
    if args.expected_val_images and len(val_rows_full) != args.expected_val_images:
        raise ValueError(f"Expected {args.expected_val_images} val images, found {len(val_rows_full)}")
    train_rows = train_rows_full[:args.limit_train] if args.limit_train > 0 else train_rows_full
    val_rows = val_rows_full[:args.limit_val] if args.limit_val > 0 else val_rows_full
    if not train_rows or not val_rows:
        raise ValueError("Both train and validation splits must be non-empty")
    train_ids = {int(x["image_id"]) for x in train_rows}
    val_ids = {int(x["image_id"]) for x in val_rows}

    # Import the repository's exact-match CoCu gallery parser and caption matcher.
    import sys
    sys.path.insert(0, str(ROOT / "experiments" / "cocu_imagelevel_compare"))
    from build_curated_concepts import build_image_semantics, load_exact_gallery

    gallery = load_exact_gallery(args.gallery)
    train_images = [train_meta[i] for i in sorted(train_ids)]
    train_captions = {int(x["image_id"]): x["raw_captions"] for x in train_rows}
    semantics = build_image_semantics(train_images, train_captions, gallery)
    observed = {concept for concepts in semantics for concept in concepts}
    train_gallery = [concept for concept in gallery if concept in observed]
    if not train_gallery:
        raise ValueError("No exact-gallery concepts were found in Train2014 raw captions")

    annotations = []
    for row in train_rows:
        iid = int(row["image_id"])
        for j, caption in enumerate(row["raw_captions"]):
            annotations.append({"id": iid * 10 + j, "image_id": iid, "caption": caption})
    write_json(input_dir / "train_coco.json", {"images": train_images, "annotations": annotations})
    write_json(input_dir / "train_gallery.json", {"concept": train_gallery})
    all_rows = sorted(train_rows + val_rows, key=lambda x: x["image_id"])
    write_json(input_dir / "raw_captions.json", all_rows)
    write_json(input_dir / "split.json", {
        "protocol": "official_coco2014_train2014_val2014",
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "train_images": len(train_ids),
        "val_images": len(val_ids),
        "captions_per_image": 5,
        "random_split": False,
    })

    # Base PTH files are the original Talk2DINO image/annotation schema used by
    # dino_extraction_v2.py. No image files are copied into the experiment.
    for split, meta in (("train", train_meta), ("val", val_meta)):
        ids = sorted(train_ids if split == "train" else val_ids)
        pth = input_dir / f"base_{split}.pth"
        torch.save({"images": [{"id": i, "file_name": meta[i]["file_name"]} for i in ids], "annotations": []}, pth)

    write_json(input_dir / "input_manifest.json", {
        "dataset": "MSCOCO2014",
        "caption_source": "official COCO2014 caption annotations normalized by full_mscoco14_ecsd/build_raw_captions.py",
        "raw_train_source": str(Path(args.raw_train).resolve()),
        "raw_train_sha256": sha256(args.raw_train),
        "raw_val_source": str(Path(args.raw_val).resolve()),
        "raw_val_sha256": sha256(args.raw_val),
        "train_annotation_sha256": sha256(args.train_annotations),
        "val_annotation_sha256": sha256(args.val_annotations),
        "gallery_source": str(Path(args.gallery).resolve()),
        "gallery_sha256": sha256(args.gallery),
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "train_gallery_concepts": len(train_gallery),
        "captions_per_image": 5,
        "raw_only": True,
        "validation_captions_used_for_gallery": False,
        "image_files_copied": False,
    })
    print(f"[prepare-full] PASS: {len(train_rows)} train / {len(val_rows)} val; {len(train_gallery)} train-only gallery concepts")
    print(f"[prepare-full] snapshot: {input_dir}")


if __name__ == "__main__":
    main()
