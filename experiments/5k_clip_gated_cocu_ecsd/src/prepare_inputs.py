#!/usr/bin/env python3
"""Prepare a raw-caption-only input snapshot for CLIP-Gated CoCu-ECSD."""
import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ECSD_PREP = ROOT / "experiments" / "5k_ecsd"
COCU_DIR = ROOT / "experiments" / "cocu_imagelevel_compare"
sys.path.insert(0, str(ECSD_PREP))
sys.path.insert(0, str(COCU_DIR))

import prepare as old_prepare  # noqa: E402
from build_curated_concepts import build_image_semantics, load_exact_gallery  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captions", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--gallery", required=True)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--expected-images", type=int, default=5000)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--val-images", type=int, default=500)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    source = Path(args.captions).resolve()
    image_root = Path(args.images).resolve()
    gallery_path = Path(args.gallery).resolve()
    input_dir = Path(args.input_dir).resolve()
    for path in (source, image_root, gallery_path):
        if not path.exists():
            raise FileNotFoundError(path)

    if input_dir.exists() and any(input_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                "Input directory already contains data: {}. Use a new RUN_TAG or --overwrite.".format(input_dir)
            )
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)

    rows = read_json(source)
    if not isinstance(rows, list):
        raise ValueError("Raw caption JSON must be a list of {image_id, raw_captions} records.")
    if args.expected_images and len(rows) != args.expected_images:
        raise ValueError("Expected {} records, found {}.".format(args.expected_images, len(rows)))

    sanitized = []
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "image_id" not in row:
            raise ValueError("Record {} is missing image_id.".format(index))
        image_id = int(row["image_id"])
        if image_id in seen:
            raise ValueError("Duplicate image_id {}.".format(image_id))
        seen.add(image_id)
        captions = row.get("raw_captions")
        if not isinstance(captions, list) or len(captions) != 5:
            raise ValueError("image_id={} must contain exactly five raw_captions.".format(image_id))
        if not all(isinstance(x, str) and x.strip() for x in captions):
            raise ValueError("Invalid raw caption at image_id={}.".format(image_id))
        sanitized.append({"image_id": image_id, "raw_captions": [x.strip() for x in captions]})

    sanitized.sort(key=lambda x: x["image_id"])
    if args.limit > 0:
        sanitized = sanitized[:args.limit]
    if not 1 < args.val_images < len(sanitized):
        raise ValueError("val-images must be between 2 and selected_image_count-1.")

    raw_copy = input_dir / "raw_captions.json"
    write_json(raw_copy, sanitized)

    # Reuse the existing 5k ECSD image resolver and symlink staging. Restrict its
    # caption schema to raw_captions so rich/LLM captions are never read.
    old_prepare.ARMS = {"raw": "raw_captions"}
    old_prepare.init(argparse.Namespace(
        captions=str(raw_copy), images=str(image_root), work=str(input_dir),
        expected_images=len(sanitized),
    ))

    ids = [int(x["image_id"]) for x in sanitized]
    shuffled = ids[:]
    random.Random(args.split_seed).shuffle(shuffled)
    val_ids = sorted(shuffled[:args.val_images])
    val_set = set(val_ids)
    train_ids = sorted(set(ids) - val_set)
    write_json(input_dir / "split.json", {
        "seed": args.split_seed,
        "num_images": len(ids),
        "train_ids": train_ids,
        "val_ids": val_ids,
        "train_images": len(train_ids),
        "val_images": len(val_ids),
        "captions_per_image": 5,
    })

    base = torch_load(input_dir / "base.pth")
    image_by_id = {int(x["id"]): x for x in base["images"]}
    rows_by_id = {int(x["image_id"]): x["raw_captions"] for x in sanitized}
    train_images = [image_by_id[i] for i in train_ids]
    train_captions = {i: rows_by_id[i] for i in train_ids}
    annotations = []
    for image_id in train_ids:
        for j, caption in enumerate(train_captions[image_id]):
            annotations.append({"id": image_id * 10 + j, "image_id": image_id, "caption": caption})
    write_json(input_dir / "train_coco.json", {"images": train_images, "annotations": annotations})

    # Reuse the repository's exact-match CoCu gallery parser and phrase matcher,
    # but restrict the gallery to concepts actually observed in TRAIN raw captions.
    gallery = load_exact_gallery(gallery_path)
    semantics = build_image_semantics(train_images, train_captions, gallery)
    observed = set(concept for concepts in semantics for concept in concepts)
    train_gallery = [concept for concept in gallery if concept in observed]
    if not train_gallery:
        raise ValueError("No exact-gallery concepts were found in training raw captions.")
    write_json(input_dir / "train_gallery.json", {"concept": train_gallery})

    write_json(input_dir / "input_manifest.json", {
        "source_captions": str(source),
        "source_sha256": sha256(source),
        "raw_snapshot": str(raw_copy),
        "raw_snapshot_sha256": sha256(raw_copy),
        "image_root": str(image_root),
        "gallery_source": str(gallery_path),
        "gallery_sha256": sha256(gallery_path),
        "selected_images": len(sanitized),
        "train_images": len(train_ids),
        "val_images": len(val_ids),
        "raw_only": True,
        "rich_caption_fields_loaded": False,
        "train_gallery_concepts": len(train_gallery),
        "image_staging": "symlinks to original COCO files",
    })
    print("[prepare-inputs] PASS: {} train / {} val; {} train-only gallery concepts".format(
        len(train_ids), len(val_ids), len(train_gallery)
    ))
    print("[prepare-inputs] input snapshot: {}".format(input_dir))


if __name__ == "__main__":
    main()
