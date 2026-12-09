#!/usr/bin/env python3
"""Prepare and audit the five-arm 5K Caption Diversity experiment.

This is an isolated side-car. It reuses the repository's original
dino_extraction_v2.py, text_features_extraction.py, train.py and OVSS evaluator.
No original Talk2DINO source file is modified.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import random
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIELD_MAP = Path(__file__).resolve().parent / "configs" / "caption_fields.json"
ARMS = ("raw", "rich", "rich_weaken", "rich_diversity", "diversity")
ALIASES = {
    "raw": ("raw_captions", "raw", "captions_raw"),
    "rich": ("rich_captions", "rich", "captions_rich"),
    "rich_weaken": ("rich_weaken_captions", "rich_weaken", "rich_weakened_captions"),
    "rich_diversity": ("rich_diversity_captions", "rich_diversity", "captions_rich_diversity"),
    "diversity": ("diversity_captions", "diversity", "captions_diversity"),
}


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_field_map(path):
    path = Path(path)
    mapping = json.loads(path.read_text(encoding="utf-8"))
    missing = [arm for arm in ARMS if arm not in mapping]
    if missing:
        raise ValueError("Caption field map is missing arms: {}".format(missing))
    return {arm: str(mapping[arm]) for arm in ARMS}


def load_captions(path, field_map, expected_images=5000):
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Caption JSON must be a list of image records.")

    caption_map = {}
    resolved_fields = {}
    for row_index, row in enumerate(rows):
        if not isinstance(row, dict) or "image_id" not in row:
            raise ValueError("Record {} is missing image_id.".format(row_index))
        image_id = int(row["image_id"])
        if image_id in caption_map:
            raise ValueError("Duplicate image_id: {}".format(image_id))

        caption_map[image_id] = {}
        for arm in ARMS:
            requested = field_map[arm]
            candidates = tuple(dict.fromkeys((requested,) + ALIASES[arm]))
            actual = resolved_fields.get(arm)
            if actual is None:
                actual = next((key for key in candidates if key in row), None)
                if actual is None:
                    raise KeyError(
                        "Cannot resolve caption field for arm={!r}. Requested={!r}; "
                        "available keys={}. Edit {}.".format(
                            arm, requested, sorted(row.keys()), DEFAULT_FIELD_MAP
                        )
                    )
                resolved_fields[arm] = actual
            if actual not in row:
                raise KeyError(
                    "image_id={} is missing resolved field {!r} for arm {}.".format(
                        image_id, actual, arm
                    )
                )
            captions = row[actual]
            if not isinstance(captions, list) or len(captions) != 5:
                raise ValueError(
                    "image_id={} field={} must contain exactly five captions.".format(
                        image_id, actual
                    )
                )
            if not all(isinstance(x, str) and x.strip() for x in captions):
                raise ValueError(
                    "image_id={} field={} contains an empty/non-string caption.".format(
                        image_id, actual
                    )
                )
            caption_map[image_id][arm] = [x.strip() for x in captions]

    if expected_images is not None and len(caption_map) != expected_images:
        raise ValueError(
            "Expected {} unique images, found {}.".format(
                expected_images, len(caption_map)
            )
        )
    return caption_map, resolved_fields


def resolve_image(image_root, image_id):
    """Resolve COCO 2014 train/val images in common subset layouts."""
    image_root = Path(image_root).resolve()
    filenames = (
        "COCO_train2014_{:012d}.jpg".format(image_id),
        "COCO_val2014_{:012d}.jpg".format(image_id),
    )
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
    searched = "\n".join("  - {}".format(x) for x in directories)
    raise FileNotFoundError(
        "Cannot locate COCO image_id={} under {}.\nSearched:\n{}\n"
        "Expected a filename such as {} or {}.".format(
            image_id, image_root, searched, filenames[0], filenames[1]
        )
    )


def init(args):
    field_map = load_field_map(args.field_map)
    caption_map, resolved_fields = load_captions(
        args.captions, field_map, args.expected_images
    )
    work_dir = Path(args.work).resolve()
    image_root = Path(args.images).resolve()
    stage_dir = work_dir / "images" / "train2014"
    stage_dir.mkdir(parents=True, exist_ok=True)

    images, manifest = [], []
    for image_id in sorted(caption_map):
        source = resolve_image(image_root, image_id)
        staged_name = "COCO_train2014_{:012d}.jpg".format(image_id)
        target = stage_dir / staged_name
        if target.is_symlink():
            if not target.exists() or target.resolve() != source:
                raise RuntimeError(
                    "Existing staged symlink points elsewhere: {}\nExpected: {}\n"
                    "Use a fresh WORK_DIR or remove the stale link manually.".format(
                        target, source
                    )
                )
        elif target.exists():
            if not filecmp.cmp(str(target), str(source), shallow=False):
                raise RuntimeError(
                    "Existing staged file differs from source: {}. Use a fresh WORK_DIR.".format(
                        target
                    )
                )
        else:
            target.symlink_to(source)

        images.append({"id": image_id, "file_name": staged_name})
        manifest.append(
            {
                "image_id": image_id,
                "staged_file": str(target),
                "source_file": str(source),
            }
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images, "annotations": []}, work_dir / "base.pth")
    save_json(manifest, work_dir / "image_manifest.json")
    save_json(
        {
            "num_images": len(images),
            "caption_json": str(Path(args.captions).resolve()),
            "image_root": str(image_root),
            "staged_images": str(stage_dir),
            "caption_fields_requested": field_map,
            "caption_fields_resolved": resolved_fields,
            "arms": list(ARMS),
            "note": (
                "Staged filenames use the COCO_train2014 prefix so the original "
                "DINO extractor reads them from WORK_DIR/images/train2014."
            ),
        },
        work_dir / "prepare_metadata.json",
    )
    print("[init] staged {} images".format(len(images)))
    print("[init] base annotation: {}".format(work_dir / "base.pth"))
    print("[init] resolved caption fields: {}".format(resolved_fields))


def assemble(args):
    field_map = load_field_map(args.field_map)
    caption_map, resolved_fields = load_captions(
        args.captions, field_map, args.expected_images
    )
    work_dir = Path(args.work).resolve()
    dino_path = work_dir / "dino.pth"
    if not dino_path.is_file():
        raise FileNotFoundError(
            "Missing {}. Run dino_extraction_v2.py or provide DINO_FEATURES.".format(dino_path)
        )

    dino_data = torch_load(dino_path)
    if "images" not in dino_data:
        raise ValueError("dino.pth does not contain an 'images' list.")
    image_by_id = {}
    for image in dino_data["images"]:
        image_id = int(image["id"])
        if image_id in image_by_id:
            raise ValueError("Duplicate image_id in dino.pth: {}".format(image_id))
        image_by_id[image_id] = image

    caption_ids = set(caption_map)
    dino_ids = set(image_by_id)
    if caption_ids != dino_ids:
        raise ValueError(
            "DINO feature IDs and caption IDs differ. Missing features (first 20): {}; "
            "extra features (first 20): {}".format(
                sorted(caption_ids - dino_ids)[:20], sorted(dino_ids - caption_ids)[:20]
            )
        )
    ids = sorted(caption_ids)
    if args.val_images <= 0 or args.val_images >= len(ids):
        raise ValueError("--val-images must be between 1 and image_count - 1.")

    rng = random.Random(args.split_seed)
    shuffled_ids = ids[:]
    rng.shuffle(shuffled_ids)
    val_ids = set(shuffled_ids[: args.val_images])
    train_ids = caption_ids - val_ids
    save_json(sorted(val_ids), work_dir / "val_ids.json")
    save_json(sorted(train_ids), work_dir / "train_ids.json")
    save_json(
        {
            "split_seed": args.split_seed,
            "num_images": len(ids),
            "train_images": len(train_ids),
            "val_images": len(val_ids),
            "captions_per_image": 5,
            "train_annotations_per_arm": len(train_ids) * 5,
            "val_annotations_per_arm": len(val_ids) * 5,
            "arms": list(ARMS),
            "caption_fields_resolved": resolved_fields,
        },
        work_dir / "split_metadata.json",
    )

    for arm in ARMS:
        for split, selected_ids in (("train", train_ids), ("val", val_ids)):
            selected_sorted = sorted(selected_ids)
            images = [image_by_id[image_id] for image_id in selected_sorted]
            annotations = []
            for image_id in selected_sorted:
                for caption_index, caption in enumerate(caption_map[image_id][arm]):
                    annotations.append(
                        {
                            "id": image_id * 10 + caption_index,
                            "image_id": image_id,
                            "caption": caption,
                        }
                    )
            output_path = work_dir / "{}_{}.pth".format(arm, split)
            torch.save({"images": images, "annotations": annotations}, output_path)
            print(
                "[assemble] {}_{}: {} images / {} captions -> {}".format(
                    arm, split, len(images), len(annotations), output_path
                )
            )
    print("[assemble] shared validation IDs: {}".format(work_dir / "val_ids.json"))


def audit(args):
    work_dir = Path(args.work).resolve()
    val_ids_path = work_dir / "val_ids.json"
    if not val_ids_path.is_file():
        raise FileNotFoundError("Missing {}. Run assemble first.".format(val_ids_path))
    val_ids = set(
        int(value) for value in json.loads(val_ids_path.read_text(encoding="utf-8"))
    )
    all_ids = set()
    optional_maps = []

    for arm in ARMS:
        split_ids = {}
        for split in ("train", "val"):
            path = work_dir / "{}_{}.pth".format(arm, split)
            if not path.is_file():
                raise FileNotFoundError("Missing feature file: {}".format(path))
            data = torch_load(path)
            image_ids = [int(image["id"]) for image in data["images"]]
            if len(image_ids) != len(set(image_ids)):
                raise ValueError("{} contains duplicate image IDs.".format(path))
            ids = set(image_ids)
            split_ids[split] = ids

            required_image_fields = ("disentangled_self_attn", "avg_self_attn_out")
            for image in data["images"]:
                missing = [key for key in required_image_fields if key not in image]
                if missing:
                    raise ValueError("{} image_id={} missing DINO fields {}.".format(
                        path, image.get("id"), missing
                    ))
            has_maps = all("self_attn_maps" in image for image in data["images"])
            optional_maps.append(has_maps)

            groups = {}
            for ann in data["annotations"]:
                groups.setdefault(int(ann["image_id"]), []).append(ann)
                if not isinstance(ann.get("caption"), str) or not ann["caption"].strip():
                    raise ValueError("{} contains an empty caption.".format(path))
                if not torch.is_tensor(ann.get("ann_feats")):
                    raise ValueError(
                        "{} is missing CLIP ann_feats. Run text_features_extraction.py first.".format(path)
                    )
            if set(groups) != ids:
                raise ValueError("{} annotation image IDs do not match image IDs.".format(path))
            bad = [(iid, len(rows)) for iid, rows in groups.items() if len(rows) != 5]
            if bad:
                raise ValueError("{} expected exactly five captions per image; examples={}".format(path, bad[:5]))

        if split_ids["train"] & split_ids["val"]:
            raise ValueError("{} has train/validation image overlap.".format(arm))
        if len(split_ids["train"]) + len(split_ids["val"]) != args.expected_images:
            raise ValueError("{} train + val image count is incorrect.".format(arm))
        if split_ids["val"] != val_ids:
            raise ValueError("{} validation IDs differ from shared val_ids.json.".format(arm))
        arm_ids = split_ids["train"] | split_ids["val"]
        if all_ids and arm_ids != all_ids:
            raise ValueError("Image ID sets differ across caption arms.")
        all_ids = arm_ids
        print("[audit] {}: train={} images, val={} images".format(
            arm, len(split_ids["train"]), len(split_ids["val"])
        ))

    report = {
        "status": "ok",
        "num_images": len(all_ids),
        "num_train_images": args.expected_images - args.val_images,
        "num_val_images": args.val_images,
        "captions_per_image": 5,
        "arms": list(ARMS),
        "same_image_ids_across_arms": True,
        "same_validation_ids_across_arms": True,
        "clip_features_present": True,
        "dino_disentangled_and_avg_features_present": True,
        "self_attention_maps_present_in_all_files": all(optional_maps),
        "self_attention_maps_optional": True,
    }
    save_json(report, work_dir / "audit_report.json")
    print("[audit] PASS -> {}".format(work_dir / "audit_report.json"))
    print("[audit] self_attn_maps present in all files: {}".format(all(optional_maps)))


def add_common(parser):
    parser.add_argument("--field-map", default=str(DEFAULT_FIELD_MAP))
    parser.add_argument("--expected-images", type=int, default=5000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="Validate captions and stage source images.")
    add_common(p)
    p.add_argument("--captions", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--work", required=True)
    p.set_defaults(func=init)

    p = sub.add_parser("assemble", help="Build five caption arms using one shared split.")
    add_common(p)
    p.add_argument("--captions", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--val-images", type=int, default=500)
    p.set_defaults(func=assemble)

    p = sub.add_parser("audit", help="Audit all ten feature files.")
    add_common(p)
    p.add_argument("--work", required=True)
    p.add_argument("--val-images", type=int, default=500)
    p.set_defaults(func=audit)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
