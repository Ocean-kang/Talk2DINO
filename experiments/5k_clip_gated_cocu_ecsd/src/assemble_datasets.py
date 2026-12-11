#!/usr/bin/env python3
"""Assemble Talk2DINO PTH datasets from raw-only captions and DINO features."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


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


def assemble(args):
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    dataset_dir = output_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = read_json(input_dir / "raw_captions.json")
    raw_by_id = {int(r["image_id"]): r["raw_captions"] for r in raw_rows}
    split = read_json(input_dir / "split.json")
    train_ids = [int(x) for x in split["train_ids"]]
    val_ids = [int(x) for x in split["val_ids"]]
    selected_rows = read_json(output_dir / "captions" / "selected_captions.json")
    selected_by_id = {int(r["image_id"]): r for r in selected_rows}
    if set(selected_by_id) != set(train_ids):
        raise ValueError("Selected caption image IDs differ from the raw train split.")

    dino_path = output_dir / "features" / "dino.pth"
    dino = torch_load(dino_path)
    dino_images = dino.get("images", [])
    dino_by_id = {int(x["id"]): x for x in dino_images}
    if len(dino_by_id) != len(dino_images) or set(dino_by_id) != set(raw_by_id):
        raise ValueError("DINO feature image IDs do not exactly match the raw input snapshot.")

    arms = [x for x in args.arms.split() if x]
    if "raw" not in arms:
        arms.insert(0, "raw")
    for arm in arms:
        if arm != "raw" and any(arm not in selected_by_id[i] for i in train_ids):
            raise ValueError("Selected caption arm {!r} is missing for one or more train images.".format(arm))

    def build(split_name, ids, arm):
        feature_key = "disentangled_self_attn" if split_name == "train" else "avg_self_attn_out"
        images = []
        annotations = []
        for image_id in ids:
            item = dino_by_id[image_id]
            if feature_key not in item:
                raise KeyError("DINO feature {!r} missing for image_id={}.".format(feature_key, image_id))
            images.append({
                "id": image_id,
                "file_name": item.get("file_name", "COCO_train2014_{:012d}.jpg".format(image_id)),
                feature_key: item[feature_key],
            })
            if split_name == "val" or arm == "raw":
                captions = raw_by_id[image_id]
            else:
                captions = selected_by_id[image_id][arm]
            if len(captions) != 5 or not all(isinstance(x, str) and x.strip() for x in captions):
                raise ValueError("Invalid five-caption contract for {} image_id={}.".format(arm, image_id))
            for index, caption in enumerate(captions):
                annotations.append({
                    "id": image_id * 100 + index,
                    "image_id": image_id,
                    "caption": caption.strip(),
                })
        path = dataset_dir / ("{}_{}.pth".format(arm, split_name))
        torch.save({"images": images, "annotations": annotations}, path)
        print("[assemble] {}_{}: {} images / {} captions -> {}".format(
            arm, split_name, len(images), len(annotations), path
        ))
        return path

    for arm in arms:
        build("train", train_ids, arm)
    # A single Raw validation set is shared by every caption arm.
    build("val", val_ids, "raw")
    write_json(dataset_dir / "dataset_manifest.json", {
        "arms": arms,
        "train_images": len(train_ids),
        "val_images": len(val_ids),
        "captions_per_image": 5,
        "shared_validation": "raw_val.pth",
        "dino_source_sha256": sha256(dino_path),
    })


def audit(args):
    dataset_dir = Path(args.output_dir) / "datasets"
    manifest = read_json(dataset_dir / "dataset_manifest.json")
    report = {}
    for arm in manifest["arms"]:
        path = dataset_dir / "{}_train.pth".format(arm)
        data = torch_load(path)
        images = data.get("images", [])
        annotations = data.get("annotations", [])
        ids = [int(x["id"]) for x in images]
        counts = Counter(int(x["image_id"]) for x in annotations)
        if len(ids) != len(set(ids)) or len(ids) != manifest["train_images"]:
            raise ValueError("Invalid image IDs/count in {}.".format(path))
        if set(counts) != set(ids) or any(counts[i] != 5 for i in ids):
            raise ValueError("Each image must have exactly five annotations in {}.".format(path))
        if any("disentangled_self_attn" not in x for x in images):
            raise ValueError("Missing DINO training features in {}.".format(path))
        if any(not torch.is_tensor(a.get("ann_feats")) or a["ann_feats"].numel() != 512 for a in annotations):
            raise ValueError("Missing/invalid 512-D CLIP ann_feats in {}. Run text_features_extraction.py.".format(path))
        if any(not torch.isfinite(a["ann_feats"]).all() for a in annotations):
            raise ValueError("Non-finite CLIP ann_feats in {}.".format(path))
        report[path.name] = {"images": len(images), "annotations": len(annotations), "sha256": sha256(path)}

    val_path = dataset_dir / "raw_val.pth"
    val_data = torch_load(val_path)
    val_images = val_data.get("images", [])
    val_anns = val_data.get("annotations", [])
    val_ids = [int(x["id"]) for x in val_images]
    val_counts = Counter(int(x["image_id"]) for x in val_anns)
    if len(val_ids) != manifest["val_images"] or set(val_counts) != set(val_ids) or any(val_counts[i] != 5 for i in val_ids):
        raise ValueError("Invalid shared Raw validation PTH.")
    if any("avg_self_attn_out" not in x for x in val_images):
        raise ValueError("Missing DINO validation features.")
    if any(not torch.is_tensor(a.get("ann_feats")) or a["ann_feats"].numel() != 512 for a in val_anns):
        raise ValueError("Missing/invalid CLIP ann_feats in raw_val.pth.")
    report["raw_val.pth"] = {"images": len(val_images), "annotations": len(val_anns), "sha256": sha256(val_path)}
    write_json(Path(args.output_dir) / "audit_report.json", {
        "status": "ok",
        "dataset_manifest": manifest,
        "datasets": report,
        "same_shared_validation_for_all_arms": True,
        "captions_per_image": 5,
    })
    print("[audit] PASS: all PTH datasets contain DINO features and CLIP ann_feats.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("assemble")
    a.add_argument("--input-dir", required=True)
    a.add_argument("--output-dir", required=True)
    a.add_argument("--arms", required=True)
    a.set_defaults(func=assemble)
    b = sub.add_parser("audit")
    b.add_argument("--output-dir", required=True)
    b.set_defaults(func=audit)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
