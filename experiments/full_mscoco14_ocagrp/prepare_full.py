#!/usr/bin/env python3
"""Validate full COCO Raw feature files, make manifests, and assemble Hybrid PTHs."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

import torch


def torch_load(path: str | Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_json(obj, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _validate_split(path: Path, split: str, expected_images: int, captions_per_image: int,
                    image_root: Path | None = None) -> Dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {split} Raw PTH: {path}\n"
            "Run experiments/full_mscoco14_ecsd/run_preprocess.sh first, or set "
            "BASE_TRAIN_PTH / BASE_VAL_PTH to compatible full Raw PTH files."
        )
    data = torch_load(path)
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    if not images or not annotations:
        raise ValueError(f"{path} must contain non-empty images and annotations")
    ids = [int(x["id"]) for x in images]
    id_set = set(ids)
    if len(ids) != len(id_set):
        raise ValueError(f"Duplicate image IDs in {path}")
    if expected_images > 0 and len(images) != expected_images:
        raise ValueError(f"{split}: found {len(images)} images, expected {expected_images}")

    base_feature = "disentangled_self_attn" if split == "train" else "avg_self_attn_out"
    for im in images:
        if not im.get("file_name"):
            raise ValueError(f"Image {im['id']} has no file_name")
        feat = im.get(base_feature)
        if not torch.is_tensor(feat):
            raise ValueError(f"Image {im['id']} missing tensor field {base_feature}")
        expected_shape = (12, 768) if split == "train" else (768,)
        if tuple(feat.shape) != expected_shape:
            raise ValueError(f"Image {im['id']} {base_feature} shape={tuple(feat.shape)}, expected={expected_shape}")
        if image_root is not None:
            image_path = image_root / ("train2014" if split == "train" else "val2014") / Path(im["file_name"]).name
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing COCO image: {image_path}")

    counts = Counter(int(a["image_id"]) for a in annotations)
    if set(counts) != id_set:
        raise ValueError(f"{split}: annotation image IDs do not match image IDs")
    wrong = [(iid, n) for iid, n in counts.items() if n != captions_per_image]
    if wrong:
        raise ValueError(f"{split}: expected {captions_per_image} captions/image; examples={wrong[:10]}")
    for ann in annotations:
        if not isinstance(ann.get("caption"), str) or not ann["caption"].strip():
            raise ValueError(f"Invalid caption annotation in {path}: {ann.get('id')}")
        emb = ann.get("ann_feats")
        if not torch.is_tensor(emb) or emb.numel() != 512:
            raise ValueError(f"Annotation {ann.get('id')} missing 512-D CLIP ann_feats")

    return {
        "path": str(path.resolve()),
        "num_images": len(images),
        "num_annotations": len(annotations),
        "image_ids": id_set,
        "images": [{"id": int(im["id"]), "file_name": im["file_name"]} for im in images],
        "annotation_count_per_image": captions_per_image,
        "base_feature": base_feature,
    }


def validate(args):
    work = Path(args.work).resolve()
    image_root = Path(args.coco_root).resolve() if args.coco_root else None
    train = _validate_split(Path(args.train_pth), "train", args.expected_train_images,
                            args.captions_per_image, image_root)
    val = _validate_split(Path(args.val_pth), "val", args.expected_val_images,
                          args.captions_per_image, image_root)
    overlap = train["image_ids"] & val["image_ids"]
    if overlap:
        raise ValueError(f"Train/Val image ID overlap: {sorted(overlap)[:20]}")

    work.mkdir(parents=True, exist_ok=True)
    for split, info in (("train", train), ("val", val)):
        records = [{"id": int(im["id"]), "file_name": im["file_name"]} for im in info["images"]]
        save_json(records, work / f"image_manifest_{split}.json")

    # Discover the global head bank on a deterministic, train-only sample.
    records = [{"id": int(im["id"]), "file_name": im["file_name"]} for im in train["images"]]
    records.sort(key=lambda x: x["id"])
    rng = random.Random(args.discovery_seed)
    if args.discovery_limit > 0 and args.discovery_limit < len(records):
        chosen_ids = set(rng.sample([x["id"] for x in records], args.discovery_limit))
        sample = [x for x in records if x["id"] in chosen_ids]
    else:
        sample = records
    torch.save({"images": sample, "annotations": []}, work / "discovery_base.pth")
    save_json([], work / "discovery_val_ids.json")

    report = {
        "status": "ok",
        "dataset": "MSCOCO2014",
        "caption_source": "Raw five human captions/image; supplied source PTHs must be Raw arms",
        "train": {k: v for k, v in train.items() if k not in ("image_ids", "images")},
        "val": {k: v for k, v in val.items() if k not in ("image_ids", "images")},
        "train_val_disjoint": True,
        "captions_per_image": args.captions_per_image,
        "discovery_images": len(sample),
        "discovery_seed": args.discovery_seed,
        "discovery_split": "Train2014 only",
        "image_root": str(image_root) if image_root else None,
    }
    save_json(report, work / "source_audit.json")
    print(f"[VALIDATE] PASS train={len(train['images'])}/{len(train['images']) * args.captions_per_image} captions; "
          f"val={len(val['images'])}/{len(val['images']) * args.captions_per_image} captions")
    print(f"[DISCOVERY SAMPLE] {len(sample)} train images -> {work / 'discovery_base.pth'}")


def _load_feature_chunks(features_dir: Path):
    feature_map = {}
    files = sorted(features_dir.glob("rank_*/chunk_*.pt"))
    if not files:
        raise FileNotFoundError(f"No feature chunks found under {features_dir}")
    for path in files:
        chunk = torch_load(path)
        for item in chunk.get("features", []):
            iid = int(item["image_id"])
            if iid in feature_map:
                raise ValueError(f"Duplicate extracted feature for image_id={iid}")
            baseline = item.get("baseline_cls")
            object_qkv = item.get("object_qkv")
            if not torch.is_tensor(baseline) or tuple(baseline.shape) != (12, 768):
                raise ValueError(f"Bad baseline_cls shape in {path}: {getattr(baseline, 'shape', None)}")
            if not torch.is_tensor(object_qkv) or tuple(object_qkv.shape) != (12, 768):
                raise ValueError(f"Bad object_qkv shape in {path}: {getattr(object_qkv, 'shape', None)}")
            feature_map[iid] = (baseline, object_qkv)
    return feature_map, files


def merge_hybrid(args):
    source_path = Path(args.source).resolve()
    features_dir = Path(args.features_dir).resolve()
    out_path = Path(args.out).resolve()
    source = torch_load(source_path)
    images = source.get("images", [])
    source_ids = {int(im["id"]) for im in images}
    feature_map, chunk_files = _load_feature_chunks(features_dir)
    feature_ids = set(feature_map)
    if source_ids != feature_ids:
        raise ValueError(
            f"Extracted feature IDs mismatch for {args.split}: "
            f"missing={sorted(source_ids-feature_ids)[:20]}, extra={sorted(feature_ids-source_ids)[:20]}"
        )

    baseline_cosines = []
    new_images = []
    for im in images:
        iid = int(im["id"])
        recomputed_baseline, object_qkv = feature_map[iid]
        # Preserve the exact original Talk2DINO per-head representation on Train2014.
        # Val2014's original protocol stores only avg_self_attn_out, so use the
        # freshly recomputed 12 per-head CLS features for the Hybrid validation arm.
        source_baseline = im.get("disentangled_self_attn")
        if args.split == "train" and torch.is_tensor(source_baseline) and tuple(source_baseline.shape) == (12, 768):
            baseline = source_baseline.detach().cpu().float()
            cos = torch.nn.functional.cosine_similarity(
                baseline.float(), recomputed_baseline.float(), dim=-1
            ).mean().item()
            baseline_cosines.append(float(cos))
        else:
            baseline = recomputed_baseline.float()
        hybrid = torch.cat([baseline.float(), object_qkv.float()], dim=0).to(dtype=torch.float16).contiguous()
        if tuple(hybrid.shape) != (24, 768):
            raise RuntimeError(f"Unexpected hybrid feature shape for image {iid}: {tuple(hybrid.shape)}")
        item = dict(im)
        item["object_hybrid"] = hybrid
        new_images.append(item)

    out_data = dict(source)
    out_data["images"] = new_images
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(out_data, tmp_path)
    tmp_path.replace(out_path)

    meta = {
        "split": args.split,
        "source_pth": str(source_path),
        "output_pth": str(out_path),
        "num_images": len(new_images),
        "num_annotations": len(source.get("annotations", [])),
        "feature_field": "object_hybrid",
        "feature_shape": [24, 768],
        "feature_dtype": "float16",
        "feature_composition": ["12 original CLS-to-patch Attention pooled features", "12 Object-DINO QKV affinity pooled features"],
        "selected_heads_file": str(Path(args.discovery).resolve()),
        "num_feature_chunks": len(chunk_files),
        "train_original_vs_recomputed_baseline_mean_cosine": (
            sum(baseline_cosines) / len(baseline_cosines) if baseline_cosines else None
        ),
        "note": "Hybrid train uses the exact source disentangled_self_attn for its original 12 candidates; validation uses recomputed 12 per-head CLS candidates because the original full protocol stores only avg_self_attn_out for Val2014.",
    }
    save_json(meta, out_path.with_suffix(".meta.json"))
    print(f"[MERGE] {args.split}: {len(new_images)} images -> {out_path}")
    if baseline_cosines:
        mean_cos = sum(baseline_cosines) / len(baseline_cosines)
        print(f"[AUDIT] source vs recomputed original CLS features mean cosine={mean_cos:.6f}")
        if mean_cos < 0.98:
            print("[WARN] Recomputed CLS features differ from cached Talk2DINO train features; inspect preprocessing/model checkpoint consistency.")


def audit_hybrid(args):
    source = torch_load(args.source)
    hybrid = torch_load(args.hybrid)
    src_images = {int(x["id"]): x for x in source.get("images", [])}
    hyb_images = {int(x["id"]): x for x in hybrid.get("images", [])}
    if set(src_images) != set(hyb_images):
        raise ValueError("Source and Hybrid image IDs differ")
    if len(hybrid.get("annotations", [])) != len(source.get("annotations", [])):
        raise ValueError("Source and Hybrid annotation counts differ")
    for iid, im in hyb_images.items():
        feat = im.get("object_hybrid")
        if not torch.is_tensor(feat) or tuple(feat.shape) != (24, 768):
            raise ValueError(f"Image {iid} has invalid object_hybrid feature")
    print(f"[AUDIT] PASS {args.split}: {len(hyb_images)} images, {len(hybrid['annotations'])} annotations, object_hybrid=[24,768]")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate")
    v.add_argument("--train-pth", required=True)
    v.add_argument("--val-pth", required=True)
    v.add_argument("--work", required=True)
    v.add_argument("--coco-root", default=None)
    v.add_argument("--expected-train-images", type=int, default=82783)
    v.add_argument("--expected-val-images", type=int, default=40504)
    v.add_argument("--captions-per-image", type=int, default=5)
    v.add_argument("--discovery-limit", type=int, default=4500)
    v.add_argument("--discovery-seed", type=int, default=123)
    v.set_defaults(func=validate)

    m = sub.add_parser("merge-hybrid")
    m.add_argument("--split", choices=["train", "val"], required=True)
    m.add_argument("--source", required=True)
    m.add_argument("--features-dir", required=True)
    m.add_argument("--discovery", required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(func=merge_hybrid)

    a = sub.add_parser("audit-hybrid")
    a.add_argument("--split", choices=["train", "val"], required=True)
    a.add_argument("--source", required=True)
    a.add_argument("--hybrid", required=True)
    a.set_defaults(func=audit_hybrid)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
