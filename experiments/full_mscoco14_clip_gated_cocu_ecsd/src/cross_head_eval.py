#!/usr/bin/env python3
"""Cross-evaluate trained projector weights against caption-arm features.

For a fixed shared set of COCO Train2014 images, every weight is evaluated
against every caption arm. Each of the five captions selects one of 12 DINOv2
heads using the original Talk2DINO projector/cosine matching implementation.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def load_sample(path, sample_ids, feature_key):
    data = torch_load(path)
    images = {int(x["id"]): x for x in data.get("images", [])}
    if not set(sample_ids).issubset(images):
        raise ValueError(f"{path}: missing sampled image IDs")
    annotations = defaultdict(list)
    wanted = set(sample_ids)
    for ann in data.get("annotations", []):
        iid = int(ann["image_id"])
        if iid in wanted:
            annotations[iid].append(ann)
    sample = {}
    for iid in sample_ids:
        item = images[iid]
        if feature_key not in item:
            raise ValueError(f"{path}: image {iid} has no {feature_key}")
        anns = sorted(annotations[iid], key=lambda x: int(x.get("id", 0)))
        if len(anns) != 5:
            raise ValueError(f"{path}: image {iid} has {len(anns)} captions, expected 5")
        feats = []
        for ann in anns:
            feat = ann.get("ann_feats")
            if not torch.is_tensor(feat) or feat.numel() != 512 or not torch.isfinite(feat).all():
                raise ValueError(f"{path}: image {iid} has invalid 512-D ann_feats")
            feats.append(feat.detach().float().flatten())
        heads = torch.as_tensor(item[feature_key]).detach().float()
        if heads.shape != (12, 768) or not torch.isfinite(heads).all():
            raise ValueError(f"{path}: image {iid} head tensor must be finite [12,768], got {tuple(heads.shape)}")
        sample[iid] = {
            "heads": heads,
            "text_features": torch.stack(feats),
            "captions": [str(x["caption"]) for x in anns],
            "annotation_ids": [int(x.get("id", -1)) for x in anns],
        }
    del data
    return sample


def load_projector(config_path, weight_path, device):
    from src.model import ProjectionLayer
    projector = ProjectionLayer.from_config(str(config_path))
    state = torch_load(weight_path)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format: {weight_path}")
    cleaned = {}
    for key, value in state.items():
        key = key.removeprefix("module.").removeprefix("projector.")
        cleaned[key] = value
    projector.load_state_dict(cleaned, strict=True)
    return projector.to(device).eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--weight-tag", required=True)
    p.add_argument("--config", default="configs/vitb_mlp_infonce.yaml")
    p.add_argument("--weight-arms", nargs="+", required=True)
    p.add_argument("--caption-arms", nargs="+", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--feature-key", default="disentangled_self_attn")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--sample-size", type=int, default=50)
    p.add_argument("--sample-seed", type=int, default=123)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; set --device cpu for a slow fallback")

    dataset_root = Path(args.dataset_root)
    weight_arms = list(args.weight_arms)
    caption_arms = list(args.caption_arms)
    first_path = dataset_root / "datasets" / f"{caption_arms[0]}_{args.split}.pth"
    first = torch_load(first_path)
    first_ids = sorted(int(x["id"]) for x in first.get("images", []))
    if len(first_ids) < args.sample_size:
        raise ValueError(f"Only {len(first_ids)} images available, cannot sample {args.sample_size}")
    sample_ids = sorted(random.Random(args.sample_seed).sample(first_ids, args.sample_size))
    del first

    # Load only one full PTH at a time, retain the 50-image slice, then release
    # the full dataset to keep peak RAM manageable on MSCOCO14.
    samples = {}
    reference_heads = None
    for arm in caption_arms:
        path = dataset_root / "datasets" / f"{arm}_{args.split}.pth"
        if not path.is_file():
            raise FileNotFoundError(path)
        samples[arm] = load_sample(path, sample_ids, args.feature_key)
        if reference_heads is None:
            reference_heads = {iid: x["heads"] for iid, x in samples[arm].items()}
        else:
            for iid in sample_ids:
                if not torch.allclose(reference_heads[iid], samples[arm][iid]["heads"], rtol=1e-4, atol=1e-5):
                    raise ValueError(f"DINO head features differ across caption arms for image_id={iid}")

    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "sample_size": len(sample_ids),
        "sample_seed": args.sample_seed,
        "image_ids": sample_ids,
        "weight_arms": weight_arms,
        "caption_arms": caption_arms,
        "dataset_split": args.split,
        "visual_feature_key": args.feature_key,
        "weight_seed": args.seed,
        "weight_tag": args.weight_tag,
        "protocol": f"same 50 images from {args.split}; every trained weight crossed with every caption arm",
        "captions_per_image": 5,
        "num_dino_heads": 12,
        "max_unique_heads_per_image": 5,
        "interpretation": "Caption-to-head assignment changes through the trained projector; raw DINO attention tensors are fixed.",
    }
    (out / "manifest_50.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Import the exact head matching implementation used by the existing
    # Caption_Head_Visualization experiment.
    from experiments.Caption_Head_Visualization.core import compute_matches

    per_image, per_caption, usage_rows, summary = [], [], [], []
    pair_lookup = {}
    for weight_arm in weight_arms:
        weight_name = f"vitb_mlp_infonce_{args.weight_tag}_s{args.seed}_{weight_arm}.pth"
        weight_path = Path(args.weights_dir) / weight_name
        if not weight_path.is_file():
            raise FileNotFoundError(f"Missing trained weight: {weight_path}")
        projector = load_projector(args.config, weight_path, args.device)
        for caption_arm in caption_arms:
            pair_counts = Counter()
            pair_unique, pair_entropy, pair_top1, pair_margin = [], [], [], []
            for iid in sample_ids:
                item = samples[caption_arm][iid]
                scores = compute_matches(projector, item["text_features"], item["heads"], device=args.device)
                best = [int(x) for x in scores["best_heads"].tolist()]
                counts = Counter(best)
                unique = len(counts)
                probs = [n / 5.0 for n in counts.values()]
                entropy = -sum(q * math.log(q) for q in probs if q > 0)
                normalized_entropy = entropy / math.log(12.0)
                top1 = [float(x) for x in scores["top1_scores"].tolist()]
                margins = [float(x) for x in scores["margins"].tolist()]
                pair_unique.append(unique); pair_entropy.append(normalized_entropy)
                pair_top1.extend(top1); pair_margin.extend(margins)
                pair_counts.update(best)
                per_image.append({
                    "weight_arm": weight_arm,
                    "caption_arm": caption_arm,
                    "image_id": iid,
                    "unique_heads_used": unique,
                    "head_coverage_12": unique / 12.0,
                    "head_entropy_normalized": normalized_entropy,
                    "mean_top1_cosine": sum(top1) / len(top1),
                    "mean_top1_top2_margin": sum(margins) / len(margins),
                    "head_use_counts_1_to_12": json.dumps([counts.get(h, 0) for h in range(12)]),
                })
                for j, caption in enumerate(item["captions"]):
                    per_caption.append({
                        "weight_arm": weight_arm,
                        "caption_arm": caption_arm,
                        "image_id": iid,
                        "caption_index": j,
                        "caption": caption,
                        "selected_head": best[j] + 1,
                        "top1_cosine": top1[j],
                        "top2_cosine": float(scores["top2_scores"][j]),
                        "top1_top2_margin": margins[j],
                    })
            total = len(sample_ids) * 5
            for h in range(12):
                usage_rows.append({
                    "weight_arm": weight_arm,
                    "caption_arm": caption_arm,
                    "head_number": h + 1,
                    "caption_assignments": pair_counts.get(h, 0),
                    "assignment_rate": pair_counts.get(h, 0) / total,
                })
            row = {
                "weight_arm": weight_arm,
                "caption_arm": caption_arm,
                "images": len(sample_ids),
                "captions": total,
                "mean_unique_heads_used": sum(pair_unique) / len(pair_unique),
                "mean_head_coverage_12": sum(pair_unique) / len(pair_unique) / 12.0,
                "mean_normalized_head_entropy": sum(pair_entropy) / len(pair_entropy),
                "mean_top1_cosine": sum(pair_top1) / len(pair_top1),
                "mean_top1_top2_margin": sum(pair_margin) / len(pair_margin),
                "max_possible_unique_heads_per_image": 5,
            }
            summary.append(row)
            pair_lookup[(weight_arm, caption_arm)] = row
        del projector

    write_csv(out / "cross_evaluation_summary.csv", summary)
    write_csv(out / "per_image_metrics.csv", per_image)
    write_csv(out / "per_caption_matches.csv", per_caption)
    write_csv(out / "head_usage_distribution.csv", usage_rows)

    weight_effect = []
    for weight_arm in weight_arms:
        vals = [pair_lookup[(weight_arm, cap)] for cap in caption_arms]
        weight_effect.append({
            "weight_arm": weight_arm,
            "mean_unique_heads_used": sum(x["mean_unique_heads_used"] for x in vals) / len(vals),
            "mean_normalized_head_entropy": sum(x["mean_normalized_head_entropy"] for x in vals) / len(vals),
            "mean_top1_cosine": sum(x["mean_top1_cosine"] for x in vals) / len(vals),
            "mean_top1_top2_margin": sum(x["mean_top1_top2_margin"] for x in vals) / len(vals),
        })
    caption_effect = []
    for caption_arm in caption_arms:
        vals = [pair_lookup[(weight, caption_arm)] for weight in weight_arms]
        caption_effect.append({
            "caption_arm": caption_arm,
            "mean_unique_heads_used": sum(x["mean_unique_heads_used"] for x in vals) / len(vals),
            "mean_normalized_head_entropy": sum(x["mean_normalized_head_entropy"] for x in vals) / len(vals),
            "mean_top1_cosine": sum(x["mean_top1_cosine"] for x in vals) / len(vals),
            "mean_top1_top2_margin": sum(x["mean_top1_top2_margin"] for x in vals) / len(vals),
        })
    write_csv(out / "weight_effect_summary.csv", weight_effect)
    write_csv(out / "caption_effect_summary.csv", caption_effect)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for key, title, filename in [
            ("mean_unique_heads_used", "Mean unique heads used (max 5)", "heatmap_unique_heads.png"),
            ("mean_normalized_head_entropy", "Normalized head-use entropy", "heatmap_head_entropy.png"),
            ("mean_top1_cosine", "Mean top-1 cosine similarity", "heatmap_top1_cosine.png"),
            ("mean_top1_top2_margin", "Mean top-1 / top-2 margin", "heatmap_matching_margin.png"),
        ]:
            matrix = [[pair_lookup[(w, c)][key] for c in caption_arms] for w in weight_arms]
            fig, ax = plt.subplots(figsize=(max(6, len(caption_arms) * 1.6), max(5, len(weight_arms) * 1.3)))
            im = ax.imshow(matrix, aspect="auto")
            ax.set_xticks(range(len(caption_arms)), caption_arms, rotation=35, ha="right")
            ax.set_yticks(range(len(weight_arms)), weight_arms)
            ax.set_xlabel("Caption feature arm")
            ax.set_ylabel("Trained projector weight")
            ax.set_title(title)
            fig.colorbar(im, ax=ax)
            for i in range(len(weight_arms)):
                for j in range(len(caption_arms)):
                    ax.text(j, i, f"{matrix[i][j]:.3f}", ha="center", va="center", fontsize=8)
            fig.tight_layout(); fig.savefig(out / filename, dpi=180); plt.close(fig)
    except Exception as exc:
        (out / "heatmap_warning.txt").write_text(f"Matplotlib heatmaps skipped: {exc!r}\n", encoding="utf-8")

    (out / "interpretation.txt").write_text(
        "Head assignment is computed by the original Talk2DINO projector: each caption's 512-D CLIP feature is projected and matched by cosine similarity to 12 cached DINOv2 disentangled_self_attn head features.\n"
        "The DINO features are fixed across arms. Changes indicate a different caption-to-head assignment induced by the trained projector, not a change in the frozen DINO attention maps.\n"
        "With five captions per image, unique_heads_used is bounded by five; head_coverage_12 = unique_heads_used / 12.\n",
        encoding="utf-8",
    )
    print(f"[head-eval] PASS: {len(weight_arms)}x{len(caption_arms)} weight-caption pairs on {len(sample_ids)} shared images -> {out}")


if __name__ == "__main__":
    main()
