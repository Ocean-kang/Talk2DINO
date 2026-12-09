#!/usr/bin/env python3
"""5x5 cross evaluation of trained Talk2DINO projectors and held-out captions.

For each of five trained weights, match all five caption variants against the
same cached DINOv2 ViT-B/14-reg head features on the same 50 validation images.
The matching implementation is reused from Caption_Head_Visualization.core.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from collections import defaultdict

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ARMS = ("raw", "rich", "rich_weaken", "rich_diversity", "diversity")


def load_data(path):
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
        raise ValueError("Expected Talk2DINO COCO PTH with images and annotations: {}".format(path))
    image_map = {int(x["id"]): x for x in data["images"]}
    if len(image_map) != len(data["images"]):
        raise ValueError("Duplicate image IDs in {}".format(path))
    annotation_map = defaultdict(list)
    for ann in data["annotations"]:
        annotation_map[int(ann["image_id"])].append(ann)
    for rows in annotation_map.values():
        rows.sort(key=lambda x: int(x.get("id", 0)))
    return image_map, annotation_map


def entropy(values, normalizer):
    counts = defaultdict(int)
    for value in values:
        counts[int(value)] += 1
    total = max(1, len(values))
    h = -sum((count / total) * math.log(count / total) for count in counts.values())
    return h, (h / math.log(normalizer) if normalizer > 1 else 0.0)


def patch_union_coverage(attention_maps, selected_heads, fraction):
    """Union of each selected head's top-fraction patches; not a semantic mask."""
    if attention_maps is None:
        return None
    maps = torch.as_tensor(attention_maps).float()
    while maps.ndim > 2 and maps.shape[0] == 1:
        maps = maps.squeeze(0)
    if maps.ndim != 2 or maps.shape[0] < 1:
        return None
    num_heads, num_patches = maps.shape
    k = max(1, int(math.ceil(num_patches * fraction)))
    union = set()
    for head in sorted(set(int(x) for x in selected_heads)):
        if head < 0 or head >= num_heads:
            return None
        union.update(torch.topk(maps[head], k=k).indices.tolist())
    return len(union) / float(num_patches)


def mean_std(values):
    values = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_matrix(rows, metric, title, output, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.full((len(arms), len(arms)), np.nan, dtype=np.float32)
    for row in rows:
        i = arms.index(row["weight_arm"])
        j = arms.index(row["caption_arm"])
        value = row.get(metric)
        if value is not None:
            matrix[i, j] = float(value)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, aspect="auto")
    ax.set_xticks(range(len(arms)), arms, rotation=25, ha="right")
    ax.set_yticks(range(len(arms)), arms)
    ax.set_xlabel("Input caption variant")
    ax.set_ylabel("Trained projector weight")
    ax.set_title(title)
    for i in range(len(arms)):
        for j in range(len(arms)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, "{:.3f}".format(matrix[i, j]), ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_head_usage(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = ["{}→{}".format(r["weight_arm"], r["caption_arm"]) for r in rows]
    matrix = np.asarray([r["head_usage_proportions"] for r in rows], dtype=np.float32)
    fig, ax = plt.subplots(figsize=(13, 9))
    im = ax.imshow(matrix, aspect="auto")
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xticks(range(12), ["H{}".format(i) for i in range(1, 13)])
    ax.set_xlabel("DINOv2 attention head")
    ax.set_ylabel("Weight → Caption condition")
    ax.set_title("Head selection distribution across 50 held-out images")
    fig.colorbar(im, ax=ax, label="Selection proportion")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def group_effects(rows, group_key, arms):
    metrics = (
        "mean_unique_heads",
        "mean_head_coverage",
        "mean_image_entropy_norm5",
        "global_head_entropy_norm12",
        "mean_top1_cosine",
        "mean_top1_top2_margin",
        "mean_patch_union_coverage_top10",
    )
    output = []
    for arm in arms:
        subset = [r for r in rows if r[group_key] == arm]
        item = {group_key: arm, "num_cross_conditions": len(subset)}
        for metric in metrics:
            vals = [r.get(metric) for r in subset if r.get(metric) is not None]
            m, s = mean_std(vals)
            item[metric + "_mean"] = m
            item[metric + "_std"] = s
        output.append(item)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="outputs/subset5k_caption_diversity/work")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--weight-tag", default="subset5kdiv")
    parser.add_argument("--seed", type=int, default=123, help="Training seed whose five weights are compared.")
    parser.add_argument("--config", default="configs/vitb_mlp_infonce.yaml")
    parser.add_argument("--manifest", default="outputs/subset5k_caption_diversity/head_analysis/manifest_50.json")
    parser.add_argument("--output", default="outputs/subset5k_caption_diversity/head_analysis/seed_123")
    parser.add_argument("--arms", default="raw rich rich_weaken rich_diversity diversity")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for a slower run.")
    arms = tuple(args.arms.split())
    if tuple(arm for arm in ARMS if arm in arms) != arms:
        raise ValueError("Unknown or reordered arms: {}".format(arms))
    work_dir = Path(args.work_dir)
    weights_dir = Path(args.weights_dir)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    image_ids = [int(x) for x in manifest["image_ids"]]
    if len(image_ids) != 50:
        raise ValueError("This protocol expects exactly 50 fixed validation images; got {}.".format(len(image_ids)))

    image_maps = {}
    annotation_maps = {}
    feature_paths = {}
    for arm in arms:
        path = work_dir / "{}_val.pth".format(arm)
        feature_paths[arm] = str(path.resolve())
        image_maps[arm], annotation_maps[arm] = load_data(path)
        missing = set(image_ids) - set(image_maps[arm])
        if missing:
            raise ValueError("{} is missing selected validation IDs: {}".format(arm, sorted(missing)[:10]))
        for image_id in image_ids:
            if len(annotation_maps[arm].get(image_id, [])) != 5:
                raise ValueError("{} image_id={} must have exactly five captions.".format(arm, image_id))

    canonical_images = image_maps[arms[0]]
    for arm in arms[1:]:
        if set(image_maps[arm]) != set(canonical_images):
            raise ValueError("Image IDs differ across caption arms; preprocessing is not shared.")

    # Import the exact matching and checkpoint-loading code already used by the repository.
    from experiments.Caption_Head_Visualization.core import compute_matches
    from experiments.Caption_Head_Visualization.run import load_projector

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    per_image_rows = []
    per_caption_rows = []
    pair_rows = []
    head_usage_rows = []
    weight_paths = {}

    for weight_arm in arms:
        weight_name = "vitb_mlp_infonce_{}_{}_s{}".format(args.weight_tag, weight_arm, args.seed)
        weight_path = weights_dir / (weight_name + ".pth")
        if not weight_path.is_file():
            raise FileNotFoundError(
                "Missing projector weight {}. Train all five arms for seed {} first.".format(
                    weight_path, args.seed
                )
            )
        weight_paths[weight_arm] = str(weight_path.resolve())
        print("[WEIGHT] loading {} ...".format(weight_path), flush=True)
        projector = load_projector(Path(args.config), weight_path, args.device)

        for caption_arm in arms:
            head_counts = [0] * 12
            pair_image_metrics = []
            all_top1, all_margins = [], []
            for image_id in image_ids:
                image_record = canonical_images[image_id]
                if "disentangled_self_attn" not in image_record:
                    raise KeyError(
                        "image_id={} lacks disentangled_self_attn in cached DINO features.".format(image_id)
                    )
                heads = torch.as_tensor(image_record["disentangled_self_attn"]).float()
                if heads.ndim == 3 and heads.shape[0] == 1:
                    heads = heads[0]
                if heads.shape != (12, 768):
                    raise ValueError(
                        "Expected image_id={} head features [12,768], got {}.".format(
                            image_id, tuple(heads.shape)
                        )
                    )

                annotations = annotation_maps[caption_arm][image_id]
                captions = [str(a["caption"]) for a in annotations]
                annotation_ids = [int(a["id"]) for a in annotations]
                text_features = torch.stack(
                    [torch.as_tensor(a["ann_feats"]).float().flatten() for a in annotations]
                )
                if text_features.shape != (5, 512):
                    raise ValueError(
                        "Expected five CLIP [512] features for image_id={}, got {}.".format(
                            image_id, tuple(text_features.shape)
                        )
                    )

                scores = compute_matches(projector, text_features, heads, device=args.device)
                selected = [int(x) for x in scores["best_heads"].tolist()]
                counts = [selected.count(h) for h in range(12)]
                for h, count in enumerate(counts):
                    head_counts[h] += count

                h_entropy, h_entropy_norm5 = entropy(selected, min(12, len(selected)))
                _, h_entropy_norm12 = entropy(selected, 12)
                top1 = [float(x) for x in scores["top1_scores"].tolist()]
                margins = [float(x) for x in scores["margins"].tolist()]
                top2 = [float(x) for x in scores["top2_scores"].tolist()]
                unique_heads = sorted(set(selected))
                attention_maps = image_record.get("self_attn_maps")
                patch10 = patch_union_coverage(attention_maps, unique_heads, 0.10)
                patch20 = patch_union_coverage(attention_maps, unique_heads, 0.20)

                image_row = {
                    "weight_arm": weight_arm,
                    "caption_arm": caption_arm,
                    "image_id": image_id,
                    "num_captions": len(captions),
                    "unique_heads": len(unique_heads),
                    "unique_head_numbers": ",".join(str(h + 1) for h in unique_heads),
                    "head_coverage_ratio": len(unique_heads) / 12.0,
                    "image_head_entropy": h_entropy,
                    "image_head_entropy_norm5": h_entropy_norm5,
                    "image_head_entropy_norm12": h_entropy_norm12,
                    "mean_top1_cosine": statistics.mean(top1),
                    "mean_top2_cosine": statistics.mean(top2),
                    "mean_top1_top2_margin": statistics.mean(margins),
                    "patch_union_coverage_top10": patch10,
                    "patch_union_coverage_top20": patch20,
                }
                per_image_rows.append(image_row)
                pair_image_metrics.append(image_row)
                all_top1.extend(top1)
                all_margins.extend(margins)

                for idx, ann in enumerate(annotations):
                    per_caption_rows.append(
                        {
                            "weight_arm": weight_arm,
                            "caption_arm": caption_arm,
                            "image_id": image_id,
                            "caption_index": idx,
                            "annotation_id": annotation_ids[idx],
                            "caption": captions[idx],
                            "selected_head": selected[idx] + 1,
                            "second_best_head": int(scores["top2_heads"][idx]) + 1,
                            "top1_cosine": top1[idx],
                            "top2_cosine": top2[idx],
                            "top1_top2_margin": margins[idx],
                            "all_12_head_cosines": json.dumps(
                                [round(float(v), 8) for v in scores["similarities"][idx].tolist()]
                            ),
                        }
                    )

            global_entropy, global_entropy_norm = entropy(
                [int(r["selected_head"]) - 1 for r in per_caption_rows
                 if r["weight_arm"] == weight_arm and r["caption_arm"] == caption_arm],
                12,
            )
            unique_mean, unique_std = mean_std([r["unique_heads"] for r in pair_image_metrics])
            coverage_mean, coverage_std = mean_std([r["head_coverage_ratio"] for r in pair_image_metrics])
            image_entropy_mean, image_entropy_std = mean_std(
                [r["image_head_entropy_norm5"] for r in pair_image_metrics]
            )
            patch10_mean, patch10_std = mean_std(
                [r["patch_union_coverage_top10"] for r in pair_image_metrics]
            )
            patch20_mean, patch20_std = mean_std(
                [r["patch_union_coverage_top20"] for r in pair_image_metrics]
            )
            total_selections = sum(head_counts)
            proportions = [count / float(total_selections) for count in head_counts]
            pair_row = {
                "weight_arm": weight_arm,
                "caption_arm": caption_arm,
                "num_images": len(image_ids),
                "num_caption_matches": total_selections,
                "mean_unique_heads": unique_mean,
                "std_unique_heads": unique_std,
                "mean_head_coverage": coverage_mean,
                "std_head_coverage": coverage_std,
                "mean_image_entropy_norm5": image_entropy_mean,
                "std_image_entropy_norm5": image_entropy_std,
                "global_head_entropy": global_entropy,
                "global_head_entropy_norm12": global_entropy_norm,
                "mean_top1_cosine": statistics.mean(all_top1),
                "mean_top1_top2_margin": statistics.mean(all_margins),
                "mean_patch_union_coverage_top10": patch10_mean,
                "std_patch_union_coverage_top10": patch10_std,
                "mean_patch_union_coverage_top20": patch20_mean,
                "std_patch_union_coverage_top20": patch20_std,
                "head_usage_counts": head_counts,
                "head_usage_proportions": proportions,
            }
            pair_rows.append(pair_row)
            for head_idx, (count, proportion) in enumerate(zip(head_counts, proportions), start=1):
                head_usage_rows.append(
                    {
                        "weight_arm": weight_arm,
                        "caption_arm": caption_arm,
                        "head_number": head_idx,
                        "selection_count": count,
                        "selection_proportion": proportion,
                    }
                )
            print(
                "[CROSS] weight={} captions={} unique={:.3f} coverage={:.3f} top1={:.4f} margin={:.4f}".format(
                    weight_arm, caption_arm, unique_mean, coverage_mean,
                    pair_row["mean_top1_cosine"], pair_row["mean_top1_top2_margin"]
                ),
                flush=True,
            )

        del projector
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()

    write_csv(output / "per_image_metrics.csv", per_image_rows)
    write_csv(output / "per_caption_matches.csv", per_caption_rows)
    write_csv(output / "cross_evaluation_summary.csv", pair_rows)
    write_csv(output / "head_usage_distribution.csv", head_usage_rows)

    weight_effects = group_effects(pair_rows, "weight_arm", arms)
    caption_effects = group_effects(pair_rows, "caption_arm", arms)
    write_csv(output / "weight_effect_summary.csv", weight_effects)
    write_csv(output / "caption_effect_summary.csv", caption_effects)

    diagonal = [r for r in pair_rows if r["weight_arm"] == r["caption_arm"]]
    off_diagonal = [r for r in pair_rows if r["weight_arm"] != r["caption_arm"]]
    diagonal_vs_cross = {}
    for metric in (
        "mean_unique_heads", "mean_head_coverage", "mean_image_entropy_norm5",
        "global_head_entropy_norm12", "mean_top1_cosine", "mean_top1_top2_margin",
    ):
        d, _ = mean_std([r[metric] for r in diagonal])
        c, _ = mean_std([r[metric] for r in off_diagonal])
        diagonal_vs_cross[metric] = {
            "diagonal_mean": d,
            "off_diagonal_mean": c,
            "diagonal_minus_off_diagonal": (d - c) if d is not None and c is not None else None,
        }
    (output / "diagonal_vs_offdiagonal.json").write_text(
        json.dumps(diagonal_vs_cross, indent=2), encoding="utf-8"
    )

    run_config = {
        "weight_tag": args.weight_tag,
        "training_seed": args.seed,
        "arms": list(arms),
        "manifest": str(manifest_path.resolve()),
        "image_ids": image_ids,
        "num_images": len(image_ids),
        "num_caption_conditions": 5,
        "num_weight_conditions": 5,
        "num_cross_conditions": 25,
        "num_caption_head_matches": len(per_caption_rows),
        "feature_files": feature_paths,
        "weight_files": weight_paths,
        "projector_config": str(Path(args.config).resolve()),
        "device": args.device,
        "head_selection": "argmax cosine(project_clip_txt(CLIP ann_feats), DINO disentangled_self_attn)",
        "head_coverage_definition": "number of unique selected heads among five captions divided by 12",
        "patch_union_coverage_note": (
            "Only computed when cached self_attn_maps exist. It is the union of each selected "
            "head's top-k attention patches, not a semantic segmentation mask."
        ),
    }
    (output / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(
            {
                "num_pairs": len(pair_rows),
                "num_images_per_pair": len(image_ids),
                "num_caption_matches": len(per_caption_rows),
                "weight_effect_summary": weight_effects,
                "caption_effect_summary": caption_effects,
                "diagonal_vs_offdiagonal": diagonal_vs_cross,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    plot_matrix(pair_rows, "mean_unique_heads", "Mean unique selected heads (max 5)", output / "heatmap_unique_heads.png", arms)
    plot_matrix(pair_rows, "mean_head_coverage", "Unique-head coverage ratio (unique heads / 12)", output / "heatmap_head_coverage.png", arms)
    plot_matrix(pair_rows, "global_head_entropy_norm12", "Global head usage entropy (normalized by log 12)", output / "heatmap_head_entropy.png", arms)
    plot_matrix(pair_rows, "mean_top1_cosine", "Mean best-head cosine similarity", output / "heatmap_top1_cosine.png", arms)
    plot_matrix(pair_rows, "mean_top1_top2_margin", "Mean Top-1 / Top-2 matching margin", output / "heatmap_matching_margin.png", arms)
    plot_head_usage(pair_rows, output / "heatmap_head_usage_25_conditions.png")

    print("[DONE] 25 cross conditions, {} images each -> {}".format(len(image_ids), output))


if __name__ == "__main__":
    main()
