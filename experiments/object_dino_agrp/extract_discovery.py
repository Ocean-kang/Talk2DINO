#!/usr/bin/env python3
"""Discover Object-DINO-style heads on the COCO training split only."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .core import discover_image_heads, rank_global_heads
from .dino_runtime import DinoV2MultiLayerExtractor, load_pil_batch


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="base.pth created by prepare.py init")
    parser.add_argument("--image-root", required=True, help="Staged image root containing train2014/")
    parser.add_argument("--val-ids", required=True, help="Shared validation image IDs JSON")
    parser.add_argument("--out", required=True, help="Output head_discovery.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-clusters", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--final-top-k", type=int, default=6)
    parser.add_argument("--kmeans-seed", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="Optional train-image limit for a discovery smoke run")
    parser.add_argument("--hub-source", choices=["github", "local"], default="github")
    parser.add_argument("--dinov2-repo", default="facebookresearch/dinov2")
    args = parser.parse_args()

    base = torch_load(args.base)
    images = base.get("images", [])
    if not images:
        raise ValueError("base.pth has no images")
    val_ids = set(int(x) for x in json.loads(Path(args.val_ids).read_text(encoding="utf-8")))
    train_images = [im for im in images if int(im["id"]) not in val_ids]
    if args.limit > 0:
        train_images = train_images[:args.limit]
    if not train_images:
        raise ValueError("No training images available for head discovery")

    extractor = DinoV2MultiLayerExtractor(
        device=args.device,
        image_size=args.image_size,
        repo=args.dinov2_repo,
        hub_source=args.hub_source,
    )
    per_image = {}
    head_counts = Counter()
    try:
        for start in tqdm(range(0, len(train_images), args.batch_size), desc="Object-DINO discovery"):
            records = train_images[start:start + args.batch_size]
            pil_images, _ = load_pil_batch(args.image_root, records)
            qkv_by_layer, _patches = extractor.forward(pil_images)
            for local_idx, record in enumerate(records):
                iid = str(int(record["id"]))
                image_qkv = {layer: value[local_idx:local_idx + 1].to(args.device) for layer, value in qkv_by_layer.items()}
                result = discover_image_heads(
                    image_qkv,
                    num_heads=extractor.num_heads,
                    num_special_tokens=extractor.num_special_tokens,
                    num_clusters=args.num_clusters,
                    kmeans_seed=args.kmeans_seed,
                    n_init=args.n_init,
                    iters=args.iters,
                )
                per_image[iid] = result
                for layer, head in result["selected_heads"]:
                    head_counts[(int(layer), int(head))] += 1
    finally:
        extractor.close()

    ranked = rank_global_heads(
        per_image,
        num_layers=extractor.num_layers,
        num_heads=extractor.num_heads,
        top_k=args.top_k,
        final_top_k=args.final_top_k,
    )
    output = {
        "method": "Object-DINO-inspired dataset-level head bank for Talk2DINO",
        "source_algorithm": {
            "similarity": "normalize(Q/K/V); cosine self-similarity; multiply logits by head_dim**-0.5; softmax",
            "descriptor": "mean of Q/K/V affinity matrices, then mean over query positions",
            "clustering": "StandardScaler + sklearn KMeans per image",
            "cluster_selection": "cluster containing the most final-layer heads",
        },
        "adaptation": {
            "discovery_split": "training images only; validation images excluded",
            "globalization": "rank each (layer, head) by frequency in per-image winning clusters",
            "global_top_k": args.top_k,
            "final_layer_top_k": args.final_top_k,
        },
        "run": {
            "base": str(Path(args.base).resolve()),
            "num_discovery_images": len(train_images),
            "num_layers": extractor.num_layers,
            "num_heads": extractor.num_heads,
            "num_special_tokens": extractor.num_special_tokens,
            "image_size": args.image_size,
            "num_clusters": args.num_clusters,
            "kmeans_seed": args.kmeans_seed,
            "n_init": args.n_init,
            "iters": args.iters,
            "limit": args.limit,
        },
        **ranked,
        "per_image": per_image,
    }
    out_path = Path(args.out).resolve()
    save_json(output, out_path)

    csv_path = out_path.with_name("head_frequency.csv")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ranked["frequency_rows"][0].keys()))
        writer.writeheader()
        writer.writerows(ranked["frequency_rows"])

    selected_path = out_path.with_name("selected_heads.json")
    save_json({
        "num_layers": extractor.num_layers,
        "num_heads": extractor.num_heads,
        "final_layer": extractor.num_layers - 1,
        "selected_heads": ranked["selected_heads"],
        "selected_final_heads": ranked["selected_final_heads"],
        "frequency_rows": ranked["frequency_rows"],
        "num_discovery_images": len(train_images),
        "discovery_file": str(out_path),
    }, selected_path)

    try:
        import matplotlib.pyplot as plt
        matrix = np.zeros((extractor.num_layers, extractor.num_heads), dtype=np.float32)
        for row in ranked["frequency_rows"]:
            matrix[int(row["layer"]), int(row["head"])] = float(row["frequency"])
        plt.figure(figsize=(12, 6))
        plt.imshow(matrix, aspect="auto", interpolation="nearest")
        plt.colorbar(label="Winning-cluster selection frequency")
        plt.xlabel("Attention head")
        plt.ylabel("Transformer layer (0-indexed)")
        plt.title("Object-DINO head frequency on COCO training split")
        plt.xticks(range(extractor.num_heads))
        plt.yticks(range(extractor.num_layers))
        plt.tight_layout()
        plt.savefig(out_path.with_name("head_frequency_heatmap.png"), dpi=180)
        plt.close()
    except Exception as exc:
        print("[WARN] Could not create heatmap: {}".format(exc))

    print("[DONE] Discovery images: {}".format(len(train_images)))
    print("[DONE] Global heads: {}".format(ranked["selected_heads"]))
    print("[DONE] Final-layer heads: {}".format(ranked["selected_final_heads"]))
    print("[DONE] Saved {}".format(out_path))


if __name__ == "__main__":
    main()
