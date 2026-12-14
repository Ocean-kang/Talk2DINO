#!/usr/bin/env python3
"""Merge distributed per-image discovery results into the global Top-12 head bank."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.object_dino_agrp.core import rank_global_heads


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--expected-images", type=int, default=4500)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--final-top-k", type=int, default=6)
    args = p.parse_args()

    part_dir = Path(args.parts)
    files = sorted(part_dir.glob("rank_*.json"))
    if not files:
        raise FileNotFoundError(f"No rank discovery JSON files in {part_dir}")
    per_image = {}
    num_layers = num_heads = num_special_tokens = None
    run_meta = None
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if num_layers is None:
            num_layers = int(payload["num_layers"])
            num_heads = int(payload["num_heads_per_layer"])
            num_special_tokens = int(payload["num_special_tokens"])
            run_meta = {k: payload[k] for k in ("image_size", "num_clusters", "kmeans_seed", "n_init", "iters")}
        if int(payload["num_layers"]) != num_layers or int(payload["num_heads_per_layer"]) != num_heads:
            raise ValueError("Discovery ranks used inconsistent DINO model dimensions")
        overlap = set(per_image) & set(payload["per_image"])
        if overlap:
            raise ValueError(f"Duplicate image IDs across ranks: {sorted(overlap)[:10]}")
        per_image.update(payload["per_image"])

    if args.expected_images > 0 and len(per_image) != args.expected_images:
        raise ValueError(f"Expected {args.expected_images} discovery images, got {len(per_image)}")
    ranked = rank_global_heads(
        per_image,
        num_layers=num_layers,
        num_heads=num_heads,
        top_k=args.top_k,
        final_top_k=args.final_top_k,
    )
    output = {
        "method": "Object-DINO-inspired dataset-level head bank for full MSCOCO14 Talk2DINO",
        "source_algorithm": {
            "similarity": "L2-normalized Q/Q, K/K, V/V self-similarity; head_dim^-0.5 scale; row softmax",
            "descriptor": "mean Q/K/V affinity, then mean over query positions",
            "clustering": "StandardScaler + KMeans per image",
            "cluster_selection": "cluster with most final-layer heads",
        },
        "adaptation": {
            "discovery_split": "Train2014 only",
            "discovery_sampling": "deterministic random sample from Train2014",
            "globalization": "frequency of each (layer, head) in per-image winning clusters",
            "global_top_k": args.top_k,
        },
        "run": {
            "num_discovery_images": len(per_image),
            "num_layers": num_layers,
            "num_heads_per_layer": num_heads,
            "num_special_tokens": num_special_tokens,
            **(run_meta or {}),
        },
        **ranked,
        "per_image": per_image,
    }
    out = Path(args.out).resolve()
    save_json(output, out)
    save_json({
        "num_layers": num_layers,
        "num_heads": num_heads,
        "final_layer": num_layers - 1,
        "selected_heads": ranked["selected_heads"],
        "selected_final_heads": ranked["selected_final_heads"],
        "num_discovery_images": len(per_image),
        "discovery_file": str(out),
    }, out.with_name("selected_heads.json"))

    csv_path = out.with_name("head_frequency.csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ranked["frequency_rows"][0].keys()))
        writer.writeheader()
        writer.writerows(ranked["frequency_rows"])

    try:
        import matplotlib.pyplot as plt
        matrix = np.zeros((num_layers, num_heads), dtype=np.float32)
        for row in ranked["frequency_rows"]:
            matrix[int(row["layer"]), int(row["head"])] = float(row["frequency"])
        plt.figure(figsize=(12, 6))
        plt.imshow(matrix, aspect="auto", interpolation="nearest")
        plt.colorbar(label="Winning-cluster selection frequency")
        plt.xlabel("Attention head")
        plt.ylabel("Transformer layer (0-indexed)")
        plt.title("Full MSCOCO14 Train2014 Object-DINO Head Frequency")
        plt.xticks(range(num_heads))
        plt.yticks(range(num_layers))
        plt.tight_layout()
        plt.savefig(out.with_name("head_frequency_heatmap.png"), dpi=180)
        plt.close()
    except Exception as exc:
        print(f"[WARN] Heatmap not generated: {exc}")

    print(f"[DONE] discovered={len(per_image)} selected_heads={ranked['selected_heads']}")
    layer_counts = {}
    for layer, _head in ranked["selected_heads"]:
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
    print(f"[HEAD DISTRIBUTION] {layer_counts}")


if __name__ == "__main__":
    main()
