#!/usr/bin/env python3
"""Distributed, train-only Object-DINO head discovery over a fixed image sample."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from experiments.object_dino_agrp.core import discover_image_heads
from experiments.object_dino_agrp.dino_runtime import DinoV2MultiLayerExtractor, load_pil_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--image-size", type=int, default=448)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-clusters", type=int, default=12)
    p.add_argument("--kmeans-seed", type=int, default=42)
    p.add_argument("--n-init", type=int, default=10)
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--hub-source", choices=["github", "local"], default="github")
    p.add_argument("--dinov2-repo", default="facebookresearch/dinov2")
    args = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full MSCOCO14 QKV discovery")
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    base = torch.load(args.base, map_location="cpu", weights_only=False)
    records = sorted(base["images"], key=lambda x: int(x["id"]))
    local_records = records[rank::world_size]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"rank_{rank:03d}.json"

    extractor = DinoV2MultiLayerExtractor(
        device=device,
        image_size=args.image_size,
        repo=args.dinov2_repo,
        hub_source=args.hub_source,
    )
    per_image = {}
    try:
        for start in tqdm(range(0, len(local_records), args.batch_size),
                          desc=f"Discovery rank {rank}/{world_size}"):
            batch_records = local_records[start:start + args.batch_size]
            pil_images, _ = load_pil_batch(args.image_root, batch_records)
            qkv_by_layer, _patches = extractor.forward(pil_images)
            for i, record in enumerate(batch_records):
                iid = str(int(record["id"]))
                one_image_qkv = {
                    layer: value[i:i + 1].to(device)
                    for layer, value in qkv_by_layer.items()
                }
                result = discover_image_heads(
                    one_image_qkv,
                    num_heads=extractor.num_heads,
                    num_special_tokens=extractor.num_special_tokens,
                    num_clusters=args.num_clusters,
                    kmeans_seed=args.kmeans_seed,
                    n_init=args.n_init,
                    iters=args.iters,
                )
                per_image[iid] = result
    finally:
        extractor.close()

    payload = {
        "rank": rank,
        "world_size": world_size,
        "num_images": len(per_image),
        "per_image": per_image,
        "num_layers": extractor.num_layers,
        "num_heads_per_layer": extractor.num_heads,
        "num_special_tokens": extractor.num_special_tokens,
        "image_size": args.image_size,
        "num_clusters": args.num_clusters,
        "kmeans_seed": args.kmeans_seed,
        "n_init": args.n_init,
        "iters": args.iters,
    }
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[RANK {rank}] saved {len(per_image)} image discoveries -> {out_path}")


if __name__ == "__main__":
    main()
