#!/usr/bin/env python3
"""Extract full-split Hybrid features with distributed, resumable DINOv2 inference."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from experiments.object_dino_agrp.core import baseline_cls_attention_features, selected_head_features
from experiments.object_dino_agrp.dino_runtime import DinoV2MultiLayerExtractor, load_pil_batch


def save_atomic(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def chunks(seq, size):
    for start in range(0, len(seq), size):
        yield start // size, seq[start:start + size]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--discovery", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--image-size", type=int, default=448)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--chunk-images", type=int, default=256)
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--hub-source", choices=["github", "local"], default="github")
    p.add_argument("--dinov2-repo", default="facebookresearch/dinov2")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full MSCOCO14 Hybrid feature extraction")
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    records = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    records = sorted(records, key=lambda x: int(x["id"]))
    local_records = records[rank::world_size]
    discovery = json.loads(Path(args.discovery).read_text(encoding="utf-8"))
    selected_heads = [tuple(map(int, x)) for x in discovery["selected_heads"]]
    if len(selected_heads) != 12:
        raise ValueError(f"Expected exactly 12 global selected heads, got {len(selected_heads)}")
    num_layers = int(discovery["run"]["num_layers"])
    num_heads = int(discovery["run"]["num_heads_per_layer"])
    final_layer = num_layers - 1
    selected_layers = sorted({final_layer, *[l for l, _h in selected_heads]})

    out_root = Path(args.out_dir).resolve()
    rank_dir = out_root / f"rank_{rank:03d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    extractor = DinoV2MultiLayerExtractor(
        device=device,
        image_size=args.image_size,
        repo=args.dinov2_repo,
        hub_source=args.hub_source,
        selected_layers=selected_layers,
    )
    processed = 0
    try:
        for chunk_idx, image_chunk in tqdm(
            list(chunks(local_records, args.chunk_images)),
            desc=f"{args.split} Hybrid rank {rank}/{world_size}",
        ):
            chunk_path = rank_dir / f"chunk_{chunk_idx:06d}.pt"
            if chunk_path.is_file() and not args.overwrite:
                processed += len(torch.load(chunk_path, map_location="cpu", weights_only=False)["features"])
                continue
            feature_rows = []
            for start in range(0, len(image_chunk), args.batch_size):
                batch_records = image_chunk[start:start + args.batch_size]
                pil_images, _ = load_pil_batch(args.image_root, batch_records)
                qkv_by_layer, patch_tokens = extractor.forward(pil_images)
                # The extractor deliberately offloads hooked QKV to CPU to bound
                # forward-hook memory. Move only the current batch back to its
                # rank-local GPU for the O(N^2) affinity and pooling operations.
                patch_tokens = patch_tokens.to(device, non_blocking=True)
                qkv_by_layer = {layer: value.to(device, non_blocking=True)
                                for layer, value in qkv_by_layer.items()}
                raw_last = qkv_by_layer[final_layer]
                baseline, _avg_baseline, _baseline_maps = baseline_cls_attention_features(
                    raw_last,
                    patch_tokens,
                    num_heads=num_heads,
                    num_special_tokens=extractor.num_special_tokens,
                )
                distributed, _maps = selected_head_features(
                    qkv_by_layer,
                    patch_tokens,
                    selected_heads,
                    num_heads=num_heads,
                    num_special_tokens=extractor.num_special_tokens,
                    iters=args.iters,
                )
                object_qkv = distributed["qkv"]
                if baseline.shape[1:] != (12, 768) or object_qkv.shape[1:] != (12, 768):
                    raise RuntimeError(
                        f"Unexpected pooled feature shapes baseline={tuple(baseline.shape)} "
                        f"object={tuple(object_qkv.shape)}"
                    )
                for i, record in enumerate(batch_records):
                    feature_rows.append({
                        "image_id": int(record["id"]),
                        "baseline_cls": baseline[i].detach().to(device="cpu", dtype=torch.float16).contiguous(),
                        "object_qkv": object_qkv[i].detach().to(device="cpu", dtype=torch.float16).contiguous(),
                    })
            if len(feature_rows) != len(image_chunk):
                raise RuntimeError(f"Chunk {chunk_idx}: produced {len(feature_rows)} features for {len(image_chunk)} images")
            save_atomic({
                "split": args.split,
                "rank": rank,
                "chunk_index": chunk_idx,
                "features": feature_rows,
            }, chunk_path)
            processed += len(feature_rows)
            print(f"[RANK {rank}] {args.split} chunk={chunk_idx} images={len(feature_rows)} saved={chunk_path}")
    finally:
        extractor.close()

    done = {
        "rank": rank,
        "world_size": world_size,
        "split": args.split,
        "assigned_images": len(local_records),
        "processed_or_reused_images": processed,
        "selected_heads": [[int(l), int(h)] for l, h in selected_heads],
        "selected_layers": selected_layers,
    }
    (rank_dir / "rank_done.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    print(f"[DONE] rank={rank} split={args.split} processed={processed}/{len(local_records)}")


if __name__ == "__main__":
    main()
