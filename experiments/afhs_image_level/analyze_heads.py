#!/usr/bin/env python3
"""Post-training Head activation/utilization analysis on a fixed image set."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import random
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt

from src.model import ProjectionLayer
from experiments.Caption_Head_Visualization.core import compute_matches
from .data import GroupedImageDataset, torch_load_legacy
from .selection import METHODS, select_heads, assignment_metrics


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8"); return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=Path, default=Path("outputs/afhs_image_level/work/raw_val.pth"))
    p.add_argument("--val-ids", type=Path, default=Path("outputs/afhs_image_level/work/val_ids.json"))
    p.add_argument("--weights-dir", type=Path, default=Path("outputs/afhs_image_level/checkpoints"))
    p.add_argument("--model-config", type=Path, default=Path("configs/vitb_mlp_infonce.yaml"))
    p.add_argument("--selection-config", type=Path, default=Path("experiments/afhs_image_level/configs/afhs.yaml"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/afhs_image_level/head_analysis/seed_123"))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--seed", type=int, default=123, help="Checkpoint seed")
    p.add_argument("--manifest-seed", type=int, default=2026)
    p.add_argument("--num-images", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dataset = GroupedImageDataset(args.val)
    if args.val_ids.is_file():
        ids = [int(x) for x in json.loads(args.val_ids.read_text(encoding="utf-8"))]
    else:
        ids = [int(x["image_id"]) for x in dataset.rows]
    available = set(dataset.index_by_id)
    ids = [x for x in ids if x in available]
    if not ids:
        raise ValueError("No validation IDs overlap with grouped validation feature file")
    rng = random.Random(args.manifest_seed)
    chosen = rng.sample(ids, min(args.num_images, len(ids)))
    out = args.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    manifest = {"manifest_seed": args.manifest_seed, "requested_images": args.num_images,
                "actual_images": len(chosen), "image_ids": chosen, "captions_per_image": 5}
    (out / f"manifest_{len(chosen)}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    selection_cfg = yaml.safe_load(args.selection_config.read_text(encoding="utf-8"))["selection"]
    per_image, per_caption, count_rows, summary = [], [], [], []

    for method in args.methods:
        ckpt = args.weights_dir / f"afhs_image_level_{method}_seed{args.seed}.pth"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing trained checkpoint: {ckpt}")
        model = ProjectionLayer.from_config(str(args.model_config)).to(device).eval()
        if model.weight_attn_heads is not None:
            raise ValueError("AFHS analysis requires the original unweighted ProjectionLayer")
        model.num_attn_head = 12  # metadata only; projector state dict remains unchanged
        state = torch_load_legacy(ckpt)
        model.load_state_dict(state, strict=True)
        selected_counts = Counter(); raw_counts = Counter(); metric_rows = []
        for iid in chosen:
            sample = dataset.by_image_id(iid)
            heads = sample["heads"].to(device)
            texts = sample["texts"].to(device)
            with torch.no_grad():
                # Reuse the existing Caption_Head_Visualization cosine matcher.
                match = compute_matches(model, texts, heads, device=device)
                sims = match["similarities"].to(device)
                raw_top1 = match["best_heads"].to(device)
                selected, details = select_heads(sims, method, selection_cfg,
                                                  head_features=heads, caption_features=texts)
            metrics = assignment_metrics(sims, selected)
            raw_unique = int(torch.unique(raw_top1).numel())
            row = {"method": method, "seed": args.seed, "image_id": iid,
                   **metrics, "raw_top1_unique_heads": raw_unique,
                   "selected_head_numbers": ",".join(str(int(x) + 1) for x in selected.cpu().tolist()),
                   "raw_top1_head_numbers": ",".join(str(int(x) + 1) for x in raw_top1.cpu().tolist())}
            per_image.append(row); metric_rows.append(metrics)
            selected_counts.update(int(x) for x in selected.cpu().tolist())
            raw_counts.update(int(x) for x in raw_top1.cpu().tolist())
            for ci, caption in enumerate(sample["captions"]):
                h = int(selected[ci].item()); raw_h = int(raw_top1[ci].item())
                per_caption.append({"method": method, "seed": args.seed, "image_id": iid,
                                    "caption_index": ci, "caption": caption,
                                    "selected_head_index": h, "selected_head_number": h + 1,
                                    "raw_top1_head_index": raw_h, "raw_top1_head_number": raw_h + 1,
                                    "top1_similarity": float(sims[ci].max().item()),
                                    "selected_similarity": float(sims[ci, h].item()),
                                    "similarity_drop": float(sims[ci].max().item() - sims[ci, h].item())})
        avg = {k: float(np.mean([r[k] for r in metric_rows])) for k in metric_rows[0]}
        summary.append({"method": method, "seed": args.seed, "num_images": len(chosen),
                        **avg, "mean_raw_top1_unique_heads": float(np.mean([r["raw_top1_unique_heads"] for r in per_image if r["method"] == method]))})
        for h in range(12):
            count_rows.append({"method": method, "head_index": h, "head_number": h + 1,
                               "selected_activation_count": int(selected_counts[h]),
                               "raw_top1_activation_count": int(raw_counts[h])})
        print(f"[{method}] {len(chosen)} images: mean unique={avg['unique_heads']:.3f}, "
              f"coverage={avg['head_coverage']:.3f}, entropy={avg['normalized_entropy']:.3f}, "
              f"duplicate={avg['duplicate_rate']:.3f}, sim_drop={avg['similarity_drop']:.5f}", flush=True)

    write_csv(out / "per_image_metrics.csv", per_image)
    write_csv(out / "per_caption_matches.csv", per_caption)
    write_csv(out / "head_activation_counts.csv", count_rows)
    write_csv(out / "summary.csv", summary)
    (out / "analysis_config.json").write_text(json.dumps({"seed": args.seed, "methods": args.methods,
        "model_config": str(args.model_config), "val_features": str(args.val), "selection_config": selection_cfg,
        "num_images": len(chosen)}, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(1, 13)
    width = 0.8 / max(1, len(args.methods))
    for mi, method in enumerate(args.methods):
        vals = [r["selected_activation_count"] for r in count_rows if r["method"] == method]
        ax.bar(x - 0.4 + width * (mi + 0.5), vals, width=width, label=method)
    ax.set_xlabel("DINOv2 attention head number"); ax.set_ylabel("Selected caption count")
    ax.set_title(f"AFHS-Image head activation counts ({len(chosen)} fixed images, seed {args.seed})")
    ax.set_xticks(x); ax.legend(); fig.tight_layout(); fig.savefig(out / "head_activation_counts.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([r["method"] for r in summary], [r["unique_heads"] for r in summary])
    ax.set_ylabel("Mean unique heads per image (max = 5)"); ax.set_title("Per-image Head Utilization")
    fig.tight_layout(); fig.savefig(out / "unique_heads_per_image.png", dpi=180); plt.close(fig)
    print(f"[DONE] Head activation analysis saved to {out}", flush=True)


if __name__ == "__main__":
    main()
