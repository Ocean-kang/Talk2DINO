#!/usr/bin/env python3
"""Extract Talk2DINO baseline and Object-DINO-guided region features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from .core import baseline_cls_attention_features, selected_head_features
from .dino_runtime import DinoV2MultiLayerExtractor, load_pil_batch
from .prepare import FEATURE_FIELDS, torch_load, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-text", required=True, help="CLIP-enriched base_text.pth")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--discovery", required=True, help="head_discovery.json from extract_discovery.py")
    parser.add_argument("--out", required=True, help="all_features.pth")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--modes", default="baseline qkv_last final_top6 distributed_q distributed_k distributed_v distributed_qkv hybrid")
    parser.add_argument("--save-maps", action="store_true", help="Store distributed QKV patch maps for later visualization")
    parser.add_argument("--hub-source", choices=["github", "local"], default="github")
    parser.add_argument("--dinov2-repo", default="facebookresearch/dinov2")
    args = parser.parse_args()

    data = torch_load(args.base_text)
    images = data.get("images", [])
    if not images:
        raise ValueError("base_text.pth has no images")
    if not data.get("annotations"):
        raise ValueError("base_text.pth has no annotations")
    if not all(torch.is_tensor(a.get("ann_feats")) for a in data["annotations"]):
        raise ValueError("base_text.pth is missing CLIP ann_feats; run text_features_extraction.py first")

    discovery = json.loads(Path(args.discovery).read_text(encoding="utf-8"))
    selected = [tuple(map(int, x)) for x in discovery["selected_heads"]]
    final_selected = [tuple(map(int, x)) for x in discovery["selected_final_heads"]]
    num_layers = int(discovery["num_layers"])
    num_heads = int(discovery["num_heads_per_layer"])
    final_layer = num_layers - 1
    last12 = [(final_layer, h) for h in range(num_heads)]
    if not selected or not final_selected:
        raise ValueError("Discovery file has empty selected head banks")

    modes = args.modes.split()
    unknown = set(modes) - set(FEATURE_FIELDS)
    if unknown:
        raise ValueError("Unknown modes: {}".format(sorted(unknown)))
    required_layers = sorted(set([final_layer] + [l for l, _ in selected] + [l for l, _ in final_selected]))
    extractor = DinoV2MultiLayerExtractor(
        device=args.device,
        image_size=args.image_size,
        repo=args.dinov2_repo,
        hub_source=args.hub_source,
        selected_layers=required_layers,
    )

    image_by_id = {int(im["id"]): im for im in images}
    save_maps = {}
    try:
        for start in tqdm(range(0, len(images), args.batch_size), desc="Object-DINO region pooling"):
            records = images[start:start + args.batch_size]
            pil_images, _ = load_pil_batch(args.image_root, records)
            qkv_by_layer, patches = extractor.forward(pil_images)
            patches = patches.to(args.device)

            raw_last = qkv_by_layer[final_layer].to(args.device)
            baseline, avg_baseline, baseline_maps = baseline_cls_attention_features(
                raw_last,
                patches,
                num_heads=extractor.num_heads,
                num_special_tokens=extractor.num_special_tokens,
            )

            batch_features = {}
            batch_maps = None
            if "qkv_last" in modes:
                last_features, _ = selected_head_features(
                    qkv_by_layer, patches, last12, extractor.num_heads,
                    extractor.num_special_tokens, iters=args.iters,
                )
                batch_features["qkv_last"] = last_features["qkv"]
            if "final_top6" in modes:
                final_features, _ = selected_head_features(
                    qkv_by_layer, patches, final_selected, extractor.num_heads,
                    extractor.num_special_tokens, iters=args.iters,
                )
                batch_features["final_top6"] = final_features["qkv"]
            distributed_features = None
            if any(x in modes for x in ("distributed_q", "distributed_k", "distributed_v", "distributed_qkv", "hybrid")):
                distributed_features, batch_maps = selected_head_features(
                    qkv_by_layer, patches, selected, extractor.num_heads,
                    extractor.num_special_tokens, iters=args.iters,
                )
                for mode in ("distributed_q", "distributed_k", "distributed_v", "distributed_qkv"):
                    if mode in modes:
                        batch_features[mode] = distributed_features[mode.split("_")[-1]]
                if "hybrid" in modes:
                    batch_features["hybrid"] = torch.cat([baseline, distributed_features["qkv"]], dim=1)

            for local_idx, record in enumerate(records):
                iid = int(record["id"])
                target = image_by_id[iid]
                if "baseline" in modes:
                    target["disentangled_self_attn"] = baseline[local_idx].detach().cpu().contiguous()
                    target["avg_self_attn_out"] = avg_baseline[local_idx].detach().cpu().contiguous()
                for mode, tensor in batch_features.items():
                    field = FEATURE_FIELDS[mode]
                    target[field] = tensor[local_idx].detach().cpu().contiguous()
                if args.save_maps:
                    save_maps[iid] = {
                        "baseline_cls_maps": baseline_maps[local_idx].detach().to(device="cpu", dtype=torch.float16).contiguous(),
                        "object_dino_maps": batch_maps[local_idx].detach().to(device="cpu", dtype=torch.float16).contiguous() if batch_maps is not None else None,
                    }
                if distributed_features is not None:
                    target["object_dino_head_ids"] = [[int(l), int(h)] for l, h in selected]

    finally:
        extractor.close()

    if args.save_maps:
        for iid, maps in save_maps.items():
            image_by_id[iid]["baseline_cls_maps"] = maps["baseline_cls_maps"]
            if maps["object_dino_maps"] is not None:
                image_by_id[iid]["object_dino_maps"] = maps["object_dino_maps"]

    out_data = {"images": images, "annotations": data["annotations"]}
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_data, out_path)
    save_json({
        "output": str(out_path),
        "num_images": len(images),
        "num_annotations": len(data["annotations"]),
        "modes": modes,
        "feature_fields": {m: FEATURE_FIELDS[m] for m in modes},
        "selected_heads": [[int(l), int(h)] for l, h in selected],
        "selected_final_heads": [[int(l), int(h)] for l, h in final_selected],
        "save_maps": bool(args.save_maps),
        "image_size": args.image_size,
        "iters": args.iters,
        "num_special_tokens": extractor.num_special_tokens,
    }, out_path.with_suffix(".meta.json"))
    print("[DONE] Wrote {}".format(out_path))


if __name__ == "__main__":
    main()
