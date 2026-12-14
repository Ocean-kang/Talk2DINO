#!/usr/bin/env python3
"""Create compact baseline-vs-Object-DINO map visualizations from all_features.pth."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T

from .dino_runtime import resolve_staged_image


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def normalize_map(value):
    value = np.asarray(value, dtype=np.float32)
    lo, hi = np.percentile(value, 1), np.percentile(value, 99)
    if hi <= lo:
        return np.zeros_like(value)
    return np.clip((value - lo) / (hi - lo), 0, 1)


def overlay(image, patch_map, alpha=0.45):
    import matplotlib.cm as cm
    h, w = image.size[1], image.size[0]
    m = normalize_map(patch_map).reshape(32, 32)
    m_img = Image.fromarray(np.uint8(m * 255)).resize((w, h), Image.Resampling.BILINEAR)
    color = cm.get_cmap("jet")(np.asarray(m_img) / 255.0)[..., :3]
    base = np.asarray(image).astype(np.float32) / 255.0
    blended = np.clip((1 - alpha) * base + alpha * color, 0, 1)
    return Image.fromarray(np.uint8(blended * 255))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="outputs/object_dino_agrp/work/all_features.pth")
    parser.add_argument("--image-root", default="outputs/object_dino_agrp/work/images")
    parser.add_argument("--out", default="outputs/object_dino_agrp/visualization")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--image-ids", default="")
    parser.add_argument("--alpha", type=float, default=0.45)
    args = parser.parse_args()

    data = torch_load(args.features)
    images = data["images"]
    ids = [int(x) for x in args.image_ids.split(",") if x.strip()] if args.image_ids else []
    if ids:
        wanted = set(ids)
        selected = [im for im in images if int(im["id"]) in wanted]
    else:
        selected = images[:args.limit]
    if not selected:
        raise ValueError("No images selected")

    out = Path(args.out)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    cards = []
    for record in selected:
        iid = int(record["id"])
        if "baseline_cls_maps" not in record or "object_dino_maps" not in record:
            raise ValueError("Image {} is missing saved maps. Re-run preprocessing with SAVE_MAPS=1.".format(iid))
        path = resolve_staged_image(args.image_root, record["file_name"])
        with Image.open(path) as im:
            crop = T.Compose([
                T.Resize(448, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(448),
            ])(im.convert("RGB"))
        baseline_maps = torch.as_tensor(record["baseline_cls_maps"]).float().numpy()
        object_maps = torch.as_tensor(record["object_dino_maps"]).float().numpy()
        baseline_mean = baseline_maps.mean(axis=0)
        object_mean = object_maps.mean(axis=0)

        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(16, 10))
        ax = fig.add_subplot(3, 5, 1)
        ax.imshow(crop); ax.set_title("Input"); ax.axis("off")
        ax = fig.add_subplot(3, 5, 2)
        ax.imshow(overlay(crop, baseline_mean, args.alpha)); ax.set_title("Baseline mean"); ax.axis("off")
        ax = fig.add_subplot(3, 5, 3)
        ax.imshow(overlay(crop, object_mean, args.alpha)); ax.set_title("Object-DINO mean"); ax.axis("off")
        for head_idx in range(min(12, len(object_maps))):
            ax = fig.add_subplot(3, 5, 4 + head_idx)
            ax.imshow(overlay(crop, object_maps[head_idx], args.alpha))
            ax.set_title("OC {}".format(head_idx + 1))
            ax.axis("off")
        fig.suptitle("COCO image {}: baseline CLS attention vs Object-DINO QKV affinity".format(iid))
        fig.tight_layout()
        target = img_out / "{}.png".format(iid)
        fig.savefig(target, dpi=120)
        plt.close(fig)
        cards.append('<article><h3>Image {}</h3><a href="images/{}.png"><img src="images/{}.png"></a></article>'.format(iid, iid, iid))

    page = """<!doctype html><html><head><meta charset='utf-8'><title>OC-AGRP region maps</title>
<style>body{font:15px/1.5 system-ui;margin:24px;background:#f3f5f8;color:#172033}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:18px}article{background:white;padding:14px;border-radius:10px}img{width:100%}</style></head>
<body><h1>OC-AGRP: Baseline vs Object-DINO maps</h1><p>Maps are soft affinity weights, not semantic segmentation masks.</p><main>""" + "\n".join(cards) + "</main></body></html>"
    (out / "index.html").write_text(page, encoding="utf-8")
    print("[DONE] Open {}".format(out / "index.html"))


if __name__ == "__main__":
    main()
