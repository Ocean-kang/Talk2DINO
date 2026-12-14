"""Grouped image-level reader for Talk2DINO's original COCO feature PTH."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import Dataset


def torch_load_legacy(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class GroupedImageDataset(Dataset):
    """One item = one COCO image + exactly five raw-caption features."""

    def __init__(self, path, *, captions_per_image=5, heads_field="disentangled_self_attn", text_field="ann_feats"):
        self.path = str(path)
        obj = torch_load_legacy(path)
        if not isinstance(obj, dict) or not {"images", "annotations"}.issubset(obj):
            raise ValueError(f"{path}: expected COCO PTH with images and annotations")
        image_map = {}
        for image in obj["images"]:
            iid = int(image["id"])
            if iid in image_map:
                raise ValueError(f"Duplicate image_id in images: {iid}")
            if heads_field not in image:
                raise ValueError(f"image_id={iid}: missing {heads_field}")
            heads = torch.as_tensor(image[heads_field]).float()
            if heads.ndim != 2 or heads.shape[0] != 12:
                raise ValueError(f"image_id={iid}: expected [12,D] head features, got {tuple(heads.shape)}")
            image_map[iid] = heads
        annotations = defaultdict(list)
        for ann in obj["annotations"]:
            iid = int(ann["image_id"])
            annotations[iid].append(ann)
        if set(image_map) != set(annotations):
            missing = sorted(set(image_map) - set(annotations))[:10]
            extra = sorted(set(annotations) - set(image_map))[:10]
            raise ValueError(f"Image/annotation IDs mismatch. no captions={missing}; no image={extra}")

        self.rows = []
        self.index_by_id = {}
        for iid in sorted(image_map):
            anns = sorted(annotations[iid], key=lambda a: int(a.get("id", 0)))
            if len(anns) != captions_per_image:
                raise ValueError(f"image_id={iid}: expected {captions_per_image} captions, found {len(anns)}")
            if any(text_field not in a for a in anns):
                raise ValueError(f"image_id={iid}: one or more captions lack {text_field}; run CLIP feature extraction")
            texts = torch.stack([torch.as_tensor(a[text_field]).float().flatten() for a in anns])
            if texts.ndim != 2 or texts.shape[1] != 512:
                raise ValueError(f"image_id={iid}: expected caption features [5,512], got {tuple(texts.shape)}")
            captions = [str(a.get("caption", "")) for a in anns]
            if any(not x.strip() for x in captions):
                raise ValueError(f"image_id={iid}: empty raw caption")
            self.index_by_id[iid] = len(self.rows)
            self.rows.append({"image_id": iid, "heads": image_map[iid], "texts": texts, "captions": captions})
        if not self.rows:
            raise ValueError(f"{path}: no image groups found")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {
            "image_id": int(row["image_id"]),
            "heads": row["heads"],
            "texts": row["texts"],
            "captions": row["captions"],
        }

    def by_image_id(self, image_id):
        return self[self.index_by_id[int(image_id)]]
