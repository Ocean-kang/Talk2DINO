"""Shared HCR-v1 cache, dataset, search and validation adapters."""

import gc
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def save(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


def report(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(*args):
    print("+", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def prepare(a):
    out = a.out / "work"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        path = out / f"{split}.pth"
        ann = (
            Path(getattr(a, split + "_ann"))
            if getattr(a, split + "_ann")
            else Path(a.coco_root) / "annotations" / f"captions_{split}2014.json"
        )
        if not ann.is_file():
            raise FileNotFoundError(
                f"COCO annotation unavailable: {ann}. Set COCO_ROOT or TRAIN_ANN / VAL_ANN."
            )
        obj = json.loads(ann.read_text())
        images = obj["images"]
        anns = obj["annotations"]
        ids = {int(i["id"]) for i in images}
        assert len(ids) == len(images) and len({int(t["id"]) for t in anns}) == len(anns)
        assert {int(t["image_id"]) for t in anns} == ids
        assert all(split + "2014" in i["file_name"] for i in images)
        assert all(isinstance(t["caption"], str) and t["caption"].strip() for t in anns)
        if not a.allow_subset:
            assert len(ids) == {"train": 82783, "val": 40504}[split], "Not full COCO14 split"
        if path.exists() and not a.overwrite:
            meta = json.loads((out / f"{split}_source.json").read_text())
            if meta["annotation_sha256"] != digest(ann):
                raise ValueError("Annotation source changed. Use a new OUT_DIR.")
            print("Reusing", path)
            continue
        # Preserve all official caption IDs, including images with >5 captions.
        base = {
            "images": [{"id": int(i["id"]), "file_name": i["file_name"]} for i in images],
            "annotations": [
                {"id": int(t["id"]), "image_id": int(t["image_id"]), "caption": t["caption"]}
                for t in anns
            ],
        }
        feature = "disentangled_self_attn" if split == "train" else "avg_self_attn_out"
        shape = (12, 768) if split == "train" else (768,)
        source = getattr(a, split + "_source")
        if source is None:
            source = next(
                (
                    str(p)
                    for p in [
                        ROOT / "outputs/full_mscoco14_ecsd/work" / f"raw_{split}.pth",
                        ROOT / "outputs/coco2014_b14" / f"{split}.pth",
                    ]
                    if p.is_file()
                ),
                None,
            )
        if source == "extract":
            source = None
        reused_text = 0
        if source:
            old = load(source)
            lookup = {int(i["id"]): i for i in old["images"]}
            if len(lookup) != len(old["images"]) or not ids.issubset(lookup):
                raise ValueError("DINO source missing or duplicate image IDs")
            for i in base["images"]:
                v = lookup[i["id"]][feature]
                assert tuple(v.shape) == shape, (i["id"], v.shape)
                i[feature] = v
                if split == "val" and "disentangled_self_attn" in lookup[i["id"]]:
                    i["disentangled_self_attn"] = lookup[i["id"]]["disentangled_self_attn"]
            # reuse caption embeddings by exact (image_id, caption), never by synthesized ID
            tlookup = {
                (int(t["image_id"]), t.get("caption")): t["ann_feats"]
                for t in old.get("annotations", [])
                if torch.is_tensor(t.get("ann_feats")) and tuple(t["ann_feats"].shape) == (512,)
            }
            for t in base["annotations"]:
                v = tlookup.get((t["image_id"], t["caption"]))
                if v is not None:
                    t["ann_feats"] = v
                    reused_text += 1
            del old, lookup, tlookup
            gc.collect()
        else:
            p = out / f"{split}_base.pth"
            d = out / f"{split}_dino.pth"
            save(base, p)
            del base
            run(
                "dino_extraction_v2.py",
                "--ann_path",
                p,
                "--out_path",
                d,
                "--data_dir",
                a.coco_root,
                "--model",
                "dinov2_vitb14_reg",
                "--resize_dim",
                448,
                "--crop_dim",
                448,
                "--batch_size",
                a.dino_batch,
                "--extract_avg_self_attn",
                "--extract_disentangled_self_attn",
            )
            base = load(d)
            p.unlink()
            d.unlink()
            # Keep only required features, not unnecessary duplicate cache fields.
            base["images"] = [
                {k: i[k] for k in {"id", "file_name", feature, "disentangled_self_attn"}}
                for i in base["images"]
            ]
        missing = [t for t in base["annotations"] if "ann_feats" not in t]
        if missing:
            p = out / f"{split}_missing_text.pth"
            q = out / f"{split}_encoded_text.pth"
            save({"images": [], "annotations": missing}, p)
            run(
                "text_features_extraction.py",
                "--ann_path",
                p,
                "--out_path",
                q,
                "--model",
                "ViT-B/16",
                "--batch_size",
                a.clip_batch,
            )
            encoded = {t["id"]: t["ann_feats"] for t in load(q)["annotations"]}
            assert len(encoded) == len(missing)
            for t in missing:
                t["ann_feats"] = encoded[t["id"]]
            p.unlink()
            q.unlink()
        assert all(tuple(t["ann_feats"].shape) == (512,) for t in base["annotations"])
        save(base, path)
        report(
            {
                "annotation_sha256": digest(ann),
                "annotation_file": str(ann.resolve()),
                "source": source,
                "images": len(images),
                "captions": len(anns),
                "reused_text": reused_text,
                "feature": feature,
            },
            out / f"{split}_source.json",
        )
        print("Prepared", path, len(images), len(anns), flush=True)
        del base, missing
        gc.collect()
    tr = json.loads((out / "train_source.json").read_text())
    va = json.loads((out / "val_source.json").read_text())
    report({"train": tr, "val": va}, out / "audit.json")


class Bank(Dataset):
    """Equivalent to DinoClipDataset PTH path, but compact shared index tables."""

    def __init__(self, path, feature):
        d = load(path)
        ims = d["images"]
        anns = d["annotations"]
        self.image_ids = torch.tensor([int(x["id"]) for x in ims])
        self.caption_ids = torch.tensor([int(t["id"]) for t in anns])
        assert len(set(self.image_ids.tolist())) == len(ims) and len(
            set(self.caption_ids.tolist())
        ) == len(anns)
        ids = {int(i["id"]): k for k, i in enumerate(ims)}
        self.src = torch.tensor([ids[int(t["image_id"])] for t in anns])
        self.v = torch.stack([i[feature] for i in ims]).float()
        self.t = torch.stack([t["ann_feats"] for t in anns])
        self.text = [t["caption"] for t in anns]
        assert self.t.ndim == 2 and self.t.shape[1] == 512 and self.v.shape[-1] == 768
        assert all(torch.isfinite(x).all() for x in self.v.split(2048)) and all(
            torch.isfinite(x).all() for x in self.t.split(8192)
        )

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        j = int(self.src[i])
        return {
            "image": self.v[j],
            "annotation": self.t[i],
            "metadata": {"image_id": self.image_ids[j], "annotation_id": self.caption_ids[i]},
        }


class Pairs(Dataset):
    def __init__(self, bank, rows):
        self.bank = bank
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        im, h, cap = self.rows[i].tolist()
        b = self.bank
        return {
            "image": b.v[im, h],
            "annotation": b.t[cap],
            "metadata": {"image_id": b.image_ids[im], "annotation_id": b.caption_ids[cap]},
        }


def config(a):
    c = yaml.safe_load((ROOT / "configs/vitb_mlp_infonce.yaml").read_text())
    m = c["model"]
    assert (
        m.get("model_class", "ProjectionLayer") == "ProjectionLayer"
        and m.get("alignment_strategy", "max_score") == "max_score"
        and m.get("cosine", True)
        and not m.get("weight_attn_heads")
        and not m.get("starting_checkpoint")
    )
    assert (
        m.get("dino_embed_dim") == 768
        and m.get("clip_embed_dim", 512) == 512
        and c["train"]["ltype"] == "infonce"
    )
    return c


def make_model(a):
    from src.model import ProjectionLayer

    return ProjectionLayer.from_config(config(a)["model"]).to(a.device)


def paths(a):
    return a.out / f"seed{a.seed}"


def signature(a):
    # Cache identity without repeatedly hashing multi-GB feature tensors.
    p = a.cache / "train.pth"
    s = p.stat()
    return [s.st_size, s.st_mtime_ns, digest(a.cache / "train_source.json")]


@torch.no_grad()
def project(model, t, device, chunk=8192):
    return torch.cat(
        [F.normalize(model.project_clip_txt(x.to(device)), dim=-1).cpu() for x in t.split(chunk)]
    )


@torch.no_grad()
def raw_matches(bank, gallery, device, chunk=4096):
    raw = []
    scores = []
    margins = []
    for start in range(0, len(bank), chunk):
        cap = torch.arange(start, min(start + chunk, len(bank)))
        im = bank.src[cap]
        v = F.normalize(bank.v[im].to(device).float(), dim=-1)
        g = gallery[cap].to(device)
        # argmax matches original max_score (first index on ties).
        sim = (v * g[:, None]).sum(-1)
        vals = sim.topk(2, dim=-1).values
        head = sim.argmax(-1).cpu()
        raw.append(torch.stack((im, head, cap), dim=1))
        scores.append(vals[:, 0].cpu())
        margins.append((vals[:, 0] - vals[:, 1]).cpu())
    return torch.cat(raw), torch.cat(scores), torch.cat(margins)


@torch.no_grad()
def exact_search(q, g, qchunk=256, gchunk=32768):
    """Full-gallery top-2, bounded temporary memory; both inputs normalized."""
    assert len(g) >= 2
    all_i = []
    all_s = []
    for x in q.split(qchunk):
        best = torch.full((len(x), 2), -float("inf"), device=x.device)
        ids = torch.full((len(x), 2), -1, dtype=torch.long, device=x.device)
        for j, y in enumerate(g.split(gchunk)):
            s = x @ y.T
            v, i = s.topk(min(2, len(y)), dim=-1)
            i = i + j * gchunk
            merged = torch.cat([best, v], dim=-1)
            index = torch.cat([ids, i], dim=-1)
            best, k = merged.topk(2, dim=-1)
            ids = index.gather(1, k)
        all_i.append(ids.cpu())
        all_s.append(best.cpu())
    return torch.cat(all_i), torch.cat(all_s)


def analyze(a):
    # Val head features optional; raw baseline validation continues to use avg feature.
    p = a.cache / "val.pth"
    d = load(p)
    if not all("disentangled_self_attn" in i for i in d["images"]):
        raise ValueError(
            "Val head cache absent; rerun prepare with a source containing val heads (see README)"
        )
    del d
    gc.collect()
    b = Bank(p, "disentangled_self_attn")
    model = make_model(a)
    model.load_state_dict(
        load(a.teacher if a.arm == "teacher" else paths(a) / "weights" / f"{a.arm}.pth")
    )
    model.eval()
    g = project(model, b.t, a.device)
    r, s, m = raw_matches(b, g, a.device)
    coverage = torch.zeros((len(b.v), 12), dtype=torch.bool)
    coverage[r[:, 0], r[:, 1]] = True
    cnt = coverage.sum(1)
    usage = torch.bincount(r[:, 1], minlength=12).float()
    prob = usage / usage.sum()
    report(
        {
            "unique_heads_mean": cnt.float().mean().item(),
            "coverage": coverage.float().mean().item(),
            "head_usage": usage.tolist(),
            "head_entropy": float(-(prob * prob.clamp_min(1e-12).log()).sum()),
            "score_mean": s.mean().item(),
            "margin_mean": m.mean().item(),
        },
        paths(a) / f"{a.arm}_head_eval.json",
    )
