"""COCO14 full paired caption audit and frozen-feature preparation."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import random
import re
import subprocess
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs/vitb_mlp_infonce.yaml"
ARMS = ("raw", "rich")
DEFAULT = Path("/home/master/code/oymk/ConsensusAlign/data/coco2014_full")
VAL_FILES = [
    "outputs/full_mscoco14_ecsd/work/raw_val.pth",
    "outputs/coco2014_b14/val.pth",
    "outputs/subset10k_scale_sensitivity/work/val_shared.pth",
    "outputs/full_mscoco14_hcr/work/val.pth",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def records(path):
    data = read(path)
    if isinstance(data, dict):
        for key in ("data", "images", "records", "items", "samples", "results"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            if all(str(k).isdigit() and isinstance(v, dict) for k, v in data.items()):
                data = [dict(v, image_id=v.get("image_id", k)) for k, v in data.items()]
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty array of paired rows in " + str(path))
    rows, counts, dup, words = {}, Counter(), Counter(), Counter()
    for n, r in enumerate(data):
        if not isinstance(r, dict):
            raise ValueError("Invalid row " + str(n))
        name = Path(str(r.get("file_name", r.get("filename", r.get("image", ""))))).name
        idx = str(r.get("image_id", r.get("id", "")))
        match = re.fullmatch(r"COCO_train2014_(\d{12})\.jpg", name)
        if not idx and match:
            idx = match[1]
        if not idx.isdigit():
            raise ValueError(f"Missing integer image_id at row {n}, keys={list(r)}")
        i = int(idx)
        if i in rows or (match and int(match[1]) != i) or "val2014" in name:
            raise ValueError(f"Duplicate ID or inconsistent filename at row {n}: {i} {name}")
        raw = r.get("raw_captions", r.get("captions"))
        rich = r.get("rich_diversity_captions", r.get("rich_captions"))
        if not isinstance(raw, list) or len(raw) < 5 or not isinstance(rich, list) or len(rich) != 5:
            raise ValueError(f"{i}: need raw_captions >=5, rich_diversity_captions ==5. "
                             f"Counts: {[len(x) if isinstance(x,list) else None for x in (raw,rich)]}, keys={list(r)}")
        counts[len(raw)] += 1
        rows[i] = {}
        for arm, caps in zip(ARMS, (raw, rich)):
            if any(not isinstance(c, str) or not c.strip() for c in caps):
                raise ValueError(f"{i}: invalid {arm} caption")
            texts = [c.strip() for c in caps[:5]]
            rows[i][arm] = texts
            dup[arm] += int(len(set(texts)) < 5)
            words[arm] += sum(len(c.split()) for c in texts)
    return rows, dict(images=len(rows), pairs_per_arm=5*len(rows), raw_counts=dict(counts),
                      dropped_extra_raw=sum((n-5)*v for n,v in counts.items()),
                      duplicate_caption_images=dict(dup),
                      mean_words={k:v/(5*len(rows)) for k,v in words.items()})


def audit(out, expected=82783):
    root = Path(os.getenv("DATA_ROOT", DEFAULT if (DEFAULT/"full.json").is_file()
                          else ROOT/"data/coco2014_full")).resolve()
    path = Path(os.getenv("JSON_PATH", root/"full.json")).resolve()
    print("Reading", path, "images", root/"train2014")
    rows, info = records(path)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} unique train2014 IDs, got {len(rows)}. Check full.json.")
    ids = sorted(rows)
    random.Random(2026).shuffle(ids)
    images = [{"id": i, "file_name": f"COCO_train2014_{i:012d}.jpg"} for i in ids]
    missing = [x["file_name"] for x in images if not (root/"train2014"/x["file_name"]).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} missing image files. First examples: {missing[:5]}")
    old = os.getenv("SUBSET30_JSON")
    if old:
        sub, _ = records(Path(old))
        common = rows.keys() & sub.keys()
        info["subset_overlap"] = dict(subset=len(sub), common=len(common),
            **{a+"_same":sum(rows[i][a] == sub[i][a] for i in common) for a in ARMS})
    val = os.getenv("VAL_FEATURES") or next((p for p in VAL_FILES if Path(p).is_file()), None)
    if not val or not Path(val).is_file():
        raise FileNotFoundError("Set VAL_FEATURES to the shared Raw val PTH from the 30K experiment. "
                                "Checked: " + ", ".join(VAL_FILES))
    val = Path(val).resolve()
    source = os.getenv("TRAIN_SOURCE") or None
    if source:
        source = Path(source).resolve()
    signature = dict(json=str(path), sha256=digest(path), data_root=str(root),
                     validation=str(val), val_sha256=digest(val), model_sha256=digest(CFG),
                     train_source=str(source) if source else None,
                     train_sha256=digest(source) if source else None,
                     sample_seed=2026, raw="first5", rich="exact5",
                     vision="dinov2_vitb14_reg@448", text="ViT-B/16")
    meta = out/"protocol.json"
    if meta.exists() and read(meta) != signature:
        raise ValueError("Inputs/config changed. Choose a new OUT_DIR under outputs/. Keep TRAIN_SOURCE consistent.")
    write(meta, signature)
    write(out/"audit.json", info)
    write(out/"image_ids.json", ids)
    print(json.dumps(info, ensure_ascii=False), "Validation:", val)
    return rows, images, root, val, source


def run(args, log, **env):
    print("Running", *args, "\nLog:", log, flush=True)
    log.parent.mkdir(exist_ok=True, parents=True)
    with log.open("w", encoding="utf-8") as f:
        proc = subprocess.run([sys.executable, "-Bu", *map(str, args)], cwd=ROOT,
                              env=dict(os.environ, **env), stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 2500))
            print(f.read().decode(errors="replace"))
        proc.check_returncode()


def stack(values, dims):
    t = torch.stack(values)
    if tuple(t.shape[1:]) != dims or not t.is_floating_point():
        raise ValueError(f"Bad feature shape/dtype: {t.shape} {t.dtype}, expected (*,{dims})")
    for part in t.split(1024):
        norms = part.float().norm(dim=-1)
        if not torch.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Zero or nonfinite embedding")
    return t


def index_images(d):
    lookup = {int(r["id"]):r for r in d["images"]}
    if not lookup or len(lookup) != len(d["images"]):
        raise ValueError("Missing or duplicate image IDs in PTH")
    return lookup


def validation(path, train_ids):
    d = load(path)
    lookup = index_images(d)
    pos = {i:n for n,i in enumerate(lookup)}
    ann = d["annotations"]
    order = [int(t["image_id"]) for t in ann]
    if train_ids.intersection(pos) or set(order) != set(pos):
        raise ValueError("Train/val overlap or invalid validation image-caption mapping")
    return dict(v=stack([x["avg_self_attn_out"] for x in lookup.values()], (768,)).float(),
                t=stack([x["ann_feats"] for x in ann], (512,)), index=torch.tensor([pos[i] for i in order]))


def vision(path, images):
    lookup = index_images(load(path))
    if set(lookup) != {x["id"] for x in images}:
        raise ValueError("Train DINO PTH must contain exactly the full train IDs")
    return stack([lookup[x["id"]]["disentangled_self_attn"] for x in images], (12,768))


def text_bank(path, annotations):
    a = load(path)["annotations"]
    if len(a) != len(annotations) or any(
        (x["id"],x["image_id"],x["caption"]) != (y["id"],y["image_id"],y["caption"])
        for x,y in zip(a,annotations)):
        raise ValueError("CLIP annotation order/content mismatch")
    return stack([x["ann_feats"] for x in a], (512,)).view(-1,5,512)


def cisd(t):
    i,j = torch.triu_indices(5,5,offset=1)
    def score(chunk):
        x = F.normalize(chunk.float(), dim=-1)
        return 1 - (x @ x.transpose(1,2))[:,i,j].mean(1)
    return torch.cat([score(x) for x in t.split(2048)])


def prepare(out, inputs):
    rows, images, root, val, source = inputs
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    if not (cache/"val.pt").exists():
        save(cache/"val.pt", validation(val, set(rows)))
    base, encoded = cache/"input.pth", cache/"encoded.pth"
    if not (cache/"heads.pt").exists():
        if source is None:
            save(base, dict(images=images, annotations=[]))
            run(["dino_extraction_v2.py","--ann_path",base,"--data_dir",root,
                 "--out_path",encoded,"--model","dinov2_vitb14_reg","--resize_dim",448,
                 "--crop_dim",448,"--batch_size",os.getenv("DINO_BATCH","16"),
                 "--extract_avg_self_attn","--extract_disentangled_self_attn"],out/"logs/dino.log")
        save(cache/"heads.pt", vision(source or encoded, images))
        if source is None:
            base.unlink()
            encoded.unlink()
    scores = {}
    for a in ARMS:
        dest = cache/(a+".pt")
        if not dest.exists():
            ann = [dict(id=5*n+j, image_id=x["id"],caption=c)
                   for n,x in enumerate(images) for j,c in enumerate(rows[x["id"]][a])]
            save(base, dict(images=[], annotations=ann))
            run(["text_features_extraction.py","--ann_path",base,"--out_path",encoded,
                 "--model","ViT-B/16","--batch_size",os.getenv("CLIP_BATCH","256")],
                out/("logs/clip_"+a+".log"))
            save(dest,text_bank(encoded,ann))
            base.unlink()
            encoded.unlink()
            del ann
        scores[a] = cisd(load(dest))
    stats = {a:float(v.mean()) for a,v in scores.items()}
    stats["rich_minus_raw"] = stats["rich"]-stats["raw"]
    stats["fraction_rich_higher"] = float((scores["rich"]>scores["raw"]).float().mean())
    write(out/"cisd.json",stats)
    print("Mean CISD",stats)
    write(cache/"ready.json", {p.name:p.stat().st_size for p in cache.glob("*.pt")})
