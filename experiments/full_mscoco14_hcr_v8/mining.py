"""V8 retrieval and matching. Rows always refer to the V1 train Bank, never to caption order."""

from pathlib import Path
import os
import json
import math
import re
import sys

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "full_mscoco14_hcr_v3"))
from local import nearest, random_neighbors

env = os.getenv


def parse(arm):
    if arm in ("original", "global"):
        return arm, 0
    m = re.fullmatch(r"(visual|random|new|union)_k([1-9][0-9]*)", arm)
    if not m:
        raise ValueError("Expected original, global or {visual,random,new,union}_kN: " + arm)
    return m[1], int(m[2])


def cls_file(out, hcr, create=True, subset=None):
    """An explicit file wins. Extract only when no existing CLS was selected."""
    work = out / "work"
    path = work / "dino_cls.pt"
    if env("CLS_FILE"):
        path = Path(env("CLS_FILE")).resolve()
    if path.is_file():
        return path
    if env("CLS_FILE"):
        raise FileNotFoundError(path)
    root = Path(env("COCO_ROOT", "data/coco2014"))
    ann = Path(env("TRAIN_ANN", str(root / "annotations/captions_train2014.json")))
    if not ann.is_file() or not (root / "train2014").is_dir():
        raise FileNotFoundError(
            "Set CLS_FILE to a Local-CoCu dino_cls.pt or set COCO_ROOT for extraction"
        )
    if not create:
        print("CLS will be extracted at 448 from", ann)
        return None
    images = json.loads(ann.read_text(encoding="utf8"))["images"]
    if subset is not None:
        ids = set(subset.tolist())
        images = [x for x in images if int(x["id"]) in ids]
        work = work / "smoke"
        path = work / "dino_cls.pt"
    base = work / "cls_input.pth"
    tmp = work / "cls_extract.pth"
    hcr.save(
        dict(images=[dict(id=i["id"], file_name=i["file_name"]) for i in images], annotations=[]), base
    )
    hcr.run(
        "dino_extraction_v2.py",
        "--ann_path",
        base,
        "--out_path",
        tmp,
        "--data_dir",
        root,
        "--model",
        "dinov2_vitb14_reg",
        "--resize_dim",
        448,
        "--crop_dim",
        448,
        "--batch_size",
        env("DINO_BATCH", "8"),
        "--extract_cls",
    )
    table = {int(i["id"]): i["dino_features"].clone() for i in hcr.load(tmp)["images"]}
    if len(table) != len(images):
        raise ValueError("Incomplete CLS extraction")
    hcr.save(table, path)
    base.unlink()
    tmp.unlink()
    return path


def read_cls(path, ids, hcr):
    data = hcr.load(path)
    if "images" in data:
        rows = data["images"]
        data = {int(x["id"]): x["dino_features"] for x in rows}
        if len(rows) != len(data):
            raise ValueError("Duplicate image IDs in CLS cache")
        del rows
    table = {int(i): x for i, x in data.items()}
    if len(table) != len(data):
        raise ValueError("Duplicate normalized CLS IDs")
    missing = set(ids.tolist()) - table.keys()
    if missing:
        raise ValueError(f"CLS missing {len(missing)} train IDs, e.g. {min(missing)}")
    x = torch.stack([table[i].reshape(-1) for i in ids.tolist()]).float()
    if x.shape != (len(ids), 768) or not torch.isfinite(x).all() or (x.norm(dim=1) == 0).any():
        raise ValueError("Expected finite, nonzero DINO CLS [N,768]")
    return x


def visual_neighbors(a, ids, k, path, sha, hcr, smoke):
    limit = min(max(200, k), len(ids) - 1)
    cache = a.dest.parent / "work" / f"top{limit}.pt"
    if cache.exists() and not smoke:
        d = hcr.load(cache)
        if sha != d["sha"] or not torch.equal(ids, d["ids"]):
            raise ValueError("Changed CLS or image order. Use a new OUT_DIR.")
        return d["nn"]
    x = read_cls(path, ids, hcr)
    nn = nearest(x, limit, a.device, int(env("IMAGE_BATCH", "512")))
    if (nn == torch.arange(len(ids))[:, None]).any():
        raise RuntimeError("Self neighbor")
    if not smoke:
        hcr.save(dict(sha=sha, ids=ids, nn=nn), cache)
    return nn


def candidate_mask(mode, own, counts, minimum):
    if mode == "global":
        return torch.ones_like(own)
    if mode == "original":
        return own
    ok = counts >= minimum
    if mode == "new":
        return ok & ~own
    if mode == "union":
        return ok | own
    return ok


def match_block(scores, mask, used, mutual, margins):
    """Each head proposes one word. Check that word against ALL heads, including used."""
    scores = scores.masked_fill(~mask[:, None, :], -torch.inf)
    val, idx = scores.topk(2, dim=2)
    j = idx[:, :, 0]
    rev = scores.gather(2, j[:, None, :].expand(-1, scores.size(1), -1))
    best, winner = rev.topk(2, dim=1)
    back = winner[:, 0] == torch.arange(scores.size(1), device=scores.device)
    valid = (~used) & torch.isfinite(val[:, :, 0])
    if margins:
        valid = valid & torch.isfinite(val[:, :, 1])
    eligible = valid & back if mutual else valid
    # Score minus best OTHER head, even for the unrestricted ablation.
    alt = torch.where(back, best[:, 1], best[:, 0])
    return (
        eligible,
        j,
        val[:, :, 0],
        val[:, :, 0] - val[:, :, 1],
        val[:, :, 0] - alt,
        valid.sum(),
        (valid & back).sum(),
    )


def choose(eligible, dh, dc, score, cfg):
    if not eligible.any():
        raise ValueError("No eligible pairs. Check vocabulary, K, support or the smoke subset.")
    if cfg["margins"]:
        th = torch.quantile(dh[eligible], cfg["qh"]).item()
        tc = torch.quantile(dc[eligible], cfg["qc"]).item()
        eligible = eligible & (dh >= th) & (dc >= tc)
        rank = torch.minimum(dh, dc)
    else:
        th = tc = None
        rank = score
    order = rank.masked_fill(~eligible, -torch.inf).argsort(dim=1, descending=True, stable=True)
    keep = torch.zeros_like(eligible).scatter_(1, order[:, : cfg["max_heads"]], True)
    return keep & eligible, th, tc


@torch.no_grad()
def mine(a, b, arm, words, z, presence, used, nn, key, hcr, table, smoke):
    mode, k = parse(arm)
    if mode == "random":
        nn = random_neighbors(len(used), k, a.seed)
    elif k:
        nn = nn[:, :k]
    parts = []
    totals = torch.zeros(3, device=a.device, dtype=torch.long)
    batch = int(env("MINE_BATCH", "256"))
    for start in range(0, len(used), batch):
        sl = slice(start, start + batch)
        own = presence[sl].bool()
        counts = (
            F.embedding_bag(nn[sl].to(a.device), presence, mode="sum")
            if k
            else torch.zeros_like(presence[sl])
        )
        mask = candidate_mask(mode, own, counts, key["support"])
        scores = F.normalize(b.v[sl].to(a.device), dim=-1) @ z.T
        ok, j, s, dh, dc, n, m = match_block(
            scores, mask, used[sl].to(a.device), key["mutual"], key["margins"]
        )
        totals += torch.stack((mask.sum(), n, m))
        parts.append(tuple(x.cpu() for x in (ok, j, s, dh, dc, counts.gather(1, j), ~own.gather(1, j))))
    ok, j, s, dh, dc, support, novel = [torch.cat(x) for x in zip(*parts)]
    keep, th, tc = choose(ok, dh, dc, s, key)
    i, h = keep.nonzero().T
    pairs = torch.stack((i, h, j[keep]), 1)
    freq = torch.bincount(pairs[:, 2], minlength=len(words))
    if (freq > 0).sum() < 2:
        raise ValueError(
            f"{arm}: need at least two different accepted concepts. Inspect support/margins."
        )
    p = freq[freq > 0].double() / len(pairs)
    entropy = -(p * p.log()).sum().item()
    nc, n, m = totals.tolist()
    stats = dict(
        arm=arm,
        images=len(used),
        captions=len(b),
        candidates_per_image=nc / len(used),
        proposed=n,
        mutual=m,
        mutual_rate=m / max(n, 1),
        accepted=len(i),
        raw_heads=used.sum().item() / len(used),
        additional_heads=len(i) / len(used),
        supervised_heads=(used | keep).sum().item() / len(used),
        image_coverage=keep.any(1).float().mean().item(),
        new_concept_ratio=novel[keep].float().mean().item(),
        concepts=len(p),
        entropy=entropy,
        effective_concepts=math.exp(entropy),
        top10_share=p.topk(min(10, len(p))).values.sum().item(),
        head_threshold=th,
        concept_threshold=tc,
        head_margin=dh[keep].mean().item() if key["margins"] else None,
        concept_margin=dc[keep].mean().item(),
        mean_cosine=s[keep].mean().item(),
        extra_histogram=torch.bincount(keep.sum(1), minlength=13).tolist(),
    )
    print("W100 mining", stats, flush=True)
    d = dict(key=key, pairs=pairs, used=used, stats=stats, image_ids=b.image_ids)
    if not smoke:
        dest = a.dest / arm
        dest.mkdir(parents=True, exist_ok=True)
        hcr.report(stats, dest / "mining.json")
        table(dest / "frequency.csv", (dict(concept=w, count=n) for w, n in zip(words, freq.tolist())))
        audit = zip(
            b.image_ids[i].tolist(),
            h.tolist(),
            j[keep].tolist(),
            s[keep].tolist(),
            dh[keep].tolist(),
            dc[keep].tolist(),
            support[keep].int().tolist(),
            novel[keep].tolist(),
        )
        table(
            dest / "audit.csv",
            (
                dict(
                    image_id=im,
                    head=head,
                    concept=words[c],
                    cosine=sc,
                    head_margin=gap if gap != float("inf") else None,
                    concept_margin=rev,
                    support=count if k else None,
                    novel=new,
                )
                for im, head, c, sc, gap, rev, count, new in audit
            ),
        )
        hcr.save(d, dest / "matches.pth")
    return d
