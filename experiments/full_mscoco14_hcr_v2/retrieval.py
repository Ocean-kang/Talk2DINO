"""One exhaustive teacher retrieval per (train image, head), without raw duplication."""

import csv
import time

import torch
import torch.nn.functional as F
from common import (
    Bank,
    digest,
    exact_search,
    load,
    make_model,
    paths,
    project,
    raw_matches,
    report,
    save,
    signature,
)

H = 12


def train_bank(a):
    b = Bank(a.cache / "train.pth", "disentangled_self_attn")
    if b.v.shape[1:] != (H, 768) or len(b) < 2:
        raise ValueError("Expected 12x768 image features and at least two captions")
    if not a.allow_subset and (len(b.v), len(b)) != (82783, 414113):
        raise ValueError("Expected all 82783 train images and 414113 train annotations")
    return b


def validate_pairs(p, b):
    rows = p["pseudo"]
    n = len(b.v) * H
    if (
        p.get("format") != "all_heads_v2"
        or rows.shape != (n, 3)
        or rows.dtype != torch.long
        or not torch.equal(rows[:, 0], torch.arange(n) // H)
        or not torch.equal(rows[:, 1], torch.arange(n) % H)
        or rows[:, 2].min() < 0
        or rows[:, 2].max() >= len(b)
        or not torch.equal(p["image_ids"], b.image_ids)
        or not torch.equal(p["caption_ids"], b.caption_ids)
        or not torch.equal(p["caption_source_rows"], b.src)
    ):
        raise ValueError("Invalid v2 pairs or feature order. Check the cache and mine again.")
    return rows


@torch.no_grad()
def retrieve(b, g, device, qchunk, gchunk):
    # Flatten in image-major order. Every head appears exactly once.
    if not torch.isfinite(g).all() or (g.norm(dim=1) < 0.99).any():
        raise ValueError("Invalid projected gallery")
    gallery = g.to(device)
    ids = []
    scores = []
    reverse = []
    for k, v in enumerate(b.v.flatten(0, 1).split(qchunk)):
        start = k * qchunk
        idx = torch.arange(start, start + len(v))
        if (v.norm(dim=1) == 0).any():
            raise ValueError("Zero-norm head encountered")
        q = F.normalize(v.to(device), dim=-1)
        i, s = exact_search(q, gallery, qchunk, gchunk)
        cap = i[:, 0]
        ids.append(cap)
        scores.append(s)
        heads = F.normalize(b.v[idx // H].to(device), dim=-1)
        chosen = (heads * gallery[cap.to(device), None]).sum(-1).argmax(-1).cpu()
        reverse.append(chosen == idx % H)
        if k % 100 == 0:
            print("Retrieved", start + len(v), "/", len(b.v) * H, flush=True)
    idx = torch.arange(len(b.v) * H)
    return torch.stack([idx // H, idx % H, torch.cat(ids)], 1), torch.cat(scores), torch.cat(reverse)


def diagnostics(p, b):
    im, h, cap = p["pseudo"].T
    raw = p["raw"]
    active = p["originally_active"]
    cross = b.src[cap] != im
    recovered = (~cross) & (raw[cap, 1] == h)

    def stats(mask):
        count = int(mask.sum())
        if not count:
            return {"count": 0}
        reuse = torch.bincount(cap[mask], minlength=len(b))
        return {
            "count": count,
            "mean_cosine": p["pseudo_scores"][mask].mean().item(),
            "mean_margin": p["pseudo_margins"][mask].mean().item(),
            "reverse_consistency": p["reverse_consistent"][mask].float().mean().item(),
            "cross_image_ratio": cross[mask].float().mean().item(),
            "unique_retrieved_captions": int((reuse > 0).sum()),
            "max_caption_reuse": int(reuse.max()),
        }

    groups = {
        name: stats(mask)
        for name, mask in [("all", torch.ones_like(active)), ("activated", active), ("unused", ~active)]
    }
    ordered = cap.view(-1, H).sort(1).values
    unique = 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(1)
    # Mean off-diagonal cosine of the 12 original CLIP vectors, without a 12x12 matrix.
    acc = 0.0
    for block in ordered.split(1024):
        z = F.normalize(b.t[block].float(), dim=-1)
        acc += float((z.sum(1).square().sum(1) - z.square().sum((1, 2))).sum())
    return {
        "images": len(b.v),
        "gallery": len(b),
        "total": len(cap),
        "pseudo": len(cap),
        "raw_training_pairs": 0,
        "raw_unique_heads_mean": int(active.sum()) / len(b.v),
        "assignment_coverage": 1.0,
        "head_counts": torch.bincount(h, minlength=H).tolist(),
        "original_caption_recovery_rate": recovered[active].float().mean().item(),
        "unique_caption_ids_per_image": unique.float().mean().item(),
        "caption_id_diversity": unique.float().mean().item() / H,
        "mean_pairwise_clip_cosine": acc / (len(b.v) * H * (H - 1)),
        "groups": groups,
    }


@torch.no_grad()
def mine(a):
    out = paths(a)
    if (out / "pairs.pth").exists():
        raise FileExistsError("pairs.pth already exists. Use student, or choose a new OUT_DIR.")
    b = train_bank(a)
    model = make_model(a)
    model.load_state_dict(load(a.teacher))
    model.eval()
    # Reproject once to avoid stale v1 galleries. No new CLIP extraction.
    gallery = project(model, b.t, a.device)
    raw, _, _ = raw_matches(b, gallery, a.device)
    active = torch.zeros((len(b.v), H), dtype=torch.bool)
    active[raw[:, 0], raw[:, 1]] = True
    start = time.monotonic()
    rows, s, rev = retrieve(b, gallery, a.device, a.query_batch, a.gallery_batch)
    seconds = time.monotonic() - start
    p = {
        "format": "all_heads_v2",
        "pseudo": rows,
        "raw": raw,
        "originally_active": active.flatten(),
        "pseudo_scores": s[:, 0],
        "pseudo_margins": s[:, 0] - s[:, 1],
        "reverse_consistent": rev,
        "image_ids": b.image_ids,
        "caption_ids": b.caption_ids,
        "caption_source_rows": b.src,
        "teacher_sha256": digest(a.teacher),
        "train_signature": signature(a),
    }
    validate_pairs(p, b)
    stats = diagnostics(p, b)
    stats.update(
        teacher=str(a.teacher),
        teacher_sha256=p["teacher_sha256"],
        retrieval_seconds=seconds,
        seed=a.seed,
    )
    report(stats, out / "mining_summary.json")
    with (out / "retrieval_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "image_id",
                "head_id_zero_based",
                "originally_active",
                "caption_id",
                "source_image_id",
                "caption",
                "score",
                "margin",
                "reverse_consistent",
            ]
        )
        for k in torch.randperm(len(rows), generator=torch.Generator().manual_seed(a.seed))[
            :500
        ].tolist():
            i, h, j = rows[k].tolist()
            w.writerow(
                [
                    int(b.image_ids[i]),
                    h,
                    bool(active[i, h]),
                    int(b.caption_ids[j]),
                    int(b.image_ids[b.src[j]]),
                    b.text[j],
                    float(s[k, 0]),
                    float(s[k, 0] - s[k, 1]),
                    bool(rev[k]),
                ]
            )
    save(p, out / "pairs.pth")
    print(stats)
