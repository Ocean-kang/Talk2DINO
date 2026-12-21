"""Head -> all train captions, fixed at W100 or refreshed at each epoch boundary."""
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
V2 = Path(__file__).resolve().parents[1] / "full_mscoco14_hcr_v2"
if not (V2 / "hcr_v2.py").is_file():
    raise SystemExit("Missing experiments/full_mscoco14_hcr_v2. Use the Ocean-kang/Talk2DINO repository.")
sys.path.insert(0, str(V2))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import hcr_v2 as v2
from common import (ROOT, Bank, Pairs, config, digest, load, make_model, paths,
                    project, raw_matches, report, save, signature)
from retrieval import H, retrieve, train_bank


def csv_table(path, records):
    if not records:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    tmp.replace(path)


@torch.no_grad()
def match(a, b, model):
    model.eval()
    start = time.monotonic()
    gallery = project(model, b.t, a.device)
    rows, scores, reverse = retrieve(b, gallery, a.device, a.query_batch, a.gallery_batch)
    cap = rows[:, 2].clone()
    n = len(b.v) * H
    if (len(cap) != n or not torch.equal(rows[:, 0] * H + rows[:, 1], torch.arange(n))
            or cap.min() < 0 or cap.max() >= len(b) or not torch.isfinite(scores).all()):
        raise ValueError("Invalid head order, caption indices or scores")
    freq = torch.bincount(cap, minlength=len(b))
    stats = dict(unique_captions=int((freq > 0).sum()),
                 caption_utilization=float((freq > 0).float().mean()),
                 max_reuse=int(freq.max()), top1=float(scores[:, 0].mean()),
                 margin=float((scores[:, 0] - scores[:, 1]).mean()),
                 cross_image=float((b.src[cap] != rows[:, 0]).float().mean()),
                 reverse_consistency=float(reverse.float().mean()))
    return cap, stats, time.monotonic() - start


def changes(b, prev, cap):
    if prev is None:
        return None, None
    changed = (prev != cap).nonzero().flatten()
    total = 0.
    for idx in changed.split(8192):
        total += float(F.cosine_similarity(b.t[prev[idx]].float(), b.t[cap[idx]].float()).sum())
    return len(changed) / len(cap), total / len(changed) if len(changed) else None


def duplicate_rate(ids, batch_size):
    # Count occurrences beyond the first within each actual training batch.
    padded = F.pad(ids, (0, -len(ids) % batch_size), value=-1)
    s = padded.view(-1, batch_size).sort(1).values
    return int(((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)).sum()) / len(ids)


def run_arm(a, b, val_loader, arm, initial, spec, stop):
    from src import train_util as u

    out = paths(a) / arm
    last = out / "last.pth"
    u.set_seed(a.seed)
    model = make_model(a)
    model.load_state_dict(load(a.teacher))
    loss = u.ContrastiveLoss(model, ltype="infonce")
    loss.logit_scale.requires_grad_(False)  # original optimizer includes only model parameters
    opt = torch.optim.Adam(model.parameters(), lr=spec["lr"])
    history, prev = [], None
    if last.exists():
        state = load(last)
        if state["spec"] != spec or state["arm"] != arm:
            raise ValueError(f"Incompatible checkpoint {last}. Use a new OUT_DIR.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["adam"])
        history, prev = state["history"], state["cap"]
        csv_table(out / "metrics.csv", history)
        print(f"{arm} restored epoch {history[-1]['epoch']}")
    idx = torch.arange(len(b.v) * H)
    first = a.teacher_epochs + 1
    for epoch in range(first + len(history), stop + 1):
        start = time.monotonic()
        refresh = arm == "dynamic" and epoch != first
        print(f"{arm} epoch {epoch} | matching weights W{epoch-1 if refresh else first-1}")
        if refresh:
            cap, stats, seconds = match(a, b, model)
        else:
            cap, stats = initial["cap"], initial["stats"]
            seconds = initial["seconds"] if epoch == first else 0.
        pcr, changed_cos = changes(b, prev, cap)
        # Pairs returns one raw head [768] and the unprojected CLIP vector [512].
        ds = Pairs(b, torch.stack((idx // H, idx % H, cap), 1))
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.seed + epoch))
        dup = duplicate_rate(cap[order], a.batch_size)
        loader = DataLoader(ds, batch_size=a.batch_size, sampler=order.tolist(), num_workers=a.workers)
        model.train()
        tr = u.train(model, loader, loss, opt, n_epochs=epoch-1)
        model.eval()
        va = u.validate(model, val_loader, loss)
        if not (math.isfinite(tr) and math.isfinite(va)):
            raise FloatingPointError(f"Non-finite loss at {epoch}")
        row = dict(epoch=epoch, source_epoch=epoch-1 if refresh else first-1,
                   rematched=int(refresh or epoch == first), pairs=len(ds),
                   optimizer_steps=(epoch-first+1)*len(loader), train_loss=tr, raw_val_loss=va,
                   pair_change_rate=pcr, changed_clip_cosine=changed_cos,
                   batch_duplicate_rate=dup, **stats, retrieval_s=seconds,
                   epoch_s=time.monotonic()-start + (seconds if epoch == first else 0))
        history.append(row)
        if epoch % 10 == 0 or epoch == a.teacher_epochs + a.student_epochs:
            save(model.state_dict(), out / "weights" / f"e{epoch}.pth")
        save(dict(spec=spec, arm=arm, model=model.state_dict(), adam=opt.state_dict(),
                  cap=cap, history=history), last)
        csv_table(out / "metrics.csv", history)
        print(json.dumps(row))
        prev = cap


def train(a, arms):
    end = a.teacher_epochs + a.student_epochs
    stop = int(os.getenv("STOP_EPOCH", end))
    if not a.teacher_epochs < stop <= end:
        raise ValueError(f"STOP_EPOCH must be in [{a.teacher_epochs+1}, {end}]")
    valpath = a.cache / "val.pth"
    spec = dict(seed=a.seed, teacher=digest(a.teacher), train=signature(a),
                val=[valpath.stat().st_size, valpath.stat().st_mtime_ns],
                teacher_epoch=a.teacher_epochs, end=end, batch=a.batch_size,
                lr=config(a)["train"]["lr"], query=a.query_batch, gallery=a.gallery_batch)
    target = paths(a)
    initial_file = target / "initial.pth"
    initial = load(initial_file) if initial_file.exists() else None
    if initial is not None and initial["spec"] != spec:
        raise ValueError("Teacher/cache/config changed. Choose a new OUT_DIR.")
    b = train_bank(a)
    val = Bank(valpath, "avg_self_attn_out")
    if val.v.ndim != 2 or (not a.allow_subset and len(val.v) != 40504):
        raise ValueError("Invalid COCO val2014 feature bank")
    if set(b.image_ids.tolist()).intersection(val.image_ids.tolist()):
        raise ValueError("Train/val image overlap")
    val_loader = DataLoader(val, batch_size=a.batch_size, num_workers=a.workers)
    if initial is None:
        model = make_model(a)
        model.load_state_dict(load(a.teacher))
        cap, stats, seconds = match(a, b, model)
        initial = dict(spec=spec, cap=cap, stats=stats, seconds=seconds)
        save(initial, initial_file)
        report(dict(spec=spec, stats=stats, seconds=seconds), target / "initial.json")
        del model
    for arm in arms:
        run_arm(a, b, val_loader, arm, initial, spec, stop)


@torch.no_grad()
def analyze(a, arms):
    # Load the validation head bank once, after the training banks have been released.
    try:
        b = Bank(a.cache / "val.pth", "disentangled_self_attn")
    except KeyError as exc:
        if exc.args != ("disentangled_self_attn",):
            raise
        print("Skipping natural activation: val.pth lacks disentangled_self_attn")
        return
    model = make_model(a)
    model.eval()
    records = []
    files = [("teacher", a.teacher_epochs, a.teacher)]
    for arm in arms:
        files.extend((arm, int(p.stem[1:]), p) for p in sorted((paths(a)/arm/"weights").glob("e*.pth")))
    for arm, epoch, path in files:
        model.load_state_dict(load(path))
        rows, _, _ = raw_matches(b, project(model, b.t, a.device), a.device)
        active = torch.zeros(len(b.v), H, dtype=torch.bool)
        active[rows[:, 0], rows[:, 1]] = True
        records.append(dict(arm=arm, epoch=epoch, natural_heads=float(active.sum(1).float().mean())))
    csv_table(paths(a) / "natural_heads.csv", records)
