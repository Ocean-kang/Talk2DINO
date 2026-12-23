"""HCR-V6. Only the second-stage objective and mining policy differ from HCR."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "experiments/full_mscoco14_hcr"
if not (V1 / "hcr.py").is_file():
    sys.exit("Missing experiments/full_mscoco14_hcr. Use the Ocean-kang/Talk2DINO repository.")
sys.path.insert(0, str(V1))
import hcr

env = os.getenv
ARMS = ("rawft", "static", "dynamic", "mutual", "caption")
EVAL = (105, 110, 120, 130, 140, 150)
BENCH = ("voc20", "context59", "coco_stuff", "ade20k")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def table(path, rows):
    rows = list(rows)
    if rows:
        with path.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


def paths():
    root = (ROOT / "outputs").resolve()
    out = Path(env("OUT_DIR", "outputs/full_mscoco14_hcr_v6")).resolve()
    old = Path(env("HCR_DIR", "outputs/full_mscoco14_hcr")).resolve()
    require(root in out.parents and root in old.parents and out != old and
            old not in out.parents and out not in old.parents, "Use separate folders under outputs/")
    out.mkdir(parents=True, exist_ok=True)
    return out, old


def v1(out, stage, **kwargs):
    settings = dict(os.environ, OUT_DIR=str(out), PYTHON=sys.executable, OVERWRITE="0",
                    SKIP_EXISTING="1", PYTHONDONTWRITEBYTECODE="1", TEACHER_EPOCHS="100",
                    BASELINE_EPOCHS="150")
    settings.update(kwargs)
    subprocess.run(["bash", str(V1 / "run.sh"), stage], env=settings, check=True)


def options(out, old, seed):
    cache = out if (out / "work/train.pth").exists() else old
    a = SimpleNamespace(out=cache, dest=out / f"seed{seed}", old=old / f"seed{seed}",
                        seed=seed, device=env("DEVICE", "cuda:0"), batch_size=int(env("BATCH_SIZE", "128")),
                        lr=float(env("LR", "1e-5")), alpha=float(env("LAMBDA", "0.25")),
                        tau=float(env("TAU", "0.07")), workers=int(env("WORKERS", "0")))
    require(a.batch_size > 1 and 0 < a.lr < 1 and 0 <= a.alpha < math.inf and
            0 < a.tau < math.inf and a.workers >= 0, "Invalid training options")
    return a


def verify(a):
    for name in ("train.pth", "train_source.json", "val.pth"):
        if not (a.out / "work" / name).is_file():
            raise FileNotFoundError(f"{a.out}/work/{name} missing. Set HCR_DIR or run prepare.")
    src = a.dest if (a.dest / "weights/teacher.pth").exists() else a.old
    if not (src / "baseline_training.json").is_file():
        raise FileNotFoundError(f"Missing W100 metadata under {src}. Set HCR_DIR or run baseline.")
    info = read(src / "baseline_training.json")
    require(info["seed"] == a.seed and info["teacher_epoch"] == 100 and
            info["train_signature"] == hcr.signature(a) and
            info["config"]["model"] == hcr.config(a)["model"], "W100 seed/cache/config mismatch")
    meta = read(a.out / "work/train_source.json")
    if env("ALLOW_SUBSET") != "1":
        require((meta["images"], meta["captions"]) == (82783, 414113), "Expected full COCO14")
    if a.device.startswith("cuda"):
        require(torch.cuda.is_available(), "CUDA unavailable")
    w = src / "weights/teacher.pth"
    hcr.make_model(a).load_state_dict(hcr.load(w))
    print("Verified", w, "| cache", a.out / "work", "| output", a.dest)
    return src


def import_refs(a, src):
    if src == a.dest:
        return
    (a.dest / "weights").mkdir(parents=True, exist_ok=True)
    for name in ("baseline_training.json", "weights/baseline.pth", "weights/teacher.pth"):
        if (src / name).is_file():
            shutil.copy2(src / name, a.dest / name)


@torch.no_grad()
def gallery(out, device):
    path = Path(env("GALLERY", "data/hcr_v6/cocu_gallery.json"))
    words = read(path)["concept"]
    require(len(words) == len(set(words)) == 1921 and all(w.strip() for w in words), "Bad gallery")
    cache = out / "work/concepts.pth"
    key = (hcr.digest(path), "ViT-B/16", "a photo of a {}")
    if cache.exists():
        obj = hcr.load(cache)
        require(obj["key"] == key, "Gallery changed. Choose a new OUT_DIR.")
        t = obj["features"]
    else:
        import clip
        model, _ = clip.load(key[1], device=device)
        model.eval()
        tokens = clip.tokenize([key[2].format(w) for w in words], truncate=True)
        t = torch.cat([model.encode_text(x.to(device)).float().cpu() for x in tokens.split(128)])
        require(t.shape == (1921, 512) and torch.isfinite(t).all(), "Invalid CLIP features")
        hcr.save(dict(key=key, features=t, words=words), cache)
    require(t.shape == (1921, 512) and torch.isfinite(t).all(), "Invalid gallery cache")
    print("Concepts:", len(words), cache)
    return words, t.float(), hcr.digest(cache)


@torch.no_grad()
def mine(a, b, model, text, arm):
    """Snapshot raw assignments, then test the reverse match against ALL 12 heads."""
    model.eval()
    raw_z = hcr.project(model, b.t, a.device)
    raw, _, _ = hcr.raw_matches(b, raw_z, a.device)
    used = torch.zeros(len(b.v), 12, dtype=torch.bool)
    used[raw[:, 0], raw[:, 1]] = True
    labels = torch.full(used.shape, -1, dtype=torch.long)
    stats = dict(raw_heads=used.sum().item()/len(used), unused_heads=(~used).sum().item()/len(used))
    if arm == "rawft" or used.all():
        return labels, stats
    z = (raw_z if arm == "caption" else hcr.project(model, text, a.device)).to(a.device)
    scores, mutual = [], []
    for rows in (~used).nonzero().split(4096):
        i, h = rows.T
        v = F.normalize(b.v[i].to(a.device), dim=-1)
        q = v[torch.arange(len(i), device=a.device), h.to(a.device)]
        ids, s = hcr.exact_search(q, z, 512 if arm == "caption" else 4096, 32768)
        best = ids[:, 0]
        reverse = (v * z[best.to(a.device), None]).sum(-1).argmax(-1).cpu() == h
        scores.append(s)
        mutual.append(reverse)
        if arm in ("mutual", "caption"):
            best = best.masked_fill(~reverse, -1)
        labels[i, h] = best
    vals, rev = torch.cat(scores), torch.cat(mutual)
    keep = rev if arm in ("mutual", "caption") else torch.ones_like(rev)
    stats.update(mutual_rate=rev.float().mean().item(), candidate_cosine=vals[:, 0].mean().item(),
                 candidate_margin=(vals[:, 0]-vals[:, 1]).mean().item())
    if keep.any():
        stats.update(accepted_cosine=vals[keep, 0].mean().item(),
                     accepted_margin=(vals[keep, 0]-vals[keep, 1]).mean().item())
    return labels, stats


def raw_mentions(b, words):
    # Exact token sequence, including multi-word terms, with no stemming.
    tokenize = re.compile(r"\w+").findall
    terms = {tuple(tokenize(w.lower())): j for j, w in enumerate(words)}
    lengths = sorted(set(map(len, terms)) - {0})
    found = [set() for _ in range(len(b.v))]
    for i, s in zip(b.src.tolist(), b.text):
        tokens = tokenize(s.lower())
        for n in lengths:
            for k in range(len(tokens)-n+1):
                j = terms.get(tuple(tokens[k:k+n]))
                if j is not None:
                    found[i].add(j)
    return found


def describe(y, prev, size, mentions):
    i, h = (y >= 0).nonzero(as_tuple=True)
    ids = y[i, h]
    counts = torch.bincount(ids, minlength=size)
    stats = dict(accepted=len(ids), accepted_heads=len(ids)/len(y),
                 distinct_per_image=(i*size+ids).unique().numel()/len(y),
                 gallery_utilization=(counts > 0).sum().item()/size,
                 switch_rate=None, common_pairs=0, novel_rate=None)
    if prev is not None:
        common = (prev >= 0) & (y >= 0)
        stats["common_pairs"] = int(common.sum())
        if common.any():
            stats["switch_rate"] = (prev[common] != y[common]).float().mean().item()
    if mentions is not None and len(ids):
        stats["novel_rate"] = sum(j not in mentions[k] for k,j in zip(i.tolist(),ids.tolist()))/len(ids)
    return stats, counts


def train_epoch(a, b, model, criterion, opt, text, y, epoch, arm):
    # Independent, reproducible permutations. Each caption and accepted pair occurs once.
    g = torch.Generator().manual_seed(a.seed * 1000 + epoch)
    raw = torch.randperm(len(b), generator=g).split(a.batch_size)
    pairs = (y >= 0).nonzero()
    pairs = pairs[torch.randperm(len(pairs), generator=g)]
    model.train()
    losses = torch.zeros(3, device=a.device)
    for k, ids in enumerate(raw):
        rows = pairs[k*len(pairs)//len(raw):(k+1)*len(pairs)//len(raw)]
        x, t = b.v[b.src[ids]].to(a.device), b.t[ids].float().to(a.device)
        # src/loss.py divides mean bidirectional InfoNCE by B**2.
        main = criterion(x, t)
        aux = main.new_zeros(())
        if len(rows):
            i, h = rows.T
            q = F.normalize(b.v[i, h].to(a.device), dim=-1)
            target = y[i, h]
            bank = text
            if arm == "caption":
                # Full caption retrieval, sampled CE with all positives retained.
                pos = target.unique()
                neg = torch.randint(len(text), (4096,), generator=g).unique()
                neg = neg[~torch.isin(neg, pos)]
                pool = torch.cat([pos, neg[torch.randperm(len(neg), generator=g)[:max(0,1921-len(pos))]]])
                pool = pool.sort().values
                target = torch.searchsorted(pool, target)
                bank = text[pool].float().to(a.device)
            z = F.normalize(model.project_clip_txt(bank), dim=-1)
            aux = F.cross_entropy((q @ z.T)/a.tau, target.to(a.device))
        loss = main + a.alpha * aux / len(ids)**2
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{arm} epoch {epoch} step {k}: nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses += torch.stack([main.detach()*len(ids)**2, aux.detach(), loss.detach()])
    return dict(zip(("raw_ce", "aux_ce", "train_loss"), (losses/len(raw)).tolist()))


def fit(a, b, val, arm, gallery_data, mentions, smoke=False):
    from src import train_util as u
    u.set_seed(a.seed)
    words, features, digest = gallery_data
    text = b.t if arm == "caption" else features.to(a.device)
    if arm in ("rawft", "caption"):
        mentions = None
    dest = a.dest
    weight = dest / "weights" / f"{arm}.pth"
    result = dest / f"{arm}_training.json"
    last = dest / arm / "latest.pth"
    teacher = dest / "weights/teacher.pth"
    spec = dict(seed=a.seed, arm=arm, teacher=hcr.digest(teacher), gallery=digest,
                signature=hcr.signature(a), batch_size=a.batch_size, lr=a.lr, alpha=a.alpha, tau=a.tau)
    if not smoke and result.exists():
        run = read(result)
        require(run["spec"] == spec and hcr.digest(weight) == run["checksum"],
                f"Stale {arm} run. Use a different OUT_DIR.")
        print("Already complete:", arm)
        return
    model = hcr.make_model(a)
    model.load_state_dict(hcr.load(teacher))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    criterion = u.ContrastiveLoss(model, ltype="infonce").to(a.device)
    criterion.logit_scale.requires_grad_(False)
    loader = u.DataLoader(val, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    history, prev, frozen, elapsed = [], None, None, 0.
    if last.exists() and not smoke:
        ck = hcr.load(last)
        require(ck["spec"] == spec, "Resume settings differ. Use a fresh OUT_DIR.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history, prev, frozen, elapsed = ck["history"], ck["labels"], ck["stats"], ck["seconds"]
        del ck
        print(arm, "resume after", 100 + len(history))
    start = time.monotonic()
    for e in range(101+len(history), 103 if smoke else 151):
        if arm == "static" and prev is not None:
            y, stats = prev, frozen
        else:
            y, stats = mine(a, b, model, text, arm)
        extra, counts = describe(y, prev, len(text), mentions)
        row = dict(epoch=e, **stats, **extra, supervised_heads=stats["raw_heads"]+extra["accepted_heads"])
        row.update(train_epoch(a, b, model, criterion, opt, text, y, e, arm))
        model.eval()
        row["val_loss"] = u.validate(model, loader, criterion)
        require(math.isfinite(row["val_loss"]), "Nonfinite validation loss")
        history.append(row)
        print(arm, e, row, flush=True)
        prev, frozen = y, stats
        if smoke:
            continue
        if e in EVAL and e < 150:
            hcr.save(model.state_dict(), dest / "weights" / f"{arm}_e{e}.pth")
        last.parent.mkdir(parents=True, exist_ok=True)
        if arm in ("static", "dynamic", "mutual"):
            table(last.parent / f"frequency_{e}.csv",
                  (dict(concept=w, count=n) for w,n in zip(words,counts.tolist())))
        if e in (101, 110, 150) and arm != "rawft":
            pos = (y >= 0).nonzero()[:240].tolist()
            table(last.parent / f"audit_{e}.csv",
                  (dict(image_id=int(b.image_ids[i]), head=h, target_id=int(y[i,h]),
                        target=(b.text if arm == "caption" else words)[int(y[i,h])]) for i,h in pos))
        hcr.save(dict(spec=spec, history=history, model=model.state_dict(), optimizer=opt.state_dict(),
                      labels=y, stats=stats, seconds=elapsed+time.monotonic()-start), last)
        table(last.parent / "epochs.csv", history)
    if smoke:
        return
    table(last.parent / "epochs.csv", history)
    hcr.save(model.state_dict(), weight)
    hcr.report(dict(seed=a.seed, arm=arm, epochs=50, init="teacher", samples_per_epoch=len(b),
                    optimizer_steps=50*math.ceil(len(b)/a.batch_size), seconds=elapsed+time.monotonic()-start,
                    spec=spec, checksum=hcr.digest(weight), history=history), result)


def train(a, arms, data, smoke):
    b, val = hcr.banks(a)
    b.t, val.t = b.t.float(), val.t.float()
    if env("ALLOW_SUBSET") != "1":
        require((len(b.v), len(b), len(val.v)) == (82783, 414113, 40504), "Wrong split sizes")
    if smoke:
        for bank in (b, val):
            ids = (bank.src < 32).nonzero().flatten()
            bank.v, bank.image_ids = bank.v[:32], bank.image_ids[:32]
            bank.src, bank.caption_ids, bank.t = bank.src[ids], bank.caption_ids[ids], bank.t[ids]
            bank.text = [bank.text[i] for i in ids.tolist()]
    mentions = raw_mentions(b, data[0]) if set(arms) - {"rawft", "caption"} else None
    for arm in arms:
        fit(a, b, val, arm, data, mentions, smoke)


def evaluate(a, out, arms, stage):
    epochs = [int(e) for e in env("EVAL_EPOCHS", "150").split()]
    refs = env("REFS", "").split()
    require(epochs and set(epochs) <= set(EVAL) and set(refs) <= {"teacher", "baseline"},
            "Use EVAL_EPOCHS='105 110 120 130 140 150' and/or REFS='teacher baseline'")
    names = refs + [arm if e == 150 else f"{arm}_e{e}" for arm in arms for e in epochs]
    for name in names:
        if not (a.dest / "weights" / f"{name}.pth").exists():
            raise FileNotFoundError(a.dest / "weights" / f"{name}.pth")
    if stage != "eval":
        for name in names:
            if (a.dest / f"{name}_head_eval.json").exists():
                continue
            a.arm = name
            try:
                with patch.object(hcr, "paths", lambda _: a.dest):
                    hcr.analyze(a)
            except ValueError as exc:
                if stage != "all" or "Val head cache absent" not in str(exc):
                    raise
                print("Skipped head analysis: val.pth lacks disentangled_self_attn. See guide.")
                break
    if stage != "analyze":
        v1(out, "eval", SEEDS=str(a.seed), EVAL_ARMS=" ".join(names))


def summary(out):
    hcr.run(V1 / "summarize.py", out)
    scores = {}
    with (out / "per_seed_results.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["seed"], r["arm"], r["pamr"])
            scores.setdefault(key, {})[r["benchmark"]] = float(r["miou"])
    table(out / "segmentation.csv", (dict(seed=s, arm=n, pamr=p, **{k:d.get(k) for k in BENCH},
          avg4=sum(d[k] for k in BENCH)/4 if all(k in d for k in BENCH) else None)
          for (s,n,p),d in scores.items()))
    rows = []
    for path in sorted(out.glob("seed*/*_head_eval.json")):
        r = read(path)
        usage = r.pop("head_usage")
        rows.append(dict(seed=path.parent.name[4:], arm=path.name[:-len("_head_eval.json")],
                         **r, **{f"head_{i}":v for i,v in enumerate(usage)}))
    table(out / "heads.csv", rows)
    table(out / "matching.csv", (dict(seed=p.parents[1].name[4:], arm=p.parent.name, **r)
          for p in sorted(out.glob("seed*/*/epochs.csv")) for r in csv.DictReader(p.read_text().splitlines())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="check",
                        choices="prepare baseline check smoke train analyze eval summary all".split())
    stage = parser.parse_args().stage
    out, old = paths()
    seeds = [int(s) for s in env("SEEDS", "123").split()]
    arms = env("ARMS", "rawft static dynamic mutual").split()
    require(seeds and min(seeds) >= 0 and arms and set(arms) <= set(ARMS), f"Use {ARMS}")
    if stage == "summary":
        return summary(out)
    if stage in ("prepare", "baseline"):
        # HCR-v1 writes its own work/ and baseline to the V6 output directory.
        return v1(out, stage, SEEDS=" ".join(map(str, seeds)))
    for seed in seeds:
        a = options(out, old, seed)
        if stage in ("check", "smoke", "train", "all"):
            src = verify(a)
            data = gallery(out, a.device)
            if stage == "check":
                continue
            import_refs(a, src)
            train(a, arms, data, stage == "smoke")
        if stage in ("all", "eval", "analyze"):
            evaluate(a, out, arms, stage)
    if stage not in ("check", "smoke"):
        summary(out)


if __name__ == "__main__":
    main()
