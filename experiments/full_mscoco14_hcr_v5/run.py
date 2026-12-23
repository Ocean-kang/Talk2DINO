"""HCR-v5. The v1 cache is read-only. Use the v1 miner and Talk2DINO's training loop."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "experiments/full_mscoco14_hcr"
if not (V1 / "hcr.py").is_file():
    raise SystemExit("Missing experiments/full_mscoco14_hcr/hcr.py. Install HCR-v1 first.")
sys.path.insert(0, str(V1))
import hcr

env = os.environ.get
RATES = {"ft": 1e-4, "lowlr": 1e-5, "rawstep": 1e-4}
EPOCHS = (105, 110, 120, 130, 140, 150)
BENCH = ("voc20", "context59", "coco_stuff", "ade20k")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def locations():
    root = (ROOT / "outputs").resolve()
    out = Path(env("OUT_DIR", "outputs/full_mscoco14_hcr_v5")).resolve()
    old = Path(env("HCR_DIR", "outputs/full_mscoco14_hcr")).resolve()
    require(root in out.parents and root in old.parents and out != old
            and old not in out.parents and out not in old.parents,
            "OUT_DIR and HCR_DIR must be separate directories inside repository outputs/")
    return out, old


def options(out, old, seed):
    # The v1 functions read <a.out>/work. Redirect their per-seed writes in main().
    cache = out if (out / "work/train.pth").exists() else old
    return SimpleNamespace(out=cache, seed=seed, dest=out / f"seed{seed}", old=old / f"seed{seed}",
                           device=env("DEVICE", "cuda:0"), workers=int(env("WORKERS", "8")),
                           teacher_epochs=100, baseline_epochs=150, student_epochs=50,
                           batch_size=int(env("BATCH_SIZE", "128")), overwrite=False,
                           query_batch=int(env("QUERY_BATCH", "256")),
                           gallery_batch=int(env("GALLERY_BATCH", "32768")), search="torch")


def cache_check(a):
    cache = a.out / "work"
    for name in ("train.pth", "train_source.json", "val.pth"):
        if not (cache / name).is_file():
            raise FileNotFoundError(f"{cache/name} missing. Set HCR_DIR or run prepare.")
    meta = read(cache / "train_source.json")
    if env("ALLOW_SUBSET") != "1":
        require((meta["images"], meta["captions"]) == (82783, 414113), "Expected full train2014")
    require(a.batch_size > 0 and a.workers >= 0 and min(a.query_batch, a.gallery_batch) > 0,
            "Invalid batch size or workers")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check CUDA_VISIBLE_DEVICES or DEVICE.")
    print(f"Cache {cache} | target {a.dest} | train images {meta['images']} | captions {meta['captions']}")


def teacher(a):
    weight = a.dest / "weights/teacher.pth"
    src = a.dest if weight.is_file() else a.old
    meta = src / "baseline_training.json"
    if not meta.is_file() or not (src / "weights/teacher.pth").is_file():
        raise FileNotFoundError("Missing W100 or baseline_training.json. Set HCR_DIR or run baseline.")
    info = read(meta)
    require(info["seed"] == a.seed and info["teacher_epoch"] == 100
            and info["train_signature"] == hcr.signature(a),
            "W100 seed, epoch or train cache mismatch. Check HCR_DIR and cache provenance.")
    require(info["config"]["model"] == hcr.config(a)["model"], "Teacher projector config differs")
    model = hcr.make_model(a)
    model.load_state_dict(hcr.load(src / "weights/teacher.pth"))
    if src != a.dest:
        weight.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(meta, a.dest / meta.name)
        shutil.copy2(src / "weights/teacher.pth", weight)
        if (src / "weights/baseline.pth").is_file():
            shutil.copy2(src / "weights/baseline.pth", weight.with_name("baseline.pth"))
    print("W100 verified:", weight)
    return hcr.digest(weight)


def check_pairs(p, sha, a):
    require(p["teacher_sha256"] == sha and p["train_signature"] == hcr.signature(a),
            "Pairs differ from W100 or cache. Use a fresh OUT_DIR and run mine.")
    raw, pseudo = p["raw"], p["pseudo"]
    n, m = len(p["image_ids"]), len(p["caption_ids"])
    for rows in (raw, pseudo):
        require(rows.ndim == 2 and rows.size(1) == 3 and rows.dtype == torch.long
                and (rows >= 0).all() and (rows < torch.tensor([n, 12, m])).all(),
                "Bad image/head/caption triple")
    require(torch.equal(raw[:, 2], torch.arange(m)) and
            torch.equal(raw[:, 0], p["caption_source_rows"]), "Raw caption mapping mismatch")
    used = torch.zeros(n, 12, dtype=torch.bool)
    used[raw[:, 0], raw[:, 1]] = True
    require(torch.equal(pseudo[:, :2], (~used).nonzero()),
            "Expected exactly one pseudo pair per unused head in HCR-v1 order")
    print(f"Raw {m} | pseudo {len(pseudo)} | raw heads/image {used.sum(1).float().mean():.3f}")


def pairs(a, sha, stage):
    path = a.dest / "pairs.pth"
    source = path if path.exists() or stage == "mine" else a.old / path.name
    if not source.exists():
        if stage == "check":
            print("W100 ready. No pairs.pth found. Training will call the original v1 miner once.")
            return
        hcr.mine(a)
        source = path
    p = hcr.load(source)
    check_pairs(p, sha, a)
    if source != path:
        print("Reusing fixed pairs from", source)
        for name in ("mining_summary.json", "retrieval_audit.csv", "pairs.pth"):
            if (source.parent / name).is_file():
                shutil.copy2(source.parent / name, a.dest / name)
    return p


def finetune(a, p, sha, arms):
    from src import train_util as u

    pair_hash = hcr.digest(a.dest / "pairs.pth")
    pending = []
    for arm in arms:
        result = a.dest / f"{arm}_training.json"
        weight = a.dest / f"weights/{arm}.pth"
        spec = dict(arm=arm, seed=a.seed, teacher_sha256=sha, pairs_sha256=pair_hash,
                    batch_size=a.batch_size, lr=RATES[arm], epochs=50)
        if result.exists() or weight.exists():
            require(result.exists() and weight.exists(), f"Incomplete {arm}. Choose a new OUT_DIR.")
            log = read(result)
            require(all(log[k] == v for k, v in spec.items()) and hcr.digest(weight) == log["weight_sha256"],
                    f"Stale {arm} run. Choose another OUT_DIR.")
            print("Already complete:", arm)
        else:
            pending.append(spec)
    if not pending:
        return
    b, val = hcr.banks(a)
    require(torch.equal(p["image_ids"], b.image_ids) and torch.equal(p["caption_ids"], b.caption_ids)
            and torch.equal(p["caption_source_rows"], b.src), "Pair indices differ from cache")
    if env("ALLOW_SUBSET") != "1":
        require((len(b.v), len(b), len(val.v)) == (82783, 414113, 40504), "Wrong split sizes")
    rows = torch.cat([p["raw"], p["pseudo"]])
    for spec in pending:
        arm = spec["arm"]
        dataset = hcr.Pairs(b, rows)
        if arm == "rawstep":
            # Repeat raw annotations to match both update count and final batch size.
            g = torch.Generator().manual_seed(a.seed)
            ids = torch.cat([torch.randperm(len(b), generator=g)
                             for _ in range(math.ceil(len(rows) / len(b)))])
            dataset = torch.utils.data.Subset(b, ids[:len(rows)].tolist())
        cfg = hcr.config(a)
        cfg["train"].update(num_epochs=50, batch_size=a.batch_size, lr=spec["lr"], save_best_model=False)
        u.set_seed(a.seed)
        model = hcr.make_model(a)
        weights = a.dest / "weights"
        model.load_state_dict(hcr.load(weights / "teacher.pth"))
        print(f"{arm}: W100, new Adam, lr={spec['lr']}, samples={len(dataset)}")
        train_one, loader = u.train, u.DataLoader

        def epoch(*args, **kwargs):
            loss = train_one(*args, **kwargs)
            e = 101 + kwargs["n_epochs"]
            require(math.isfinite(loss), f"Nonfinite training loss at epoch {e}")
            if e in EPOCHS and e < 150:
                hcr.save(model.state_dict(), weights / f"{arm}_e{e}.pth")
            print(f"{arm} epoch {e}/150 | loss {loss:.8g}", flush=True)
            return loss

        def batches(*args, **kwargs):
            kwargs["num_workers"] = a.workers
            return loader(*args, **kwargs)

        start = time.monotonic()
        with patch.object(u, "train", epoch), patch.object(u, "DataLoader", batches):
            model, tr, va = u.do_train(model, dataset, val, cfg["train"], seed=a.seed,
                                       optimizer_name="Adam", scheduler_name="linear", warmup=0)
        require(torch.isfinite(tr).all() and torch.isfinite(va).all(), "Nonfinite loss")
        weight = weights / f"{arm}.pth"
        hcr.save(model.state_dict(), weight)
        hcr.report(dict(**spec, config=cfg, samples_per_epoch=len(dataset), init="teacher",
                        teacher_epoch=100, optimizer_steps=50 * math.ceil(len(dataset) / a.batch_size),
                        train_loss=tr.tolist(), val_loss=va.tolist(), seconds=time.monotonic() - start,
                        train_signature=hcr.signature(a), weight_sha256=hcr.digest(weight)),
                   a.dest / f"{arm}_training.json")

def targets(arms):
    epochs = [int(i) for i in env("EVAL_EPOCHS", "150").split()]
    require(epochs and set(epochs) <= set(EPOCHS), f"EVAL_EPOCHS must be selected from {EPOCHS}")
    names = [arm if e == 150 else f"{arm}_e{e}" for arm in arms for e in epochs]
    refs = env("REFS", "").split()
    require(set(refs) <= {"teacher", "baseline", "hcr"}, "Invalid REFS")
    return refs + names


def analyze(a, names, optional):
    for name in names:
        path = a.dest / f"{name}_head_eval.json"
        if path.exists():
            continue
        try:
            hcr.analyze(SimpleNamespace(out=a.out, device=a.device, arm=name, seed=a.seed))
        except ValueError as err:
            if not optional or "Val head cache absent" not in str(err):
                raise
            print("Skipped natural head evaluation: val.pth lacks disentangled_self_attn.", flush=True)
            return
        print(name, read(path))


def v1_run(out, stage, **params):
    settings = dict(os.environ, OUT_DIR=str(out), OVERWRITE="0", SKIP_EXISTING="1",
                    PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1")
    settings.update(params)
    subprocess.run(["bash", str(V1 / "run.sh"), stage], cwd=ROOT, env=settings, check=True)


def summary(out):
    subprocess.run([sys.executable, str(V1 / "summarize.py"), str(out)], check=True)
    scores = {}
    with (out / "per_seed_results.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["seed"], r["arm"], r["pamr"])
            scores.setdefault(key, {})[r["benchmark"]] = float(r["miou"])
    with (out / "segmentation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "arm", "pamr", *BENCH, "avg4"])
        for key, values in sorted(scores.items()):
            avg = sum(values[b] for b in BENCH) / 4 if all(b in values for b in BENCH) else ""
            w.writerow([*key, *(values.get(b, "") for b in BENCH), avg])
    with (out / "heads.csv").open("w", newline="") as f:
        w = csv.writer(f)
        cols = ["unique_heads_mean", "coverage", "head_entropy", "score_mean", "margin_mean"]
        w.writerow(["seed", "arm", *cols, *(f"head_{i}" for i in range(12))])
        for path in sorted(out.glob("seed*/*_head_eval.json")):
            r = read(path)
            w.writerow([path.parent.name[4:], path.name[:-len("_head_eval.json")],
                        *(r[k] for k in cols), *r["head_usage"]])
    print("Results:", out)


def run_seed(a, stage, arms, out):
    if stage in ("eval", "analyze"):
        names = targets(arms)
        for name in names:
            path = a.dest / f"weights/{name}.pth"
            if not path.is_file():
                raise FileNotFoundError(path)
        if stage == "eval":
            v1_run(out, "eval", SEEDS=str(a.seed), EVAL_ARMS=" ".join(names))
        else:
            analyze(a, names, False)
        return
    cache_check(a)
    if stage == "baseline":
        require(not (a.dest / "weights/teacher.pth").exists() and not (a.dest / "pairs.pth").exists(),
                "Existing W100 or pairs. Use a new OUT_DIR for a fresh baseline.")
        a.arm = "baseline"
        hcr.train(a)
        return
    sha = teacher(a)
    p = pairs(a, sha, stage)
    if stage in ("check", "mine"):
        return
    if stage == "student":
        a.arm = "hcr"
        hcr.train(a)
        return
    finetune(a, p, sha, arms)
    if stage == "all":
        names = targets(arms)
        analyze(a, names, True)
        v1_run(out, "eval", SEEDS=str(a.seed), EVAL_ARMS=" ".join(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="check",
                        choices="prepare baseline mine check student train analyze eval summary all".split())
    stage = parser.parse_args().stage
    out, old = locations()
    out.mkdir(parents=True, exist_ok=True)
    if stage == "prepare":
        # Only write to our own cache. Keep validation heads when extracting from images.
        v1_run(out, stage)
        return
    if stage == "summary":
        summary(out)
        return
    arms = env("ARMS", "ft lowlr").split()
    seeds = [int(s) for s in env("SEEDS", "123").split()]
    require(arms and set(arms) <= RATES.keys() and len(set(arms)) == len(arms), "Use ft, lowlr, rawstep")
    require(seeds and min(seeds) >= 0, "Invalid SEEDS")
    for seed in seeds:
        a = options(out, old, seed)
        # Only the input cache lives under a.out. All per-seed writes go into v5.
        with patch.object(hcr, "paths", lambda _: a.dest):
            run_seed(a, stage, arms, out)
    if stage in ("train", "all", "eval", "analyze", "student", "baseline"):
        summary(out)


if __name__ == "__main__":
    main()
