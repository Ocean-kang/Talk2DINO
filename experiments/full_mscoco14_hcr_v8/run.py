"""HCR-V8. V7 Lite residual training with fixed visual-neighborhood concept pairs."""

import argparse
import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import torch
from torch.nn import functional as F
from residual import attach, restore
import mining

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.chdir(ROOT)
v6_file = HERE.parent / "full_mscoco14_hcr_v6/run.py"
if not v6_file.exists():
    sys.exit("Missing experiments/full_mscoco14_hcr_v6/run.py. Install the repository HCR-V6 code.")
spec = importlib.util.spec_from_file_location("hcr_v6", v6_file)
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)
from src import train_util as u  # noqa: E402
from src.model import ProjectionLayer  # noqa: E402

hcr, require, table, env = v6.hcr, v6.require, v6.table, os.getenv
CONTROLS = ("raw", "raw_kd")
os.environ.setdefault("GALLERY", "data/hcr_v8/cocu_gallery.json")
os.environ.setdefault("OUT_DIR", "outputs/full_mscoco14_hcr_v8")


def options(out, old, seed):
    a = v6.options(out, old, seed)
    a.lr = float(env("LR", "1e-4"))
    a.alpha = float(env("ALPHA", "0.1"))
    a.kd = float(env("KD", "0.5"))
    a.temp = float(env("KD_TEMP", "0.07"))
    a.max_heads = int(env("MAX_HEADS", "3"))
    a.quantile = float(env("HEAD_MARGIN_Q", "0.5"))
    a.cap = int(env("CONCEPT_CAP", "2000"))
    require(
        0 < a.alpha < 1
        and 0 <= a.quantile <= 1
        and 1 <= a.max_heads <= 12
        and 0 <= a.kd < math.inf
        and 0 < a.temp < math.inf
        and a.cap > 0,
        "Invalid V8 settings",
    )
    a.qc = float(env("CONCEPT_MARGIN_Q", "0.5"))
    a.support = int(env("MIN_SUPPORT", "2"))
    a.lam = float(env("LOCAL_WEIGHT", "0.1"))
    for name in ("MUTUAL", "MARGINS", "EQUAL_PAIRS"):
        require(env(name, "1") in ("0", "1"), "Expected 0 or 1 for " + name)
    a.mutual = env("MUTUAL", "1") == "1"
    a.margins = env("MARGINS", "1") == "1"
    a.budget = None
    require(0 <= a.qc <= 1 and a.support >= 1 and 0 < a.lam < math.inf, "Invalid mining/loss setting")
    return a


def mentions(b, words):
    """Longest contiguous dictionary span per position, including simple plurals."""
    tokens = re.compile(r"[a-z0-9]+").findall
    vocab = {tuple(tokens(w.lower())): j for j, w in enumerate(words) if tokens(w.lower())}
    irregular = dict(
        man="men",
        woman="women",
        person="people",
        child="children",
        mouse="mice",
        foot="feet",
        tooth="teeth",
        knife="knives",
        leaf="leaves",
    )
    for key, j in list(vocab.items()):
        w = key[-1]
        plural = irregular.get(w)
        if not plural:
            if w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
                plural = w[:-1] + "ies"
            else:
                plural = w + ("es" if w.endswith(("s", "x", "z", "sh", "ch")) else "s")
        vocab[(*key[:-1], plural)] = j
    # Canonicalize a few unambiguous aliases for multi-positive training.
    for alias, name in [
        ("bike", "bicycle"),
        ("bikes", "bicycle"),
        ("automobile", "car"),
        ("sofa", "couch"),
        ("airplane", "aeroplane"),
        ("tv", "television"),
    ]:
        if (name,) in vocab:
            vocab[(alias,)] = vocab[(name,)]
    sizes = sorted(set(map(len, vocab)), reverse=True)
    groups = [set() for _ in range(len(b.v))]
    for i, caption in zip(b.src.tolist(), b.text):
        t = tokens(caption.lower())
        p = 0
        while p < len(t):
            for n in sizes:
                if p + n <= len(t) and tuple(t[p : p + n]) in vocab:
                    groups[i].add(vocab[tuple(t[p : p + n])])
                    p += n
                    break
            else:
                p += 1
    return groups


def teacher(a):
    model = hcr.make_model(a)
    model.load_state_dict(hcr.load(a.dest / "weights/teacher.pth"))
    return model.eval().requires_grad_(False)


def sample_pairs(a, d, epoch, arm):
    if arm in CONTROLS:
        return torch.empty(0, 3, dtype=torch.long)
    g = torch.Generator().manual_seed(a.seed * 1000 + epoch + 1000000)
    pairs = d["pairs"]
    rows = pairs[torch.randperm(len(pairs), generator=g)]
    # Keep the first cap occurrences of each concept after random permutation.
    order = rows[:, 2].argsort(stable=True)
    _, counts = rows[order, 2].unique_consecutive(return_counts=True)
    rank = torch.arange(len(rows)) - (counts.cumsum(0) - counts).repeat_interleave(counts)
    rows = rows[order[rank < a.cap].sort().values]
    return rows[: a.budget]


def local_loss(model, b, text, rows, a):
    # Same canonical concept = positive, never an in-batch false negative.
    i, h, j = rows.T
    q = F.normalize(b.v[i, h].to(a.device), dim=-1)
    z = F.normalize(model.project_clip_txt(text[j.to(a.device)]), dim=-1)
    logits = q @ z.T / a.tau
    pos = (j[:, None] == j[None, :]).to(a.device)
    return (logits.logsumexp(1) - logits.masked_fill(~pos, -torch.inf).logsumexp(1)).mean()


def train_epoch(a, arm, b, model, criterion, opt, text, d, e):
    g = torch.Generator().manual_seed(a.seed * 1000 + e)
    batches = torch.randperm(len(b), generator=g).split(a.batch_size)
    rows = sample_pairs(a, d, e, arm)
    lam = a.lam if len(rows) else 0.0
    kd = 0.0 if arm == "raw" else a.kd
    acc = torch.zeros(5, device=a.device)
    diagnostics = []
    model.adapter.train()
    # Merge singleton auxiliary chunks so a local contrastive batch has negatives.
    steps = min(len(batches), len(rows) // 2)
    require(not len(rows) or steps > 0, "Need at least two extra pairs for local learning")
    chunks = iter(torch.tensor_split(rows, steps)) if steps else iter(())
    for k, ids in enumerate(batches):
        x, t = b.v[b.src[ids]].to(a.device), b.t[ids].float().to(a.device)
        raw = criterion(x, t) * len(ids) ** 2
        keep, local = raw.new_zeros(()), raw.new_zeros(())
        if kd:
            v = F.normalize(x, dim=-1)

            def logits(z):
                return (v * F.normalize(z, dim=-1)[:, None]).sum(-1) / a.temp

            target = logits(model.base_project(t)).softmax(-1)
            keep = F.kl_div(
                logits(model.project_clip_txt(t)).log_softmax(-1), target, reduction="batchmean"
            )
        if (k + 1) * steps // len(batches) > k * steps // len(batches):
            local = local_loss(model, b, text, next(chunks), a)
        # Sample auxiliary interference without changing optimizer gradients.
        if local.requires_grad and (not diagnostics or k % 200 == 0):

            def gradient(term):
                tensors = torch.autograd.grad(term, tuple(model.adapter.parameters()), retain_graph=True)
                return torch.cat([t.flatten() for t in tensors])

            g0, g1 = gradient(raw), gradient(lam * local)
            g2 = gradient(kd * keep).norm() if kd else raw.new_zeros(())
            diagnostics.append(
                torch.stack((g0.norm(), g1.norm(), g2, F.cosine_similarity(g0, g1, dim=0)))
            )
        loss = raw + kd * keep + lam * local
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.adapter.parameters(), math.inf, error_if_nonfinite=True
        )
        opt.step()
        acc += torch.stack([raw, keep, local, loss, grad]).detach()
    require(torch.isfinite(acc).all(), "Nonfinite training loss")
    diag = torch.stack(diagnostics).mean(0).tolist() if diagnostics else [None] * 4
    return dict(
        raw_grad=diag[0],
        weighted_local_grad=diag[1],
        weighted_kd_grad=diag[2],
        raw_local_grad_cos=diag[3],
        epoch=e,
        local_weight=lam,
        kd_weight=kd,
        sampled_pairs=len(rows),
        local_steps=steps,
        **dict(
            zip(("raw_ce", "head_kl", "local_ce", "loss", "grad_norm"), (acc / len(batches)).tolist())
        ),
    )


def fit(a, b, val, text, d, arm, smoke):
    u.set_seed(a.seed)
    dest = a.dest / arm
    last = dest / "latest.pth"
    result = a.dest / f"{arm}_training.json"
    weight = a.dest / "weights" / f"{arm}.pth"
    src = a.dest / "weights/teacher.pth"
    cfg = dict(
        arm=arm,
        seed=a.seed,
        teacher=hcr.digest(src),
        signature=hcr.signature(a),
        code=hcr.digest(__file__),
        adapter=hcr.digest(HERE / "residual.py"),
        mining=d["key"] if d else None,
        local_weight=a.lam if d else 0.0,
        pair_budget=a.budget if d else None,
        **{k: getattr(a, k) for k in ("batch_size", "lr", "alpha", "kd", "temp", "tau", "cap")},
    )
    if result.exists() and not smoke:
        r = v6.read(result)
        require(
            r["spec"] == cfg and hcr.digest(weight) == r["checksum"],
            "Completed run differs. Set new OUT_DIR.",
        )
        print("Already complete:", arm)
        return
    model = attach(teacher(a), a.alpha)
    criterion = u.ContrastiveLoss(model, ltype="infonce").to(a.device)
    criterion.logit_scale.requires_grad_(False)
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=a.lr, weight_decay=0.01)
    loader = u.DataLoader(val, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    history, elapsed = [], 0.0
    if last.exists() and not smoke:
        ck = hcr.load(last)
        require(ck["spec"] == cfg, "Resume mismatch. Use original settings or a different OUT_DIR.")
        model.adapter.load_state_dict(ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        history, elapsed = ck["history"], ck["elapsed"]
        print("Resume", arm, 100 + len(history))
    start = time.monotonic()
    base = hcr.load(src)

    def snapshot(p):
        hcr.save(dict(base=base, v7_adapter=model.adapter.state_dict(), width=64, alpha=a.alpha), p)

    for e in range(101 + len(history), 103 if smoke else 151):
        row = train_epoch(a, arm, b, model, criterion, opt, text, d, e)
        model.eval()
        row["val_loss"] = u.validate(model, loader, criterion)
        require(math.isfinite(row["val_loss"]), "Nonfinite validation loss")
        history.append(row)
        print(arm, row, flush=True)
        if smoke:
            continue
        if e in v6.EVAL and e < 150:
            snapshot(weight.with_name(f"{arm}_e{e}.pth"))
        hcr.save(
            dict(
                spec=cfg,
                history=history,
                elapsed=elapsed + time.monotonic() - start,
                optimizer=opt.state_dict(),
                adapter=model.adapter.state_dict(),
            ),
            last,
        )
        table(dest / "epochs.csv", history)
    if smoke:
        return
    snapshot(weight)
    table(dest / "epochs.csv", history)
    hcr.report(
        dict(
            spec=cfg,
            checksum=hcr.digest(weight),
            seed=a.seed,
            arm=arm,
            epochs=50,
            init="frozen_W100",
            samples_per_epoch=len(b),
            optimizer_steps=50 * math.ceil(len(b) / a.batch_size),
            seconds=elapsed + time.monotonic() - start,
        ),
        result,
    )


def stage2(a, arms, data, stage):
    smoke = stage == "smoke"
    if stage == "mine":
        b = hcr.Bank(a.out / "work/train.pth", "disentangled_self_attn")
        val = None
    else:
        b, val = hcr.banks(a)
    if smoke:
        for bank in (b, val):
            n = min(len(bank.v), 256 if bank is b else 64)
            ids = (bank.src < n).nonzero().flatten()
            bank.v, bank.image_ids = bank.v[:n], bank.image_ids[:n]
            bank.t, bank.src, bank.caption_ids = bank.t[ids], bank.src[ids], bank.caption_ids[ids]
            bank.text = [bank.text[i] for i in ids.tolist()]
    local = [arm for arm in arms if arm not in CONTROLS]
    matches = {}
    text = None
    if local:
        words, features, digest = data
        text = features.to(a.device)
        max_k = max((k for mode, k in map(mining.parse, local) if mode != "random"), default=0)
        cls = (
            mining.cls_file(a.dest.parent, hcr, subset=b.image_ids if smoke else None) if max_k else None
        )
        sha = hcr.digest(cls) if cls else None
        nn = presence = None
        for arm in local:
            mode, k = mining.parse(arm)
            require(k < len(b.v), f"{arm} needs at least {k + 1} train images")
            key = dict(
                arm=arm,
                seed=a.seed,
                teacher=hcr.digest(a.dest / "weights/teacher.pth"),
                signature=hcr.signature(a),
                gallery=digest,
                code=hcr.digest(__file__),
                mining_code=hcr.digest(mining.__file__),
                cls=sha if k and mode != "random" else None,
                max_heads=a.max_heads,
                qh=a.quantile,
                qc=a.qc,
                support=a.support if k else 0,
                mutual=a.mutual,
                margins=a.margins,
            )
            p = a.dest / arm / "matches.pth"
            if not smoke and p.exists():
                d = hcr.load(p)
                require(
                    d["key"] == key and torch.equal(d["image_ids"], b.image_ids),
                    f"Mining settings changed for {arm}. Use a new OUT_DIR.",
                )
                print("Reuse", p)
            else:
                if presence is None:
                    model = teacher(a)
                    raw, _, _ = hcr.raw_matches(b, hcr.project(model, b.t, a.device), a.device)
                    used = torch.zeros(len(b.v), 12, dtype=torch.bool)
                    used[raw[:, 0], raw[:, 1]] = True
                    groups = mentions(b, words)
                    presence = torch.zeros(len(b.v), len(words))
                    for i, g in enumerate(groups):
                        if g:
                            presence[i, list(g)] = 1.0
                    presence = presence.to(a.device)
                    z = hcr.project(model, features, a.device).to(a.device)
                    del groups, model
                if k and mode != "random" and nn is None:
                    nn = mining.visual_neighbors(a, b.image_ids, max_k, cls, sha, hcr, smoke)
                d = mining.mine(a, b, arm, words, z, presence, used, nn, key, hcr, table, smoke)
            matches[arm] = d
        del presence, nn
        if env("EQUAL_PAIRS", "0") == "1":
            require(len(local) > 1, "EQUAL_PAIRS requires multiple mining arms in one command")
            a.budget = min(
                int(torch.bincount(d["pairs"][:, 2]).clamp_max(a.cap).sum()) for d in matches.values()
            )
            print("Equal post-cap pairs per epoch:", a.budget)
    if stage != "mine":
        for arm in arms:
            fit(a, b, val, text, matches.get(arm), arm, smoke)


def targets(a, arms):
    refs = env("REFS", "").split()
    epochs = [int(x) for x in env("EVAL_EPOCHS", "150").split()]
    require(
        epochs and set(epochs) <= set(v6.EVAL) and set(refs) <= {"teacher", "baseline"},
        "Invalid EVAL_EPOCHS or REFS",
    )
    for ref in refs:
        yield ref, a.dest / "weights" / f"{ref}.pth", None
    for arm in arms:
        for e in epochs:
            stem = arm if e == 150 else f"{arm}_e{e}"
            p = a.dest / "weights" / f"{stem}.pth"
            state = hcr.load(p)
            require("v7_adapter" in state, f"Not a residual weight: {p}")
            for s in env("EVAL_ALPHAS", str(state["alpha"])).split():
                alpha = float(s)
                require(0 <= alpha < 1, "Bad EVAL_ALPHAS")
                suffix = "" if alpha == state["alpha"] else "_a" + str(alpha).replace(".", "p")
                yield stem + suffix, p, alpha


def retrieval(b, z, device):
    """Fixed diagnostic pool, max cosine over 12 heads per text/image pair."""
    n = min(1000, len(b.v))
    order = b.image_ids.argsort()
    ids = (order.argsort()[b.src] < n).nonzero().flatten()
    t = z[ids].to(device)
    sims = torch.cat(
        [(F.normalize(b.v[i].to(device), dim=-1) @ t.T).amax(1).cpu() for i in order[:n].split(64)]
    )
    hits = order[:n, None] == b.src[ids][None, :]
    result = dict(retrieval_images=n, retrieval_captions=len(ids))
    for name, mat, labels in [("i2t", sims, hits), ("t2i", sims.T, hits.T)]:
        for k in (1, 5):
            idx = mat.topk(min(k, mat.size(1)), dim=1).indices
            result[f"{name}_r{k}"] = float(labels.gather(1, idx).any(1).float().mean())
    return result


@torch.no_grad()
def analyze(a, jobs, optional):
    p = Path(env("VAL_HEAD_CACHE", str(a.out / "work/val.pth")))
    try:
        b = hcr.Bank(p, "disentangled_self_attn")
    except KeyError as exc:
        if optional and exc.args[0] == "disentangled_self_attn":
            print(
                "WARNING: no validation heads. Skipping heads.csv. Set VAL_HEAD_CACHE and run analyze."
            )
            return
        raise
    require(b.v.shape[1:] == (12, 768), "Expected 12 validation heads")
    if env("ALLOW_SUBSET") != "1":
        require((len(b.v), len(b)) == (40504, 202654), "Expected full validation split")
    z0 = hcr.project(teacher(a), b.t, a.device)
    original, _, margin = hcr.raw_matches(b, z0, a.device)
    high = margin >= margin.median()
    for name, path, alpha in jobs:
        m = hcr.make_model(a)
        restore(m, hcr.load(path), ProjectionLayer.load_state_dict, alpha)
        m.eval()
        z = hcr.project(m, b.t, a.device)
        r, s, gap = hcr.raw_matches(b, z, a.device)
        used = torch.zeros(len(b.v), 12, dtype=torch.bool)
        used[r[:, 0], r[:, 1]] = True
        same = (r[:, 1] == original[:, 1]).float()
        usage = torch.bincount(r[:, 1], minlength=12)
        prob = usage.float() / len(r)
        kl = cosine = 0.0
        for ids in torch.arange(len(b)).split(1024):
            v = F.normalize(b.v[b.src[ids]].to(a.device), dim=-1)

            def scores(x):
                return (v * x[ids].to(a.device)[:, None]).sum(-1) / a.temp

            kl += F.kl_div(scores(z).log_softmax(-1), scores(z0).softmax(-1), reduction="sum").item()
            cosine += (z0[ids] * z[ids]).sum().item()
        stats = dict(
            unique_heads_mean=used.sum().item() / len(used),
            head_usage=usage.tolist(),
            head_entropy=float(-(prob * prob.clamp_min(1e-12).log()).sum()),
            rha=float(same.mean()),
            rha_high=float(same[high].mean()),
            high_threshold=float(margin.median()),
            head_kl=max(kl / len(b), 0.0),
            kd_temp=a.temp,
            text_cosine=cosine / len(b),
            score_mean=float(s.mean()),
            margin_mean=float(gap.mean()),
        )
        stats.update(retrieval(b, z, a.device))
        print(name, stats)
        hcr.report(stats, a.dest / f"{name}_head_eval.json")


def evaluate(a, jobs):
    pamr = env("PAMR", "0")
    require(pamr in ("0", "1"), "PAMR must be 0 or 1")
    dirs = dict(zip(v6.BENCH, ("voc", "context", "stuff", "ade")))
    for name, path, alpha in jobs:
        require(path.is_file(), f"Missing {path}")
        for bench in env("BENCHMARKS", " ".join(v6.BENCH)).split():
            folder = dirs[bench]
            cfg = ROOT / "src/open_vocabulary_segmentation/configs" / folder
            m = cfg / f"dinotext_{folder}_vitb_mlp_infonce.yml"
            e = cfg / ("eval_" + folder + ("_pamr" if pamr == "1" else "") + ".yml")
            dest = a.dest / "segmentation" / name / f"pamr{pamr}" / bench
            dest.mkdir(parents=True, exist_ok=True)
            result = dest / "result.json"
            marker = dest / "evaluated.json"
            key = dict(
                weight=hcr.digest(path), alpha=alpha, model_cfg=hcr.digest(m), eval_cfg=hcr.digest(e)
            )
            if result.exists() and marker.exists() and v6.read(marker) == key:
                continue
            tmp = dest / "pending.json"
            tmp.unlink(missing_ok=True)
            settings = dict(
                os.environ,
                HCR_WEIGHT=str(path),
                HCR_RESULT=str(tmp),
                V7_EVAL_ALPHA=str(alpha or 0.0),
                V7_EXPECT_ADAPTER=str(int(alpha is not None)),
            )
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node=1",
                "--master_port=" + env("MASTER_PORT", "29517"),
                str(HERE / "residual.py"),
                "--eval",
                "--eval_cfg",
                str(m),
                "--eval_base_cfg",
                str(e),
                "--output",
                str(dest),
                "--opts",
                "model.proj_name=hcr_external",
            ]
            print("OVSS", name, bench, pamr, flush=True)
            subprocess.run(cmd, env=settings, check=True)
            require(math.isfinite(float(v6.read(tmp)["miou"])), "Invalid mIoU")
            tmp.replace(result)
            hcr.report(key, marker)


def summary(out):
    v6.summary(out)
    table(
        out / "mining.csv",
        (
            dict(seed=p.parents[1].name[4:], **v6.read(p))
            for p in sorted(out.glob("seed*/*/mining.json"))
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="check",
        choices="prepare baseline cls check smoke mine train analyze eval summary all".split(),
    )
    stage = parser.parse_args().stage
    out, old = v6.paths()
    if stage == "summary":
        return summary(out)
    if stage == "cls":
        print(mining.cls_file(out, hcr))
        return
    seeds = list(map(int, env("SEEDS", "123").split()))
    arms = env("ARMS", "visual_k50").split()
    require(seeds and min(seeds) >= 0 and arms and len(arms) == len(set(arms)), "Invalid SEEDS or ARMS")
    local = [mining.parse(arm) for arm in arms if arm not in CONTROLS]
    if stage == "mine":
        require(local, "Select a mining arm, e.g. visual_k50")
    if stage in ("prepare", "baseline"):
        if stage == "baseline" and not (out / "work/train.pth").exists():
            raise FileNotFoundError(
                "Fresh baseline needs prepare in the same OUT_DIR. For existing W100, run check."
            )
        return v6.v1(out, stage, SEEDS=" ".join(map(str, seeds)))
    if stage in ("all", "eval"):
        require(env("PAMR", "0") in ("0", "1"), "PAMR must be 0 or 1")
        benches = env("BENCHMARKS", " ".join(v6.BENCH)).split()
        require(
            benches and set(benches) <= set(v6.BENCH),
            "Unknown BENCHMARKS: use voc20 context59 coco_stuff ade20k",
        )
    for seed in seeds:
        a = options(out, old, seed)
        if stage in ("check", "mine", "train", "smoke", "all"):
            src = v6.verify(a)
            if stage in ("all", "check") and "baseline" in env("REFS", "").split():
                require(
                    (src / "weights/baseline.pth").is_file(),
                    "Missing Raw-150. Use REFS=teacher or supply baseline.pth.",
                )
            for mode, k in local:
                require(not k or a.support <= k, f"MIN_SUPPORT exceeds K={k}")
            if stage == "check" and any(k and m != "random" for m, k in local):
                path = mining.cls_file(out, hcr, create=False)
                if path:
                    print("CLS source:", path, "(ID alignment checked during mining)")
            data = v6.gallery(out, a.device) if local else None
            if stage == "check":
                print("Ready", arms)
                continue
            v6.import_refs(a, src)
            stage2(a, arms, data, stage)
            if stage == "all":
                summary(out)
        if stage in ("all", "analyze", "eval"):
            jobs = list(targets(a, arms))
            if stage != "eval":
                analyze(a, jobs, stage == "all")
            if stage != "analyze":
                torch.cuda.empty_cache()
                evaluate(a, jobs)
    if stage not in ("check", "smoke"):
        summary(out)


if __name__ == "__main__":
    main()
