"""Full COCO14 HCR-v2. Run through run.sh from any directory."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from common import (
    ROOT,
    Bank,
    Pairs,
    analyze,
    config,
    digest,
    load,
    make_model,
    paths,
    prepare,
    report,
    save,
    signature,
)
from retrieval import mine, train_bank, validate_pairs


def options():
    env = os.environ.get
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "check", "teacher", "mine", "student", "analyze"])
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()
    root = (ROOT / "outputs").resolve()
    a.out = Path(env("OUT_DIR", "outputs/full_mscoco14_hcr_v2")).resolve()
    if root not in a.out.parents or a.seed < 0:
        p.error("Invalid OUT_DIR or seed")
    v1 = Path(env("HCR_DIR", "outputs/full_mscoco14_hcr")).resolve()
    if v1 == a.out or v1 in a.out.parents or a.out in v1.parents:
        p.error("Keep OUT_DIR and HCR_DIR separate")
    local = a.out / "work"
    a.cache = local if a.stage == "prepare" or (local / "train.pth").exists() else v1 / "work"
    own = paths(a) / "weights/teacher.pth"
    a.teacher = own if a.stage == "teacher" or own.exists() else v1 / f"seed{a.seed}/weights/teacher.pth"
    a.device = env("DEVICE", "cuda:0")
    a.allow_subset = env("ALLOW_SUBSET", "0") == "1"
    a.overwrite = False
    a.coco_root = env("COCO_ROOT", "data/coco2014" if Path("data/coco2014").exists() else "coco")
    for key in ("train_ann", "val_ann", "train_source", "val_source"):
        setattr(a, key, env(key.upper()) or None)
    for key, default in {
        "teacher_epochs": 100,
        "student_epochs": 50,
        "batch_size": 128,
        "workers": 8,
        "query_batch": 256,
        "gallery_batch": 32768,
        "dino_batch": 8,
        "clip_batch": 256,
    }.items():
        n = int(env(key.upper(), str(default)))
        if n < (0 if key == "workers" else 1):
            p.error("Invalid " + key)
        setattr(a, key, n)
    if not a.allow_subset and a.teacher_epochs != 100:
        p.error("Full run requires an epoch-100 teacher")
    return a


def check(a):
    for name in ("train.pth", "train_source.json", "val.pth"):
        if not (a.cache / name).is_file():
            raise FileNotFoundError(f"Missing {a.cache / name}. Set HCR_DIR to v1 root or run prepare.")
    if not a.allow_subset:
        meta = json.loads((a.cache / "train_source.json").read_text())
        if (meta["images"], meta["captions"]) != (82783, 414113):
            raise ValueError("Not the original full train cache")
    print(f"Cache {a.cache} | Teacher {a.teacher} | Output {paths(a)}", flush=True)
    if a.stage == "teacher":
        return
    if not a.teacher.is_file():
        raise FileNotFoundError(f"Missing {a.teacher}. Check HCR_DIR or run teacher.")
    base = a.teacher.parent.parent
    metadata = base / ("teacher_training.json" if base == paths(a) else "baseline_training.json")
    if not metadata.exists():
        raise FileNotFoundError(f"Missing {metadata}. Restore the training log or run teacher.")
    info = json.loads(metadata.read_text())
    if info["teacher_epoch"] != a.teacher_epochs or info["seed"] != a.seed:
        raise ValueError("Teacher epoch or seed mismatch")
    if info["train_signature"] != signature(a):
        raise ValueError(
            "Teacher/cache mismatch (size, mtime or train_source.json). Restore original cache, or run teacher."
        )
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check CUDA_VISIBLE_DEVICES and your PyTorch installation.")
    if a.stage == "check":
        model = make_model(a)
        model.load_state_dict(load(a.teacher))
        dest = paths(a)
        if (dest / "weights/hcr_v2.pth").exists():
            run = json.loads((dest / "hcr_v2_training.json").read_text())
            if (
                run["epochs"] != a.student_epochs
                or run["config"]["train"]["batch_size"] != a.batch_size
                or run["teacher_sha256"] != digest(a.teacher)
                or run["train_signature"] != signature(a)
                or run["pairs_sha256"] != digest(dest / "pairs.pth")
            ):
                raise ValueError("Existing student differs from requested run. Choose a new OUT_DIR.")
        print("PASS: cache files, train signature, teacher epoch, seed and model state.")


def train(a):
    from src import train_util as u

    teacher = a.stage == "teacher"
    arm = "teacher" if teacher else "hcr_v2"
    dest = paths(a)
    epochs = a.teacher_epochs if teacher else a.student_epochs
    weight = dest / "weights" / f"{arm}.pth"
    if weight.exists() or (teacher and (dest / "pairs.pth").exists()):
        raise FileExistsError(f"Existing weights or mined data in {dest}. Use a new OUT_DIR.")
    b = train_bank(a)
    val = Bank(a.cache / "val.pth", "avg_self_attn_out")
    if val.v.ndim != 2 or (not a.allow_subset and len(val.v) != 40504):
        raise ValueError("Expected val2014 average attention features.")
    if set(b.image_ids.tolist()) & set(val.image_ids.tolist()):
        raise ValueError("Train/val leakage")
    dataset = b
    extra = {}
    if not teacher:
        pairs = load(dest / "pairs.pth")
        if pairs["teacher_sha256"] != digest(a.teacher) or pairs["train_signature"] != signature(a):
            raise ValueError("Stale pairs. Use a new OUT_DIR and rerun mine.")
        dataset = Pairs(b, validate_pairs(pairs, b))
        extra.update(teacher_sha256=pairs["teacher_sha256"], pairs_sha256=digest(dest / "pairs.pth"))
    c = config(a)
    c["train"].update(num_epochs=epochs, save_best_model=False, batch_size=a.batch_size)
    u.set_seed(a.seed)
    model = make_model(a)  # Always fresh. No teacher weights or optimizer loaded here.
    original, original_loader = u.train, u.DataLoader

    def epoch_hook(*args, **kwargs):
        loss = original(*args, **kwargs)
        epoch = kwargs["n_epochs"] + 1
        if not teacher and epoch % 10 == 0 and epoch < epochs:
            save(model.state_dict(), dest / "weights" / f"hcr_v2_e{epoch}.pth")
        return loss

    def loader(*args, **kwargs):
        kwargs["num_workers"] = a.workers
        return original_loader(*args, **kwargs)

    u.train, u.DataLoader = epoch_hook, loader
    start = time.monotonic()
    try:
        model, tr, va = u.do_train(
            model,
            dataset,
            val,
            c["train"],
            seed=a.seed,
            optimizer_name="Adam",
            scheduler_name="linear",
            warmup=0,
        )
    finally:
        u.train, u.DataLoader = original, original_loader
    if not torch.isfinite(tr).all() or not torch.isfinite(va).all():
        raise ValueError("Nonfinite loss")
    report(
        dict(
            arm=arm,
            seed=a.seed,
            epochs=epochs,
            samples_per_epoch=len(dataset),
            optimizer_steps=math.ceil(len(dataset) / a.batch_size) * epochs,
            seconds=time.monotonic() - start,
            train_loss=tr.tolist(),
            val_loss=va.tolist(),
            config=c,
            train_signature=signature(a),
            init="random",
            teacher_epoch=a.teacher_epochs,
            **extra,
        ),
        dest / f"{arm}_training.json",
    )
    save(model.state_dict(), weight)
    print("Saved", weight)


def main():
    a = options()
    if a.stage == "prepare":
        if any(a.out.glob("seed*/weights/*.pth")) or any(a.out.glob("seed*/pairs.pth")):
            raise ValueError("Keep the cache fixed for a started run. Use a fresh OUT_DIR.")
        return prepare(a)
    check(a)
    if a.stage in ("teacher", "student"):
        train(a)
    elif a.stage == "mine":
        mine(a)
    elif a.stage == "analyze":
        for a.arm in ["teacher", "hcr_v2"]:
            analyze(a)


if __name__ == "__main__":
    main()
