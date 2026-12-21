"""Entry point. Delegate feature preparation, W100 and OVSS evaluation to HCR-v2."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
from dynamic import (ROOT, V2, analyze, csv_table, paths, train, v2)

BENCH = dict(voc20="voc", context59="context", coco_stuff="stuff", ade20k="ade")


def items(key, default, valid):
    result = os.getenv(key, default).split()
    if not result or not all(x in valid for x in result):
        raise SystemExit(f"Bad {key}, choose from {list(valid)}")
    return list(dict.fromkeys(result))


def evaluate(a, arms):
    cfg = ROOT / "src/open_vocabulary_segmentation/configs"
    benches = items("BENCHMARKS", " ".join(BENCH), BENCH)
    modes = items("PAMR", "0", ["0", "1"])
    epochs = items("EVAL_EPOCHS", "110 120 130 140 150", ["100","110","120","130","140","150"])
    for epoch in epochs:
        for arm in (["teacher"] if epoch == "100" else arms):
            weight = a.teacher if arm == "teacher" else paths(a)/arm/"weights"/f"e{epoch}.pth"
            if not weight.is_file():
                raise FileNotFoundError(f"{weight} missing. Finish training or set EVAL_EPOCHS.")
            for mode in modes:
                for bench in benches:
                    d = BENCH[bench]
                    out = paths(a)/"segmentation"/arm/f"e{epoch}"/f"pamr{mode}"/bench
                    result = out/"result.json"
                    if result.is_file() and os.getenv("REEVAL") != "1":
                        if math.isfinite(float(json.loads(result.read_text())["miou"])):
                            print("Reusing", result)
                            continue
                    out.mkdir(parents=True, exist_ok=True)
                    tmp = out/"pending.json"
                    tmp.unlink(missing_ok=True)
                    suffix = "_pamr" if mode == "1" else ""
                    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1",
                           "--master_port="+os.getenv("MASTER_PORT","29519"), V2/"eval_adapter.py",
                           "--eval", "--eval_cfg", cfg/d/f"dinotext_{d}_vitb_mlp_infonce.yml",
                           "--eval_base_cfg", cfg/d/f"eval_{d}{suffix}.yml", "--output", out,
                           "--opts", "model.proj_name=hcr_external"]
                    env = dict(os.environ, HCR_WEIGHT=str(weight), HCR_RESULT=str(tmp))
                    subprocess.run(list(map(str, cmd)), env=env, check=True)
                    if not math.isfinite(float(json.loads(tmp.read_text())["miou"])):
                        raise ValueError(f"Invalid mIoU in {tmp}")
                    tmp.replace(result)


def summary(root, old):
    data = {}
    for path in sorted(root.glob("seed*/segmentation/*/*/*/*/result.json")):
        seed, _, arm, ep, pamr, bench, _ = path.relative_to(root).parts
        key = (int(seed[4:]), pamr, int(ep[1:]))
        data.setdefault(key, {}).setdefault(arm, {})[bench] = float(json.loads(path.read_text())["miou"])
    base = {}
    for folder in (old, Path(os.getenv("V2_DIR", "outputs/full_mscoco14_hcr_v2"))):
        p = folder/"per_seed_results.csv"
        if p.is_file():
            with p.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    key = (int(r["seed"]), r["pamr"])
                    base.setdefault(key, {}).setdefault(r["arm"], {})[r["benchmark"]] = float(r["miou"])
    records = []
    for (seed, pamr, epoch), scores in sorted(data.items()):
        combined = dict(base.get((seed,pamr), {}))
        combined.update(data.get((seed,pamr,100), {}))
        combined.update(scores)
        for bench in [*BENCH, "avg4"]:
            row = dict(seed=seed, pamr=pamr, epoch=epoch, benchmark=bench)
            for arm in ("teacher","baseline","hcr_v2","static","dynamic"):
                d = combined.get(arm, {})
                if bench == "avg4":
                    row[arm] = sum(d[k] for k in BENCH)/4 if BENCH.keys() <= d.keys() else None
                else:
                    row[arm] = d.get(bench)
            for arm in ("static","baseline"):
                row["dynamic_minus_"+arm] = (row["dynamic"] - row[arm]
                    if None not in (row[arm], row["dynamic"]) else None)
            records.append(row)
    if records:
        csv_table(root/"comparison.csv", records)
        print(root/"comparison.csv")
    else:
        print("No segmentation results yet. See seed*/{dynamic,static}/metrics.csv.")


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "check"
    if action not in ("check","prepare","teacher","train","analyze","eval","summary","all","test"):
        raise SystemExit("Use test/check/prepare/teacher/train/analyze/eval/summary/all")
    if action == "test":
        from test_dynamic import smoke
        return smoke()
    root = Path(os.getenv("OUT_DIR","outputs/full_mscoco14_hcr_v4")).resolve()
    old = Path(os.getenv("HCR_DIR","outputs/full_mscoco14_hcr")).resolve()
    if ((ROOT/"outputs").resolve() not in root.parents or root == old or
            root == Path(os.getenv("V2_DIR","outputs/full_mscoco14_hcr_v2")).resolve() or
            root in old.parents or old in root.parents):
        raise SystemExit("OUT_DIR must be a dedicated subdirectory of Talk2DINO/outputs, separate from HCR_DIR")
    os.environ.update(OUT_DIR=str(root), HCR_DIR=str(old))
    if action == "summary":
        return summary(root, old)
    arms = items("ARMS", "dynamic static", ["dynamic","static"])
    seeds = list(dict.fromkeys(map(int,os.getenv("SEEDS","123").split())))
    if not seeds or min(seeds) < 0:
        raise ValueError("Invalid SEEDS")
    for seed in seeds:
        stage = action if action in ("prepare","teacher") else "check"
        sys.argv = [str(V2/"hcr_v2.py"), stage, "--seed", str(seed)]
        a = v2.options()
        if a.allow_subset or a.student_epochs != 50:
            raise ValueError("Full experiment requires ALLOW_SUBSET=0 and STUDENT_EPOCHS=50")
        if action == "prepare":
            if any(root.glob("seed*/initial.pth")):
                raise RuntimeError("Do not change an active cache. Use a new OUT_DIR.")
            return v2.main()
        if action == "teacher":
            if (paths(a)/"initial.pth").exists():
                raise RuntimeError("This seed already started. Use a new OUT_DIR.")
            v2.main()
            continue
        v2.check(a)
        if action in ("train","all"):
            train(a, arms)
        if action in ("analyze","all"):
            analyze(a, arms)
        if action in ("eval","all"):
            evaluate(a, arms)
    if action in ("eval","all"):
        summary(root, old)


if __name__ == "__main__":
    main()
