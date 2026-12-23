"""Run from run.sh. Existing Talk2DINO stages run as unmodified subprocesses."""
import argparse
import math
import os
import shutil
import tempfile
import subprocess
import sys
from pathlib import Path

import torch

from gallery import (ARMS, B4, EXP, GATE, HERE, NEW, OLD, ROOT, banks, calculate,
                     inputs, read, sel, write)

env = os.environ.get
FULL = EXP / "full_mscoco14_clip_gated_cocu_ecsd/src"
ECSD = EXP / "full_mscoco14_ecsd"
CONFIG = ROOT / "configs/vitb_mlp_infonce.yaml"
SEG = ROOT / "src/open_vocabulary_segmentation"
BENCH = dict(voc20="voc", context59="context", coco_stuff="stuff", ade20k="ade")
DEVICE = env("DEVICE", "cuda")
BATCH = int(env("CLIP_BATCH", "64"))
DINO_BATCH = int(env("DINO_BATCH", "8"))
OPTS = dict(gate=float(env("GATE", "0.26")), neighbors=8, top=20,
            direct_limit=5, pool=10, slots=2)


def run(*args, cwd=ROOT):
    cmd = [sys.executable, "-B", *map(str, args)]
    print("+", *cmd, flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def settings(scale):
    data = Path(env("DATA_DIR", "data/coco2014_subset_50k")).resolve()
    coco = Path(env("COCO_ROOT", "data/coco2014" if Path("data/coco2014").exists() else "coco")).resolve()
    if scale != "full":
        default = next((data / n for n in ("5k_diversity.json", "5k_rich_diversity.json")
                        if (data / n).is_file()), data / "5k_rich_diversity.json")
        return data, [Path(env("SOURCE_CAPTIONS", str(default))).resolve()]
    return coco, [coco / "annotations" / ("captions_"+s+"2014.json") for s in ("train", "val")]


def init(scale, out, data, files):
    dest = out / "inputs"
    if (dest / "input_manifest.json").exists():
        return
    tmp = out / "inputs.incomplete"
    if tmp.exists():
        raise RuntimeError("Incomplete input snapshot. Choose another RUN_TAG.")
    if scale != "full":
        run(GATE/"prepare_inputs.py", "--captions", files[0], "--images", data, "--gallery", OLD,
            "--input-dir", tmp, "--split-seed", 123, "--val-images", 20 if scale=="smoke" else 500,
            "--limit", 120 if scale=="smoke" else 0)
    else:
        args = ["--train-annotations", files[0], "--val-annotations", files[1]]
        raw = out / "raw"
        run(ECSD/"build_raw_captions.py", *args, "--output-dir", raw)
        run(FULL/"prepare_full_inputs.py", *args, "--raw-train", raw/"raw_train.json",
            "--raw-val", raw/"raw_val.json", "--gallery", OLD, "--input-dir", tmp)
    tmp.rename(dest)
    for name in ("input_manifest.json", "image_manifest.json", "prepare_metadata.json"):
        p = dest / name
        if p.exists():
            p.write_text(p.read_text(encoding="utf-8").replace(str(tmp), str(dest)), encoding="utf-8")


def extract(ann, target, image_root, maps=False):
    run(ROOT/"dino_extraction_v2.py", "--ann_path", ann, "--data_dir", image_root,
        "--out_path", target, "--model", "dinov2_vitb14_reg", "--resize_dim", 448,
        "--crop_dim", 448, "--batch_size", DINO_BATCH, "--extract_avg_self_attn",
        "--extract_disentangled_self_attn", *(["--extract_self_attn_maps"] if maps else []))


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def dino(out, image_root, scale):
    dst = out / "features/dino.pth"
    if dst.exists():
        return
    dst.parent.mkdir(exist_ok=True)
    inp = out / "inputs"
    split = read(inp / "split.json")
    rows = []
    for part, key, shape in (("train", "disentangled_self_attn", (12, 768)),
                             ("val", "avg_self_attn_out", (768,))):
        default = ROOT / "outputs/coco2014_b14" / (part+".pth")
        source = env("DINO_"+part.upper()+"_SOURCE", "")
        if source:
            path = Path(source)
        elif scale == "full" and default.is_file() and env("REUSE_DINO", "1") == "1":
            path = default
        else:
            stem = "base_"+part if scale == "full" else "base"
            path = dst.parent / (stem+".pth")
            if not path.exists():
                tmp = path.with_suffix(".partial.pth")
                extract(inp/(stem+".pth"), tmp, image_root)
                tmp.replace(path)
        print("DINO", part, path)
        images = load(path)["images"]
        lookup = {int(x["id"]): x for x in images}
        ids = split[part+"_ids"]
        if len(lookup) != len(images) or not set(ids) <= lookup.keys():
            raise ValueError(f"Check {path}: duplicate IDs or missing {part} images")
        for i in ids:
            item = lookup[i]
            if key not in item or tuple(item[key].shape) != shape or not torch.isfinite(item[key]).all():
                raise ValueError(f"Invalid {key} for {i} in {path}")
            rows.append(dict(id=i, file_name=item.get("file_name", f"COCO_train2014_{i:012d}.jpg"),
                             **{key: item[key].clone()}))
        del images, lookup
    torch.save({"images": rows, "annotations": []}, dst.with_suffix(".tmp"))
    dst.with_suffix(".tmp").replace(dst)


def assemble(out, image_root, scale, arms):
    audit = out / "audit_report.json"
    if audit.exists():
        built = read(audit)["dataset_manifest"]["arms"]
        if not set(arms) <= set(built):
            raise ValueError(f"Prepared {built}. Choose a new RUN_TAG to expand the prepared groups.")
        return
    dino(out, image_root, scale)
    script = GATE / "assemble_datasets.py"
    if not (out / "datasets/dataset_manifest.json").exists():
        run(script, "assemble", "--input-dir", out/"inputs", "--output-dir", out, "--arms", " ".join(arms))
    built = read(out/"datasets/dataset_manifest.json")["arms"]
    if not set(arms) <= set(built):
        raise ValueError("Incompatible partially prepared arms. Choose a fresh RUN_TAG.")
    for stem in [a+"_train" for a in built] + ["raw_val"]:
        p = out / "datasets" / (stem+".pth")
        done = p.with_suffix(".done")
        if not done.exists():
            tmp = p.with_suffix(".tmp.pth")
            run(ROOT/"text_features_extraction.py", "--ann_path", p, "--out_path", tmp,
                "--model", "ViT-B/16", "--batch_size", BATCH)
            tmp.replace(p)
            done.touch()
    run(script, "audit", "--output-dir", out)


def name(seed, arm):
    return f"vitb_mlp_infonce_s{seed}_{arm}"


def train(out, seed, arm):
    checkpoint = out / "weights" / (name(seed, arm)+".pth")
    checkpoint.parent.mkdir(exist_ok=True)
    if checkpoint.exists():
        return
    # train.py writes to ./weights. Stage in outputs and commit only after success.
    work = out / "training"
    (work / "weights").mkdir(parents=True, exist_ok=True)
    run(ECSD/"train_seeded.py", "--model_config", out/"vitb_mlp_infonce.yaml",
        "--train_dataset", out/"datasets"/(arm+"_train.pth"),
        "--val_dataset", out/"datasets/raw_val.pth", "--seed", seed,
        "--name_pedix", f"s{seed}_{arm}", cwd=work)
    (work/"weights"/checkpoint.name).replace(checkpoint)


def evaluate(out, seed, arm, pamr, benchmarks):
    # main.py writes ./segmentation_results and reads ./weights. Isolate both.
    with tempfile.TemporaryDirectory(dir=out, prefix="ovss_") as temp:
        work = Path(temp)
        for folder in ("src", "configs", "data", "datasets", "assets", "weights"):
            src = (out if folder == "weights" else ROOT)/folder
            if src.exists():
                (work/folder).symlink_to(src, target_is_directory=True)
        evaluate_in(work, out, seed, arm, pamr, benchmarks)


def evaluate_in(work, out, seed, arm, pamr, benchmarks):
    weight = name(seed, arm)
    if not (out/"weights"/(weight+".pth")).is_file():
        raise FileNotFoundError(weight)
    for bench in benchmarks:
        part = BENCH[bench]
        cfg = SEG/"configs"/part
        path = out/"segmentation"/f"pamr{pamr}"/f"seed_{seed}"/arm/bench
        path.mkdir(exist_ok=True, parents=True)
        if (path/"result.json").is_file():
            continue
        shared = work/"segmentation_results"/(weight+".json")
        suffix = "_pamr" if pamr else ""
        run("-m", "torch.distributed.run", "--nproc_per_node=1",
            "--master_port="+env("MASTER_PORT", "29617"), SEG/"main.py", "--eval",
            "--eval_cfg", cfg/f"dinotext_{part}_vitb_mlp_infonce.yml",
            "--eval_base_cfg", cfg/f"eval_{part}{suffix}.yml", "--output", path,
            "--opts", "model.proj_name="+weight, cwd=work)
        value = float(read(shared)[bench])
        if not math.isfinite(value):
            raise ValueError(bench)
        write(path/"result.json", dict(arm=arm, benchmark=bench, seed=seed, pamr=pamr, miou=value))
        shared.replace(path/"evaluator.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices="check audit select prepare train heads eval summary all".split())
    p.add_argument("scale", nargs="?", default=env("SCALE", "5k"), choices=("5k", "full", "smoke"))
    args = p.parse_args()
    import re
    tag = env("RUN_TAG", "v1")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", tag) or args.scale not in ("5k","full","smoke"):
        p.error("Invalid RUN_TAG or SCALE")
    stage, scale = args.stage, args.scale
    out = (ROOT/"outputs/cocu_ecsd_gallery"/scale/tag).resolve()
    out.relative_to((ROOT/"outputs").resolve())
    os.chdir(ROOT)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + env("PYTHONPATH", "")
    out.mkdir(parents=True, exist_ok=True)
    data, files = settings(scale)
    names = {"E"+str(i): arm for i, arm in enumerate(ARMS)}
    arms = [names.get(a, a) for a in env("ARMS", " ".join(ARMS)).split()]
    seeds = [int(x) for x in env("SEEDS", "123").split()]
    benches = env("BENCHMARKS", " ".join(BENCH)).split()
    pamr = int(env("PAMR", "0"))
    if not arms or not seeds or not benches or set(arms)-set(ARMS) or set(benches)-set(BENCH):
        p.error(f"ARMS: {names}, BENCHMARKS: {list(BENCH)}")
    if pamr not in (0, 1) or not 0 <= OPTS["gate"] <= 1 or min(BATCH, DINO_BATCH) < 1:
        p.error("Check PAMR, GATE and batch sizes")
    print("Output:", out, "Groups:", arms, "Seeds:", seeds)
    banks()
    if stage == "summary":
        from analysis import results
        return results(out, seeds, arms, pamr, benches)
    if stage == "check":
        print("Gallery 1515 -> 1921 (+406). B4 loaded.", names)
        for path in [*files, data, OLD, NEW, B4, CONFIG, GATE/"assemble_datasets.py",
                     GATE/"prepare_inputs.py", ECSD/"train_seeded.py", FULL/"prepare_full_inputs.py",
                     ECSD/"caption_policy.py", SEG/"main.py", ROOT/"train.py",
                     ROOT/"dino_extraction_v2.py", ROOT/"text_features_extraction.py",
                     Path.home()/".cache/clip/ViT-B-16.pt"]:
            if not path.exists():
                raise FileNotFoundError(path)
        if scale == "full":
            for d in ("train2014", "val2014"):
                if not (data/d).is_dir():
                    raise FileNotFoundError(data/d)
        import clip
        if "ViT-B/16" not in clip.available_models():
            raise RuntimeError("OpenAI CLIP ViT-B/16 required")
        if DEVICE.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        print("PASS: input paths, core imports, CLIP weights and device. Run audit for split checks.")
        return
    manifest = out / "run.json"
    signature = dict(scale=scale, data=str(data), options=OPTS,
                     sources={str(f): sel.sha256(f) for f in [*files, OLD, NEW, CONFIG, B4]},
                     dino_sources=[env("DINO_"+s+"_SOURCE") for s in ("TRAIN", "VAL")])
    if manifest.exists() and read(manifest) != signature:
        raise ValueError("Settings or sources changed. Choose another RUN_TAG.")
    if not manifest.exists():
        write(manifest, signature)
        shutil.copyfile(CONFIG, out/"vitb_mlp_infonce.yaml")
    image_root = data if scale == "full" else out/"inputs/images"
    if stage in ("audit", "select", "prepare", "all"):
        init(scale, out, data, files)
        if stage == "audit":
            inputs(out)
            return
        if not (out/"captions/selected_captions.json").exists():
            calculate(out, inputs(out), image_root/"train2014", OPTS, DEVICE, BATCH, 512)
        if stage == "select":
            return
        assemble(out, image_root, scale, arms)
        if stage == "prepare":
            return
    if not (out/"audit_report.json").exists():
        raise RuntimeError("Run prepare with these groups first.")
    for seed in seeds:
        for arm in arms:
            if arm not in read(out/"audit_report.json")["dataset_manifest"]["arms"]:
                raise ValueError(f"Unprepared group {arm}. Check ARMS.")
            if stage in ("train", "all"):
                train(out, seed, arm)
            if stage in ("heads", "all"):
                from analysis import heads
                heads(out, seed, arm, image_root, extract)
            if stage in ("eval", "all"):
                evaluate(out, seed, arm, pamr, benches)
    if stage in ("heads", "eval", "all"):
        from analysis import results
        results(out, seeds, arms, pamr, benches)


if __name__ == "__main__":
    main()
