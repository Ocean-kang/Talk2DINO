"""Full Raw vs Rich-Diversity. Launch from run.sh."""
import argparse
import csv
import os
from pathlib import Path
import statistics as st
import sys

import torch
import torch.nn.functional as F
import yaml
from rd_data import ROOT, CFG, ARMS, audit, prepare, read, write, load, save, run, digest

sys.path.insert(0, str(ROOT))
BENCH = dict(voc20="voc", context59="context", coco_stuff="stuff", ade20k="ade")
ADAPTER = ROOT/"experiments/full_mscoco14_hcr/eval_adapter.py"


class CaptionRows:
    """Same sample order as a COCO annotation list, without five copies of each image."""
    def __init__(self, v, t, index=None):
        self.v, self.t, self.index = v, t.view(-1,512), index
        if len(self.t) != (len(index) if index is not None else 5*len(v)):
            raise ValueError("Invalid feature alignment")

    def __len__(self):
        return len(self.t)

    def __getitem__(self, n):
        i = n//5 if self.index is None else int(self.index[n])
        return {"image":self.v[i].float(), "annotation":self.t[n]}


def weight(out, arm, seed):
    return out/f"checkpoints/{arm}/seed{seed}.pth"


def train(out, seeds, arms, device):
    from src.model import ProjectionLayer
    from src.train_util import set_seed, do_train
    cfg = yaml.safe_load(CFG.read_text())
    if cfg["train"].get("save_best_model",True):
        raise ValueError("Expected last-epoch selection, check vitb_mlp_infonce.yaml")
    cache = out/"cache"
    v = val = None
    for arm in arms:
        data = None
        for seed in seeds:
            dest = weight(out,arm,seed)
            if dest.exists():
                print("Reusing",dest)
                continue
            if v is None:
                v = load(cache/"heads.pt")
                val = CaptionRows(**load(cache/"val.pt"))
            if data is None:
                data = CaptionRows(v,load(cache/(arm+".pt")))
            dest.parent.mkdir(exist_ok=True,parents=True)
            set_seed(seed)
            model = ProjectionLayer.from_config(cfg["model"]).to(device)
            model, tr, va = do_train(model, data, val, cfg["train"], seed=seed,
                optimizer_name="Adam", weight_decay=0.05, scheduler_name="linear", warmup=0)
            write(dest.with_suffix(".json"), dict(arm=arm,seed=seed,config=cfg,
                  train_loss=tr.tolist(),val_loss=va.tolist(),samples=len(data)))
            save(dest,model.cpu().state_dict())
            print("Saved",dest)


@torch.no_grad()
def probe(model, v, text, device):
    counts, hist = torch.zeros(12,dtype=torch.long), torch.zeros(6,dtype=torch.long)
    total = 0.0
    if len(text) != len(v):
        raise ValueError("Image count mismatch")
    for x, t in zip(v.split(512), text.split(512)):
        x = F.normalize(x.float().to(device),dim=-1)
        y = F.normalize(model.project_clip_txt(t.reshape(-1,512).to(device)),dim=-1)
        sim = y.view(-1,5,768) @ x.transpose(1,2)
        ids = sim.softmax(-1).argmax(-1).cpu()
        counts += torch.bincount(ids.flatten(),minlength=12)
        distinct = F.one_hot(ids,12).any(1).sum(1)
        hist += torch.bincount(distinct,minlength=6)
        total += float(sim.max(-1).values.sum())
    return dict(unique_heads=sum(i*h for i,h in enumerate(hist.tolist()))/len(v),
                mean_top1_cosine=total/(5*len(v)),head_counts=counts.tolist(),
                unique_1_to_5=hist[1:].tolist())


def analyze(out, seeds, arms, device):
    from src.model import ProjectionLayer
    v = load(out/"cache/heads.pt")
    models = {}
    for s in seeds:
        for a in arms:
            m = ProjectionLayer.from_config(str(CFG))
            m.load_state_dict(load(weight(out,a,s)))
            models[s,a] = m.eval().to(device)
    for query in ARMS:
        t = load(out/f"cache/{query}.pt")
        for (s,a),m in models.items():
            result = probe(m,v,t,device)
            write(out/f"heads/seed{s}/{a}_on_{query}.json",result)
            print(s,a,"on",query,"mean distinct heads",result["unique_heads"])
        del t


def result_path(out,p,s,a,b):
    return out/f"segmentation/pamr{p}/seed{s}/{a}/{b}/result.json"


def score(path,b,sha):
    if not path.exists():
        return None
    r = read(path)
    if r.get("checkpoint_sha256") != sha:
        return None
    if r["benchmark"] != b or not 0 <= r["miou"] <= 100:
        raise ValueError(f"Invalid metric {path}")
    return r["miou"]


def evaluate(out,seeds,arms,modes,benchmarks):
    for s in seeds:
        for a in arms:
            ck = weight(out,a,s)
            sha = digest(ck)
            for p in modes:
                for b in benchmarks:
                    path = result_path(out,p,s,a,b)
                    if score(path,b,sha) is not None:
                        print("Reusing",path)
                        continue
                    folder = BENCH[b]
                    cfg = Path("src/open_vocabulary_segmentation/configs")/folder
                    model = cfg/f"dinotext_{folder}_vitb_mlp_infonce.yml"
                    suffix = "_pamr" if p else ""
                    base = cfg/f"eval_{folder}{suffix}.yml"
                    for f in (ADAPTER,model,base):
                        if not f.is_file():
                            raise FileNotFoundError(f)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    tmp = path.parent/"metric.pending.json"
                    if tmp.exists():
                        tmp.unlink()
                    run(["-m","torch.distributed.run","--nproc_per_node=1",
                         "--master_port="+os.getenv("MASTER_PORT","29637"),ADAPTER,
                         "--eval","--eval_cfg",model,"--eval_base_cfg",base,"--output",path.parent,
                         "--opts","model.proj_name=hcr_external","evaluate.pamr="+("true" if p else "false")],
                        path.parent/"eval.log",HCR_WEIGHT=str(ck),HCR_RESULT=str(tmp))
                    r = read(tmp)
                    if (r["benchmark"] != b or Path(r["weight"]) != ck
                            or not 0 <= r["miou"] <= 100):
                        raise ValueError(f"Unexpected eval output {r}")
                    write(path,dict(r,checkpoint_sha256=sha))
                    tmp.unlink()
                    print(s,a,p,b,r["miou"])


def table(path,header,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def summary(out,seeds,modes):
    root = out/"summary"
    head_rows, rows, agg = [], [], []
    for s in seeds:
        for a in ARMS:
            for q in ARMS:
                f = out/f"heads/seed{s}/{a}_on_{q}.json"
                if f.exists():
                    r = read(f)
                    head_rows.append([s,a,q,r["unique_heads"],r["mean_top1_cosine"],*r["head_counts"]])
    table(root/"heads.csv",["seed","trained_on","queried_with","unique_heads","mean_top1_cosine",
                             *[f"head_{i}" for i in range(12)]],head_rows)
    for p in modes:
        vals = {}
        for s in seeds:
            for a in ARMS:
                ck = weight(out,a,s)
                sha = digest(ck) if ck.is_file() else ""
                d = {b:score(result_path(out,p,s,a,b),b,sha) for b in BENCH}
                d["Avg4"] = st.mean(d.values()) if None not in d.values() else None
                vals[s,a] = d
        for b in [*BENCH,"Avg4"]:
            pairs = []
            for s in seeds:
                u,v = [vals[s,a][b] for a in ARMS]
                delta = None
                if None not in (u,v):
                    delta = v-u
                    pairs.append((u,v,delta))
                rows.append([p,b,s,u,v,delta])
            stats = []
            for col in zip(*pairs):
                stats.extend([st.mean(col),st.stdev(col) if len(col)>1 else None])
            agg.append([p,b,len(pairs),len(seeds),*(stats or [None]*6)])
            if b == "Avg4":
                print("PAMR",p,"paired seeds",len(pairs),"/",len(seeds),"Avg4 delta",
                      stats[4] if pairs else "pending")
    table(root/"per_seed.csv",["pamr","benchmark","seed","raw","rich","rich_minus_raw"],rows)
    table(root/"paired.csv",["pamr","benchmark","n_paired","n_requested","raw_mean","raw_sd",
          "rich_mean","rich_sd","delta_mean","delta_sd"],agg)
    print("Summary",root)


def main():
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None,[str(ROOT),os.getenv("PYTHONPATH")]))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["check","prepare","train","heads","eval","summary","all"])
    stage = parser.parse_args().stage
    out = Path(os.getenv("OUT_DIR","outputs/full_mscoco14_rich_diversity")).resolve()
    if (ROOT/"outputs").resolve() not in out.parents:
        raise ValueError("OUT_DIR must be a subdirectory of Talk2DINO/outputs")
    seeds = [int(s) for s in os.getenv("SEEDS","123 456 789").split()]
    arms = os.getenv("ARMS","raw rich").split()
    benches = os.getenv("BENCHMARKS"," ".join(BENCH)).split()
    modes = {"0":[0],"1":[1],"both":[0,1]}[os.getenv("PAMR","0")]
    if (not seeds or len(set(seeds))!=len(seeds) or not arms or not set(arms)<=set(ARMS)
            or not benches or not set(benches)<=set(BENCH)):
        raise ValueError("Check SEEDS, ARMS, BENCHMARKS")
    if stage in ("check","prepare","all"):
        for f in [CFG, ADAPTER, Path("src/train_util.py"),Path("text_features_extraction.py"),
                  Path("dino_extraction_v2.py")]:
            if not f.is_file():
                raise FileNotFoundError(f)
        inputs = audit(out)
        if stage == "check":
            return
        prepare(out,inputs)
        del inputs
        if stage == "prepare":
            return
    if stage in ("train","heads","all"):
        ready = read(out/"cache/ready.json")
        if digest(CFG) != read(out/"protocol.json")["model_sha256"]:
            raise ValueError("Projector config changed")
        for name in ["heads.pt","val.pt","raw.pt","rich.pt"]:
            if (out/"cache"/name).stat().st_size != ready[name]:
                raise ValueError("Cache size mismatch: "+name)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required. Check CUDA_VISIBLE_DEVICES.")
    if stage in ("train","all"):
        train(out,seeds,arms,"cuda")
    if stage in ("heads","all"):
        analyze(out,seeds,arms,"cuda")
    if stage in ("eval","all"):
        evaluate(out,seeds,arms,modes,benches)
    if stage in ("heads","eval","summary","all"):
        summary(out,seeds,modes)


if __name__ == "__main__":
    main()
