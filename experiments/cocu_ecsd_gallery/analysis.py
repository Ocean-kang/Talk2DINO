"""Post-training diagnostics on a fixed sample and paired OVSS comparisons."""
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from gallery import ARMS, read, table, write


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def active_mass(maps, best):
    """Union of shortest descending prefixes reaching 60% for caption-selected heads."""
    attn = maps.float().flatten(2)
    if (attn < 0).any() or not torch.allclose(attn.sum(-1), torch.ones_like(attn[:,:,0]), atol=0.002):
        raise ValueError("Expected normalized attention probabilities, not logits")
    vals, order = attn.sort(dim=-1, descending=True, stable=True)
    mask = torch.zeros_like(attn, dtype=torch.bool).scatter_(-1, order, vals.cumsum(-1)-vals < .60)
    hits = F.one_hot(best, num_classes=attn.shape[1]).bool().any(1)
    return hits.sum(-1), (mask & hits.unsqueeze(-1)).any(1).float().mean(-1)


def heads(out, seed, arm, root, extract):
    from src.model import ProjectionLayer
    folder = out/"heads"
    folder.mkdir(exist_ok=True)
    sample = folder/"maps.pth"
    if not sample.exists():
        pool = read(out/"inputs/train_coco.json")["images"]
        chosen = random.Random(123).sample(pool, min(500, len(pool)))
        ann = folder/"sample.pth"
        torch.save(dict(images=chosen, annotations=[]), ann)
        tmp = folder/"maps.partial.pth"
        extract(ann, tmp, root, maps=True)
        tmp.replace(sample)
    items = load(sample)["images"]
    ids = [i["id"] for i in items]
    visual = F.normalize(torch.stack([x["disentangled_self_attn"] for x in items]).float(), dim=-1)
    maps = torch.stack([x["self_attn_maps"] for x in items])
    model = ProjectionLayer.from_config(str(out/"vitb_mlp_infonce.yaml"))
    model.load_state_dict(load(out/"weights"/f"vitb_mlp_infonce_s{seed}_{arm}.pth"))
    model.eval()
    rows = []
    for source in dict.fromkeys(("raw", arm)):
        by_id = {i: [] for i in ids}
        for a in load(out/"datasets"/(source+"_train.pth"))["annotations"]:
            if a["image_id"] in by_id:
                by_id[a["image_id"]].append(a["ann_feats"])
        text = torch.stack([torch.stack(by_id[i]) for i in ids]).float()
        with torch.no_grad():
            proj = F.normalize(model.project_clip_txt(text), dim=-1)
            best = (proj @ visual.transpose(1,2)).argmax(-1)
        count, cover = active_mass(maps, best)
        rows += [dict(image_id=i, texts=source, heads=" ".join(map(str,best[j].tolist())),
                      unique_heads=int(count[j]), mass60_union=float(cover[j]))
                 for j,i in enumerate(ids)]
    table(folder/f"s{seed}_{arm}.csv", rows)
    write(folder/f"s{seed}_{arm}.json", [
        dict(seed=seed, arm=arm, texts=source, images=len(ids),
             **{k:statistics.mean(r[k] for r in rows if r["texts"]==source)
                for k in ("unique_heads","mass60_union")})
        for source in dict.fromkeys(("raw", arm))])


def results(out, seeds, arms, pamr, benchmarks):
    dest = out/"summary"
    per, agg, delta, diag = [], [], [], []
    for seed in seeds:
        scores = {}
        for arm in arms:
            folder = out/"segmentation"/f"pamr{pamr}"/f"seed_{seed}"/arm
            path = out/"heads"/f"s{seed}_{arm}.json"
            if path.exists():
                diag.extend(read(path))
            paths = {b:folder/b/"result.json" for b in benchmarks}
            if not all(p.is_file() for p in paths.values()):
                print("Missing evaluation:", seed, arm, [b for b,p in paths.items() if not p.is_file()])
                continue
            values = {b:float(read(p)["miou"]) for b,p in paths.items()}
            values["avg"] = statistics.mean(values.values())
            scores[arm] = values
            per.append(dict(seed=seed,arm=arm,**values))
        for a,b in ((3,2),(5,4),(7,6),(7,3),(7,5),(7,0)):
            x,y = ARMS[a], ARMS[b]
            if x in scores and y in scores:
                delta.append(dict(seed=seed, comparison=f"{x} - {y}",
                                  **{k:v-scores[y][k] for k,v in scores[x].items()}))
    for arm in arms:
        subset = [r for r in per if r["arm"]==arm]
        if subset:
            stats = dict(arm=arm, n=len(subset))
            for key in [*benchmarks,"avg"]:
                vals = [r[key] for r in subset]
                stats[key+"_mean"] = statistics.mean(vals)
                stats[key+"_std"] = statistics.stdev(vals) if len(vals)>1 else ""
            agg.append(stats)
    if not per and not diag:
        raise RuntimeError("No complete benchmark set or head results found")
    for key, rows in (("per_seed",per), ("mean_std",agg), ("paired_delta",delta), ("heads",diag)):
        if rows:
            table(dest/f"pamr{pamr}_{key}.csv",rows)
    print("Summary:", dest)
