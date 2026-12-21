"""Only replace the gallery search in HCR-v2."""
import sys
import os
import random
import json
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "full_mscoco14_hcr_v2"))
import hcr_v2 as v2
import retrieval as ret
from common import load, save, report, paths, digest, signature


def nearest(x, k, device, batch=512):
    if not 0 < k < len(x) or not torch.isfinite(x).all() or (x.norm(dim=1) == 0).any():
        raise ValueError("Invalid K or CLS")
    x = F.normalize(x.float().to(device), dim=1)
    result = []
    for start in range(0, len(x), batch):
        sim = x[start:start+batch] @ x.T
        sim[:, start:start+len(sim)].fill_diagonal_(-torch.inf)
        result.append(sim.topk(k, sorted=True).indices.cpu())
    return torch.cat(result)


def random_neighbors(n, k, seed):
    rng = random.Random(seed)
    return torch.tensor([[j + int(j >= i) for j in rng.sample(range(n-1), k)]
                         for i in range(n)], dtype=torch.long)


def neighbors(b, a, mode, k, cls, work):
    if mode == "random":
        return random_neighbors(len(b.v), k, a.seed)
    limit = min(max(200, k), len(b.v)-1)
    path = work / f"top{limit}.pt"
    key = digest(cls)
    if path.exists():
        d = load(path)
        if key != d["sha"] or not torch.equal(d["ids"], b.image_ids):
            raise ValueError("CLS or image order changed. Choose a fresh RUN_DIR")
        return d["nn"][:, :k]
    table = {int(i): v for i, v in load(cls).items()}
    missing = set(b.image_ids.tolist()) - table.keys()
    if missing:
        raise ValueError(f"CLS missing for {len(missing)} images, e.g. {min(missing)}. Check train2014 and rebuild CLS.")
    x = torch.stack([table[i] for i in b.image_ids.tolist()])
    if x.shape != (len(b.v), 768):
        raise ValueError("Expected Local-CoCu dino_cls.pt with 768-D features")
    nn = nearest(x, limit, a.device, int(os.getenv("IMAGE_BATCH", "512")))
    save(dict(sha=key, ids=b.image_ids, nn=nn), path)
    return nn[:, :k]


@torch.no_grad()
def match(b, gallery, nn, device, batch):
    n, h, _ = b.v.shape
    counts = torch.bincount(b.src, minlength=n)
    if (counts < 1).any() or not torch.isfinite(gallery).all() or (gallery.norm(dim=1)<.99).any():
        raise ValueError("Missing captions or invalid gallery")
    # Group original caption rows by source, with -1 padding for uneven counts.
    ordered = b.src.argsort(stable=True)
    offsets = counts.cumsum(0)-counts
    table = torch.full((n, int(counts.max())), -1, dtype=torch.long)
    table[b.src[ordered], torch.arange(len(ordered))-offsets[b.src[ordered]]] = ordered
    gallery = gallery.to(device)
    table = table.to(device)
    caps, scores, reverse = [], [], []
    for start in range(0, n, batch):
        nb = nn[start:start+batch]
        ids = table[nb.to(device)].flatten(1)
        q = b.v[start:start+len(nb)].to(device)
        if (q.norm(dim=-1)==0).any() or ((ids>=0).sum(1)<2).any():
            raise ValueError("Need nonzero heads and >=2 candidates")
        q = F.normalize(q, dim=-1)
        s = torch.bmm(q, gallery[ids].transpose(1, 2))
        s.masked_fill_(ids[:, None, :] < 0, -torch.inf)
        val, idx = s.topk(2, dim=-1)
        cap = ids.gather(1, idx[..., 0])
        back = torch.bmm(gallery[cap], q.transpose(1, 2)).argmax(-1)
        caps.append(cap.cpu())
        scores.append(val.cpu())
        reverse.append((back == torch.arange(h, device=device)).cpu())
    i = torch.arange(n*h)
    rows = torch.stack([i//h, i%h, torch.cat(caps).flatten()], 1)
    return rows, torch.cat(scores).reshape(-1, 2), torch.cat(reverse).flatten()


def main():
    a = v2.options()
    mode, size = a.out.name.split("_k")
    k = int(size)
    if mode not in ("random", "dino") or not 0 < k < 82783:
        raise ValueError("Invalid arm")
    v2.check(a)
    if a.stage == "check":
        return
    work = a.out.parent / "work"
    cls = Path(os.getenv("CLS_FILE", str(work / "dino_cls.pt")))
    dest = paths(a)
    meta = dest / "neighborhood.json"
    spec = dict(mode=mode, k=k, seed=a.seed, exclude_self=True,
                teacher=digest(a.teacher), train=signature(a),
                cls=digest(cls) if mode == "dino" and a.stage == "mine" else None)
    if a.stage == "mine" and not (dest/"pairs.pth").exists():
        def search(b, g, device, *_):
            nn = neighbors(b, a, mode, k, cls, work)
            if (nn == torch.arange(len(nn))[:, None]).any():
                raise ValueError("Self neighbor")
            result = match(b, g, nn, device, int(os.getenv("LOCAL_BATCH", "32")))
            chosen = b.src[result[0][:, 2]].view(len(nn), -1)
            if not all((c[:, :, None] == m[:, None, :]).any(-1).all()
                       for c, m in zip(chosen.split(512), nn.split(512))):
                raise ValueError("Caption outside neighborhood")
            spec["mean_candidates"] = torch.bincount(b.src)[nn].sum(1).float().mean().item()
            report(spec, meta)
            return result
        ret.retrieve = search
        ret.mine(a)
        return
    saved = json.loads(meta.read_text())
    if any(saved[key] != val for key, val in spec.items() if val is not None):
        raise ValueError("Stale pairs. Use a fresh RUN_DIR")
    if a.stage == "student" and not (dest/"weights/hcr_v2.pth").exists():
        v2.train(a)


if __name__ == "__main__":
    main()
