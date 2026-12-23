"""Expanded gallery adapters. All generation uses TRAIN IDs only."""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
GATE = EXP / "5k_clip_gated_cocu_ecsd/src"
COCU = EXP / "cocu_imagelevel_compare"
OLD = COCU / "MSCOCO14_train_gallery_exactmatch.json"
NEW = HERE / "cocu_gallery.json"
B4 = EXP / "5k_ecsd_v3/configs/default.json"
sys.path.insert(0, str(GATE))
import select_captions as sel
import build_curated_concepts as cocu

base = sel.base
read, write = sel.read_json, sel.write_json
ARMS = ("raw", "ecsd", "cocu_old", "cocu_new", "direct_old", "direct_new",
        "hybrid_old", "hybrid_new")


def table(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if rows or fields:
            writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def banks():
    old, new = map(cocu.load_exact_gallery, (OLD, NEW))
    if not set(old) < set(new) or (len(old), len(new)) != (1515, 1921):
        raise ValueError("Expected 1515 old concepts contained in 1921 new concepts")
    return old, new, set(new) - set(old)


def inputs(out):
    inp = out / "inputs"
    split = read(inp / "split.json")
    images = read(inp / "train_coco.json")["images"]
    ids = [i["id"] for i in images]
    if ids != split["train_ids"] or set(ids) & set(split["val_ids"]):
        raise ValueError("Train/validation split mismatch")
    captions = {x["image_id"]: x["raw_captions"] for x in read(inp / "raw_captions.json")}
    raw = {i: captions[i] for i in ids}
    old, new, extra = banks()
    sem = cocu.build_image_semantics(images, raw, new)
    counts = Counter(c for row in sem for c in row)
    table(out / "summary/exact_match.csv", [
        dict(concept=c, added=int(c in extra), train_images=counts[c]) for c in new])
    stats = dict(train_images=len(ids), val_images=len(split["val_ids"]),
                 old=len(old), new=len(new), added=len(extra),
                 old_matched=len(set(counts) - extra), added_matched=len(extra & counts.keys()),
                 added_exact_rate=len(extra & counts.keys()) / len(extra))
    print(stats)
    write(out / "summary/match.json", stats)
    return images, raw, old, new, extra, sem


def accepted(local, direct, scores, threshold, limit):
    """Keep separate rankings. Do not compare a CoCu score to a CLIP cosine."""
    left = [c for c in local if scores[c] >= threshold]
    right = [c for c in direct if scores[c] >= threshold][:limit]
    both = []
    for i in range(max(len(left), len(right))):
        for branch in (left, right):
            if i < len(branch) and branch[i] not in both:
                both.append(branch[i])
    return left, right, both


def propose(idx, sem, neighbors, visual, text, lookup, words, cosine, opt):
    original = set(sem[idx])
    ranked = cocu.cocu_score_archive(idx, neighbors, sem, visual, text, lookup)
    local = [r["concept"] for r in ranked if r["concept"] not in original][:opt["top"]]
    # Stable tie-breaking by concept name, independent of the input JSON order.
    direct = sorted((w for w in words if w not in original),
                    key=lambda w: (-cosine[w], w))[:opt["top"]]
    merged = list(dict.fromkeys(local + direct))
    gated = accepted(local, direct, cosine, opt["gate"], opt["direct_limit"])
    return zip((local, direct, merged), gated)


def select_one(raw, iid, candidates, embeddings, cfg, filt, opt, baseline):
    matches = [dict(concept=c, score=score) for c, score in candidates]
    raw_pool, pool, eligible = base.build_pool(raw, iid, matches, cfg, opt["pool"])
    if baseline is None:
        baseline = base.select(raw, raw_pool, embeddings, filt, method="B4", max_selected=0)[0]
    final = baseline
    if eligible:
        proposed = base.select(raw, pool, embeddings, filt, method="B4",
                               max_selected=opt["slots"])[0]
        final = sel.incremental_inject(raw, baseline, proposed, pool, embeddings, 0.)["final"]
    return final, eligible


def calculate(out, data, img_dir, opt, device, batch, chunk):
    import clip
    images, raw, old, new, extra, sem = data
    model, prep = clip.load("ViT-B/16", device=device, jit=False)
    model.eval()
    cache = out / "retrieval.pt"
    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=False)
        if saved["ids"] != list(raw) or saved["words"] != new:
            raise ValueError("Retrieval cache mismatch. Set a fresh RUN_TAG.")
        v, t, nn = saved["v"], saved["t"], saved["nn"]
    else:
        v = cocu.extract_clip_image_features(model, prep, images, img_dir, batch, device)
        t = cocu.extract_clip_text_features(model, new, batch, device)
        nn = cocu.exact_topk_neighbors(v, opt["neighbors"], 256, device, include_self=False)
        tmp = cache.with_suffix(".partial")
        torch.save(dict(ids=list(raw), words=new, v=v, t=t, nn=nn), tmp)
        tmp.replace(cache)
    # Re-normalize the fp16 caches for the gate just as in clip_gate.py.
    v32, t32 = (F.normalize(x.float(), dim=-1) for x in (v, t))
    if not all(torch.isfinite(x).all() for x in (v32, t32)):
        raise ValueError("Non-finite CLIP features")
    lookup = {c: j for j, c in enumerate(new)}
    oldsem = [[c for c in row if c not in extra] for row in sem]
    cfg = sel.load_config(B4)
    filt = dict(cfg["candidate_filter"])
    filt["min_content_tokens"] = dict(filt.get("min_content_tokens", {}), cocu=1)
    folder = out / "captions"
    folder.mkdir(exist_ok=True)
    prompts = ["a photo of a " + c for c in new]
    # Use the original ECSD text encoder in bounded chunks, not a full COCO-sized pool.
    common = dict(zip(prompts, base.encode_texts(prompts, clip, model, device, batch)))
    trace = folder / "trace.jsonl"
    with trace.with_suffix(".partial").open("w", encoding="utf-8") as fp:
        for start in tqdm(range(0, len(images), chunk), desc="B4 batches"):
            block = images[start:start+chunk]
            texts = set()
            for image in block:
                iid = image["id"]
                pool = base.build_pool(raw[iid], iid, [], cfg, opt["pool"])[0]
                texts.update(sel.collect_embedding_texts(raw[iid], pool))
            texts = sorted(texts - common.keys())
            embeddings = common.copy()
            embeddings.update(zip(texts, base.encode_texts(texts, clip, model, device, batch)))
            sims = v32[start:start+len(block)] @ t32.T
            for j, image in enumerate(block):
                i = start+j
                iid = image["id"]
                scores = dict(zip(new, sims[j].tolist()))
                pairs = {0: ([], []), 1: ([], [])}
                for side, words, semantics in ((0, old, oldsem), (1, new, sem)):
                    groups = propose(i, semantics, nn[i].tolist(), v, t, lookup, words, scores, opt)
                    for k, pair in enumerate(groups):
                        pairs[2+2*k+side] = pair
                baseline, memo = None, {}
                for a, arm in enumerate(ARMS):
                    retrieved, passed = pairs[a]
                    key = tuple(passed)
                    if a == 0:
                        final, eligible = base.raw_fallback(raw[iid]), []
                    else:
                        if key not in memo:
                            memo[key] = select_one(raw[iid], iid, [(c, scores[c]) for c in passed],
                                                   embeddings, cfg, filt, opt, baseline)
                        final, eligible = memo[key]
                        if a == 1:
                            baseline = final
                    captions = [c["text"] for c in final]
                    chosen = [c["concept"] for c in final if base.is_cocu(c)]
                    if len(captions) != 5 or not set(chosen) <= set(eligible) <= set(passed):
                        raise ValueError((iid, arm, chosen, eligible))
                    row = dict(image_id=iid, arm=arm, captions=captions, retrieved=retrieved,
                               gate_hits=[c for c in retrieved if scores[c] >= opt["gate"]],
                               passed=passed, eligible=eligible, chosen=chosen,
                               scores={c: round(scores[c], 7) for c in retrieved},
                               cisd=base.metrics(raw[iid], final, eligible, embeddings)["cisd"])
                    fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    trace.with_suffix(".partial").replace(trace)
    summarize(out, raw, extra)


def summarize(out, raw, extra):
    counts = {arm: Counter() for arm in ARMS}
    freq = {arm: Counter() for arm in ARMS}
    selected, samples = {}, {}
    stages = ("retrieved", "gate_hits", "passed", "eligible", "chosen")
    with (out / "captions/trace.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            iid, arm = r["image_id"], r["arm"]
            rec = selected.setdefault(iid, {"image_id": iid})
            if arm in rec:
                raise ValueError("Duplicate image/arm")
            rec[arm] = r["captions"]
            stats = counts[arm]
            stats["mean_cisd"] += r["cisd"]
            for stage in stages:
                stats[stage] += len(r[stage])
                stats["added_"+stage] += len(extra.intersection(r[stage]))
            chosen = extra.intersection(r["chosen"])
            freq[arm].update(chosen)
            stats["images_with_added"] += int(bool(chosen))
            for c in sorted(chosen):
                samples.setdefault(iid, []).append(dict(image_id=iid, arm=arm, concept=c,
                    clip_cosine=r["scores"][c], raw=" | ".join(raw[iid]), human_visible=""))
    if selected.keys() != raw.keys() or any(set(r) != set(ARMS) | {"image_id"} for r in selected.values()):
        raise ValueError("Incomplete selection")
    folder = out / "summary"
    n = len(raw)
    rows = []
    for arm, stats in counts.items():
        stats["mean_cisd"] /= n
        rows.append(dict(arm=arm, **stats, unique_added=len(freq[arm]),
                         GU_new=len(freq[arm])/len(extra), NCIR=stats["images_with_added"]/n,
                         gate_rate=stats["gate_hits"]/stats["retrieved"] if stats["retrieved"] else "",
                         added_selection_rate=stats["added_chosen"]/stats["added_passed"]
                         if stats["added_passed"] else ""))
    table(folder / "gallery.csv", rows)
    table(folder / "added_words.csv", [dict(concept=c, **{a: freq[a][c] for a in ARMS})
                                      for c in sorted(extra)])
    table(folder / "paired_changes.csv", [
        dict(old=ARMS[a], new=ARMS[a+1], images=n, changed_images=sum(
            r[ARMS[a]] != r[ARMS[a+1]] for r in selected.values())) for a in (2, 4, 6)])
    audit = random.Random(123).sample(sorted(samples), min(len(samples), 100))
    table(folder / "manual_audit.csv", [r for i in audit for r in samples[i]],
          ["image_id", "arm", "concept", "clip_cosine", "raw", "human_visible"])
    write(out / "captions/selected_captions.json", list(selected.values()))
    print("Gallery results:", folder / "gallery.csv")
