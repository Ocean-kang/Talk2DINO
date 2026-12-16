#!/usr/bin/env python3
"""Offline, exact CISD-style selection. Original training/validation schema retained."""
import argparse
import csv
import json
import random
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

ARMS = ('all12', 'random5', 'fixed5', 'min_hisd5', 'max_hisd5')
FIELD = 'disentangled_self_attn'


def load(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def validate(data, path):
    images, anns = data['images'], data['annotations']
    ids = [int(i['id']) for i in images]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f'{path}: empty/duplicate image IDs')
    for i in images:
        for key, shape in ((FIELD, (12, 768)), ('avg_self_attn_out', (768,))):
            v = i[key]
            if not torch.is_tensor(v) or tuple(v.shape) != shape or not v.is_floating_point() or not torch.isfinite(v).all():
                raise ValueError(f'{path}: image {i["id"]}, invalid {key}, expected {shape}')
        if (i[FIELD].float().norm(dim=-1) <= 1e-12).any():
            raise ValueError(f'{path}: image {i["id"]}, zero-norm head')
    groups = defaultdict(list)
    annids = set()
    for a in anns:
        aid = int(a['id'])
        if aid in annids:
            raise ValueError(f'{path}: duplicate annotation {aid}')
        annids.add(aid)
        if not isinstance(a['caption'], str) or not a['caption'].strip():
            raise ValueError(f'{path}: empty caption')
        v = a['ann_feats']
        if not torch.is_tensor(v) or tuple(v.shape) != (512,) or not v.is_floating_point() or not torch.isfinite(v).all() or v.float().norm() <= 1e-12:
            raise ValueError(f'{path}: invalid CLIP ann_feats, annotation {aid}')
        groups[int(a['image_id'])].append(a['caption'])
    if set(groups) != set(ids) or any(len(g) != 5 for g in groups.values()):
        raise ValueError(f'{path}: expected exactly 5 raw captions per image')
    return groups


def subset_table():
    combos = torch.tensor(list(combinations(range(12), 5)), dtype=torch.long)
    i, j = torch.triu_indices(5, 5, offset=1)
    return combos, combos[:, i], combos[:, j]


@torch.no_grad()
def score_batch(x, row, col):
    z = F.normalize(x.float(), dim=-1)
    d = 1 - (z @ z.transpose(-1, -2)).clamp(-1, 1)
    # [B,792,10] -> [B,792]. All candidates have identical K.
    return d[:, row, col].mean(-1)


@torch.no_grad()
def diversity(x):
    z = F.normalize(x.float(), dim=-1)
    i, j = torch.triu_indices(len(z), len(z), offset=1, device=z.device)
    return float((1 - (z @ z.T).clamp(-1, 1)[i, j]).mean())


def select(images, combos, row, col, device, batch):
    scores = []
    for start in range(0, len(images), batch):
        x = torch.stack([i[FIELD] for i in images[start:start+batch]]).to(device)
        scores.append(score_batch(x, row.to(device), col.to(device)).cpu())
    return torch.cat(scores)


def verify_raw(groups, captions_path):
    rows = json.loads(Path(captions_path).read_text(encoding='utf-8'))
    if not isinstance(rows, list):
        raise ValueError('Raw reference must be a list of image records')
    reference = {}
    for r in rows:
        iid = int(r['image_id'])
        if iid in reference:
            raise ValueError(f'Raw reference duplicate image {iid}')
        raw = next((r[k] for k in ('raw_captions','raw','captions_raw') if k in r), None)
        if not isinstance(raw, list) or len(raw) != 5 or not all(isinstance(c,str) and c.strip() for c in raw):
            raise ValueError(f'Raw reference invalid captions for {iid}')
        reference[iid] = Counter(c.strip() for c in raw)
    if set(reference) != set(groups) or any(reference[i] != Counter(c.strip() for c in groups[i]) for i in groups):
        raise ValueError('Raw caption reference differs from input features (IDs or strings)')


def slim(data, selection=None):
    # Keep all annotations verbatim (incl. ann_feats); only the visual training field is filtered.
    # Retain optional spatial maps only for shared full validation, not duplicated training caches.
    images = []
    for i in data['images']:
        j = {k: i[k] for k in ('id','file_name','avg_self_attn_out') if k in i}
        j['avg_self_attn_out'] = j['avg_self_attn_out'].float()
        x = i[FIELD].float()
        if selection is not None:
            x = x[selection[int(i['id'])]].clone()
        j[FIELD] = x
        images.append(j)
    return {**data, 'images': images}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--val', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--raw-reference', type=Path)
    p.add_argument('--expected-images', type=int, default=5000)
    p.add_argument('--val-images', type=int, default=500)
    p.add_argument('--selection-seed', type=int, default=123)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch', type=int, default=128)
    a = p.parse_args()
    if a.batch < 1:
        p.error('--batch must be positive')
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'selection.json').exists():
        raise SystemExit('Prepared selection already exists; use a new RUN_NAME to change inputs.')
    train, val = load(a.train), load(a.val)
    tg, vg = validate(train, a.train), validate(val, a.val)
    if set(tg) & set(vg) or len(vg) != a.val_images or len(tg)+len(vg) != a.expected_images:
        raise ValueError('Train/val IDs overlap or counts differ from expected split')
    if a.raw_reference:
        verify_raw({**tg, **vg}, a.raw_reference)
    combos, row, col = subset_table()
    ts = select(train['images'], combos, row, col, a.device, a.batch)
    vs = select(val['images'], combos, row, col, a.device, a.batch)
    fixed = int(ts.double().mean(0).argmax())  # learned from TRAIN only; fixed across images
    lookup = {tuple(x): j for j,x in enumerate(combos.tolist())}
    manifest = {'version': 1, 'selection_seed': a.selection_seed, 'fixed_head_ids': combos[fixed].tolist(),
                'num_subsets': len(combos), 'head_id_base': 0, 'source_train': str(a.train.resolve()),
                'source_val': str(a.val.resolve()), 'source_train_sha256': sha(a.train),
                'source_val_sha256': sha(a.val), 'raw_reference': str(a.raw_reference.resolve()) if a.raw_reference else None,
                'raw_reference_sha256': sha(a.raw_reference) if a.raw_reference else None,
                'validation_feature': 'avg_self_attn_out (unchanged, shared across arms)', 'splits': {}}
    summaries = []
    for split, data, scores in [('train',train,ts),('val',val,vs)]:
        by_id = {}
        for n, image in enumerate(data['images']):
            iid = int(image['id']); s = scores[n]
            r = tuple(sorted(random.Random(f'{a.selection_seed}:{iid}').sample(range(12), 5)))
            indices = {'random5':lookup[r], 'fixed5':fixed, 'min_hisd5':int(s.argmin()), 'max_hisd5':int(s.argmax())}
            record = {'all12':{'head_ids':list(range(12)), 'hisd':diversity(image[FIELD])}}
            record.update({arm:{'head_ids':combos[j].tolist(), 'hisd':float(s[j])} for arm,j in indices.items()})
            by_id[str(iid)] = record
        manifest['splits'][split] = by_id
        for arm in ARMS:
            vals = [r[arm]['hisd'] for r in by_id.values()]
            counts = Counter(h for r in by_id.values() for h in r[arm]['head_ids'])
            summaries.append({'split':split,'arm':arm,'num_images':len(vals),'mean_hisd':sum(vals)/len(vals),
                              **{f'h{h}_selection_rate':counts[h]/len(vals) for h in range(12)}})
        if split == 'train':
            for arm in ARMS:
                selection = {int(i):r[arm]['head_ids'] for i,r in by_id.items()}
                torch.save(slim(data, selection), out/f'{arm}_train.pth')
        else:
            # Full 12-head validation for mechanism analysis. Upstream train uses only avg_self_attn_out.
            full = slim(data)
            for src, dst in zip(data['images'], full['images']):
                if 'self_attn_maps' in src:
                    dst['self_attn_maps'] = src['self_attn_maps']
            torch.save(full, out/'shared_val.pth')
    with (out/'selection_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    dump(out/'selection.json', manifest)
    print(f'Prepared {len(tg)} train / {len(vg)} val images; fixed IDs={manifest["fixed_head_ids"]}')
    for r in summaries:
        print(r['split'], r['arm'], f'HISD={r["mean_hisd"]:.6f}')


if __name__ == '__main__':
    main()
