"""Build resumable, paired A0/A1 shards. Only trusted local feature files are accepted."""
import gc
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from experiments.Caption_Head_Visualization.vision import DinoHeadExtractor
from experiments.dcs_sampling.dcs import dump, load, read, save
from experiments.head_spatial_coverage.run import select_images
from sha import choose, encode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/full_mscoco14_ecsd'))
from build_raw_captions import load_split

env = os.environ.get
OUT = Path(os.environ['SHA_OUT']).resolve()
if (ROOT / 'outputs').resolve() not in OUT.parents:
    raise ValueError('Use run.sh to write inside Talk2DINO/outputs/')
SMOKE = env('SMOKE') == '1'
DEVICE = env('DEVICE', 'cuda:0')
COCO = Path(env('COCO_ROOT') or ('data/coco2014' if Path('data/coco2014/annotations').is_dir() else 'coco')).resolve()
REPO = env('DINOV2_REPO') or 'facebookresearch/dinov2'
BATCH = int(env('DINO_BATCH_SIZE', '8'))
CACHE = OUT / 'features'
DIAG = OUT / 'diagnostics'
SHARD = 512


def signature(path):
    p = path.resolve()
    return [str(p), p.stat().st_size, p.stat().st_mtime_ns]


def annfile(split):
    return Path(env(split.upper()+'_ANN') or COCO / 'annotations' / f'captions_{split}2014.json')


def rawfile(split):
    opt = env('RAW_'+split.upper())
    if opt:
        if opt == 'none':
            return None
        if not Path(opt).is_file():
            raise FileNotFoundError(opt)
        return Path(opt)
    p = ROOT / 'outputs/full_mscoco14_ecsd/work' / f'raw_{split}.pth'
    return p if p.is_file() else None


def guard(path, spec):
    if path.exists() and read(path) != spec:
        raise ValueError(f'Inputs changed for {path}. Use a new TAG to avoid mixing runs.')
    if not path.exists():
        dump(spec, path)


def extractor():
    return DinoHeadExtractor(DEVICE, 448, REPO, 'local' if Path(REPO).is_dir() else 'github')


def diag_paths():
    n = 8 if SMOKE else int(env('DIAG_IMAGES', '500'))
    if n <= 0:
        raise ValueError('DIAG_IMAGES must be positive')
    return select_images(COCO, 'val2014', n, 123)


def batches(items, size):
    if size < 1:
        raise ValueError('Batch size must be positive')
    for i in range(0, len(items), size):
        yield items[i:i+size]


def forward(e, paths, avg_only=False):
    crops = []
    for p in paths:
        with Image.open(p) as image:
            crops.append(e.crop(e.resize(image.convert('RGB'))))
    values = encode(e, crops, avg_only)
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise ValueError(f'Non-finite features near {paths[0]}')
    return values, crops


def records(split):
    path = annfile(split)
    rows, stats = load_split(path, split, return_stats=True)
    print(split, stats)
    if not SMOKE and len(rows) != {'train':82783, 'val':40504}[split]:
        raise ValueError(f'{split}: unexpected full COCO14 image count')
    names = {int(im['id']): im['file_name'] for im in read(path)['images']}
    if SMOKE:
        if split == 'val':
            # Keep diagnostic images available for the post-training head check.
            first = {p.name for p in diag_paths()}
            rows.sort(key=lambda r: names[r['image_id']] not in first)
        rows = rows[:128 if split == 'train' else 64]
    if not rows:
        raise ValueError(f'Empty {split} split')
    for r in rows:
        r['path'] = COCO / (split+'2014') / names[r['image_id']]
    return rows


def cached_data(path, rows, split):
    if not path:
        return {}, {}
    print('Reading Raw cache', path)
    old = load(path)
    wanted = {r['image_id'] for r in rows}
    groups = defaultdict(list)
    for ann in old['annotations']:
        if int(ann['image_id']) in wanted:
            groups[int(ann['image_id'])].append(ann)
    text, avg = {}, {}
    for r in rows:
        i = r['image_id']
        items = sorted(groups[i], key=lambda a: int(a['id']))
        if [a['caption'].strip() for a in items] != r['raw_captions']:
            raise ValueError(f'{path}, image {i}: captions differ. Set RAW_{split.upper()}=none to re-encode.')
        text[i] = torch.stack([a['ann_feats'] for a in items])
    if split == 'val':
        avg = {int(im['id']): im['avg_self_attn_out'].float() for im in old['images']
               if int(im['id']) in wanted}
        if set(avg) != wanted:
            raise ValueError('Validation cache IDs do not match')
    return text, avg


@torch.no_grad()
def encode_text(model, caps):
    import clip
    return torch.cat([model.encode_text(clip.tokenize(b, truncate=True).to(DEVICE)).cpu()
                      for b in batches(caps, int(env('CLIP_BATCH_SIZE', '256')))])


def prepare_split(split, rows, raw):
    train = split == 'train'
    text, avg = cached_data(raw, rows, split)
    e = model = None
    parts = []
    try:
        for j, group in enumerate(batches(rows, SHARD)):
            path = CACHE / f'{split}_{j:04d}.pth'
            order = path.with_suffix('.entropy.pt')
            ids = [r['image_id'] for r in group]
            if not path.exists() or (train and not order.exists()):
                if avg:
                    fields = {'avg_self_attn_out': torch.stack([avg[i] for i in ids])}
                else:
                    if e is None:
                        e = extractor()
                    cols = defaultdict(list)
                    for batch in batches(group, BATCH):
                        out, _ = forward(e, [r['path'] for r in batch], avg_only=not train)
                        for k in ('raw','transfer','entropy') if train else ('avg_self_attn_out',):
                            cols[k].append(out[k])
                    fields = {k: torch.cat(v) for k, v in cols.items()}
                if train:
                    save({'ids': ids, 'entropy': fields.pop('entropy')}, order)
                for x in fields.values():
                    if x.shape != ((len(ids),12,768) if train else (len(ids),768)) or not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
                        raise ValueError(f'Bad image features: {path}')
                caps = [c for r in group for c in r['raw_captions']]
                if text:
                    t = torch.cat([text[i] for i in ids])
                else:
                    if model is None:
                        import clip
                        model = clip.load('ViT-B/16', device=DEVICE, jit=False, download_root=env('CLIP_CACHE'))[0].eval()
                    t = encode_text(model, caps)
                if t.shape != (len(caps), 512) or not torch.isfinite(t).all() or (t.float().norm(dim=1) == 0).any():
                    raise ValueError(f'Bad CLIP cache: {path}')
                imgs = [dict(id=i, **{k: x[n] for k,x in fields.items()}) for n,i in enumerate(ids)]
                anns = [dict(id=ids[n//5]*10+n%5, image_id=ids[n//5], caption=c, ann_feats=t[n])
                        for n,c in enumerate(caps)]
                save(dict(images=imgs, annotations=anns), path)
                print(f'{split}: {min((j+1)*SHARD,len(rows))}/{len(rows)}', path.name)
            parts.append([signature(path), signature(order) if train else None, len(ids)])
    finally:
        if e is not None:
            e.close()
    return parts


def protocol():
    p = read(CACHE/'ready.json')
    for split in ('train','val'):
        for part, order, _ in p[split]:
            for s in (part, order):
                if s and signature(Path(s[0])) != s:
                    raise ValueError('Feature shard changed. Use a new TAG.')
    return p


def prepare():
    raw = {s: rawfile(s) for s in ('train','val')}
    spec = dict(coco=str(COCO), dino=REPO, smoke=SMOKE, version=1, shard=SHARD,
                annotations=[signature(annfile(s)) for s in raw],
                raw=[signature(p) if p else None for p in raw.values()])
    guard(CACHE/'inputs.json', spec)
    if (CACHE/'ready.json').exists():
        protocol()
        print('Prepared shards verified.')
        return
    p = {'inputs': spec}
    seen = set()
    for split, src in raw.items():
        rows = records(split)
        ids = {r['image_id'] for r in rows}
        if seen & ids:
            raise ValueError('Train/validation ID overlap')
        seen.update(ids)
        p[split] = prepare_split(split, rows, src)
        del rows
        gc.collect()
    dump(p, CACHE/'ready.json')


def dataset(p, split, arm, k):
    from src.dataset import DinoClipDataset
    key = 'transfer' if arm in ('transfer','sha_full') else 'raw'
    if split == 'val':
        key = 'avg_self_attn_out'
    parts = []
    for path, side, n in p[split]:
        ds = DinoClipDataset(path[0], features_name=key)
        if len(ds) != n*5:
            raise ValueError(f'Unexpected caption count: {path}')
        if split == 'train' and arm not in ('raw','transfer'):
            meta = load(side[0])
            ids = meta['ids']
            if ids != [ds.data[i*5]['image_id'] for i in range(n)]:
                raise ValueError('Mismatched entropy index')
            idx = choose(arm, meta['entropy'], ids, k)
            for i, subset in enumerate(idx):
                selected = ds.data[i*5]['image'][subset]
                for j in range(i*5, i*5+5):
                    ds.data[j]['image'] = selected
        parts.append(ds)
    return torch.utils.data.ConcatDataset(parts)
