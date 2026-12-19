#!/usr/bin/env python3
"""Offline HISD selection and thin adapters to original Talk2DINO code."""
import argparse
import collections
import csv
import gc
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ARMS = ('raw', 'min_hisd', 'max_hisd')
H = 'disentangled_self_attn'
V = 'avg_self_attn_out'


def load(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def save(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp); tmp.replace(path)


def jwrite(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8'); tmp.replace(path)


def csvwrite(rows, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def signature(path):
    p = Path(path).resolve(); s = p.stat()
    return {'path': str(p), 'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def command(*args):
    subprocess.run([sys.executable, '-B', *map(str,args)], cwd=ROOT, check=True)


@torch.no_grad()
def select_heads(heads, k=5):
    """Exact C(12,5) search; no caption/teacher dependence; original head IDs."""
    if heads.ndim != 3 or heads.shape[1] != 12 or not 2 <= k <= 12:
        raise ValueError('Expected [B,12,D] and 2 <= K <= 12')
    x = heads.float()
    if not torch.isfinite(x).all() or (x.norm(dim=-1) <= 1e-12).any():
        raise ValueError('Non-finite or zero-norm head feature')
    x = F.normalize(x, dim=-1)
    d = 1 - (x @ x.transpose(-1, -2)).clamp(-1, 1)
    combos = torch.tensor(list(itertools.combinations(range(12), k)), device=x.device)
    i,j = torch.triu_indices(k,k,1,device=x.device)
    scores = d[:, combos[:,i], combos[:,j]].mean(-1)
    lo, hi = scores.argmin(1), scores.argmax(1)
    a,b = torch.triu_indices(12,12,1,device=x.device)
    return combos[lo], combos[hi], scores.min(1).values, scores.max(1).values, d[:,a,b].mean(1)


def official_rows(path, split):
    # Reuse the corrected full ECSD first-five policy, including extra-caption audit.
    sys.path.insert(0,str(ROOT/'experiments/full_mscoco14_ecsd'))
    from build_raw_captions import load_split
    rows, stats = load_split(path,split,return_stats=True)
    return {int(x['image_id']): x['raw_captions'] for x in rows}, stats


def audit(data, split, expected, official=None):
    images = data['images']; anns = data['annotations']
    ids = [int(x['id']) for x in images]; idset = set(ids)
    if len(ids) != len(idset) or len(ids) != expected:
        raise ValueError(f'{split}: expected {expected} distinct images, got {len(ids)} / {len(idset)}')
    key = H if split == 'train' else V
    shape = (12,768) if split == 'train' else (768,)
    for im in images:
        t = im.get(key)
        if not torch.is_tensor(t) or tuple(t.shape) != shape or not torch.isfinite(t).all():
            raise ValueError(f'{split}: invalid {key} for image {im["id"]}, expected {shape}')
    grouped = collections.defaultdict(list); seen = set()
    for a in anns:
        aid, iid = int(a['id']), int(a['image_id'])
        if aid in seen or iid not in idset:
            raise ValueError(f'{split}: duplicate annotation or unknown image: {aid}/{iid}')
        seen.add(aid)
        t = a.get('ann_feats'); caption = a.get('caption')
        if not torch.is_tensor(t) or tuple(t.shape) != (512,) or not torch.isfinite(t).all():
            raise ValueError(f'{split}: invalid ann_feats {aid}')
        if not isinstance(caption,str) or not caption.strip():
            raise ValueError(f'{split}: missing caption {aid}')
        grouped[iid].append(caption.strip())
    if set(grouped) != idset or any(len(v)!=5 for v in grouped.values()):
        raise ValueError(f'{split}: expected exactly five captions per image')
    if official is not None:
        if set(official) != idset or any(collections.Counter(grouped[i])!=collections.Counter(official[i]) for i in ids):
            raise ValueError(f'{split}: cached raw captions differ from official first-five policy; regenerate cache')
    return idset


def build_raw(split, official, ann_path, coco_root, dino_source, dest, a):
    meta = json.loads(ann_path.read_text(encoding='utf-8'))
    imgs = sorted(({'id':int(x['id']), 'file_name':x['file_name']} for x in meta['images']), key=lambda x:x['id'])
    if dino_source and Path(dino_source).is_file():
        source=load(dino_source); lookup={int(x['id']):x for x in source['images']}
        if len(lookup)!=len(source['images']) or set(lookup)!=set(official):
            raise ValueError(f'{split}: DINO source IDs mismatch: {dino_source}')
        key=H if split=='train' else V
        for im in imgs:
            src=lookup[im['id']]; im[key]=src[key]
            if H in src: im[H]=src[H]
            if V in src: im[V]=src[V]
        del source,lookup
    else:
        for im in imgs:
            if not (coco_root/(split+'2014')/im['file_name']).is_file():
                raise FileNotFoundError(coco_root/(split+'2014')/im['file_name'])
        base=dest.parent/f'base_{split}.pth'; dino=dest.parent/f'dino_{split}.pth'
        save({'images':imgs,'annotations':[]},base)
        command(ROOT/'dino_extraction_v2.py','--ann_path',base,'--data_dir',coco_root,'--out_path',dino,
                '--model','dinov2_vitb14_reg','--resize_dim',448,'--crop_dim',448,'--batch_size',a.dino_batch,
                '--extract_avg_self_attn','--extract_disentangled_self_attn')
        imgs=load(dino)['images']
    anns=[{'id':iid*10+j,'image_id':iid,'caption':c} for iid in sorted(official) for j,c in enumerate(official[iid])]
    base=dest.parent/f'raw_{split}_unencoded.pth'; tmp=dest.parent/f'raw_{split}_encoded.tmp.pth'
    save({'images':imgs,'annotations':anns},base); del imgs,anns; gc.collect()
    command(ROOT/'text_features_extraction.py','--ann_path',base,'--out_path',tmp,'--model','ViT-B/16','--batch_size',a.clip_batch)
    tmp.replace(dest); base.unlink()
    return dest


def prepare(a):
    out=Path(a.out).resolve(); work=out/'work'; work.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists() and not a.rebuild:
        if a.fresh_raw or a.fresh_dino: raise ValueError('Fresh extraction requires new OUT_DIR or REBUILD=1')
        protocol=read_protocol(out);
        if protocol['k']!=a.k or protocol['splits']['train']['images']!=a.expected_train or protocol['splits']['val']['images']!=a.expected_val: raise ValueError('Preparation settings changed: use new OUT_DIR')
        if a.raw_train and str(Path(a.raw_train).resolve())!=protocol['sources']['train']['path']: raise ValueError('RAW_TRAIN changed: use new OUT_DIR')
        if a.raw_val and str(Path(a.raw_val).resolve())!=protocol['sources']['val']['path']: raise ValueError('RAW_VAL changed: use new OUT_DIR')
        print('Existing preparation verified:',protocol['sources']); return
    if (out/'protocol.json').exists():
        # Never mix regenerated inputs with existing training outputs.
        if (out/'runs').exists(): raise ValueError('Use new OUT_DIR to rebuild when runs exist')
        (out/'protocol.json').unlink()
    sources={}; info={}; idsets={}; coco=Path(a.coco_root).resolve()
    for split,expected,explicit,dino,ann in [('train',a.expected_train,a.raw_train,a.dino_train,a.train_ann),('val',a.expected_val,a.raw_val,a.dino_val,a.val_ann)]:
        ann_path=Path(ann) if ann else coco/'annotations'/f'captions_{split}2014.json'
        official=stats=None
        if ann_path.is_file(): official,stats=official_rows(ann_path,split)
        elif ann: raise FileNotFoundError(ann_path)
        candidates=[Path(explicit)] if explicit else ([] if a.fresh_raw else [work/f'raw_{split}.pth',ROOT/f'outputs/full_mscoco14_ecsd/work/raw_{split}.pth'])
        src=next((p for p in candidates if p.is_file()),None)
        if explicit and src is None: raise FileNotFoundError(explicit)
        if src is None:
            if official is None: raise FileNotFoundError(f'Need cached raw_{split}.pth or official {ann_path}')
            ds=None if a.fresh_dino else (dino or ROOT/f'outputs/coco2014_b14/{split}.pth')
            if dino and not Path(dino).is_file(): raise FileNotFoundError(dino)
            src=build_raw(split,official,ann_path,coco,ds,work/f'raw_{split}.pth',a)
        data=load(src); ids=audit(data,split,expected,official); idsets[split]=ids
        sources[split]=signature(src)
        info[split]={'images':len(ids),'captions':len(data['annotations']),'official_caption_verified':official is not None,'official_stats':stats}
        print(split,info[split],flush=True)
        if split=='train':
            ordered=sorted(data['images'],key=lambda x:int(x['id'])); rows=[]; idx={}
            for start in range(0,len(ordered),a.batch):
                group=ordered[start:start+a.batch]
                heads=torch.stack([x[H].float() for x in group]).to(a.device)
                lo,hi,ls,hs,alls=[t.cpu() for t in select_heads(heads,a.k)]
                for j,im in enumerate(group):
                    iid=int(im['id']); low=lo[j].tolist(); high=hi[j].tolist()
                    idx[iid]={'min_hisd':low,'max_hisd':high}
                    rows.append({'image_id':iid,'raw_hisd':float(alls[j]),'min_hisd':float(ls[j]),'max_hisd':float(hs[j]),'gap':float(hs[j]-ls[j]),'min_heads':' '.join(map(str,low)),'max_heads':' '.join(map(str,high))})
                if start%(a.batch*50)==0: print(f'HISD {start+len(group)}/{len(ordered)}',flush=True)
            save(idx,out/'selection/indices.pth'); csvwrite(rows,out/'selection/per_image.csv')
            agg=[]
            for arm,key in [('raw','raw_hisd'),('min_hisd','min_hisd'),('max_hisd','max_hisd')]:
                vals=[r[key] for r in rows]; counts=collections.Counter(h for i in idx.values() for h in (range(12) if arm=='raw' else i[arm]))
                agg.append({'arm':arm,'mean':statistics.mean(vals),'std':statistics.stdev(vals) if len(vals)>1 else 0,'median':statistics.median(vals),'n':len(vals),**{f'head_{h}':counts[h] for h in range(12)}})
            csvwrite(agg,out/'selection/summary.csv')
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(7,4))
            for key,label in [('raw_hisd','Raw (12)'),('min_hisd','Min-HISD (5)'),('max_hisd','Max-HISD (5)')]:
                ax.hist([r[key] for r in rows],bins=60,range=(0,2),density=True,histtype='step',label=label)
            ax.set(xlabel='Mean pairwise cosine distance',ylabel='Density'); ax.legend(); fig.tight_layout(); fig.savefig(out/'selection/hisd_distribution.png',dpi=180); plt.close(fig)
            del ordered,rows,idx
        del data; gc.collect()
    if idsets['train'] & idsets['val']: raise ValueError('Train/val overlap')
    jwrite({'status':'ok','k':a.k,'sources':sources,'splits':info,'coco_root':str(coco),'caption_policy':'official first five by annotation ID (if verified); otherwise existing raw cache with five captions per image','selection':'exact mean pairwise cosine distance, deterministic lexicographic tie','validation':'shared original avg_self_attn_out','provenance_note':'Cached encoder identity/resolution cannot be established from tensor shape alone; verify cache origin.'},out/'protocol.json')


def read_protocol(out):
    out=Path(out); p=json.loads((out/'protocol.json').read_text())
    if p['status']!='ok' or not (out/'selection/indices.pth').is_file(): raise ValueError('Incomplete preparation')
    for s in p['sources'].values():
        if signature(s['path'])!=s: raise ValueError('Feature cache changed: use new preparation/output directory')
    return p


def restrict_dataset(dataset, indices, arm, limit=0, seed=123):
    # Original dataset exposes caption-level records sharing image tensors.
    # Gather once per image, never replace the original cached PTH.
    selected={}
    for rec in dataset.data.values():
        iid=int(rec['image_id'])
        if iid not in selected:
            t=rec['image'].float()
            if arm!='raw':
                ids=indices[iid][arm]; t=t[ids].contiguous()
            selected[iid]=t
        rec['image']=selected[iid]
    if limit:
        keep=set(random.Random(seed).sample(sorted(selected),min(limit,len(selected))))
        dataset.data={i:r for i,r in enumerate(r for r in dataset.data.values() if int(r['image_id']) in keep)}
    return dataset


def train(a):
    import yaml
    from src.dataset import DinoClipDataset
    from src.model import ProjectionLayer
    from src.train_util import do_train,set_seed
    p=read_protocol(a.prep); out=Path(a.out); run=out/'runs'/a.arm/f'seed_{a.seed}'; run.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load(Path(a.config).read_text())
    if cfg['model'].get('model_class','ProjectionLayer')!='ProjectionLayer' or cfg['model'].get('alignment_strategy','max_score')!='max_score' or cfg['model'].get('weight_attn_heads') is not None or cfg['model'].get('starting_checkpoint') or cfg['train']['ltype']!='infonce' or cfg['model']['dino_embed_dim']!=768 or not cfg['model'].get('cosine',True):
        raise ValueError('HISD expects original cosine max_score 768-D ProjectionLayer + InfoNCE, from scratch')
    if a.epochs: cfg['train']['num_epochs']=a.epochs
    spec={'arm':a.arm,'seed':a.seed,'prep':str(Path(a.prep).resolve()),'protocol':p,'config':cfg,'train_limit':a.train_limit,'val_limit':a.val_limit}
    if (run/'model.pth').exists() and not a.overwrite:
        if (run/'run.json').is_file() and json.loads((run/'run.json').read_text())==spec and (run/'losses.csv').is_file(): print('SKIP completed',run); return
        raise ValueError(f'Existing incompatible/incomplete run: {run}; use new OUT_DIR or OVERWRITE=1')
    # Invalidate old eval before explicit retraining to avoid stale scores.
    if a.overwrite:
        (run/'run.json').unlink(missing_ok=True)
    if a.overwrite and (run/'seg').exists():
        import shutil
        shutil.rmtree(run/'seg')
    tr=DinoClipDataset(p['sources']['train']['path'],features_name=H,text_features='ann_feats')
    va=DinoClipDataset(p['sources']['val']['path'],features_name=V,text_features='ann_feats')
    indices=load(Path(a.prep)/'selection/indices.pth')
    tr=restrict_dataset(tr,indices,a.arm,a.train_limit); va=restrict_dataset(va,{},'raw',a.val_limit)
    print('train captions',len(tr),'val captions',len(va),'example shape',tr[0]['image'].shape,flush=True)
    set_seed(a.seed); model=ProjectionLayer.from_config(cfg['model']).to(a.device)
    model,tl,vl=do_train(model,tr,va,cfg['train'],seed=a.seed,optimizer_name='Adam',weight_decay=0.05,scheduler_name='linear',warmup=0)
    save(model.state_dict(),run/'model.pth')
    csvwrite([{'epoch':i+1,'train_loss':float(t),'val_loss':float(v)} for i,(t,v) in enumerate(zip(tl,vl))],run/'losses.csv')
    jwrite(spec,run/'run.json'); print('DONE',run)


def head(a):
    from src.model import ProjectionLayer
    from experiments.Caption_Head_Visualization.core import compute_matches
    import yaml
    p=read_protocol(a.prep); out=Path(a.out); hdir=out/'head_analysis'; hdir.mkdir(parents=True,exist_ok=True)
    data=load(p['sources']['val']['path']); ims={int(i['id']):i for i in data['images']}
    ids=sorted(random.Random(123).sample(sorted(ims),min(a.head_images,len(ims))))
    anns=collections.defaultdict(list)
    for ann in data['annotations']:
        if int(ann['image_id']) in ids: anns[int(ann['image_id'])].append(ann)
    if any(H not in ims[i] for i in ids):
        coco=Path(p['coco_root']); base=hdir/'val_head_base.pth'; dst=hdir/'val_head_features.pth'
        # Always regenerate this tiny subset if needed to prevent stale cache reuse.
        save({'images':[{'id':i,'file_name':ims[i]['file_name']} for i in ids],'annotations':[]},base)
        command(ROOT/'dino_extraction_v2.py','--ann_path',base,'--data_dir',coco,'--out_path',dst,'--model','dinov2_vitb14_reg','--resize_dim',448,'--crop_dim',448,'--batch_size',a.dino_batch,'--extract_disentangled_self_attn')
        heads={int(i['id']):i[H] for i in load(dst)['images']}
    else: heads={i:ims[i][H] for i in ids}
    del data,ims; gc.collect()
    jwrite(ids,hdir/'manifest.json'); rows=[]; detail=[]; agg=[]
    for seed in a.seeds.split():
        for arm in a.arms.split():
            run=out/'runs'/arm/f'seed_{seed}'
            spec=json.loads((run/'run.json').read_text()); cfg=spec['config']
            if spec['protocol']!=p: raise ValueError(f'Mismatched head analysis protocol: {run}')
            model=ProjectionLayer.from_config(cfg['model']).to(a.device); model.load_state_dict(load(run/'model.pth'),strict=True); model.eval()
            sub=[]; counts=collections.Counter()
            for iid in ids:
                aa=sorted(anns[iid],key=lambda x:int(x['id'])); tt=torch.stack([x['ann_feats'].float() for x in aa]); vv=heads[iid]
                if tuple(vv.shape)!=(12,768): raise ValueError('Invalid validation heads')
                m=compute_matches(model,tt,vv,device=a.device); best=m['best_heads'].tolist(); c=collections.Counter(best); counts.update(best)
                ent=-sum((n/len(best))*math.log(n/len(best)) for n in c.values())
                r={'seed':seed,'arm':arm,'image_id':iid,'unique_heads':len(c),'coverage':len(c)/12,'entropy':ent/math.log(12),'effective_heads':math.exp(ent),'top1_cosine':float(m['top1_scores'].mean()),'margin':float(m['margins'].mean())}; sub.append(r); rows.append(r)
                for j,ann in enumerate(aa): detail.append({'seed':seed,'arm':arm,'image_id':iid,'annotation_id':ann['id'],'caption':ann['caption'],'head':best[j],'cosine':float(m['top1_scores'][j]),'margin':float(m['margins'][j])})
            agg.append({'seed':seed,'arm':arm,'n':len(sub),**{k:statistics.mean(r[k] for r in sub) for k in ['unique_heads','coverage','entropy','effective_heads','top1_cosine','margin']},**{f'head_{i}':counts[i] for i in range(12)}})
    csvwrite(rows,hdir/'per_image.csv'); csvwrite(detail,hdir/'per_caption.csv'); csvwrite(agg,hdir/'summary.csv')


def summary(a):
    out=Path(a.out); rows=[]; agg=[]; paired=[]; lookup={}
    benches=['context59' if b=='pc59' else b for b in a.benchmarks.split()]
    for pamr in ('0','1'):
        for seed in a.seeds.split():
            for arm in a.arms.split():
                r={'pamr':pamr,'seed':seed,'arm':arm}; run=out/'runs'/arm/f'seed_{seed}'
                for b in benches:
                    path=run/'seg'/f'pamr_{pamr}'/b/'metrics.json'
                    val=float(json.loads(path.read_text())['miou']) if path.is_file() else None
                    r[b]=val; lookup[pamr,seed,arm,b]=val
                rows.append(r)
        for arm in a.arms.split():
            for b in benches:
                vals=[lookup[pamr,s,arm,b] for s in a.seeds.split() if lookup[pamr,s,arm,b] is not None]
                agg.append({'pamr':pamr,'arm':arm,'benchmark':b,'mean':statistics.mean(vals) if vals else None,'std':statistics.stdev(vals) if len(vals)>1 else None,'n':len(vals)})
        for seed in a.seeds.split():
            for b in benches:
                for left,right in [('max_hisd','min_hisd'),('max_hisd','raw'),('min_hisd','raw')]:
                    x=lookup.get((pamr,seed,left,b)); y=lookup.get((pamr,seed,right,b))
                    paired.append({'pamr':pamr,'seed':seed,'benchmark':b,'contrast':left+' - '+right,'delta':x-y if x is not None and y is not None else None})
    csvwrite(rows,out/'summary/per_seed_results.csv'); csvwrite(agg,out/'summary/aggregate_results.csv'); csvwrite(paired,out/'summary/paired_seed_delta.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='stage',required=True)
    s=sub.add_parser('prepare'); s.add_argument('--out',required=True); s.add_argument('--coco-root',default='coco')
    for name in ['raw-train','raw-val','dino-train','dino-val','train-ann','val-ann']: s.add_argument('--'+name,default='')
    s.add_argument('--expected-train',type=int,default=82783); s.add_argument('--expected-val',type=int,default=40504)
    s.add_argument('--k',type=int,default=5); s.add_argument('--batch',type=int,default=256); s.add_argument('--device',default='cuda'); s.add_argument('--dino-batch',type=int,default=8); s.add_argument('--clip-batch',type=int,default=256); s.add_argument('--rebuild',action='store_true'); s.add_argument('--fresh-raw',action='store_true'); s.add_argument('--fresh-dino',action='store_true'); s.set_defaults(func=prepare)
    s=sub.add_parser('train'); s.add_argument('--out',required=True); s.add_argument('--prep',required=True); s.add_argument('--arm',choices=ARMS,required=True); s.add_argument('--seed',type=int,required=True); s.add_argument('--config',default=str(ROOT/'configs/vitb_mlp_infonce.yaml')); s.add_argument('--device',default='cuda'); s.add_argument('--epochs',type=int,default=0); s.add_argument('--train-limit',type=int,default=0); s.add_argument('--val-limit',type=int,default=0); s.add_argument('--overwrite',action='store_true'); s.set_defaults(func=train)
    s=sub.add_parser('head'); s.add_argument('--out',required=True); s.add_argument('--prep',required=True); s.add_argument('--arms',default=' '.join(ARMS)); s.add_argument('--seeds',default='123'); s.add_argument('--device',default='cuda'); s.add_argument('--head-images',type=int,default=50); s.add_argument('--dino-batch',type=int,default=8); s.set_defaults(func=head)
    s=sub.add_parser('summary'); s.add_argument('--out',required=True); s.add_argument('--arms',default=' '.join(ARMS)); s.add_argument('--seeds',default='123'); s.add_argument('--benchmarks',default='voc20 context59 coco_stuff ade20k'); s.set_defaults(func=summary)
    a=p.parse_args(); a.func(a)

if __name__=='__main__': main()
