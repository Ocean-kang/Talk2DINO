#!/usr/bin/env python3
"""Raw-only DCS sidecar for Talk2DINO. Run from repository root."""
from __future__ import annotations
import argparse, csv, itertools, json, math, os, random, statistics, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ARMS = ('raw','static_s3','dynamic_s2','dynamic_s3','balanced')
BASE = Path('outputs/dcs_sampling')
CFG = 'configs/vitb_mlp_infonce.yaml'

def load(path):
    try: return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError: return torch.load(path, map_location='cpu')

def dump(obj, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write_csv(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)

def save(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,tmp); tmp.replace(path)

def source(path):
    data=read(path); rows={}; names={}
    if isinstance(data,dict):
        names={int(x['id']):x['file_name'] for x in data['images']}
        group=defaultdict(list)
        for ann in data['annotations']:
            group[int(ann['image_id'])].append((int(ann['id']),ann['caption']))
        for i, caps in group.items(): rows[i]=[c for _,c in sorted(caps)]
    elif isinstance(data,list):
        for r in data:
            i=int(r['image_id'])
            if i in rows: raise ValueError(f'Duplicate image {i}')
            rows[i]=r['raw_captions']
    else: raise ValueError('Expected COCO annotations dict or subset raw_captions records')
    for i, caps in rows.items():
        if len(caps)<5 or any(not isinstance(c,str) or not c.strip() for c in caps[:5]):
            raise ValueError(f'Image {i}: need at least 5 non-empty raw captions')
        if names and i not in names: raise ValueError(f'Missing image metadata: {i}')
    return rows,names

def resolve_image(root,i,name):
    candidates=[name] if name else [f'COCO_train2014_{i:012d}.jpg',f'COCO_val2014_{i:012d}.jpg']
    for n in candidates:
        for sub in ('','train2014','val2014','images','images/train2014','images/val2014'):
            p=root/sub/n
            if p.is_file(): return p.resolve()
    raise FileNotFoundError(f'Image {i} ({candidates}) not found under {root}')

def build_candidates(caps,token_length,max_size=3):
    # First five slots correspond to the five original captions, even if duplicated.
    out=[]; seen=set(); rejected=0
    for s in range(1,max_size+1):
        for inds in itertools.combinations(range(5),s):
            text=' '.join(caps[k].strip() for k in inds)
            n=token_length(text)
            if n>77:
                if s==1: raise ValueError(f'Raw caption exceeds CLIP 77 tokens: {text}')
                rejected+=1; continue
            if s>1 and text in seen: continue
            seen.add(text)
            out.append({'indices':list(inds),'text':text,'tokens':n,'size':s})
    assert len(out)>=5 and all(x['size']==1 for x in out[:5])
    return out,rejected

def select(groups,arm,seed,epoch,image_id):
    if arm=='raw': return list(range(5))
    ep=0 if arm=='static_s3' else epoch
    rng=random.Random(f'{seed}:{ep}:{image_id}')
    maximum=2 if arm=='dynamic_s2' else 3
    available={s:list(groups[s]) for s in range(1,maximum+1)}
    desired=[1,1,2,2,3] if arm=='balanced' else [None]*5
    out=[]
    for s in desired:
        possible=[k for k,v in available.items() if v]
        if not possible: raise ValueError('Fewer than five valid candidate indices')
        # If filtering empties a requested group, use remaining valid groups; report actual ratios.
        if s not in possible: s=rng.choice(possible)
        out.append(available[s].pop(rng.randrange(len(available[s]))))
    return out

def prepare(a):
    import clip
    from clip.simple_tokenizer import SimpleTokenizer
    root=Path(a.out); work=root/'data'; work.mkdir(parents=True,exist_ok=True)
    if any((work/x).exists() for x in ('pool.json','cache.pth','dino.pth','base.pth')): raise FileExistsError(f'{work} already has experiment data; choose fresh --out')
    if a.val_images<1 or a.limit<0 or min(a.clip_batch,a.dino_batch)<1: raise ValueError('Invalid prepare sizes')
    train,names=source(a.captions)
    ids=sorted(train); random.Random(a.split_seed).shuffle(ids)
    if a.limit: ids=ids[:a.limit]
    if a.val_captions:
        val,vnames=source(a.val_captions); vi=sorted(val); random.Random(a.split_seed).shuffle(vi); vi=vi[:a.val_images]
        if set(ids)&set(vi): raise ValueError('Train/val image overlap')
    else:
        if len(ids)<=a.val_images: raise ValueError('Need more images than --val-images')
        vi,ids=ids[:a.val_images],ids[a.val_images:]; val,vnames=train,names
    if len(vi)<a.val_images or not ids: raise ValueError('Insufficient train or val images')
    ids,vi=sorted(ids),sorted(vi)
    tok=SimpleTokenizer(); token_length=lambda text:len(tok.encode(text))+2
    pool=[]; images=[]; filtered=0; extra=0
    for split,selected,rows,fn,imroot in [('train',ids,train,names,a.images),('val',vi,val,vnames,a.val_images_root or a.images)]:
        for i in selected:
            raw=[c.strip() for c in rows[i][:5]]; extra+=len(rows[i])-5
            candidates,rejected=build_candidates(raw,token_length,1 if split=='val' else 3); filtered+=rejected
            pool.append({'image_id':i,'split':split,'raw_captions':raw,'candidates':candidates})
            # Existing DINO extractor expects a COCO train2014/val2014 directory.
            name=f'COCO_train2014_{i:012d}.jpg'; images.append({'id':i,'file_name':name})
            if not a.dino_features:
                p=resolve_image(Path(imroot),i,fn.get(i)); target=work/'images'/'train2014'/name; target.parent.mkdir(parents=True,exist_ok=True); target.symlink_to(p)
    dump(pool,work/'pool.json'); dump({'train_ids':ids,'val_ids':vi,'split_seed':a.split_seed,'discarded_extra_raw':extra,'rejected_long_combinations':filtered,'val_source':str(a.val_captions or a.captions),'clip':'ViT-B/16','max_candidates':25,'feature_dtype':'float32'},work/'metadata.json')
    if not a.dino_features:
        save({'images':images,'annotations':[]},work/'base.pth')
        cmd=[sys.executable,'dino_extraction_v2.py','--ann_path',str(work/'base.pth'),'--data_dir',str(work/'images'),'--out_path',str(work/'dino.pth'),'--model','dinov2_vitb14_reg','--resize_dim','448','--crop_dim','448','--batch_size',str(a.dino_batch),'--extract_avg_self_attn','--extract_disentangled_self_attn']
        if a.attn_maps: cmd+=['--extract_self_attn_maps']
        subprocess.run(cmd,check=True); paths=[work/'dino.pth']
    else: paths=a.dino_features
    # Compact only needed original tensors; do not duplicate patches or features per caption.
    lookup={i:j for j,i in enumerate(ids+vi)}; heads=torch.empty((len(pool),12,768)); avg=torch.empty((len(pool),768)); found=set(); maps={}
    for path in paths:
        data=load(path)
        for im in data['images']:
            i=int(im['id'])
            if i not in lookup: continue
            if i in found: raise ValueError(f'Duplicate DINO feature {i} across supplied caches')
            h=torch.as_tensor(im['disentangled_self_attn']).float().reshape(-1,768); g=torch.as_tensor(im['avg_self_attn_out']).float().reshape(-1)
            if h.shape!=(12,768) or g.shape!=(768,) or not torch.isfinite(h).all() or not torch.isfinite(g).all(): raise ValueError(f'Bad DINO feature shapes/values for {i}')
            j=lookup[i]; heads[j]=h; avg[j]=g; found.add(i)
            if i in vi and 'self_attn_maps' in im: maps[i]=torch.as_tensor(im['self_attn_maps']).cpu()
        del data
    if found!=set(lookup): raise ValueError(f'Missing DINO IDs: {sorted(set(lookup)-found)[:20]}')
    model,_=clip.load('ViT-B/16',device=a.device); model.eval()
    counts=[len(r['candidates']) for r in pool]; offsets=np.cumsum([0]+counts); text=torch.empty((int(offsets[-1]),512),dtype=torch.float32); pending=[]; offset=0
    def flush():
        nonlocal offset
        if not pending: return
        with torch.no_grad(): result=model.encode_text(clip.tokenize(pending,truncate=False).to(a.device)).float().cpu()
        if result.shape!=(len(pending),512) or not torch.isfinite(result).all(): raise ValueError('Bad CLIP feature')
        text[offset:offset+len(pending)]=result; offset+=len(pending); pending.clear()
    for r in pool:
        for c in r['candidates']:
            pending.append(c['text'])
            if len(pending)==a.clip_batch: flush()
    flush(); assert offset==len(text)
    save({'image_ids':ids+vi,'ntrain':len(ids),'heads':heads,'avg':avg,'text':text,'offsets':offsets.tolist(),'val_maps':maps},work/'cache.pth')
    print(f'Prepared {len(ids)} train + {len(vi)} val; {len(text)} CLIP features; {filtered} long combinations rejected')

def read_cache(out):
    work=Path(out)/'data'; c=load(work/'cache.pth'); pool=read(work/'pool.json')
    if [x['image_id'] for x in pool]!=c['image_ids']: raise ValueError('Pool/cache ID mismatch')
    if c['offsets'][-1]!=len(c['text']) or any(c['offsets'][i+1]-c['offsets'][i]!=len(r['candidates']) for i,r in enumerate(pool)): raise ValueError('Candidate cache offsets mismatch')
    return c,pool

class DCSData(Dataset):
    """Same sample dictionary as src.dataset.DinoClipDataset, five slots/image."""
    def __init__(self,c,pool,arm,seed,val=False):
        self.c=c; self.pool=pool; self.arm=arm; self.seed=seed; self.val=val
        self.start=c['ntrain'] if val else 0; self.end=len(pool) if val else c['ntrain']
        self.groups=[{s:[k for k,v in enumerate(r['candidates']) if v['size']==s] for s in (1,2,3)} for r in pool[self.start:self.end]]
        self.plan=None; self.set_epoch(0)
    def set_epoch(self,epoch):
        if self.plan is not None and (self.val or self.arm in ('raw','static_s3')): return
        self.plan=np.asarray([select(g,'raw' if self.val else self.arm,self.seed,epoch,self.pool[self.start+j]['image_id']) for j,g in enumerate(self.groups)],dtype=np.int64)
    def __len__(self): return (self.end-self.start)*5
    def __getitem__(self,idx):
        j,k=divmod(idx,5); i=self.start+j; pos=int(self.plan[j,k]); c=self.c
        return {'annotation':c['text'][c['offsets'][i]+pos], 'image':c['avg' if self.val else 'heads'][i], 'metadata':{'annotation_id':i*25+pos,'image_id':c['image_ids'][i]}}

def sampling_rows(ds,epochs,seed,sample_size):
    indices=sorted(random.Random(seed).sample(range(len(ds.groups)),min(sample_size,len(ds.groups))))
    used=np.zeros((len(ds.groups),25),dtype=bool); rows=[]
    sizes=np.zeros((len(ds.groups),25),dtype=np.int8)
    for j,g in enumerate(ds.groups):
        for size,ks in g.items(): sizes[j,ks]=size
    num_candidates=int((sizes>0).sum())
    tri=torch.triu_indices(5,5,1)
    for ep in range(epochs):
        ds.set_epoch(ep); cisd=[]; coverage=[]; tokens=[]
        used[np.arange(len(ds.groups))[:,None],ds.plan]=True
        selected_sizes=sizes[np.arange(len(ds.groups))[:,None],ds.plan]; counts=np.bincount(selected_sizes.flatten(),minlength=4)
        for j in indices:
            i=ds.start+j; chosen=ds.plan[j].tolist(); cand=[ds.pool[i]['candidates'][k] for k in chosen]; f=ds.c['text'][[ds.c['offsets'][i]+k for k in chosen]]
            f=torch.nn.functional.normalize(f.float(),dim=-1); sim=f@f.T; cisd.append(float(1-sim[tri[0],tri[1]].clamp(-1,1).mean()))
            coverage.append(len(set(k for v in cand for k in v['indices']))/5); tokens.extend(v['tokens'] for v in cand)
        total=len(ds); rows.append({'epoch':ep+1,'single_ratio':counts[1]/total,'double_ratio':counts[2]/total,'triple_ratio':counts[3]/total,'mean_cisd':statistics.mean(cisd),'mean_raw_coverage':statistics.mean(coverage),'mean_tokens':statistics.mean(tokens),'candidate_utilization':int(used.sum())/num_candidates,'metric_images':len(indices)})
    return rows

def train(a):
    import yaml, importlib
    import src.train_util as tu
    out=Path(a.out)/'runs'/a.arm/f'seed_{a.seed}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'model.pth').exists(): raise FileExistsError(f'{out}/model.pth already exists')
    c,pool=read_cache(a.out); cfg=yaml.safe_load(Path(a.config).read_text()); tc=dict(cfg['train'])
    if a.epochs is not None: tc['num_epochs']=a.epochs
    if a.batch_size is not None: tc['batch_size']=a.batch_size
    if min(tc['num_epochs'],tc['batch_size'])<1: raise ValueError('Invalid training config')
    tu.set_seed(a.seed); mc=cfg['model']; cls=getattr(importlib.import_module('src.model'),mc.get('model_class','ProjectionLayer')); model=cls.from_config(mc).to(a.device)
    ds=DCSData(c,pool,a.arm,a.seed); val=DCSData(c,pool,'raw',a.seed,val=True)
    dump({'arm':a.arm,'seed':a.seed,'train_cfg':tc,'model_cfg':mc,'optimizer':a.optimizer,'scheduler':a.scheduler,'weight_decay':a.weight_decay,'warmup':a.warmup,'samples_per_epoch':len(ds),'val_samples':len(val),'batch_policy':'original annotation-level random shuffle; same-image false negatives not changed'},out/'config.json')
    original=tu.train
    def epoch_train(model,train_dataloader,*args,**kwargs):
        if train_dataloader.dataset is not ds: raise RuntimeError('Unexpected training dataset')
        if getattr(train_dataloader,'persistent_workers',False): raise RuntimeError('DCS requires non-persistent workers')
        ds.set_epoch(kwargs['n_epochs'])
        return original(model,train_dataloader,*args,**kwargs)
    tu.train=epoch_train
    try: model,tr,va=tu.do_train(model,ds,val,tc,seed=a.seed,optimizer_name=a.optimizer,weight_decay=a.weight_decay,scheduler_name=a.scheduler,warmup=a.warmup)
    finally: tu.train=original
    write_csv(out/'losses.csv',[{'epoch':i+1,'train_loss':float(x),'val_loss':float(y)} for i,(x,y) in enumerate(zip(tr,va))]); save(model.state_dict(),out/'model.pth'); print(f'Saved {out}/model.pth')

def analysis(a):
    if a.sample_size<1: raise ValueError('sample-size must be positive')
    c,pool=read_cache(a.out)
    for arm in a.arms.split():
        if arm not in ARMS: raise ValueError(arm)
        for seed in map(int,a.seeds.split()):
            out=Path(a.out)/'runs'/arm/f'seed_{seed}'; config=read(out/'config.json'); ds=DCSData(c,pool,arm,seed); rows=sampling_rows(ds,config['train_cfg']['num_epochs'],a.analysis_seed,a.sample_size); write_csv(out/'sampling.csv',rows)
            print(arm,seed,'sampling analysis:',out/'sampling.csv')

def entropy(h,n):
    return -sum((v/len(h))*math.log(v/len(h)) for v in Counter(h).values())/math.log(n) if n>1 else 0.

def head(a):
    from experiments.Caption_Head_Visualization.core import compute_matches
    from experiments.Caption_Head_Visualization.run import load_projector
    c,pool=read_cache(a.out); out=Path(a.out)/'head_analysis'; out.mkdir(parents=True,exist_ok=True)
    vi=list(range(c['ntrain'],len(pool))); rng=random.Random(a.head_seed)
    if a.head_images<1 or len(vi)<a.head_images: raise ValueError('Validation set too small for fixed head probe')
    chosen=sorted(rng.sample(vi,a.head_images)); manifest={'image_ids':[c['image_ids'][i] for i in chosen],'seed':a.head_seed,'num_images':a.head_images,'captions':'same five raw captions for all weights'}
    mp=out/'manifest.json'
    if mp.exists() and read(mp)!=manifest: raise ValueError('Head manifest changed; use fresh --out or restore original parameters')
    dump(manifest,mp); summaries=[]; image_rows=[]; cap_rows=[]; usages=[]
    for arm in a.arms.split():
        for seed in map(int,a.seeds.split()):
            run=Path(a.out)/'runs'/arm/f'seed_{seed}'; weight=run/'model.pth'; p=load_projector(Path(a.config),weight,a.device); rows=[]; allh=[]
            for i in chosen:
                j=c['offsets'][i]; iid=c['image_ids'][i]; scores=compute_matches(p,c['text'][j:j+5],c['heads'][i],device=a.device); h=scores['best_heads'].tolist(); allh.extend(h); u=len(set(h)); patch=None
                if iid in c['val_maps']:
                    m=c['val_maps'][iid].float().reshape(12,-1); mask=torch.zeros(m.shape[-1],dtype=torch.bool); k=max(1,math.ceil(.1*m.shape[-1])); mask[m[sorted(set(h))].topk(k,dim=-1).indices.flatten()]=True; patch=float(mask.float().mean())
                row={'arm':arm,'seed':seed,'image_id':iid,'unique_heads':u,'head_coverage':u/12,'entropy_norm5':entropy(h,5),'top1_cosine':float(scores['top1_scores'].mean()),'margin':float(scores['margins'].mean()),'patch_union_top10':patch,'heads_1based':','.join(str(x+1) for x in sorted(set(h)))}; rows.append(row); image_rows.append(row)
                for k,x in enumerate(h): cap_rows.append({'arm':arm,'seed':seed,'image_id':iid,'caption_index':k,'caption':pool[i]['raw_captions'][k],'head':x+1,'top1':float(scores['top1_scores'][k]),'margin':float(scores['margins'][k]),'all_cosines':json.dumps(scores['similarities'][k].tolist())})
            counts=Counter(allh); summary={'arm':arm,'seed':seed,'num_images':len(rows),'num_matches':len(allh),'global_unique_heads':len(counts),'global_entropy_norm12':entropy(allh,12),'std_unique_heads':statistics.stdev([r['unique_heads'] for r in rows]) if len(rows)>1 else 0}
            for k in ('unique_heads','head_coverage','entropy_norm5','top1_cosine','margin','patch_union_top10'):
                vals=[r[k] for r in rows if r[k] is not None]; summary['mean_'+k]=statistics.mean(vals) if vals else None
            summaries.append(summary); print(summary)
            for h in range(12): usages.append({'arm':arm,'seed':seed,'head':h+1,'count':counts[h],'fraction':counts[h]/len(allh)})
            del p
    write_csv(out/'weight_summary.csv',summaries); write_csv(out/'per_image.csv',image_rows); write_csv(out/'per_caption.csv',cap_rows); write_csv(out/'head_usage.csv',usages)
    # Paired comparison on exactly the same held-out images.
    baseline={(r['seed'],r['image_id']):r['unique_heads'] for r in image_rows if r['arm']=='raw'}
    write_csv(out/'paired_delta.csv',[{'arm':r['arm'],'seed':r['seed'],'image_id':r['image_id'],'delta_unique_heads':r['unique_heads']-baseline[(r['seed'],r['image_id'])]} for r in image_rows if r['arm']!='raw' and (r['seed'],r['image_id']) in baseline])
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4)); labels=[f"{r['arm']}/{r['seed']}" for r in summaries]; ax.bar(labels,[r['mean_unique_heads'] for r in summaries]); ax.set_ylim(0,5); ax.set_ylabel('Mean unique heads per image'); ax.tick_params(axis='x',rotation=45); fig.tight_layout(); fig.savefig(out/'unique_heads.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,max(3,len(labels)*.45))); mat=np.array([[r['fraction'] for r in usages if r['arm']==s['arm'] and r['seed']==s['seed']] for s in summaries]); im=ax.imshow(mat,aspect='auto'); ax.set_yticks(range(len(labels)),labels); ax.set_xticks(range(12),range(1,13)); ax.set_xlabel('Head'); fig.colorbar(im,ax=ax,label='Selection fraction'); fig.tight_layout(); fig.savefig(out/'head_usage.png',dpi=160); plt.close(fig)

def summary(a):
    root=Path(a.out); rows=[]; benches=('voc20','context59','coco_stuff','ade20k')
    for arm in a.arms.split():
        for seed in map(int,a.seeds.split()):
            run=root/'runs'/arm/f'seed_{seed}'
            for pamr in (0,1):
                for bench in benches:
                    p=run/'seg'/f'pamr_{pamr}'/bench/'metrics.json'
                    if not p.exists(): continue
                    r=read(p); rows.append({'arm':arm,'seed':seed,'pamr':pamr,'benchmark':bench,'miou':float(r['miou']),'evaluator_task':r['benchmark']})
    base={(r['seed'],r['pamr'],r['benchmark']):r['miou'] for r in rows if r['arm']=='raw'}
    for r in rows:
        b=base.get((r['seed'],r['pamr'],r['benchmark'])); r['delta_vs_raw']=r['miou']-b if b is not None else None
    groups=defaultdict(list)
    for r in rows: groups[(r['arm'],r['pamr'],r['benchmark'])].append(r['miou'])
    means=[{'arm':k[0],'pamr':k[1],'benchmark':k[2],'n':len(v),'mean_miou':statistics.mean(v),'std_miou':statistics.stdev(v) if len(v)>1 else None} for k,v in groups.items()]
    write_csv(root/'summary'/'seg_per_seed.csv',rows); write_csv(root/'summary'/'seg_mean_std.csv',means); print(f'{len(rows)} seg results collected; missing results not imputed')

def main():
    os.chdir(ROOT); p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    def common(name):
        q=sub.add_parser(name); q.add_argument('--out',default=str(BASE)); return q
    q=common('prepare'); q.add_argument('--captions',required=True); q.add_argument('--images',required=True); q.add_argument('--val-captions'); q.add_argument('--val-images-root'); q.add_argument('--limit',type=int,default=0); q.add_argument('--val-images',type=int,default=500); q.add_argument('--split-seed',type=int,default=123); q.add_argument('--dino-features',nargs='+'); q.add_argument('--device',default='cuda'); q.add_argument('--clip-batch',type=int,default=256); q.add_argument('--dino-batch',type=int,default=8); q.add_argument('--attn-maps',action='store_true')
    q=common('train'); q.add_argument('--arm',choices=ARMS,required=True); q.add_argument('--seed',type=int,default=123); q.add_argument('--config',default=CFG); q.add_argument('--epochs',type=int); q.add_argument('--batch-size',type=int); q.add_argument('--device',default='cuda'); q.add_argument('--optimizer',choices=['Adam','AdamW'],default='Adam'); q.add_argument('--scheduler',choices=['linear','cosine'],default='linear'); q.add_argument('--warmup',type=int,default=0); q.add_argument('--weight-decay',type=float,default=.05)
    for name in ('analysis','head','summary'):
        q=common(name); q.add_argument('--arms',default=' '.join(ARMS)); q.add_argument('--seeds',default='123')
        if name=='analysis': q.add_argument('--analysis-seed',type=int,default=123); q.add_argument('--sample-size',type=int,default=500)
        if name=='head': q.add_argument('--head-seed',type=int,default=20261203); q.add_argument('--head-images',type=int,default=50); q.add_argument('--device',default='cuda'); q.add_argument('--config',default=CFG)
    a=p.parse_args(); {'prepare':prepare,'train':train,'analysis':analysis,'head':head,'summary':summary}[a.cmd](a)
if __name__=='__main__': main()
