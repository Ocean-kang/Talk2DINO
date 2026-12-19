#!/usr/bin/env python3
"""HCR: build all-caption caches, mine fixed head pairs, and reuse Talk2DINO training."""
import argparse
import collections
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / 'outputs/full_mscoco14_hcr'


def load(p):
    return torch.load(p, map_location='cpu', weights_only=False)


def save(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    torch.save(obj, tmp); tmp.replace(p)


def report(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def run(*args):
    print('+', *args, flush=True)
    subprocess.run([sys.executable, *map(str,args)], check=True, cwd=ROOT)


def prepare(a):
    out = a.out/'work'; out.mkdir(parents=True, exist_ok=True)
    for split in ('train','val'):
        path = out/f'{split}.pth'
        ann = Path(getattr(a, split+'_ann')) if getattr(a,split+'_ann') else Path(a.coco_root)/'annotations'/f'captions_{split}2014.json'
        obj = json.loads(ann.read_text())
        images = obj['images']; anns = obj['annotations']
        ids = {int(i['id']) for i in images}
        assert len(ids)==len(images) and len({int(t['id']) for t in anns})==len(anns)
        assert {int(t['image_id']) for t in anns}==ids
        assert all(split+'2014' in i['file_name'] for i in images)
        assert all(isinstance(t['caption'],str) and t['caption'].strip() for t in anns)
        if not a.allow_subset:
            assert len(ids)=={'train':82783,'val':40504}[split], 'Not full COCO14 split'
        if path.exists() and not a.overwrite:
            meta = json.loads((out/f'{split}_source.json').read_text())
            if meta['annotation_sha256'] != digest(ann): raise ValueError('Annotation source changed; use a new run or OVERWRITE=1')
            print('Reusing',path); continue
        # Preserve all official caption IDs, including images with >5 captions.
        base = {'images':[{'id':int(i['id']),'file_name':i['file_name']} for i in images],
                'annotations':[{'id':int(t['id']),'image_id':int(t['image_id']),'caption':t['caption']} for t in anns]}
        feature = 'disentangled_self_attn' if split=='train' else 'avg_self_attn_out'
        shape = (12,768) if split=='train' else (768,)
        source = getattr(a,split+'_source')
        reused_text = 0
        if source:
            old=load(source); lookup={int(i['id']):i for i in old['images']}
            if len(lookup)!=len(old['images']) or not ids.issubset(lookup): raise ValueError('DINO source missing or duplicate image IDs')
            for i in base['images']:
                v=lookup[i['id']][feature]; assert tuple(v.shape)==shape, (i['id'],v.shape)
                i[feature]=v
                if split=='val' and 'disentangled_self_attn' in lookup[i['id']]:
                    i['disentangled_self_attn']=lookup[i['id']]['disentangled_self_attn']
            # reuse caption embeddings by exact (image_id, caption), never by synthesized ID
            tlookup={(int(t['image_id']),t.get('caption')):t['ann_feats'] for t in old.get('annotations',[]) if torch.is_tensor(t.get('ann_feats')) and tuple(t['ann_feats'].shape)==(512,)}
            for t in base['annotations']:
                v=tlookup.get((t['image_id'],t['caption']))
                if v is not None: t['ann_feats']=v; reused_text+=1
            del old,lookup,tlookup; gc.collect()
        else:
            p=out/f'{split}_base.pth'; d=out/f'{split}_dino.pth'; save(base,p); del base
            run('dino_extraction_v2.py','--ann_path',p,'--out_path',d,'--data_dir',a.coco_root,'--model','dinov2_vitb14_reg','--resize_dim',448,'--crop_dim',448,'--batch_size',a.dino_batch,'--extract_avg_self_attn','--extract_disentangled_self_attn')
            base=load(d); p.unlink(); d.unlink()
            # Keep only required features, not unnecessary duplicate cache fields.
            base['images']=[{k:i[k] for k in {'id','file_name',feature,'disentangled_self_attn'}} for i in base['images']]
        missing=[t for t in base['annotations'] if 'ann_feats' not in t]
        if missing:
            p=out/f'{split}_missing_text.pth'; q=out/f'{split}_encoded_text.pth'
            save({'images':[], 'annotations':missing},p)
            run('text_features_extraction.py','--ann_path',p,'--out_path',q,'--model','ViT-B/16','--batch_size',a.clip_batch)
            encoded={t['id']:t['ann_feats'] for t in load(q)['annotations']}
            assert len(encoded)==len(missing)
            for t in missing: t['ann_feats']=encoded[t['id']]
            p.unlink(); q.unlink()
        assert all(tuple(t['ann_feats'].shape)==(512,) for t in base['annotations'])
        save(base,path)
        report({'annotation_sha256':digest(ann),'annotation_file':str(ann.resolve()),'source':source,'images':len(images),'captions':len(anns),'reused_text':reused_text,'feature':feature},out/f'{split}_source.json')
        print('Prepared',path,len(images),len(anns),flush=True)
        del base,missing; gc.collect()
    tr=json.loads((out/'train_source.json').read_text()); va=json.loads((out/'val_source.json').read_text())
    report({'train':tr,'val':va},out/'audit.json')


class Bank(Dataset):
    """Equivalent to DinoClipDataset PTH path, but compact shared index tables."""
    def __init__(self,path,feature):
        d=load(path); ims=d['images']; anns=d['annotations']
        self.image_ids=torch.tensor([int(x['id']) for x in ims]); self.caption_ids=torch.tensor([int(t['id']) for t in anns])
        assert len(set(self.image_ids.tolist()))==len(ims) and len(set(self.caption_ids.tolist()))==len(anns)
        ids={int(i['id']):k for k,i in enumerate(ims)}
        self.src=torch.tensor([ids[int(t['image_id'])] for t in anns])
        self.v=torch.stack([i[feature] for i in ims]).float(); self.t=torch.stack([t['ann_feats'] for t in anns]); self.text=[t['caption'] for t in anns]
        assert self.t.ndim==2 and self.t.shape[1]==512 and self.v.shape[-1]==768
        assert all(torch.isfinite(x).all() for x in self.v.split(2048)) and all(torch.isfinite(x).all() for x in self.t.split(8192))
    def __len__(self): return len(self.t)
    def __getitem__(self,i):
        j=int(self.src[i]); return {'image':self.v[j],'annotation':self.t[i], 'metadata':{'image_id':self.image_ids[j],'annotation_id':self.caption_ids[i]}}


class Pairs(Dataset):
    def __init__(self,bank,rows,dynamic=False): self.bank=bank; self.rows=rows; self.dynamic=dynamic
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        im,h,cap=self.rows[i].tolist(); b=self.bank
        return {'image':b.v[im] if self.dynamic else b.v[im,h], 'annotation':b.t[cap], 'metadata':{'image_id':b.image_ids[im],'annotation_id':b.caption_ids[cap]}}


def config(a):
    c=yaml.safe_load((ROOT/'configs/vitb_mlp_infonce.yaml').read_text())
    m=c['model']; assert m.get('model_class','ProjectionLayer')=='ProjectionLayer' and m.get('alignment_strategy','max_score')=='max_score' and m.get('cosine',True) and not m.get('weight_attn_heads') and not m.get('starting_checkpoint')
    assert m.get('dino_embed_dim')==768 and m.get('clip_embed_dim',512)==512 and c['train']['ltype']=='infonce'
    return c


def make_model(a):
    from src.model import ProjectionLayer
    return ProjectionLayer.from_config(config(a)['model']).to(a.device)


def paths(a):
    return a.out/f'seed{a.seed}'


def banks(a):
    b=Bank(a.out/'work/train.pth','disentangled_self_attn'); v=Bank(a.out/'work/val.pth','avg_self_attn_out')
    assert b.v.ndim==3 and tuple(b.v.shape[1:])==(12,768) and v.v.ndim==2
    assert not set(b.image_ids.tolist()) & set(v.image_ids.tolist()), 'Train/val leakage'
    return b,v


def train(a):
    from src import train_util as u
    dest=paths(a); dest.mkdir(parents=True,exist_ok=True)
    arm=a.arm; epochs=a.baseline_epochs if arm=='baseline' else a.student_epochs
    output=dest/'weights'/f'{arm}.pth'; metrics=dest/f'{arm}_training.json'
    if output.exists() and not a.overwrite: raise FileExistsError(f'{output}; set OVERWRITE=1 to replace')
    b,v=banks(a); c=config(a); c['train'].update(num_epochs=epochs,save_best_model=False)
    if a.batch_size: c['train']['batch_size']=a.batch_size
    if arm=='baseline': dataset=b
    else:
        mined=load(dest/'pairs.pth')
        assert mined['teacher_sha256']==digest(dest/'weights/teacher.pth'), 'Stale pairs: rerun mine'
        assert mined['train_signature']==signature(a), 'Stale pairs: cache changed'
        raw=mined['raw']; pseudo=mined['pseudo']; rows=torch.cat([raw,pseudo])
        if arm=='raw_restart': rows=raw
        elif arm=='raw_step_matched':
            g=torch.Generator().manual_seed(a.seed); n=len(rows); reps=math.ceil(n/len(raw)); rows=raw[torch.cat([torch.randperm(len(raw),generator=g) for _ in range(reps)])[:n]]
        elif arm=='random':
            g=torch.Generator().manual_seed(a.seed); pseudo=pseudo.clone(); pseudo[:,2]=torch.randint(len(b),(len(pseudo),),generator=g); rows=torch.cat([raw,pseudo])
        dataset=Pairs(b,rows,dynamic=arm=='dynamic')
    u.set_seed(a.seed); model=make_model(a)
    if arm=='continue': model.load_state_dict(load(dest/'weights/teacher.pth'))
    # Exact original optimizer, criterion, DataLoader, schedule, epoch and validation loops.
    # Hook the epoch function solely for the exact teacher checkpoint and optional worker count.
    original=u.train; orig_loader=u.DataLoader
    def epoch_hook(*args,**kwargs):
        value=original(*args,**kwargs)
        if arm=='baseline' and kwargs['n_epochs']+1==a.teacher_epochs:
            save(model.state_dict(),dest/'weights/teacher.pth')
            print('Saved exact teacher epoch',a.teacher_epochs,flush=True)
        return value
    def loader(*args,**kwargs): kwargs['num_workers']=a.workers; return orig_loader(*args,**kwargs)
    u.train=epoch_hook; u.DataLoader=loader
    t=time.time()
    try: model,tr,va=u.do_train(model,dataset,v,c['train'],seed=a.seed,optimizer_name='Adam',scheduler_name='linear',warmup=0)
    finally: u.train=original; u.DataLoader=orig_loader
    save(model.state_dict(),output)
    report({'arm':arm,'seed':a.seed,'epochs':epochs,'samples_per_epoch':len(dataset),'optimizer_steps':math.ceil(len(dataset)/c['train']['batch_size'])*epochs,'seconds':time.time()-t,'train_loss':tr.tolist(),'val_loss':va.tolist(),'config':c,'train_signature':signature(a),'init':'teacher' if arm=='continue' else 'random','teacher_epoch':a.teacher_epochs if arm=='baseline' else None},metrics)


def signature(a):
    # Cache identity without repeatedly hashing multi-GB feature tensors.
    p=a.out/'work/train.pth'; s=p.stat()
    return [s.st_size,s.st_mtime_ns,digest(a.out/'work/train_source.json')]


@torch.no_grad()
def project(model,t,device,chunk=8192):
    return torch.cat([F.normalize(model.project_clip_txt(x.to(device)),dim=-1).cpu() for x in t.split(chunk)])


@torch.no_grad()
def raw_matches(bank,gallery,device,chunk=4096):
    raw=[]; scores=[]; margins=[]
    for start in range(0,len(bank),chunk):
        cap=torch.arange(start,min(start+chunk,len(bank))); im=bank.src[cap]; v=F.normalize(bank.v[im].to(device).float(),dim=-1); g=gallery[cap].to(device)
        # argmax matches original max_score (first index on ties).
        sim=(v*g[:,None]).sum(-1); vals=sim.topk(2,dim=-1).values; head=sim.argmax(-1).cpu()
        raw.append(torch.stack((im,head,cap),dim=1)); scores.append(vals[:,0].cpu()); margins.append((vals[:,0]-vals[:,1]).cpu())
    return torch.cat(raw),torch.cat(scores),torch.cat(margins)


@torch.no_grad()
def exact_search(q,g,qchunk=256,gchunk=32768):
    """Full-gallery top-2, bounded temporary memory; both inputs normalized."""
    assert len(g)>=2
    all_i=[]; all_s=[]
    for x in q.split(qchunk):
        best=torch.full((len(x),2),-float('inf'),device=x.device); ids=torch.full((len(x),2),-1,dtype=torch.long,device=x.device)
        for j,y in enumerate(g.split(gchunk)):
            s=x@y.T; v,i=s.topk(min(2,len(y)),dim=-1); i=i+j*gchunk
            merged=torch.cat([best,v],dim=-1); index=torch.cat([ids,i],dim=-1); best,k=merged.topk(2,dim=-1); ids=index.gather(1,k)
        all_i.append(ids.cpu()); all_s.append(best.cpu())
    return torch.cat(all_i),torch.cat(all_s)


@torch.no_grad()
def mine(a):
    dest=paths(a); teacher=dest/'weights/teacher.pth'; output=dest/'pairs.pth'
    if output.exists() and not a.overwrite: raise FileExistsError(f'{output}; set OVERWRITE=1 to replace')
    baseline=json.loads((dest/'baseline_training.json').read_text())
    assert baseline['train_signature']==signature(a), 'Baseline was trained on a different cache; retrain'
    assert baseline['teacher_epoch']==a.teacher_epochs, 'Teacher epoch mismatch'
    b=Bank(a.out/'work/train.pth','disentangled_self_attn'); model=make_model(a); model.load_state_dict(load(teacher)); model.eval()
    gallery=project(model,b.t,a.device); raw,raw_score,raw_margin=raw_matches(b,gallery,a.device)
    covered=torch.zeros((len(b.v),12),dtype=torch.bool); covered[raw[:,0],raw[:,1]]=True
    queries=(~covered).nonzero(); print('Gallery',len(gallery),'uncovered',len(queries),flush=True)
    g=gallery.to(a.device); indices=[]; scores=[]; consistency=[]; search_start=time.time()
    # Gallery on GPU, only query chunks transferred. No NxM matrix retained.
    for k in range(0,len(queries),a.query_batch):
        x=queries[k:k+a.query_batch]; v=F.normalize(b.v[x[:,0],x[:,1]].to(a.device).float(),dim=-1)
        if a.search=='faiss':
            if k==0:
                import faiss
                idx=faiss.IndexFlatIP(g.shape[1]); idx.add(gallery.numpy())
                if str(a.device).startswith('cuda'):
                    if not hasattr(faiss,'StandardGpuResources'): raise RuntimeError('FAISS GPU unavailable; use SEARCH=torch')
                    resources=faiss.StandardGpuResources(); idx=faiss.index_cpu_to_gpu(resources,torch.device(a.device).index or 0,idx)
            ss,ii=idx.search(v.cpu().numpy(),2); i=torch.from_numpy(ii).long(); s=torch.from_numpy(ss)
        else: i,s=exact_search(v,g,a.query_batch,a.gallery_batch)
        indices.append(i[:,0]); scores.append(s)
        all_heads=F.normalize(b.v[x[:,0]].to(a.device).float(),dim=-1); selected=(all_heads*g[i[:,0].to(a.device),None]).sum(-1).argmax(-1).cpu(); consistency.append(selected==x[:,1])
        if k//a.query_batch%100==0: print(f'Mined {min(k+a.query_batch,len(queries))}/{len(queries)}',flush=True)
    cap=torch.cat(indices); s=torch.cat(scores); reverse=torch.cat(consistency); pseudo=torch.cat([queries,cap[:,None]],dim=1)
    save({'raw':raw,'pseudo':pseudo,'raw_scores':raw_score,'raw_margins':raw_margin,'pseudo_scores':s[:,0],'pseudo_margins':s[:,0]-s[:,1],'reverse_consistent':reverse,'image_ids':b.image_ids,'caption_ids':b.caption_ids,'caption_source_rows':b.src,'teacher_sha256':digest(teacher),'train_signature':signature(a)},output)
    save({'projected':gallery,'caption_ids':b.caption_ids,'source_image_ids':b.image_ids[b.src]},dest/'gallery.pth')
    raw_counts=covered.sum(1); reuse=torch.bincount(cap,minlength=len(b)); final=covered.clone(); final[pseudo[:,0],pseudo[:,1]]=True
    report({'raw':len(raw),'pseudo':len(pseudo),'total':len(raw)+len(pseudo),'images':len(b.v),'gallery':len(gallery),'raw_unique_heads_mean':raw_counts.float().mean().item(),'raw_head_count_histogram':torch.bincount(raw_counts,minlength=13).tolist(),'assignment_coverage':final.float().mean().item(),'cross_image_ratio':(b.src[cap]!=queries[:,0]).float().mean().item(),'reverse_consistency':reverse.float().mean().item(),'pseudo_score_mean':s[:,0].mean().item(),'pseudo_margin_mean':(s[:,0]-s[:,1]).mean().item(),'unique_retrieved_captions':int((reuse>0).sum()),'max_caption_reuse':int(reuse.max()),'raw_head_usage':torch.bincount(raw[:,1],minlength=12).tolist(),'pseudo_head_usage':torch.bincount(pseudo[:,1],minlength=12).tolist(),'retrieval_seconds':time.time()-search_start,'search':a.search},dest/'mining_summary.json')
    # Deterministic audit subset, plus complete indexed PTH manifest.
    with (dest/'retrieval_audit.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['image_id','head_id_zero_based','caption_id','source_image_id','caption','score','margin','reverse_consistent'])
        sample=torch.randperm(len(pseudo),generator=torch.Generator().manual_seed(a.seed))[:min(500,len(pseudo))]
        for k in sample.tolist():
            im,h,j=pseudo[k].tolist(); w.writerow([int(b.image_ids[im]),h,int(b.caption_ids[j]),int(b.image_ids[b.src[j]]),b.text[j],float(s[k,0]),float(s[k,0]-s[k,1]),bool(reverse[k])])


def analyze(a):
    # Val head features optional; raw baseline validation continues to use avg feature.
    p=a.out/'work/val.pth'; d=load(p)
    if not all('disentangled_self_attn' in i for i in d['images']):
        raise ValueError('Val head cache absent; rerun prepare with a source containing val heads (see README)')
    del d
    b=Bank(p,'disentangled_self_attn'); model=make_model(a); model.load_state_dict(load(paths(a)/'weights'/f'{a.arm}.pth')); model.eval()
    g=project(model,b.t,a.device); r,s,m=raw_matches(b,g,a.device); coverage=torch.zeros((len(b.v),12),dtype=torch.bool); coverage[r[:,0],r[:,1]]=True
    cnt=coverage.sum(1); usage=torch.bincount(r[:,1],minlength=12).float(); prob=usage/usage.sum()
    report({'unique_heads_mean':cnt.float().mean().item(),'coverage':coverage.float().mean().item(),'head_usage':usage.tolist(),'head_entropy':float(-(prob*prob.clamp_min(1e-12).log()).sum()),'score_mean':s.mean().item(),'margin_mean':m.mean().item()},paths(a)/f'{a.arm}_head_eval.json')


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','train','mine','analyze']); p.add_argument('--out',type=Path,default=OUT); p.add_argument('--seed',type=int,default=123); p.add_argument('--device',default='cuda:0'); p.add_argument('--arm',choices=['teacher','baseline','hcr','raw_restart','raw_step_matched','random','continue','dynamic'],default='hcr'); p.add_argument('--overwrite',action='store_true'); p.add_argument('--allow-subset',action='store_true'); p.add_argument('--coco-root',default='data/coco2014'); p.add_argument('--train-ann'); p.add_argument('--val-ann'); p.add_argument('--train-source'); p.add_argument('--val-source'); p.add_argument('--dino-batch',type=int,default=8); p.add_argument('--clip-batch',type=int,default=256); p.add_argument('--teacher-epochs',type=int,default=100); p.add_argument('--baseline-epochs',type=int,default=150); p.add_argument('--student-epochs',type=int,default=50); p.add_argument('--batch-size',type=int,default=0); p.add_argument('--workers',type=int,default=8); p.add_argument('--query-batch',type=int,default=256); p.add_argument('--gallery-batch',type=int,default=32768); p.add_argument('--search',choices=['torch','faiss'],default='torch'); a=p.parse_args(); a.out=a.out.resolve(); assert (ROOT/'outputs').resolve() in a.out.parents, 'All outputs must stay under outputs/'; assert 0<a.teacher_epochs<=a.baseline_epochs and a.student_epochs>0
    if a.stage=='train' and a.arm=='teacher': p.error('Teacher is saved during baseline training')
    if a.stage in ('train','mine','analyze') and a.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    globals()[a.stage](a)


if __name__=='__main__': main()
