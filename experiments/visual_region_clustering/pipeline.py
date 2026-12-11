#!/usr/bin/env python3
"""Isolated Talk2DINO VRC pipeline; runs native extractors, trainer, evaluator."""
import argparse, csv, hashlib, json, math, os, random, re, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch

from regions import METHODS, generate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
# Reuse the prior experiment's image resolution, not its all-caption-arm validator.
import importlib
previous = importlib.import_module("experiments.5k_rich_diversity.prepare")

BENCH = {'voc20':('voc','voc'), 'context59':('context','context'),
         'coco_stuff':('stuff','stuff'), 'ade20k':('ade','ade')}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(path)

def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); torch.save(obj,tmp); tmp.replace(path)

def load(path): return previous.torch_load(path)

def fixed(path,obj):
    if path.exists() and read(path)!=obj:
        raise RuntimeError(f'Configuration/data changed: {path}. Use a new OUT_ROOT or CAPTION_TAG.')
    write(path,obj)

def link(path,target):
    path=Path(path); target=Path(target).resolve()
    if path.is_symlink():
        if path.resolve()!=target: raise RuntimeError(f'Stale symlink: {path}')
    elif path.exists():
        raise RuntimeError(f'Expected symlink, found existing path: {path}')
    else:
        path.parent.mkdir(parents=True,exist_ok=True); path.symlink_to(target)

def run(args, log, cwd=ROOT):
    log=Path(log); log.parent.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy(); env['PYTHONPATH']=str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
    # Avoid the torch 2.6 default weights_only change in native scripts.
    env.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD','1')
    print('[RUN]', ' '.join(map(str,args)),flush=True)
    with open(log,'w',encoding='utf-8') as f:
        with subprocess.Popen([str(x) for x in args],cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,errors='replace') as proc:
            for line in proc.stdout:
                print(line,end='',flush=True); f.write(line); f.flush()
            rc=proc.wait()
    if rc: raise RuntimeError(f'Command failed ({rc}); see {log}')

def tag_ok(tag):
    if not re.fullmatch(r'[A-Za-z0-9_]+',tag): raise ValueError('CAPTION_TAG must be alphanumeric/underscore')
    return tag

def get_manifest(out): return read(out/'work/manifest.json')

def prepare_data(a,out):
    src=Path(a.captions).resolve(); data=read(src)
    if not isinstance(data,list): raise ValueError('Expected list of {image_id, <caption field>: [5 captions]}')
    records={}
    for row in data:
        i=int(row['image_id']); caps=row.get(a.caption_field)
        if i in records or not isinstance(caps,list) or len(caps)!=5 or not all(isinstance(c,str) and c.strip() for c in caps):
            raise ValueError(f'Duplicate image or invalid five captions for id={i}, field={a.caption_field}')
        records[i]=[c.strip() for c in caps]
    ids=sorted(records)
    if len(ids)!=a.expected_images or not 0<a.val_images<len(ids): raise ValueError('Unexpected image count or validation size')
    if not 0<a.shard_size or not 0<=a.analysis_images<=a.val_images: raise ValueError('Invalid shard/analysis size')
    shuffled=ids.copy(); random.Random(a.split_seed).shuffle(shuffled)
    val=sorted(shuffled[:a.val_images]); val_set=set(val)
    analysis=sorted(random.Random(a.split_seed).sample(val,a.analysis_images))
    images=[]
    for i in ids:
        source=previous.resolve_image(Path(a.data_dir),i)
        name=f'COCO_train2014_{i:012d}.jpg'
        stat=source.stat()
        images.append({'id':i,'file_name':name,'source':str(source),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns})
    manifest={'images':images,'val_ids':val,'analysis_ids':analysis,'split_seed':a.split_seed,'shard_size':a.shard_size,'crop_dim':448,'model':'dinov2_vitb14_reg'}
    fixed(out/'work/manifest.json',manifest)
    for row in images:
        link(out/'work/images/train2014'/row['file_name'],row['source'])
    cdir=out/'captions'/tag_ok(a.caption_tag)
    anns=[{'id':i*10+j,'image_id':i,'caption':c} for i in ids for j,c in enumerate(records[i])]
    fixed(cdir/'captions.json',anns)
    fixed(cdir/'metadata.json',{'caption_field':a.caption_field,'caption_content_sha256':sha(cdir/'captions.json'),'manifest_sha256':sha(out/'work/manifest.json'),'num_images':len(ids),'captions_per_image':5})
    if not (cdir/'annotations.pth').exists():
        save(cdir/'annotations.pth',{'images':[{'id':r['id'],'file_name':r['file_name']} for r in images],'annotations':anns})
    print(f'[PREPARE] {len(ids)-len(val_set)} train, {len(val_set)} val; {len(anns)} captions; tag={a.caption_tag}')

def extract_regions(a,out):
    manifest=get_manifest(out); images=manifest['images']; selected=set(manifest['analysis_ids'])
    if a.spatial_weight<0 or a.iterations<1: raise ValueError('Invalid clustering settings')
    if a.region_device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable for region clustering')
    torch.set_num_threads(a.cpu_threads)
    cfg={'manifest_sha256':sha(out/'work/manifest.json'),'spatial_weight':a.spatial_weight,'iterations':a.iterations,'region_seed':a.region_seed,'region_device':a.region_device,'algorithm_version':2,'K':12}
    fixed(out/'work/region_config.json',cfg)
    shard_size=manifest['shard_size']; sdir=out/'work/shards'; sdir.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(images),shard_size):
        n=start//shard_size; prefix=sdir/f'{n:04d}'
        base=Path(str(prefix)+'_base.pth'); dense=Path(str(prefix)+'_dense.pth'); pack=Path(str(prefix)+'_regions.pth')
        batch=images[start:start+shard_size]; wanted=[int(r['id']) for r in batch]
        if pack.exists():
            existing=load(pack)
            if [r['id'] for r in existing]!=wanted or any(not all(m in r['regions'] for m in METHODS) for r in existing): raise RuntimeError(f'Invalid cached regions {pack}')
            print('[SKIP]',pack); continue
        save(base,{'images':[{'id':r['id'],'file_name':r['file_name']} for r in batch],'annotations':[]})
        if not dense.exists():
            tmp=Path(str(dense)+'.tmp')
            run([sys.executable,'-u',ROOT/'dino_extraction_v2.py','--ann_path',base,'--data_dir',out/'work/images','--out_path',tmp,'--model','dinov2_vitb14_reg','--resize_dim','448','--crop_dim','448','--batch_size',a.dino_batch_size,'--extract_avg_self_attn','--extract_disentangled_self_attn','--extract_patch_tokens','--extract_self_attn_maps'],out/f'logs/dino/{n:04d}.log')
            tmp.replace(dense)
        data=load(dense); rows=data['images']
        if [int(r['id']) for r in rows]!=wanted: raise RuntimeError(f'DINO ID/order mismatch {dense}')
        output=[]
        for idx,row in enumerate(rows):
            i=int(row['id']); x=row['patch_tokens']; h=w=32
            v5=row['disentangled_self_attn']; avg=row['avg_self_attn_out']; attn=row['self_attn_maps']
            if v5.shape!=(12,768) or avg.shape!=(768,) or attn.shape!=(12,1024) or not all(torch.isfinite(v).all() for v in (v5,avg,attn)):
                raise ValueError(f'Bad native features: {i}')
            if not torch.allclose(attn.float().sum(-1),torch.ones(12),atol=1e-3): raise ValueError(f'Unexpected native attention map normalization: {i}')
            parts=generate(x,h,w,(a.region_seed+i)%(2**63-1),a.spatial_weight,a.iterations,a.region_device)
            item={'id':i,'file_name':row['file_name'],'regions':{m:parts[m][0] for m in parts},'avg_self_attn_out':avg.clone(),'labels':{m:parts[m][1] for m in parts}}
            item['regions']['V5']=v5.clone() # bit-identical native head vectors
            if i in selected: item['head_maps']=attn.clone()
            output.append(item)
            if (idx+1)%50==0: print(f'[REGIONS] shard={n} {idx+1}/{len(rows)}',flush=True)
        save(pack,output)
        if not a.keep_dense: dense.unlink()
        del data,rows,output
        if a.region_device.startswith('cuda'): torch.cuda.empty_cache()
    print('[REGIONS] complete')

def load_regions(out):
    manifest=get_manifest(out); paths=sorted((out/'work/shards').glob('*_regions.pth'))
    if not paths: raise RuntimeError('Run region extraction first')
    rows={}
    for path in paths:
        for row in load(path):
            i=int(row['id'])
            if i in rows: raise ValueError(f'Duplicate cached image ID {i}')
            for m in METHODS:
                v=row['regions'][m]
                if v.shape!=(12,768) or not torch.isfinite(v).all() or (v.float().norm(dim=-1)==0).any(): raise ValueError(f'Invalid features {i}/{m}')
                if m!='V5':
                    lab=row['labels'][m].long()
                    if lab.shape!=(1024,) or lab.min()<0 or lab.max()>=12 or (torch.bincount(lab,minlength=12)==0).any(): raise ValueError(f'Invalid labels {i}/{m}')
            rows[i]=row
    if set(rows)!={r['id'] for r in manifest['images']}: raise ValueError('Incomplete region cache')
    return manifest,rows

def build(a,out):
    cdir=out/'captions'/tag_ok(a.caption_tag); raw=cdir/'annotations.pth'; clip=cdir/'clip.pth'
    meta=read(cdir/'metadata.json')
    if meta['manifest_sha256']!=sha(out/'work/manifest.json') or meta['caption_content_sha256']!=sha(cdir/'captions.json'): raise RuntimeError('Caption manifest mismatch')
    dest=out/'features'/a.caption_tag
    if (dest/'audit_report.json').exists():
        audit_features(out,a.caption_tag)
        print('[SKIP] audited feature files already exist:',dest)
        return
    manifest,regions=load_regions(out)
    if not clip.exists():
        tmp=Path(str(clip)+'.tmp')
        run([sys.executable,'-u',ROOT/'text_features_extraction.py','--ann_path',raw,'--out_path',tmp,'--model','ViT-B/16','--batch_size',a.clip_batch_size],out/f'logs/clip/{a.caption_tag}.log')
        tmp.replace(clip)
    data=load(clip); anns=data['annotations']; expected=read(cdir/'captions.json')
    if [{k:r[k] for k in ('id','image_id','caption')} for r in anns]!=expected: raise ValueError('CLIP caption IDs/order/content mismatch')
    if any(r['ann_feats'].shape!=(512,) or not torch.isfinite(r['ann_feats']).all() for r in anns): raise ValueError('Invalid CLIP vectors')
    val_ids=set(manifest['val_ids']); train_ids=sorted(set(regions)-val_ids)
    val_anns=[r for r in anns if r['image_id'] in val_ids]; train_anns=[r for r in anns if r['image_id'] not in val_ids]
    if Counter(r['image_id'] for r in anns)!=Counter({i:5 for i in regions}): raise ValueError('Caption ID mismatch')
    dest=out/'features'/a.caption_tag; dest.mkdir(parents=True,exist_ok=True)
    audit={'status':'ok','train_images':len(train_ids),'val_images':len(val_ids),'train_captions':len(train_anns),'val_captions':len(val_anns),'methods':list(METHODS),'caption_sha256':sha(cdir/'captions.json'),'region_config_sha256':sha(out/'work/region_config.json'),'validation':'native avg_self_attn_out, shared across V1–V5','files':{}}
    # Exact same validation protocol as original train.py. No region-dependent validation.
    save(dest/'val_shared.pth',{'images':[{'id':i,'file_name':regions[i]['file_name'],'avg_self_attn_out':regions[i]['avg_self_attn_out']} for i in sorted(val_ids)],'annotations':val_anns})
    for m in METHODS:
        p=dest/f'train_{m}.pth'
        save(p,{'images':[{'id':i,'file_name':regions[i]['file_name'],'disentangled_self_attn':regions[i]['regions'][m]} for i in train_ids],'annotations':train_anns})
    for p in [dest/'val_shared.pth']+[dest/f'train_{m}.pth' for m in METHODS]: audit['files'][p.name]=sha(p)
    write(dest/'audit_report.json',audit)
    print('[AUDIT] PASS',dest/'audit_report.json')

def config_snapshot(a,out):
    src=Path(a.config).resolve(); dst=out/'configs/vitb_mlp_infonce.yaml'
    import yaml
    cfg=yaml.safe_load(src.read_text()); model=cfg['model']; tr=cfg['train']
    if model.get('model_class','ProjectionLayer')!='ProjectionLayer' or model.get('dino_embed_dim')!=768 or model.get('clip_embed_dim',512)!=512 or model.get('alignment_strategy','max_score')!='max_score' or not model.get('cosine',True) or model.get('weight_attn_heads') is not None or model.get('starting_checkpoint') is not None or tr.get('ltype')!='infonce':
        raise ValueError('Only native 768-d ProjectionLayer max_score cosine InfoNCE without warm-start is supported')
    if dst.exists() and dst.read_bytes()!=src.read_bytes(): raise RuntimeError('Training config changed; use a new OUT_ROOT')
    dst.parent.mkdir(parents=True,exist_ok=True); dst.write_bytes(src.read_bytes())
    return dst

def name(tag,m,seed): return f'vitb_mlp_infonce_vrc_{tag}_{m.lower()}_s{seed}'

def audit_features(out,tag):
    dest=out/'features'/tag; audit=read(dest/'audit_report.json')
    if audit['status']!='ok': raise ValueError('Feature audit failed')
    if read(out/'work/region_config.json')['manifest_sha256']!=sha(out/'work/manifest.json'): raise ValueError('Stale image manifest')
    if audit['caption_sha256']!=sha(out/'captions'/tag/'captions.json') or audit['region_config_sha256']!=sha(out/'work/region_config.json'): raise ValueError('Stale feature audit')
    for f,digest in audit['files'].items():
        if sha(dest/f)!=digest: raise ValueError(f'Feature file changed: {f}')
    return dest

def train(a,out):
    tag=tag_ok(a.caption_tag); dest=audit_features(out,tag); cfg=config_snapshot(a,out)
    (out/'weights').mkdir(exist_ok=True)
    for seed in a.seeds:
        for m in a.versions:
            proj=name(tag,m,seed); p=out/'weights'/f'{proj}.pth'; stamp=p.with_suffix('.json')
            provenance={'feature_sha256':sha(dest/f'train_{m}.pth'),'val_sha256':sha(dest/'val_shared.pth'),'config_sha256':sha(cfg),'seed':seed,'optimizer':'Adam','scheduler':'linear','warmup':0}
            if p.exists():
                if a.skip_existing and stamp.exists() and read(stamp)==provenance: print('[SKIP]',p); continue
                raise RuntimeError(f'Weight exists or incomplete provenance: {p}. Use fresh OUT_ROOT or remove this weight and its stamp.')
            if stamp.exists(): stamp.unlink()
            suffix=proj[len('vitb_mlp_infonce_'):]
            # Reuse the existing seeded wrapper, which calls original train.py and do_train.
            run([sys.executable,'-u',ROOT/'experiments/full_mscoco14_ecsd/train_seeded.py','--model_config',cfg,'--feature_name','disentangled_self_attn','--text_features','ann_feats','--train_dataset',dest/f'train_{m}.pth','--val_dataset',dest/'val_shared.pth','--optimizer','Adam','--scheduler','linear','--warmup','0','--name_pedix',suffix,'--seed',seed],out/f'logs/train/{proj}.log',cwd=out)
            if not p.is_file(): raise RuntimeError(f'Native trainer did not save {p}')
            write(stamp,provenance)

def evaluate(a,out):
    tag=tag_ok(a.caption_tag); pamr=f'pamr{a.pamr}'; runtime=out/'eval_runtime'/pamr; runtime.mkdir(parents=True,exist_ok=True)
    for key,target in [('src',ROOT/'src'),('data',ROOT/'data'),('weights',out/'weights'),('configs',out/'configs')]: link(runtime/key,target)
    for optional in ('coco','datasets','pretrained','checkpoints'):
        if (ROOT/optional).exists(): link(runtime/optional,ROOT/optional)
    (runtime/'segmentation_results').mkdir(exist_ok=True)
    for seed in a.seeds:
        for m in a.versions:
            proj=name(tag,m,seed); weight=out/'weights'/f'{proj}.pth'
            if not weight.is_file() or not weight.with_suffix('.json').is_file(): raise FileNotFoundError(f'Missing trained weight/provenance: {weight}')
            result=out/f'results/{pamr}/{proj}.json'; info=result.with_suffix('.meta.json')
            key={'weight_sha256':sha(weight),'config_sha256':sha(out/'configs/vitb_mlp_infonce.yaml'),'pamr':a.pamr}
            fixed(info,key)
            values=read(result) if result.exists() else {}
            global_result=runtime/'segmentation_results'/f'{proj}.json'
            for bench in a.benchmarks:
                if a.skip_existing and bench in values: print('[SKIP]',pamr,proj,bench); continue
                d,stem=BENCH[bench]; base=ROOT/'src/open_vocabulary_segmentation/configs'/d
                mc=base/f'dinotext_{stem}_vitb_mlp_infonce.yml'; ec=base/f'eval_{stem}{"_pamr" if a.pamr else ""}.yml'
                if not mc.exists() or not ec.exists(): raise FileNotFoundError(f'Missing eval config: {mc} / {ec}')
                # Avoid stale native aggregate JSON; each benchmark must produce fresh result.
                if global_result.exists(): global_result.unlink()
                run([sys.executable,'-u','-m','torch.distributed.run',f'--nproc_per_node={a.nproc}',f'--master_port={a.master_port}',ROOT/'src/open_vocabulary_segmentation/main.py','--eval','--eval_cfg',mc,'--eval_base_cfg',ec,'--output',out/f'segmentation/{pamr}/{tag}/{m}/seed{seed}/{bench}','--opts',f'model.proj_name={proj}',f'evaluate.pamr={str(bool(a.pamr)).lower()}'],out/f'logs/seg/{pamr}/{proj}_{bench}.log',cwd=runtime)
                fresh=read(global_result)
                if bench not in fresh: raise ValueError(f'Native evaluator did not emit {bench}: {fresh}')
                values[bench]=fresh[bench]; write(result,values)
    print('[EVAL] complete',out/'results'/pamr)

def summary(a,out):
    groups=defaultdict(list); rows=[]
    for p in sorted((out/'results').glob('pamr*/*.json')):
        if p.name.endswith('.meta.json'): continue
        match=re.fullmatch(r'vitb_mlp_infonce_vrc_(.+)_(v[1-5])_s(\d+)\.json',p.name)
        if not match: continue
        tag,m,seed=match.groups(); m=m.upper(); seed=int(seed)
        for bench,v in read(p).items():
            if bench not in BENCH: continue
            if not isinstance(v,(float,int)) or not math.isfinite(v): raise ValueError(f'Non-numeric native result {p}: {v}')
            key=(tag,p.parent.name,m,bench); groups[key].append((seed,float(v))); rows.append((*key,seed,v))
    if not rows: raise RuntimeError('No eval results found')
    dest=out/'summary'; dest.mkdir(exist_ok=True)
    with open(dest/'per_seed.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['caption_tag','pamr','version','benchmark','seed','miou']); w.writerows(rows)
    with open(dest/'mean_std.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['caption_tag','pamr','version','benchmark','n','seeds','mean_miou','sample_std','paired_n','paired_delta_vs_V5'])
        for key,vals in sorted(groups.items()):
            tag,pamr,m,bench=key; base=dict(groups.get((tag,pamr,'V5',bench),[])); ds=[v-base[s] for s,v in vals if s in base]; x=[v for _,v in vals]
            w.writerow([*key,len(x),' '.join(str(s) for s,_ in sorted(vals)),np.mean(x),np.std(x,ddof=1) if len(x)>1 else '',len(ds),np.mean(ds) if ds else ''])
    print('[SUMMARY]',dest)

def analysis(a,out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from torchvision import transforms as T
    import torch.nn.functional as F
    manifest,regions=load_regions(out); source={r['id']:r['source'] for r in manifest['images']}; dest=out/'region_analysis'; dest.mkdir(exist_ok=True)
    transform=T.Compose([T.Resize(448,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(448)])
    with open(dest/'per_image.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['image_id','version','mean_pairwise_cosine','min_area_fraction','max_area_fraction','mean_effective_support_fraction'])
        for i in manifest['analysis_ids']:
            row=regions[i]; image=np.asarray(transform(Image.open(source[i]).convert('RGB')))
            fig,ax=plt.subplots(2,3,figsize=(12,8)); ax=ax.ravel(); ax[0].imshow(image); ax[0].set_title('Image (native crop)')
            for k,m in enumerate(METHODS,1):
                x=F.normalize(row['regions'][m].float(),dim=-1); sim=x@x.T; mean=float(sim[torch.triu_indices(12,12,1).unbind()].mean())
                ax[k].imshow(image)
                if m!='V5':
                    labels=row['labels'][m].long(); area=torch.bincount(labels,minlength=12).float()/1024; eff=float(area.mean()); mn=float(area.min()); mx=float(area.max())
                    ax[k].imshow(labels.reshape(32,32),cmap='tab20',vmin=0,vmax=19,alpha=.5,extent=(0,448,448,0),interpolation='nearest')
                    ax[k].set_title(m+' partition')
                else:
                    attn=row['head_maps'].float(); attn=attn/attn.sum(-1,keepdim=True); eff=float((1/attn.square().sum(-1)/1024).mean()); mn=mx=''
                    # Argmax only a visualization; original heads overlap and are continuous.
                    ax[k].imshow(attn.argmax(0).reshape(32,32),cmap='tab20',vmin=0,vmax=19,alpha=.5,extent=(0,448,448,0),interpolation='nearest'); ax[k].set_title('V5 dominant head (display only)')
                w.writerow([i,m,mean,mn,mx,eff])
            for axis in ax: axis.axis('off'); axis.set_xlim(0,448); axis.set_ylim(448,0)
            fig.tight_layout(); fig.savefig(dest/f'{i:012d}.png',dpi=120); plt.close(fig)
    print('[ANALYSIS]',dest,'(diagnostics only, no GT IoU)')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','regions','build','train','eval','analysis','summary'])
    p.add_argument('--out-root',default='outputs/visual_region_clustering')
    p.add_argument('--data-dir',default='data/coco2014_subset_50k'); p.add_argument('--captions',default='data/coco2014_subset_50k/5k_rich_diversity.json'); p.add_argument('--caption-field',default='raw_captions'); p.add_argument('--caption-tag',default='raw')
    p.add_argument('--expected-images',type=int,default=5000); p.add_argument('--val-images',type=int,default=500); p.add_argument('--split-seed',type=int,default=123); p.add_argument('--analysis-images',type=int,default=50); p.add_argument('--shard-size',type=int,default=500)
    p.add_argument('--dino-batch-size',type=int,default=8); p.add_argument('--clip-batch-size',type=int,default=256); p.add_argument('--spatial-weight',type=float,default=.3); p.add_argument('--iterations',type=int,default=20); p.add_argument('--region-seed',type=int,default=123); p.add_argument('--region-device',default='cuda'); p.add_argument('--cpu-threads',type=int,default=2); p.add_argument('--keep-dense',action='store_true')
    p.add_argument('--config',default='configs/vitb_mlp_infonce.yaml'); p.add_argument('--seeds',type=int,nargs='+',default=[123]); p.add_argument('--versions',nargs='+',choices=METHODS,default=list(METHODS)); p.add_argument('--pamr',type=int,choices=[0,1],default=0); p.add_argument('--benchmarks',nargs='+',choices=BENCH,default=list(BENCH)); p.add_argument('--master-port',type=int,default=29617); p.add_argument('--nproc',type=int,default=1); p.add_argument('--skip-existing',action='store_true')
    a=p.parse_args(); out=Path(a.out_root).resolve(); out.mkdir(parents=True,exist_ok=True)
    if out==ROOT or out in (ROOT/'data',ROOT/'weights',ROOT/'segmentation_results',ROOT/'configs',ROOT/'src'): raise ValueError('OUT_ROOT must be an independent directory')
    {'prepare':prepare_data,'regions':extract_regions,'build':build,'train':train,'eval':evaluate,'analysis':analysis,'summary':summary}[a.command](a,out)

if __name__=='__main__': main()
