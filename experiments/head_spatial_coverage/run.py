"""AHSC: reuse Talk2DINO CHCV extraction, add spatial statistics only."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .metrics import H, PAIRS, masks_from_attention, measure, randomized, independent_distribution, exact_growth

ROOT = Path(__file__).resolve().parents[2]


def csv_write(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def select_images(root, split, limit, seed):
    root = Path(root).expanduser().resolve()
    candidates = [root/split, root/'coco2014'/split, root]
    folder = next((p for p in candidates if p.is_dir() and any(p.glob('COCO_'+split+'_*.jpg'))), None)
    if folder is None:
        raise FileNotFoundError(f'No COCO_{split}_*.jpg in {candidates}; set --image-root correctly')
    images = sorted(folder.glob('COCO_'+split+'_*.jpg'))
    order = np.random.default_rng(seed).permutation(len(images))
    if limit > len(images):
        raise ValueError(f'Requested {limit} images, found {len(images)}')
    return [images[i] for i in order[:limit or len(images)]]


def extractor_for(args):
    from experiments.Caption_Head_Visualization.vision import DinoHeadExtractor
    e = DinoHeadExtractor(device=args.device, size=args.size, repo=args.dinov2_repo, hub_source=args.hub_source)
    if args.view == 'full':
        import torchvision.transforms as T
        e.resize = T.Resize((args.size,args.size), interpolation=T.InterpolationMode.BICUBIC)
    return e


def get_attention(e, image, path):
    if path.exists():
        with np.load(path, allow_pickle=False) as obj:
            a = obj['attention']
        crop = e.crop(e.resize(image)) if e is not None else None
    else:
        _, attn, crop = e.extract(image)
        a = attn.numpy().astype(np.float32)
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, attention=a)
        tmp.replace(path)
    return a,crop


def plot_image(image, crop, resized, a, mask, dest):
    from experiments.Caption_Head_Visualization.visualize import overlay_attention, shared_limits
    dest.mkdir(parents=True, exist_ok=True)
    # Same geometry as torchvision CenterCrop. Unseen context remains untouched.
    left = int(round((resized.width-crop.width)/2.)); top = int(round((resized.height-crop.height)/2.))
    def on_original(overlay):
        canvas = resized.copy(); canvas.paste(overlay,(left,top))
        return canvas.resize(image.size,Image.Resampling.BILINEAR)
    shared = shared_limits(a)
    fig, axes = plt.subplots(3,5,figsize=(16,10), constrained_layout=True)
    for ax in axes.flat: ax.axis('off')
    axes.flat[0].imshow(image); axes.flat[0].set_title('Original image')
    for h in range(H):
        ov = overlay_attention(crop,a[h],global_range=shared)
        axes.flat[h+1].imshow(on_original(ov)); axes.flat[h+1].set_title(f'H{h+1}')
    axes.flat[13].imshow(crop); axes.flat[13].set_title('DINO input')
    fig.suptitle('CLS-to-patch attention | shared display scale | outside crop unobserved')
    fig.savefig(dest/'all_12_heads.png',dpi=130); plt.close(fig)
    count = mask.sum(0)
    fig, axes = plt.subplots(1,4,figsize=(15,4), constrained_layout=True)
    def full_mask(m):
        # Original image coordinates; NaN means not observed, not count=0.
        patch = Image.fromarray(m.astype(np.uint8)).resize(crop.size,Image.Resampling.NEAREST)
        canvas = Image.new('L',resized.size,255); canvas.paste(patch,(left,top))
        full = np.asarray(canvas.resize(image.size,Image.Resampling.NEAREST),dtype=float)
        full[full==255] = np.nan
        return full
    for ax,m,title,vmax in zip(axes,[count,count>=1,count==1,count>=2],['Head count','Union','Exclusive','Overlap'],[12,1,1,1]):
        ax.imshow(image)
        im=ax.imshow(full_mask(m),vmin=0,vmax=vmax,cmap='viridis',alpha=.65,interpolation='nearest')
        fig.colorbar(im,ax=ax,shrink=.68,ticks=[0,3,6,9,12] if vmax==12 else [0,1]); ax.set_title(title); ax.axis('off')
    fig.savefig(dest/'activation_count_map.png',dpi=150); plt.close(fig)
    crop.save(dest/'dino_input.png')
    np.savez_compressed(dest/'primary_masks.npz',mask=mask,count=count)


def summarize(out, rows, distributions, pairs, heads, growth, analytic):
    metrics = out/'metrics'; summary = out/'summary'
    metrics.mkdir(exist_ok=True); summary.mkdir(exist_ok=True)
    for name,data in [('per_image_metrics',rows),('activation_distribution',distributions),('pairwise_head_iou',pairs),('head_unique_contribution',heads),('coverage_growth',growth),('independent_theory',analytic)]:
        csv_write(metrics/(name+'.csv'),data)
    keys = [k for k in rows[0] if k not in ('image_id','mode','threshold','baseline')]
    groups = sorted({(r['mode'],r['threshold'],r['baseline']) for r in rows})
    aggregate=[]; dist_agg=[]
    for mode,t,b in groups:
        matches=[r for r in rows if (r['mode'],r['threshold'],r['baseline'])==(mode,t,b)]
        rec=dict(mode=mode,threshold=t,baseline=b,n_images=len(matches))
        for k in keys:
            v=np.array([r[k] for r in matches]); rec[k+'_mean']=float(v.mean()); rec[k+'_std']=float(v.std(ddof=1)) if len(v)>1 else 0.
        aggregate.append(rec)
        d=[r for r in distributions if (r['mode'],r['threshold'],r['baseline'])==(mode,t,b)]
        for k in range(H+1):
            dist_agg.append(dict(mode=mode,threshold=t,baseline=b,count=k,probability=float(np.mean([r[f'p{k}'] for r in d]))))
    csv_write(summary/'threshold_sensitivity.csv',aggregate)
    csv_write(summary/'activation_distribution_mean.csv',dist_agg)
    dump(summary/'summary.json',{'n_images':len({r['image_id'] for r in rows}), 'aggregation':'equal weight per image; baseline replicates averaged within image; sample SD across images','metrics':aggregate})
    # Pairwise and unique head summary for every setting.
    pair_agg=[]; head_agg=[]
    for mode,t in sorted({(r['mode'],r['threshold']) for r in pairs}):
        pp=[r for r in pairs if (r['mode'],r['threshold'])==(mode,t)]
        hh=[r for r in heads if (r['mode'],r['threshold'])==(mode,t)]
        mat=np.eye(H)
        for i,j in zip(*PAIRS):
            v=[r['iou'] for r in pp if r['head_i']==i+1 and r['head_j']==j+1]
            mat[i,j]=mat[j,i]=np.mean(v); pair_agg.append(dict(mode=mode,threshold=t,head_i=i+1,head_j=j+1,iou_mean=mat[i,j]))
        for h in range(1,H+1):
            v=[r for r in hh if r['head']==h]
            head_agg.append(dict(mode=mode,threshold=t,head=h,unique_mean=float(np.mean([r['unique'] for r in v])),area_mean=float(np.mean([r['area'] for r in v])),unique_within_head_mean=float(np.mean([r['unique_within_head'] for r in v]))))
        if (mode,t)==('top',.2):
            np.savetxt(summary/'head_iou_matrix_top20.csv',mat,delimiter=',',fmt='%.8f',header=','.join(f'H{i}' for i in range(1,13)),comments='')
            fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(mat,vmin=0,vmax=1,cmap='viridis'); fig.colorbar(im,ax=ax)
            ax.set_xticks(range(H),[f'H{i}' for i in range(1,13)],rotation=45); ax.set_yticks(range(H),[f'H{i}' for i in range(1,13)]); ax.set_title('Mean pairwise head IoU | Top 20%')
            fig.tight_layout(); fig.savefig(summary/'head_iou_heatmap.png',dpi=180); plt.close(fig)
    csv_write(summary/'pairwise_head_iou_mean.csv',pair_agg); csv_write(summary/'head_unique_contribution_mean.csv',head_agg)
    if any(r['mode']=='top' and r['threshold']==.2 for r in aggregate):
        fig,ax=plt.subplots(figsize=(9,4))
        for b in sorted({r['baseline'] for r in dist_agg}):
            d=[r for r in dist_agg if (r['mode'],r['threshold'],r['baseline'])==('top',.2,b)]
            if d: ax.plot([r['count'] for r in d],[100*r['probability'] for r in d],marker='o',label=b)
        ax.set(xlabel='Number of active heads',ylabel='Patch percentage (%)',xticks=range(13)); ax.legend(); fig.tight_layout(); fig.savefig(summary/'activation_histogram.png',dpi=180); plt.close(fig)
        d=[r for r in head_agg if (r['mode'],r['threshold'])==('top',.2)]
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar([r['head'] for r in d],[100*r['unique_mean'] for r in d]); ax.set(xlabel='Head',ylabel='Exclusive area (%)',xticks=range(1,13)); fig.tight_layout(); fig.savefig(summary/'unique_contribution.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for b in sorted({r['baseline'] for r in aggregate}):
        d=[r for r in aggregate if r['mode']=='top' and r['baseline']==b]
        for ax,k in zip(axes,['union','overlap']):
            ax.plot([100*r['threshold'] for r in d],[100*r[k+'_mean'] for r in d],marker='o',label=b); ax.set(xlabel='Top activation area (%)',ylabel=k+' (%)',ylim=(0,102))
    theory=[r for r in analytic if r['mode']=='top']
    ts=sorted({r['threshold'] for r in theory})
    for ax,k in zip(axes,['union','overlap']):
        ax.plot([100*t for t in ts],[100*np.mean([r[k] for r in theory if r['threshold']==t]) for t in ts],linestyle='--',label='independent theory'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(summary/'threshold_sensitivity.png',dpi=180); plt.close(fig)
    if growth:
        g=[dict(n_heads=k,**{key:float(np.mean([r[key] for r in growth if r['n_heads']==k])) for key in ('min','mean','max')}) for k in range(1,13)]
        csv_write(summary/'coverage_growth_mean.csv',g)
        fig,ax=plt.subplots(figsize=(7,4))
        for key in ('min','mean','max'): ax.plot(range(1,13),[100*r[key] for r in g],marker='o',label=key)
        ax.set(xlabel='Number of heads',ylabel='Union coverage (%)',xticks=range(1,13),ylim=(0,102)); ax.legend(); fig.tight_layout(); fig.savefig(summary/'coverage_growth.png',dpi=180); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image-root',required=True); p.add_argument('--split',default='val2014',choices=['val2014','train2014','test2014'])
    p.add_argument('--limit',type=int,default=500); p.add_argument('--seed',type=int,default=123)
    p.add_argument('--size',type=int,default=448); p.add_argument('--device',default='cuda:0')
    p.add_argument('--view',choices=['crop','full'],default='crop'); p.add_argument('--tag',default='main')
    p.add_argument('--top',type=float,nargs='+',default=[.05,.1,.2,.3,.4,.5]); p.add_argument('--mass',type=float,nargs='*',default=[.6])
    p.add_argument('--visualize',type=int,default=50); p.add_argument('--repeats',type=int,default=20); p.add_argument('--growth',action='store_true')
    p.add_argument('--dinov2-repo',default='facebookresearch/dinov2'); p.add_argument('--hub-source',choices=['github','local'],default='github')
    p.add_argument('--check',action='store_true',help='Validate dataset and imports without loading model')
    args=p.parse_args()
    if not args.tag or Path(args.tag).name!=args.tag or args.tag in ('.','..'): p.error('tag must be a single directory name')
    if args.limit<0 or args.visualize<0 or args.seed<0 or args.repeats<1 or args.size<14 or args.size%14: p.error('invalid size, seed, limit, visualize or repeats')
    if .2 not in args.top or any(not 0<t<=1 for t in args.top+args.mass): p.error('--top must include 0.2; all thresholds in (0,1]')
    images=select_images(args.image_root,args.split,args.limit,args.seed)
    from experiments.Caption_Head_Visualization.vision import DinoHeadExtractor  # verify repository interface
    if args.check:
        print(f'OK: {len(images)} images; CHCV extractor import OK; first={images[0]}'); return
    out=ROOT/'outputs'/'head_spatial_coverage'/args.tag
    try:
        out.resolve().relative_to((ROOT/'outputs').resolve())
    except ValueError:
        raise ValueError('Output must stay within outputs')
    out.mkdir(parents=True,exist_ok=True)
    cache=out/'attention_maps'; cache.mkdir(exist_ok=True)
    manifest=[dict(image_id=path.stem,path=str(path),size_bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns) for path in images]
    cfg={k:v for k,v in vars(args).items() if k not in ('device','check','image_root')}
    cfg['manifest']=manifest
    try: cfg['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except Exception: cfg['git_commit']=None
    config=out/'run_config.json'
    if config.exists() and json.loads(config.read_text())!=cfg: raise RuntimeError('Run config changed; use a new --tag (do not mix caches)')
    dump(config,cfg); dump(out/'manifest.json',manifest)
    done=out/'COMPLETED'; done.unlink(missing_ok=True)
    settings=[('top',v) for v in sorted(set(args.top))]+[('mass',v) for v in sorted(set(args.mass))]
    rows=[]; distributions=[]; pairs=[]; heads=[]; growth=[]; analytic=[]; geometry=[]
    e=extractor_for(args)
    try:
        for idx,path in enumerate(images):
            ident=path.stem
            with Image.open(path) as im: image=im.convert('RGB')
            a,crop=get_attention(e,image,cache/(ident+'.npz'))
            if a.shape!=(H,args.size//14,args.size//14) or not np.allclose(a.sum((1,2)),1,atol=1e-5): raise ValueError(f'Bad map shape/mass: {ident}')
            resized=e.resize(image)
            geometry.append(dict(image_id=ident,original_width=image.width,original_height=image.height,resized_width=resized.width,resized_height=resized.height,crop_left=int(round((resized.width-crop.width)/2.)),crop_top=int(round((resized.height-crop.height)/2.)),crop_width=crop.width,crop_height=crop.height,observed_fraction=crop.width*crop.height/(resized.width*resized.height)))
            for si,(mode,t) in enumerate(settings):
                mask=masks_from_attention(a,mode,t)
                scalar,dist,iou,unique,areas=measure(mask)
                base=dict(image_id=ident,mode=mode,threshold=t)
                for kind in ('real','random','shift','identical'):
                    if kind=='real': s,d=scalar,dist
                    else:
                        rng=np.random.default_rng(np.random.SeedSequence([args.seed,idx,si,1 if kind=='random' else 2]))
                        vals=[measure(randomized(mask,rng,kind)) for _ in range(1 if kind=='identical' else args.repeats)]
                        s={k:float(np.mean([v[0][k] for v in vals])) for k in scalar}; d=np.mean([v[1] for v in vals],axis=0)
                    rows.append(dict(**base,baseline=kind,**s)); distributions.append(dict(**base,baseline=kind,**{f'p{k}':float(d[k]) for k in range(13)}))
                d=independent_distribution(areas); analytic.append(dict(**base,union=1-d[0],overlap=d[2:].sum(),**{f'p{k}':float(d[k]) for k in range(13)}))
                pairs.extend(dict(**base,head_i=int(i+1),head_j=int(j+1),iou=iou[i,j]) for i,j in zip(*PAIRS))
                heads.extend(dict(**base,head=h+1,unique=unique[h],area=areas[h],unique_within_head=unique[h]/areas[h]) for h in range(H))
                if (mode,t)==('top',.2):
                    if idx<args.visualize: plot_image(image,crop,resized,a,mask,out/'visualizations'/ident)
                    if args.growth: growth.extend(dict(image_id=ident,n_heads=k,min=lo,mean=avg,max=hi) for k,lo,avg,hi in exact_growth(mask))
            print(f'[{idx+1}/{len(images)}] {ident}',flush=True)
    finally: e.close()
    summarize(out,rows,distributions,pairs,heads,growth,analytic)
    csv_write(out/'metrics'/'image_geometry.csv',geometry)
    done.write_text(f'{len(images)} images\n'); print(f'Completed: {out}')


if __name__=='__main__': main()
