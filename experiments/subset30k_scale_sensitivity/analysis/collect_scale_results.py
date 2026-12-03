#!/usr/bin/env python3
import argparse, csv, json, math, statistics
from collections import defaultdict
from pathlib import Path
BENCHMARKS=('voc20','context59','coco_stuff','ade20k')

def write(path, fields, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def summarize(rows, keys, metric, mean='mean',std='std'):
    groups=defaultdict(list)
    for row in rows: groups[tuple(row[k] for k in keys)].append(row[metric])
    return [dict(zip(keys,k),n=len(v),**{mean:statistics.mean(v),std:statistics.stdev(v) if len(v)>1 else ''}) for k,v in sorted(groups.items())]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out-root',required=True); p.add_argument('--scales',required=True); p.add_argument('--seeds',required=True); p.add_argument('--arms',default='raw rich'); p.add_argument('--benchmarks',default=' '.join(BENCHMARKS)); p.add_argument('--pamr',default='0'); a=p.parse_args()
    root=Path(a.out_root); out=root/'summary'; out.mkdir(parents=True,exist_ok=True)
    rows=[]; missing=[]; modes=[0,1] if a.pamr=='both' else [int(a.pamr)]
    for k in sorted({int(x[:-1]) for x in a.scales.split()}):
        for arm in a.arms.split():
            for seed in map(int,a.seeds.split()):
                for pamr in modes:
                    for b in a.benchmarks.split():
                        f=root/f'segmentation/pamr{pamr}/{k}k/{arm}/seed{seed}/{b}/segmentation_results.json'
                        base=dict(scale=f'{k}k',scale_k=k,arm=arm,seed=seed,pamr=pamr,benchmark=b)
                        try:
                            v=json.loads(f.read_text())[b]
                            if type(v) not in (float,int) or not math.isfinite(v): raise ValueError('invalid metric')
                        except (OSError,ValueError,KeyError,TypeError):
                            missing.append(dict(**base,source_file=str(f))); continue
                        rows.append(dict(**base,miou=float(v),source_file=str(f)))
    keys=['scale','scale_k','arm','seed','pamr','benchmark']
    write(out/'metrics_per_seed.csv',keys+['miou','source_file'],rows)
    write(out/'missing_results.csv',keys+['source_file'],missing)
    group=['scale_k','scale','arm','pamr','benchmark']
    write(out/'metrics_mean_std.csv',group+['n','mean','std'],summarize(rows,group,'miou'))
    pairs=defaultdict(dict)
    for r in rows: pairs[(r['scale_k'],r['scale'],r['seed'],r['pamr'],r['benchmark'])][r['arm']]=r['miou']
    dk=['scale_k','scale','seed','pamr','benchmark']; deltas=[]
    for k,v in sorted(pairs.items()):
        if 'raw' in v and 'rich' in v: deltas.append(dict(zip(dk,k),raw_miou=v['raw'],rich_miou=v['rich'],delta_rich_minus_raw=v['rich']-v['raw']))
    write(out/'delta_per_seed.csv',dk+['raw_miou','rich_miou','delta_rich_minus_raw'],deltas)
    dg=['scale_k','scale','pamr','benchmark']
    write(out/'delta_mean_std.csv',dg+['n','mean_delta','std_delta'],summarize(deltas,dg,'delta_rich_minus_raw','mean_delta','std_delta'))
    # Discrete data-efficiency comparison using complete, matching seed sets.
    expected=set(map(int,a.seeds.split())); curves=defaultdict(dict)
    for (k,scale,seed,pamr,b),v in pairs.items():
        if 'raw' in v and 'rich' in v:
            curves[(pamr,b,k)][seed]=v
    efficiency=[]
    for pamr,b in sorted({(x[0],x[1]) for x in curves}):
        points={k:{arm:statistics.mean(v[seed][arm] for seed in expected) for arm in ('raw','rich')} for (p,bn,k),v in curves.items() if (p,bn)==(pamr,b) and set(v)==expected}
        for k in sorted(points):
            target=points[k]['raw']; eligible=[n for n,v in points.items() if v['rich']>=target]; n=min(eligible) if eligible else None
            efficiency.append(dict(pamr=pamr,benchmark=b,raw_scale_k=k,target_miou=target,rich_min_observed_scale_k=n if n is not None else '',image_reduction_pct=100*(k-n)/k if n is not None else '',n_seeds=len(expected)))
    write(out/'data_efficiency.csv',['pamr','benchmark','raw_scale_k','target_miou','rich_min_observed_scale_k','image_reduction_pct','n_seeds'],efficiency)
    print(f'[SUMMARY] {len(rows)} results, {len(deltas)} paired deltas, {len(missing)} missing. See {out}')
    if not rows: raise SystemExit('No evaluation results found')
if __name__=='__main__': main()
