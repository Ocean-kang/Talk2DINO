#!/usr/bin/env python3
"""Aggregate independent eval snapshots and caption diagnostics, no model dependencies."""
import argparse,csv,json,statistics
from pathlib import Path
from collections import defaultdict

def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args(); root=a.root
    rows=[json.loads(p.read_text()) for p in sorted(root.glob('segmentation/pamr*/seed_*/*/*/result.json'))]
    rows.sort(key=lambda x:(x['pamr'],x['benchmark'],x['arm'],x['seed']))
    write_csv(root/'seg_per_seed.csv',rows)
    groups=defaultdict(list); baseline={(r['pamr'],r['benchmark'],r['seed']):r['miou'] for r in rows if r['arm']=='raw'}
    for r in rows:groups[r['pamr'],r['benchmark'],r['arm']].append(r)
    summary=[]
    for (pamr,b,arm),rs in sorted(groups.items()):
        values=[r['miou'] for r in rs]; diff=[r['miou']-baseline[pamr,b,r['seed']] for r in rs if (pamr,b,r['seed']) in baseline]
        summary.append(dict(pamr=pamr,benchmark=b,arm=arm,n=len(values),seeds=' '.join(str(r['seed']) for r in rs),mean_miou=statistics.mean(values),std_sample=statistics.stdev(values) if len(values)>1 else '',paired_n=len(diff),mean_delta_raw=statistics.mean(diff) if diff else ''))
    write_csv(root/'seg_summary.csv',summary)
    cap=root/'work/caption_metrics.json'
    if cap.exists():write_csv(root/'caption_summary.csv',json.loads(cap.read_text()))
    print(f'Collected {len(rows)} evaluations in {root}')
if __name__=='__main__':main()
