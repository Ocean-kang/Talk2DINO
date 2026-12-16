import csv,json,statistics,sys
from pathlib import Path
from collections import defaultdict
root=Path(sys.argv[1]); out=root/'summary'; out.mkdir(exist_ok=True)
rows=[]
for p in sorted(root.glob('segmentation/pamr*/*/seed*/*/segmentation_results.json')):
    pamr,arm,seed,bench,_=p.relative_to(root/'segmentation').parts
    rows.append({'pamr':pamr,'arm':arm,'seed':int(seed[4:]),'benchmark':bench,'miou':json.loads(p.read_text())[bench]})
groups=defaultdict(list)
for r in rows: groups[r['pamr'],r['arm'],r['benchmark']].append(r['miou'])
agg=[{'pamr':k[0],'arm':k[1],'benchmark':k[2],'n':len(v),'mean':statistics.mean(v),'std':statistics.stdev(v) if len(v)>1 else ''} for k,v in sorted(groups.items())]
for x in agg:
    raw=groups.get((x['pamr'],'raw',x['benchmark'])); x['delta_vs_raw']=x['mean']-statistics.mean(raw) if raw and len(raw)==x['n'] else ''
for name,items,fields in [('per_seed',rows,['pamr','arm','seed','benchmark','miou']),('mean_std',agg,['pamr','arm','benchmark','n','mean','std','delta_vs_raw'])]:
    with (out/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items)
print(f'{len(rows)} segmentation records -> {out}')
