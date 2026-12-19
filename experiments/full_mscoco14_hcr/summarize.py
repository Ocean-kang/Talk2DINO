import csv,json,statistics,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for p in sorted(root.glob('seed*/segmentation/*/*/*/result.json')):
    seed,_,arm,pamr,bench,_=p.relative_to(root).parts
    d=json.loads(p.read_text()); rows.append(dict(seed=int(seed[4:]),arm=arm,pamr=pamr,benchmark=bench,miou=d['miou']))
def write(name,rows,fields):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
write('per_seed_results.csv',rows,['seed','arm','pamr','benchmark','miou'])
keys=sorted({(r['arm'],r['pamr'],r['benchmark']) for r in rows}); out=[]
for arm,pamr,bench in keys:
    vals=[r['miou'] for r in rows if (r['arm'],r['pamr'],r['benchmark'])==(arm,pamr,bench)]
    out.append(dict(arm=arm,pamr=pamr,benchmark=bench,n=len(vals),mean=statistics.mean(vals),std=statistics.stdev(vals) if len(vals)>1 else ''))
write('segmentation_mean_std.csv',out,['arm','pamr','benchmark','n','mean','std'])
train=[]
for p in sorted(root.glob('seed*/*_training.json')):
    d=json.loads(p.read_text());train.append({k:d[k] for k in ('seed','arm','epochs','samples_per_epoch','optimizer_steps','seconds','init')})
write('training_budget.csv',train,['seed','arm','epochs','samples_per_epoch','optimizer_steps','seconds','init'])
print('Summary:',root,len(rows),'evaluation rows')
