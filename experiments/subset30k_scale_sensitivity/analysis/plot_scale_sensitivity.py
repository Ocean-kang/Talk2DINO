#!/usr/bin/env python3
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def read(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--summary-dir',required=True); a=p.parse_args(); root=Path(a.summary_dir)
    metrics=read(root/'metrics_mean_std.csv'); delta=read(root/'delta_mean_std.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for pamr,b in sorted({(r['pamr'],r['benchmark']) for r in metrics}):
        out=root/f'plots/pamr{pamr}'; out.mkdir(parents=True,exist_ok=True)
        fig,ax=plt.subplots(figsize=(7.8,4.3))
        for arm,label,ls,marker in [('raw','Raw','--','o'),('rich','Rich-Diversity','-','s')]:
            rr=sorted((r for r in metrics if (r['pamr'],r['benchmark'],r['arm'])==(pamr,b,arm)),key=lambda r:int(r['scale_k']))
            if not rr: continue
            x=np.array([int(r['scale_k']) for r in rr]); y=np.array([float(r['mean']) for r in rr]); sd=np.array([float(r['std']) if r['std'] else np.nan for r in rr])
            ax.plot(x,y,color='black',ls=ls,marker=marker,markersize=3,label=label); ax.fill_between(x,y-sd,y+sd,color='black',alpha=.10)
        ax.set(xlabel='Training images (K)',ylabel='mIoU (%)',title=f'{b} | PAMR={pamr}'); ax.grid(alpha=.18); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out/f'{b}_scale_trend.png',dpi=240); plt.close(fig)
        rr=sorted((r for r in delta if (r['pamr'],r['benchmark'])==(pamr,b)),key=lambda r:int(r['scale_k']))
        if not rr: continue
        x=np.array([int(r['scale_k']) for r in rr]); y=np.array([float(r['mean_delta']) for r in rr]); sd=np.array([float(r['std_delta']) if r['std_delta'] else np.nan for r in rr])
        fig,ax=plt.subplots(figsize=(7.8,4.3)); ax.axhline(0,color='gray',ls='--',lw=1); ax.plot(x,y,color='black',marker='o',markersize=3); ax.fill_between(x,y-sd,y+sd,color='black',alpha=.12); ax.set(xlabel='Training images (K)',ylabel='Rich − Raw (mIoU points)',title=f'{b} | PAMR={pamr}'); ax.grid(alpha=.18); fig.tight_layout(); fig.savefig(out/f'{b}_rich_minus_raw.png',dpi=240); plt.close(fig)
if __name__=='__main__': main()
