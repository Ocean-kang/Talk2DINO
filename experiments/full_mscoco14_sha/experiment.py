"""Thin orchestration over Talk2DINO training, DCS evaluation and AHSC diagnostics."""
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from experiments.dcs_sampling.dcs import dump, read, save, write_csv
from data import (COCO, DEVICE, OUT, ROOT, SMOKE, annfile, dataset, env, guard, prepare,
                  protocol, rawfile, signature)
from sha import ARMS

CFG = yaml.safe_load(Path('configs/vitb_mlp_infonce.yaml').read_text())
if SMOKE:
    CFG['train']['num_epochs'] = 1
elif env('EPOCHS'):
    CFG['train']['num_epochs'] = int(env('EPOCHS'))
BENCH = dict(voc20='voc',context59='context',coco_stuff='stuff',ade20k='ade')
BENCHES = env('BENCHMARKS',' '.join(BENCH)).replace('pc59','context59').split()
PAMR = int(env('PAMR','0'))
K = int(env('K','7'))
SEEDS = [int(s) for s in env('SEEDS','123').split()]
NAMES = env('ARMS','raw transfer').split()
if not NAMES or not set(NAMES) <= set(ARMS) or not 1 <= K <= 12:
    raise ValueError(f'Allowed arms: {ARMS}, K=1..12')
if not SEEDS or min(SEEDS)<0 or not BENCHES or not set(BENCHES) <= set(BENCH) or PAMR not in (0,1):
    raise ValueError('Invalid SEEDS, BENCHMARKS or PAMR')
if any(len(a) != len(set(a)) for a in (SEEDS,NAMES,BENCHES)):
    raise ValueError('Repeated seed, arm or benchmark')
if CFG['train']['num_epochs'] < 1 or CFG['train']['ltype'] != 'infonce' or CFG['model'].get('alignment_strategy','max_score') != 'max_score':
    raise ValueError('Expected original vitb_mlp_infonce training configuration')


def folder(arm, seed):
    name = arm if arm in ('raw','transfer') else f'{arm}_k{K}'
    return OUT/'runs'/name/f'seed_{seed}'


def runs():
    for seed in SEEDS:
        for arm in NAMES:
            yield arm, seed, folder(arm,seed)


def configs(bench):
    name = BENCH[bench]
    base = ROOT/'src/open_vocabulary_segmentation/configs'/name
    suffix = '_pamr' if PAMR else ''
    model = base/f'dinotext_{name}_vitb_mlp_infonce.yml'
    evaluation = base/f'eval_{name}{suffix}.yml'
    spec = yaml.safe_load(evaluation.read_text())['evaluate']
    if not model.is_file() or spec['task'] != [bench] or bool(spec['pamr']) != bool(PAMR):
        raise ValueError(f'Unexpected OVSS configuration: {model}, {evaluation}')
    return model, evaluation


def check():
    from src.train_util import do_train
    from src.dataset import DinoClipDataset
    from test_sha import test
    test()
    if not (ROOT/'experiments/dcs_sampling/seg_entry.py').is_file():
        raise FileNotFoundError('Missing DCS seg_entry.py')
    for bench in BENCHES:
        configs(bench)
    if DEVICE.startswith('cuda'):
        print('GPU:', torch.cuda.get_device_name(torch.device(DEVICE)))
    print('Output:', OUT, 'COCO:', COCO)
    for s in ('train','val'):
        if not annfile(s).is_file():
            raise FileNotFoundError(annfile(s))
        if not (COCO/(s+'2014')).is_dir():
            raise FileNotFoundError(COCO/(s+'2014'))
        print(s, annfile(s), 'cache:', rawfile(s) or 'encode via CLIP')
    print('PASS: inputs, repository training imports and OVSS YAML. Dataset labels and MMSeg runtime are checked at seg.')


def train(p):
    from src.train_util import do_train, set_seed
    if env('LOADER_WORKERS') is not None:
        # Optional process-local change for limited /dev/shm or CPU testing.
        import src.train_util as util
        loader = util.DataLoader
        def local_loader(*args, **kwargs):
            kwargs['num_workers'] = int(env('LOADER_WORKERS'))
            return loader(*args, **kwargs)
        util.DataLoader = local_loader
    from src.model import ProjectionLayer
    guard(OUT/'runs/training_config.json', CFG)
    for arm, seed, run in runs():
        guard(run/'run.json', dict(arm=arm, seed=seed, k=None if arm in ('raw','transfer') else K,
                                   config=CFG, features=signature(OUT/'features/ready.json')))
        if (run/'done.json').exists():
            verify(run)
            print('Skip completed',run)
            continue
        tr = dataset(p,'train',arm,K)
        va = dataset(p,'val',arm,K)
        print(run, 'captions',len(tr),len(va),'features',tr[0]['image'].shape,va[0]['image'].shape)
        set_seed(seed)
        model = ProjectionLayer.from_config(CFG['model']).to(DEVICE)
        model, tl, vl = do_train(model,tr,va,CFG['train'],seed=seed)
        if not torch.isfinite(tl).all() or not torch.isfinite(vl).all():
            raise ValueError('Non-finite loss')
        write_csv(run/'losses.csv',[dict(epoch=i+1,train_loss=float(x),val_loss=float(y))
                                    for i,(x,y) in enumerate(zip(tl,vl))])
        save(model.state_dict(),run/'model.pth')
        dump(dict(weight=signature(run/'model.pth')),run/'done.json')
        del tr,va,model


def verify(run):
    if read(run/'run.json')['config']['model'] != CFG['model']:
        raise ValueError('Projector configuration has changed since training')
    if read(run/'done.json')['weight'] != signature(run/'model.pth'):
        raise ValueError(f'Checkpoint changed: {run}')
    if read(run/'run.json')['features'] != signature(OUT/'features/ready.json'):
        raise ValueError(f'Prepared data changed: {run}')


def score(path, bench, run):
    m = read(path)
    value = float(m['miou'])
    if m['benchmark'] != bench or m['weight'] != str(run/'model') or not 0 <= value <= 100:
        raise ValueError(f'Invalid evaluation result: {path}')
    return value


def seg():
    for arm, seed, run in runs():
        verify(run)
        for b in BENCHES:
            model, base = configs(b)
            target = run/'seg'/f'pamr_{PAMR}'/b
            target.mkdir(parents=True,exist_ok=True)
            dest = target/'metrics.json'
            if dest.exists():
                print('Cached',dest,score(dest,b,run))
                continue
            tmp = target/'pending.json'
            if tmp.exists():
                tmp.unlink()
            cmd = [sys.executable,'-B','-m','torch.distributed.run','--nproc_per_node=1',
                   '--master_port='+env('MASTER_PORT','29617'),'experiments/dcs_sampling/seg_entry.py',
                   '--eval','--eval_cfg',str(model),'--eval_base_cfg',str(base),
                   '--output',str(target),'--opts',f'model.proj_name={run}/model']
            print('Evaluating',arm,seed,b)
            subprocess.run(cmd,env=dict(os.environ,DCS_METRICS_PATH=str(tmp), MASTER_ADDR='127.0.0.1'),check=True)
            print(b,score(tmp,b,run))
            tmp.replace(dest)


def summary():
    rows, grouped, deltas, heads = [], [], [], []
    dest = OUT/'summary'/f'pamr_{PAMR}_k{K}'
    lookup = {}
    for arm, seed, run in runs():
        verify(run)
        vals = {b:score(run/'seg'/f'pamr_{PAMR}'/b/'metrics.json',b,run) for b in BENCHES}
        vals['avg'] = st.mean(vals.values())
        lookup[arm,seed] = vals
        rows.append(dict(arm=arm, seed=seed, **vals))
        if (run/'head/summary.json').exists():
            heads.append(read(run/'head/summary.json'))
    for arm in NAMES:
        for b in BENCHES+['avg']:
            values = [lookup[arm,s][b] for s in SEEDS]
            grouped.append(dict(arm=arm,benchmark=b,n=len(values),mean=st.mean(values),
                                std=st.stdev(values) if len(values)>1 else None))
    for seed in SEEDS:
        for a,b in [('transfer','raw'),('selection','raw'),('sha_full','raw'),('random','raw'),
                    ('selection','random'),('sha_full','transfer'),('sha_full','selection')]:
            if a in NAMES and b in NAMES:
                diff = {m:lookup[a,seed][m]-lookup[b,seed][m] for m in BENCHES+['avg']}
                deltas.append(dict(seed=seed,contrast=f'{a} - {b}',**diff))
    for name, results in [('per_seed',rows),('aggregate',grouped),('paired_delta',deltas),('head',heads)]:
        file = dest/(name+'.csv')
        if results:
            write_csv(file,results)
        elif file.exists():
            file.unlink()
    dump(dict(seeds=SEEDS, arms=NAMES, benchmarks=BENCHES, k=K, pamr=PAMR),dest/'selection.json')
    print(*rows, sep='\n')
    print(dest)


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage in ('diagnose','head'):
        from diagnostics import diagnose, head
        if stage == 'diagnose':
            diagnose()
        else:
            for _,_,run in runs():
                verify(run)
            head(protocol(), runs(), CFG)
    elif stage == 'train':
        train(protocol())
    else:
        {'check':check,'prepare':prepare,'seg':seg,'summary':summary}[stage]()
