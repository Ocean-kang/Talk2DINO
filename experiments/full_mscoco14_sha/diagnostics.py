"""Paired spatial diagnostics, then post-training comparisons on a common Raw gallery."""
from collections import defaultdict
import statistics as st
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
from experiments.Caption_Head_Visualization.core import compute_matches
from experiments.Caption_Head_Visualization.visualize import overlay_attention, shared_limits, font
from experiments.head_spatial_coverage.metrics import masks_from_attention, measure
from experiments.dcs_sampling.dcs import dump, load, save, write_csv
from data import (BATCH, DEVICE, DIAG, REPO, SMOKE, batches, diag_paths, env, extractor,
                  forward, guard, signature)


def panel(path, crop, maps):
    display = Image.new('RGB', (7*160, 4*188), 'white')
    draw = ImageDraw.Draw(display)
    limits = shared_limits(maps)
    for r in range(4):
        y = r*188
        label = ('Raw', 'SHA')[r%2]
        display.paste(crop.resize((160,160)), (0,y+26))
        draw.text((6,y+3), label, font=font(16), fill='black')
        for j in range(6):
            h = (r//2)*6+j
            x = (j+1)*160
            draw.text((x+5,y+3), f'H{h:02}', font=font(15), fill='black')
            pic = overlay_attention(crop, maps[r%2,h], global_range=limits)
            display.paste(pic.resize((160,160)), (x,y+26))
    path.parent.mkdir(parents=True, exist_ok=True)
    display.save(path)


def diagnose():
    paths = diag_paths()
    nvis = int(env('VIS_IMAGES', '2' if SMOKE else '12'))
    guard(DIAG/'sample.json', dict(dino=REPO, files=[signature(p) for p in paths]))
    if (DIAG/'raw_heads.pth').is_file() and (DIAG/'summary.json').is_file() and all(
            (DIAG/'visualization'/f'{int(p.stem.split("_")[-1])}.png').is_file() for p in paths[:nvis]):
        print('Reusing matched diagnostics', DIAG)
        return
    rows, detail, heads = [], [], {}
    e = extractor()
    try:
        for chunk in batches(paths, BATCH):
            v, crops = forward(e, chunk)
            for j, path in enumerate(chunk):
                iid = int(path.stem.split('_')[-1])
                heads[iid] = v['raw'][j].clone()
                maps = torch.stack([v['attention'][j],v['refined'][j]]).reshape(2,12,32,32)
                shift = 1 - F.cosine_similarity(v['raw'][j], v['transfer'][j], dim=-1).clamp(-1,1)
                row = dict(image_id=iid, shift=shift.mean().item(), diagonal=v['diagonal'][j].mean().item())
                unique = {}
                for tag, a in zip(('raw','transfer'), maps):
                    metrics, _, _, u, _ = measure(masks_from_attention(a.numpy(),'top',0.2))
                    unique[tag] = u
                    for key in ('union','mean_iou','exclusive','overlap'):
                        row[tag+'_'+key] = float(metrics[key])
                    x = F.normalize(v[tag][j], dim=-1)
                    ij = torch.triu_indices(12,12,1)
                    row[tag+'_hisd'] = (1-(x @ x.T)[ij[0],ij[1]]).mean().item()
                    row[tag+'_entropy_bits'] = -(a*a.clamp_min(1e-30).log2()).sum().item()/12
                for h in range(12):
                    detail.append(dict(image_id=iid, head=h, shift=shift[h].item(),
                                       diagonal=v['diagonal'][j,h].item(), kk_entropy=v['entropy'][j,h].item(),
                                       raw_unique=unique['raw'][h], transfer_unique=unique['transfer'][h]))
                if len(rows) < nvis:
                    panel(DIAG/'visualization'/f'{iid}.png', crops[j], maps)
                rows.append(row)
            print(f'Diagnostics {len(rows)}/{len(paths)}')
    finally:
        e.close()
    write_csv(DIAG/'per_image.csv', rows)
    write_csv(DIAG/'per_head.csv', detail)
    result = {k:st.mean(r[k] for r in rows) for k in rows[0] if k != 'image_id'}
    print(result)
    dump(dict(n=len(rows), **result), DIAG/'summary.json')
    save(heads, DIAG/'raw_heads.pth')


def head(p, runs, cfg):
    from src.model import ProjectionLayer
    heads = load(DIAG/'raw_heads.pth')
    anns = defaultdict(list)
    for path, _, _ in p['val']:
        for a in load(path[0])['annotations']:
            if a['image_id'] in heads:
                anns[a['image_id']].append(a)
    if set(anns) != set(heads) or any(len(v) != 5 for v in anns.values()):
        raise ValueError('Diagnostic IDs do not match validation captions')
    for arm, seed, run in runs:
        model = ProjectionLayer.from_config(cfg['model']).to(DEVICE).eval()
        model.load_state_dict(load(run/'model.pth'))
        rows, detail = [], []
        for iid, raw in heads.items():
            text = torch.stack([a['ann_feats'] for a in anns[iid]])
            m = compute_matches(model, text, raw, device=DEVICE)
            best = m['best_heads'].tolist()
            rows.append(dict(image_id=iid, unique_heads=len(set(best)),
                             top1=m['top1_scores'].mean().item(), margin=m['margins'].mean().item()))
            for j, a in enumerate(anns[iid]):
                detail.append(dict(image_id=iid, caption=a['caption'], head=best[j],
                                   cosine=m['top1_scores'][j].item(), margin=m['margins'][j].item()))
        dst = run/'head'
        write_csv(dst/'per_caption.csv',detail)
        write_csv(dst/'per_image.csv',rows)
        result = dict(arm=arm,seed=seed,n=len(rows),gallery='raw12',
                      **{k:st.mean(r[k] for r in rows) for k in ('unique_heads','top1','margin')})
        dump(result,dst/'summary.json')
        print(result)
