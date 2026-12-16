#!/usr/bin/env python3
"""Compare all trained projectors with shared raw captions and full head pool."""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from collections import Counter

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prepare import ARMS, FIELD, diversity, dump
from experiments.subset5k_caption_diversity.cross_head_eval import (
    load_data, entropy, patch_union_coverage, write_csv,
)
from experiments.Caption_Head_Visualization.core import compute_matches
from experiments.Caption_Head_Visualization.run import load_projector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', default='123')
    p.add_argument('--arms', default=' '.join(ARMS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--num-images', type=int, default=50, help='0 = all validation images')
    p.add_argument('--sample-seed', type=int, default=123)
    a = p.parse_args()
    out = a.out.resolve()
    manifest = json.loads((out/'features/selection.json').read_text())['splits']['val']
    images, annotations = load_data(out/'features/shared_val.pth')
    ids = sorted(images)
    if a.num_images < 0 or a.num_images > len(ids):
        p.error('--num-images must be 0 or <= val size')
    if a.num_images:
        ids = sorted(random.Random(a.sample_seed).sample(ids, a.num_images))
    target = out/'head_analysis'
    target.mkdir(exist_ok=True)
    sample = {'image_ids':ids,'sample_seed':a.sample_seed,'num_images':len(ids)}
    sample_path = target/'manifest.json'
    if sample_path.exists() and json.loads(sample_path.read_text()) != sample:
        raise RuntimeError('Analysis sample changed; remove old head_analysis directory or use a new RUN_NAME')
    dump(sample_path, sample)
    summaries = []
    for seed in a.seeds.split():
        for arm in a.arms.split():
            if arm not in ARMS:
                p.error(f'Unknown arm {arm}')
            ckpt = out/'weights'/f'vitb_mlp_infonce_hisd_{arm}_s{seed}.pth'
            projector = load_projector(out/'config_snapshot/vitb_mlp_infonce.yaml', ckpt, a.device)
            per_image, per_caption = [], []
            for iid in ids:
                img = images[iid]; anns = annotations[iid]
                heads = img[FIELD].float(); texts = torch.stack([x['ann_feats'] for x in anns])
                full = compute_matches(projector, texts, heads, device=a.device)
                full_best = full['best_heads'].tolist()
                for pool in ('all12','training_policy'):
                    # Same raw captions and full 12 heads is the primary fair evaluation.
                    entry = manifest[str(iid)]['all12' if pool == 'all12' else arm]
                    selected = entry['head_ids']
                    scores = full if pool == 'all12' else compute_matches(projector, texts, heads[selected], device=a.device)
                    best = [selected[j] for j in scores['best_heads'].tolist()]
                    unique = len(set(best)); e, en = entropy(best, 5)
                    row = {'seed':int(seed),'arm':arm,'pool':pool,'image_id':iid,'candidate_hisd':entry['hisd'],
                           'activated_hisd':diversity(heads[best]), 'unique_heads':unique,
                           'coverage_global':unique/12, 'coverage_candidate':unique/len(selected),
                           'entropy_norm5':en,'top1_cosine':float(scores['top1_scores'].mean()),
                           'margin':float(scores['margins'].mean()),
                           'full_best_retention':sum(h in selected for h in full_best)/len(best),
                           'spatial_union_top10':patch_union_coverage(img.get('self_attn_maps'), best, .1)}
                    per_image.append(row)
                    for j, ann in enumerate(anns):
                        per_caption.append({'image_id':iid,'pool':pool,'annotation_id':int(ann['id']),
                                            'caption':ann['caption'],'head_id':best[j],
                                            'full_best_head_id':full_best[j],
                                            'top1_cosine':float(scores['top1_scores'][j]),'margin':float(scores['margins'][j])})
            dst = target/f'seed_{seed}'/arm
            write_csv(dst/'per_image.csv',per_image)
            write_csv(dst/'per_caption.csv',per_caption)
            usage = []
            for pool in ('all12','training_policy'):
                rows = [r for r in per_image if r['pool']==pool]
                item = {'seed':int(seed),'arm':arm,'pool':pool,'num_images':len(rows)}
                for key in ('candidate_hisd','activated_hisd','unique_heads','coverage_global','coverage_candidate','entropy_norm5','top1_cosine','margin','full_best_retention','spatial_union_top10'):
                    vals = [r[key] for r in rows if r[key] is not None]
                    item[key] = statistics.mean(vals) if vals else None
                chosen = [r['head_id'] for r in per_caption if r['pool']==pool]
                item['global_entropy_norm12'] = entropy(chosen,12)[1]
                counts = Counter(chosen)
                usage.extend({'pool':pool,'head_id':h,'count':counts[h],'fraction':counts[h]/len(chosen)} for h in range(12))
                summaries.append(item)
            write_csv(dst/'head_usage.csv', usage)
            print(seed, arm, 'done', flush=True)
    # Allow partial/individual-seed reruns without losing other seed summaries.
    import csv
    summary = target/'summary.csv'
    old = []
    if summary.exists():
        with summary.open(encoding='utf-8-sig') as f:
            old = list(csv.DictReader(f))
    keys = {(str(r['seed']),r['arm'],r['pool']) for r in summaries}
    old = [r for r in old if (r['seed'],r['arm'],r['pool']) not in keys]
    write_csv(summary, old+summaries)


if __name__ == '__main__':
    main()
