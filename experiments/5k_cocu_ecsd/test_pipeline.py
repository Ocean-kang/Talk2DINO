#!/usr/bin/env python3
"""CPU synthetic check using the repository's actual ECSD helpers; no CLIP/GPU."""
import torch
from pipeline import build_pool, select, metrics, load_config, ROOT, canonical_surface_text, raw_fallback

def main():
    raw=['A man rides a bicycle.', 'A cyclist travels along a road.', 'A person sits on a bike.', 'A bicycle is on a street.', 'A rider wears a red shirt.']
    matches=[{'concept':'helmet','score':3.0},{'concept':'traffic light','score':2.0},{'concept':'backpack','score':1.0},{'concept':'bicycle','score':0.9}]
    cfg=load_config(ROOT/'experiments/5k_ecsd_v3/configs/default.json')
    rp,pool,eligible=build_pool(raw,9,matches,cfg,3)
    assert eligible==['helmet','traffic light','backpack'],eligible
    texts=list(dict.fromkeys(raw+[c['text'] for c in pool])); gen=torch.Generator().manual_seed(42)
    e=torch.nn.functional.normalize(torch.randn(len(texts),512,generator=gen),dim=-1); em=dict(zip(texts,e)); filt=cfg['candidate_filter']
    baseline,_=select(raw,rp,em,filt)
    same,_=select(raw,[c for c in pool if c['candidate_type']!='cocu'],em,filt)
    assert [c['text'] for c in baseline]==[c['text'] for c in same]
    for b in ['B1','B2','B3','B4']:
        chosen,tr=select(raw,pool,em,filt,method=b)
        assert len(chosen)==len(tr)==5
        assert chosen[0]['candidate_type']=='original'
        assert sum(c['candidate_type']=='cocu' for c in chosen)<=2
        assert len({canonical_surface_text(c['text']) for c in chosen})==5
        m=metrics(raw,chosen,eligible,em)
        assert 0<=m['raw_coverage']<=1.000001 and 0<=m['cocu_coverage']<=1
        assert -1e-6<=m['cisd']<=2.000001
    rank,_=select(raw,pool,em,filt,ranked=True)
    assert [c['concept'] for c in rank if c['candidate_type']=='cocu']==eligible[:2]
    assert metrics(raw,raw_fallback(raw),[],em)['cocu_coverage'] is None
    # Five identical raw captions: explicit fallback rather than hallucination.
    dup=[raw[0]]*5; rp2,p2,_=build_pool(dup,10,[],cfg,3)
    for c in p2:em.setdefault(c['text'],e[0])
    chosen,tr=select(dup,p2,em,filt)
    assert len(chosen)==5 and any(t['rule']=='raw_duplicate_fallback' for t in tr)
    print('PASS: actual ECSD helpers, fixed budget, rank, cap, coverage, fallback')
if __name__=='__main__':main()
