#!/usr/bin/env python3
"""Thin adapters for CoCu + ECSD; run from the Talk2DINO root."""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / 'experiments/5k_ecsd', ROOT / 'experiments/5k_ecsd_v3',
          ROOT / 'experiments/cocu_imagelevel_compare'):
    sys.path.insert(0, str(p))
import prepare as old_prepare
from build_curated_concepts import load_exact_gallery, build_image_semantics, normalize_phrase
from candidate_quality.build_candidate_pool_v3 import build_candidates, candidate_id_for
from candidate_quality.semantic_role_classifier import content_tokens, classify_semantic_roles, quality_flags
from selection_ablation.selection_methods_v3 import build_fact_weights, choose_anchor, DEFAULT_WEIGHTS, weighted_jaccard
from utils.text_utils import canonical_surface_text
from clip_utils import load_clip_model, encode_texts
from config_utils import load_config

MAIN_ARMS = ('raw', 'rich_diversity', 'ecsd', 'cocu_ranked', 'cocu_ecsd')
EXTRA_ARMS = ('cocu_aug', 'cocu_b1', 'cocu_b2', 'cocu_b3')
ALL_ARMS = MAIN_ARMS + EXTRA_ARMS


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(cond, message):
    if not cond:
        raise ValueError(message)


def get_rows(args):
    return read(args.work / 'source.json')


def init(args):
    rows = read(args.captions)
    require(isinstance(rows, list), 'Expected list of image records')
    require(len(rows) == args.expected_images, f'Expected {args.expected_images} source images, found {len(rows)}')
    ids = [int(r['image_id']) for r in rows]
    require(len(set(ids)) == len(ids), 'Duplicate source IDs')
    for r in rows:
        for k in ('raw_captions', 'rich_diversity_captions'):
            v = r.get(k)
            require(isinstance(v, list) and len(v) == 5 and all(isinstance(t,str) and t.strip() for t in v), f"Invalid {k} at {r['image_id']}")
    rows = sorted(rows, key=lambda r: int(r['image_id']))
    if args.limit:
        rows = rows[:args.limit]
    rows = [{'image_id': int(r['image_id']), 'raw_captions': r['raw_captions'], 'rich_diversity_captions': r['rich_diversity_captions']} for r in rows]
    require(0 < args.val_images < len(rows), 'Invalid val size')
    ids = [r['image_id'] for r in rows]
    shuffled = ids[:]; random.Random(args.split_seed).shuffle(shuffled)
    val = set(shuffled[:args.val_images]); train = set(ids) - val
    require(len(train) > args.top_k, 'Train split must have more images than top-k')
    work = args.work
    write(work/'source.json', rows)
    write(work/'split.json', {'train':sorted(train), 'val':sorted(val), 'seed':args.split_seed, 'source_sha256':digest(args.captions), 'source_gallery_sha256':digest(args.gallery)})
    # Reuse existing image resolver, symlink staging and DINO base schema.
    old_prepare.ARMS = {'raw':'raw_captions'}
    old_prepare.init(argparse.Namespace(captions=str(work/'source.json'), images=str(args.images), work=str(work), expected_images=len(rows)))
    base = old_prepare.torch_load(work/'base.pth')
    images = [x for x in base['images'] if int(x['id']) in train]
    caps = {r['image_id']:r['raw_captions'] for r in rows if r['image_id'] in train}
    anns = [{'id':i*10+j, 'image_id':i, 'caption':t} for i in sorted(train) for j,t in enumerate(caps[i])]
    # Existing exact-match vocabulary is a lexicon only: restrict to concepts
    # actually present in training raw captions, never val or rich captions.
    gallery = load_exact_gallery(args.gallery)
    semantics = build_image_semantics(images, caps, gallery)
    observed = set(c for ss in semantics for c in ss)
    filtered = [c for c in gallery if c in observed]
    require(bool(filtered), 'No gallery concepts observed in train captions')
    write(work/'train_coco.json', {'images':images, 'annotations':anns})
    write(work/'train_gallery.json', {'concept':filtered})
    print(f'[init] {len(train)} train / {len(val)} val; {len(filtered)} train-only concepts')


def build_pool(raw, image_id, matches, config, max_concepts):
    raw_pool, _ = build_candidates(raw, image_id, config)
    require(any(c['candidate_type']=='original' for c in raw_pool), f'No original candidate {image_id}')
    pool = list(raw_pool)
    raw_facts = set().union(*(content_tokens(t) for t in raw))
    known = set(canonical_surface_text(c['text']) for c in pool)
    seen = set(); eligible = []
    for entry in matches:
        concept = normalize_phrase(entry['concept']); score = float(entry['score'])
        facts = content_tokens(concept)
        # Conservative near-duplicate filter in addition to CoCu exact match.
        fact_key = frozenset(facts)
        if not math.isfinite(score) or not facts or facts <= raw_facts or fact_key in seen:
            continue
        text = f'a photo of a {concept}'  # same template as original CoCu encoder
        key = canonical_surface_text(text)
        if key in known:
            continue
        flags = quality_flags(concept, 'cocu', {'min_content_tokens':{'cocu':1}, 'max_words':36})
        if flags:
            continue
        rank = len(eligible)+1
        eligible.append(concept); seen.add(fact_key); known.add(key)
        categories = set(classify_semantic_roles(concept)['categories']) - {'Unknown'}
        pool.append({'candidate_id':candidate_id_for(image_id,key), 'text':text,
                     'candidate_type':'cocu', 'facts':sorted(facts), 'categories':sorted(categories),
                     'quality_flags':[], 'heuristic_valid':True, 'source_caption_ids':[], 'source_spans':[],
                     'concept':concept, 'cocu_score':score, 'cocu_rank':rank, 'evidence':'retrieved_concept_proposal'})
        if len(eligible) >= max_concepts:
            break
    return raw_pool, pool, eligible


def is_cocu(c):
    return c['candidate_type']=='cocu'


def roles(c):
    return set(c.get('categories', [])) - {'Unknown'}


def raw_fallback(raw):
    return [{'text':t, 'facts':sorted(content_tokens(t)), 'categories':classify_semantic_roles(t)['categories'], 'candidate_type':'original', 'candidate_id':f'raw_slot_{j}'} for j,t in enumerate(raw)]


def select(raw, pool, embeddings, filter_config, method='B4', max_selected=2, redundancy=0.1, ranked=False):
    raw_pool = [c for c in pool if not is_cocu(c)]
    anchor = choose_anchor(raw_pool, raw, filter_config)
    selected = [anchor]; trace = [{'rule':'raw_anchor'}]
    _, rw = build_fact_weights(raw)
    cw = {c['concept']:1/c['cocu_rank'] for c in pool if is_cocu(c)}
    weights = DEFAULT_WEIGHTS[method]
    def coverage(new, w):
        return sum(w.get(x,0) for x in new)/(sum(w.values()) or 1.)
    def add(c, why):
        selected.append(c); trace.append(why)
    def unused(c):
        return canonical_surface_text(c['text']) not in {canonical_surface_text(x['text']) for x in selected}
    def under_cap(c):
        return not is_cocu(c) or sum(is_cocu(x) for x in selected)<max_selected
    if ranked:
        for c in sorted((c for c in pool if is_cocu(c)), key=lambda c:c['cocu_rank']):
            if len(selected)<5 and under_cap(c) and unused(c):
                add(c, {'rule':'cocu_rank'})
    else:
        while len(selected)<5:
            seen_raw = set().union(*(set(c['facts']) for c in selected)) & set(rw)
            seen_cocu = {c['concept'] for c in selected if is_cocu(c)}
            seen_roles = set().union(*(roles(c) for c in selected))
            valid = [c for c in pool if unused(c) and under_cap(c) and not c.get('quality_flags') and not c.get('unsupported_content_tokens')]
            if not valid:
                break
            best = None; best_score = -math.inf; best_parts = None
            for c in valid:
                facts = set(c['facts'])
                cr = coverage(facts-seen_raw,rw)
                cc = coverage({c['concept']}-seen_cocu,cw) if is_cocu(c) else 0.
                cov = .6*cr+.4*cc if cw else cr
                div = sum(float(((1-torch.dot(embeddings[c['text']],embeddings[x['text']]))/2).clamp(0,1)) for x in selected)/len(selected)
                role = len(roles(c)-seen_roles)/5
                red = max(weighted_jaccard(facts,x['facts'],rw) for x in selected)
                # B1/B2/B3 are pure ablations; B4 includes the shared penalty.
                score = weights['coverage']*cov+weights['diversity']*div+weights['role_novelty']*role-(redundancy*red if method=='B4' else 0.)
                if score>best_score:
                    best,best_score,best_parts=c,score,{'rule':method,'score':score,'delta_raw':cr,'delta_cocu':cc,'diversity':div,'role_novelty':role,'redundancy':red}
            add(best,best_parts)
    # Preserve raw evidence instead of relaxing invalid fragments or inventing text.
    for c in raw_fallback(raw):
        if len(selected)<5 and unused(c):
            add(c,{'rule':'raw_distinct_fallback'})
    k=0
    while len(selected)<5:
        add(raw_fallback(raw)[k%5],{'rule':'raw_duplicate_fallback'}); k+=1
    require(len(selected)==5 and sum(is_cocu(c) for c in selected)<=max_selected, 'Selection constraint failed')
    return selected, trace


def metrics(raw, chosen, eligible, embeddings):
    _, weights = build_fact_weights(raw)
    facts = set().union(*(set(c['facts']) for c in chosen))
    cocu = {c['concept'] for c in chosen if is_cocu(c)}
    em = torch.stack([embeddings[c['text']] for c in chosen]); sim=em@em.T
    pair = sim[torch.triu_indices(len(chosen),len(chosen),offset=1).unbind()].mean().item()
    return {'cisd':1-pair, 'raw_coverage':sum(weights.get(f,0) for f in facts)/(sum(weights.values()) or 1),
            'cocu_coverage':len(cocu)/len(eligible) if eligible else None,
            'cocu_slots':sum(is_cocu(c) for c in chosen), 'cocu_slot_share':sum(is_cocu(c) for c in chosen)/len(chosen),
            'role_coverage':len(set().union(*(roles(c) for c in chosen)))/5,
            'duplicate_slots':len(chosen)-len({canonical_surface_text(c['text']) for c in chosen}),
            'caption_count':len(chosen)}


def generate(args):
    w=args.work; rows=get_rows(args); split=read(w/'split.json'); train=set(split['train'])
    cocu_data=read(w/'cocu_matches.json'); require(cocu_data['meta']['backend']=='clip' and cocu_data['meta']['include_self'] is False, 'Unexpected CoCu backend or retrieval mode')
    cocu=cocu_data['images']; matches={int(r['image_id']):r for r in cocu}
    require(len(matches)==len(cocu) and set(matches)==train,'CoCu IDs differ from train split')
    config=load_config(args.ecsd_config); filt=config['candidate_filter']
    per=[]; texts={}
    for r in rows:
        i=r['image_id']
        if i not in train: continue
        raw=r['raw_captions']; match=matches[i]
        require(match['captions']==raw, f'Stale CoCu captions for {i}')
        raw_pool,pool,eligible=build_pool(raw,i,match['new_curated_concepts'],config,args.max_concepts)
        per.append((r,raw_pool,pool,eligible))
        for t in raw+r['rich_diversity_captions']+[c['text'] for c in pool]: texts.setdefault(t,None)
    clip,model,device=load_clip_model('ViT-B/16',args.device,args.clip_cache)
    strings=list(texts); em=encode_texts(strings,clip,model,device,batch_size=args.batch_size)
    require(bool(torch.isfinite(em).all()),'Nonfinite CLIP embeddings')
    torch.save({'texts':strings,'features':em,'normalized':True},w/'candidate_embeddings.pt')
    embeddings=dict(zip(strings,em)); del model
    fields=[]; output=[]
    with (w/'candidate_pool.jsonl').open('w',encoding='utf-8') as pf,(w/'selection_trace.jsonl').open('w',encoding='utf-8') as tf:
        for r,raw_pool,pool,eligible in per:
            i=r['image_id']; raw=r['raw_captions']; rich=r['rich_diversity_captions']
            result={'raw':(raw_fallback(raw),[]),'rich_diversity':(raw_fallback(rich),[]),
                    'ecsd':select(raw,raw_pool,embeddings,filt,max_selected=args.max_selected),
                    'cocu_ranked':select(raw,pool,embeddings,filt,max_selected=args.max_selected,ranked=True),
                    'cocu_ecsd':select(raw,pool,embeddings,filt,max_selected=args.max_selected),
                    'cocu_aug':(raw_fallback(raw)+[c for c in pool if is_cocu(c)],[])}
            for b in ('B1','B2','B3'):
                result['cocu_'+b.lower()]=select(raw,pool,embeddings,filt,method=b,max_selected=args.max_selected)
            row={'image_id':i,'eligible_cocu':eligible}
            pf.write(json.dumps({'image_id':i,'candidates':pool,'eligible_cocu':eligible},ensure_ascii=False,allow_nan=False)+'\n')
            for arm,(chosen,trace) in result.items():
                row[arm]=[c['text'] for c in chosen]
                m=metrics(raw,chosen,eligible,embeddings)
                # Rich is external comparison; lexical novel coverage measured separately
                # from explicit CoCu selection, never used as a generation source.
                m['eligible_concepts']=len(eligible)
                m['fallback_slots']=sum('fallback' in t['rule'] for t in trace)
                m['cocu_reach']=int(m['cocu_slots']>0)
                m['cocu_lexical_coverage']=sum(any(' '+normalize_phrase(c)+' ' in ' '+normalize_phrase(t)+' ' for t in row[arm]) for c in eligible)/len(eligible) if eligible else None
                fields.append({'image_id':i,'arm':arm,**m})
                tf.write(json.dumps({'image_id':i,'arm':arm,'selected':chosen,'trace':trace},ensure_ascii=False,allow_nan=False)+'\n')
            output.append(row)
    write(w/'selected_captions.json',output)
    with (w/'metrics_per_image.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(fields[0]));writer.writeheader();writer.writerows(fields)
    summaries=[]
    for arm in ALL_ARMS:
        subset=[x for x in fields if x['arm']==arm]; summary={'arm':arm,'images':len(subset)}
        for key in fields[0]:
            if key in ('arm','image_id'):continue
            values=[x[key] for x in subset if x[key] is not None]
            summary['mean_'+key]=sum(values)/len(values) if values else None
        summaries.append(summary)
    write(w/'caption_metrics.json',summaries)
    write(w/'selection_metadata.json',{'source_sha256':digest(w/'source.json'),'split_sha256':digest(w/'split.json'),'cocu_sha256':digest(w/'cocu_matches.json'),'ecsd_config_sha256':digest(args.ecsd_config),'max_concepts':args.max_concepts,'max_selected':args.max_selected,'backend':'clip','coverage_weights':[.6,.4],'b4_redundancy':.1,'cocu_coverage_is_explicit_selection':True,'human_verified':False})
    audit_ids=set(random.Random(42).sample(sorted(train),min(100,len(train))))
    write(w/'manual_audit_100.json',[r for r in output if r['image_id'] in audit_ids])
    print('[select] regenerated pool, CLIP candidate features, all 9 caption arms and diagnostics')


def assemble(args):
    w=args.work; split=read(w/'split.json'); train=split['train']; val=split['val']; rows={r['image_id']:r for r in get_rows(args)}
    selected={r['image_id']:r for r in read(w/'selected_captions.json')}
    require(set(selected)==set(train),'Selected caption IDs mismatch')
    meta=read(w/'selection_metadata.json')
    for file,key in [('source.json','source_sha256'),('split.json','split_sha256'),('cocu_matches.json','cocu_sha256')]:
        require(digest(w/file)==meta[key],f'Stale selection: {file}')
    dino=old_prepare.torch_load(w/'dino.pth'); images={int(x['id']):x for x in dino['images']}
    require(len(images)==len(dino['images']) and set(images)==set(rows),'DINO image IDs mismatch')
    def save(arm, ids, split_name, field):
        im=[]; anns=[]
        for i in ids:
            x=images[i]; require(field in x and torch.is_tensor(x[field]),f'Missing {field} for {i}')
            im.append({'id':i,'file_name':x['file_name'],field:x[field]})
            captions=rows[i]['raw_captions'] if split_name=='val' else selected[i][arm]
            require((5<=len(captions)<=5+meta['max_concepts']) if arm=='cocu_aug' else len(captions)==5,f'Wrong caption count {arm} {i}')
            anns.extend({'id':i*100+j,'image_id':i,'caption':t} for j,t in enumerate(captions))
        torch.save({'images':im,'annotations':anns},w/f'{arm}_{split_name}.pth')
    if not args.skip_val:
        save('raw',val,'val','avg_self_attn_out')
    for arm in args.arms: save(arm,train,'train','disentangled_self_attn')


def audit(args):
    w=args.work; split=read(w/'split.json'); expected=read(w/'selection_metadata.json')['max_concepts']; report={}
    source={r['image_id']:r for r in get_rows(args)}
    selected={r['image_id']:r for r in read(w/'selected_captions.json')}
    for arm,s in [('raw','val')]+[(a,'train') for a in args.arms]:
        file=w/f'{arm}_{s}.pth'; data=old_prepare.torch_load(file); counts=Counter(int(a['image_id']) for a in data['annotations'])
        require(set(counts)==set(split[s])=={int(i['id']) for i in data['images']},f'ID mismatch: {file}')
        require(all(5<=c<=5+expected if arm=='cocu_aug' else c==5 for c in counts.values()),f'Count mismatch: {file}')
        require(all(torch.is_tensor(a.get('ann_feats')) and a['ann_feats'].numel()==512 and bool(torch.isfinite(a['ann_feats']).all()) for a in data['annotations']),f'Bad ann_feats: {file}')
        require(len({a['id'] for a in data['annotations']})==len(data['annotations']),f'Duplicate annotation IDs: {file}')
        actual={}
        for a in data['annotations']: actual.setdefault(int(a['image_id']),[]).append(a['caption'])
        require(all(ts == (source[i]['raw_captions'] if s=='val' else selected[i][arm]) for i,ts in actual.items()),f'Caption mismatch: {file}')
        report[f'{arm}_{s}']={'images':len(counts),'annotations':len(data['annotations']),'sha256':digest(file)}
    write(w/'audit_report.json',{'status':'ok','datasets':report,'shared_validation':'raw_val.pth','selection_sha256':digest(w/'selected_captions.json')})
    print('[audit] PASS')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['init','select','assemble','audit']);p.add_argument('--work',type=Path,required=True)
    p.add_argument('--captions',type=Path,default=Path('data/coco2014_subset_50k/5k_rich_diversity.json'));p.add_argument('--images',type=Path,default=Path('data/coco2014_subset_50k'))
    p.add_argument('--gallery',type=Path,default=ROOT/'experiments/cocu_imagelevel_compare/MSCOCO14_train_gallery_exactmatch.json');p.add_argument('--ecsd-config',type=Path,default=ROOT/'experiments/5k_ecsd_v3/configs/default.json')
    p.add_argument('--expected-images',type=int,default=5000);p.add_argument('--limit',type=int,default=0);p.add_argument('--val-images',type=int,default=500);p.add_argument('--split-seed',type=int,default=123);p.add_argument('--top-k',type=int,default=8)
    p.add_argument('--max-concepts',type=int,default=3);p.add_argument('--max-selected',type=int,default=2);p.add_argument('--device',default='cuda');p.add_argument('--clip-cache',default='~/.cache/clip');p.add_argument('--batch-size',type=int,default=256);p.add_argument('--arms',nargs='+',choices=ALL_ARMS,default=list(MAIN_ARMS));p.add_argument('--skip-val',action='store_true')
    args=p.parse_args();require(1<=args.max_selected<=4 and args.max_selected<=args.max_concepts<=20,'Invalid concept cap');args.work.mkdir(parents=True,exist_ok=True)
    {'init':init,'select':generate,'assemble':assemble,'audit':audit}[args.stage](args)

if __name__=='__main__':main()
