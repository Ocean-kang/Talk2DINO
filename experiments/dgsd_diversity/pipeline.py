#!/usr/bin/env python3
"""DGSD offline gallery pipeline. Run from Talk2DINO root."""
import argparse
import collections as C
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ECSD = 'experiments.5k_ecsd.ecsd_core'
COCU = 'experiments.cocu_imagelevel_compare.build_curated_concepts'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)); tmp.replace(p)


def load(p):
    return torch.load(p, map_location='cpu', weights_only=False)


def norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def raw_records(path):
    data = read(path); grouped = C.defaultdict(list)
    for a in data['annotations']:
        if str(a['caption']).strip():
            grouped[int(a['image_id'])].append((int(a['id']), a['caption'].strip()))
    result = []
    for im in sorted(data['images'], key=lambda x: int(x['id'])):
        i = int(im['id']); caps = sorted(grouped[i])
        if len(caps) < 5:
            raise ValueError(f'image {i}: expected at least five raw captions')
        result.append({'id': i, 'file_name': im['file_name'], 'captions': [c for _,c in caps[:5]], 'original_count': len(caps), 'all_raw': [c for _,c in caps] if len(caps)>5 else None})
    assert len({r['id'] for r in result}) == len(result)
    return result


def prepare(a):
    train, val = raw_records(a.train_json), raw_records(a.val_json)
    byid = {r['id']:r for r in train}
    if set(byid) & {r['id'] for r in val}: raise ValueError('train/val overlap')
    if a.subset:
        s = read(a.subset)
        if isinstance(s, dict): s = s.get('images', s.get('records'))
        target = []
        for item in s:
            i = int(item if isinstance(item, int) else item.get('image_id', item.get('id')))
            r = dict(byid[i])
            if isinstance(item, dict):
                raw = item.get('raw_captions')
                if raw is not None:
                    if len(raw) != 5 or not all(isinstance(c,str) and c.strip() for c in raw): raise ValueError(f'bad raw {i}')
                    if not set(c.strip() for c in raw).issubset(set(r['all_raw'] or r['captions'])):
                        raise ValueError(f'raw mismatch {i}: subset must use the same five official captions')
                    r['captions'] = raw
                rich = item.get('rich_diversity_captions')
                if rich is not None:
                    if len(rich)!=5 or not all(isinstance(c,str) and c.strip() for c in rich): raise ValueError(f'bad rich {i}')
                    r['rich_diversity'] = rich
            target.append(r)
    else:
        target = train.copy(); random.Random(a.seed).shuffle(target)
    if a.size: target = target[:a.size]
    if not target or (a.size and len(target)!=a.size) or len({r['id'] for r in target})!=len(target): raise ValueError('invalid target size/IDs')
    # Use the exact same raw captions for target and bank when they overlap.
    target_map = {r['id']:r for r in target}
    bank = target if a.bank_scope=='target' else [target_map.get(r['id'],r) for r in train]
    bank = sorted(bank,key=lambda r:r['id'])
    random.Random(a.head_seed).shuffle(val)
    held = val[:a.head_size]
    if len(held)!=a.head_size: raise ValueError('insufficient val images')
    for name, rows in [('bank',bank),('target',target),('head_val',held)]: write(a.out/f'{name}.json',rows)
    write(a.out/'protocol.json', {'bank_scope':a.bank_scope,'bank_images':len(bank),'target_images':len(target),'head_val_images':len(held),'seed':a.seed,'head_seed':a.head_seed,'raw_policy':'first five by annotation ID; subset order preserved when supplied','teacher':str(a.teacher),'teacher_sha256':file_hash(a.teacher) if a.teacher else None})


def file_hash(p):
    import hashlib
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def extract_facts(doc, ecsd):
    """Noun concepts and explicitly bound adjective+noun phrases. Never invent a relation."""
    facts = {}
    for chunk in doc.noun_chunks:
        root = chunk.root
        if root.pos_ not in {'NOUN','PROPN'}: continue
        if root.lemma_.lower() in {'photo','picture','image','view','thing','lot','group','couple','number','kind','type'}: continue
        parts = [t for t in chunk if t.i==root.i or (t.dep_=='compound' and t.head.i==root.i and t.pos_ in {'NOUN','PROPN'})]
        if not parts or len(parts)>3: continue
        parts.sort(key=lambda t:t.i)
        noun=' '.join(t.lemma_.lower() for t in parts)
        surface=' '.join(t.text.lower() for t in parts)
        if not re.fullmatch(r'[a-z]+(?: [a-z]+){0,2}',noun): continue
        role='scene' if root.lemma_.lower() in ecsd.CONTEXT_WORDS else 'object'
        facts[noun]={'key':noun,'phrase':surface,'role':role,'noun':noun,'span':chunk.text}
        for adj in chunk:
            if adj.dep_=='amod' and adj.head.i==root.i and adj.lower_ in ecsd.ATTRIBUTE_WORDS:
                key=adj.lower_+' '+noun
                facts[key]={'key':key,'phrase':adj.lower_+' '+surface,'role':'attribute','noun':noun,'span':chunk.text}
    return list(facts.values())


def text_stage(a):
    import spacy
    import clip
    if read(a.out/'protocol.json')['teacher_sha256'] != file_hash(a.teacher): raise ValueError('teacher differs from prepare stage')
    ecsd=importlib.import_module(ECSD)
    cocu=importlib.import_module(COCU)
    nlp=spacy.load(a.spacy_model, disable=['ner'])
    bank=read(a.out/'bank.json'); val=read(a.out/'head_val.json')
    gallery={}; image_keys={}; records={}
    pairs=((cap,(r['id'],j,cap,is_bank)) for rows,is_bank in [(bank,True),(val,False)] for r in rows for j,cap in enumerate(r['captions']))
    for doc,(i,j,cap,is_bank) in tqdm(nlp.pipe(pairs,as_tuples=True,batch_size=256),total=5*(len(bank)+len(val)),desc='Raw concept parsing'):
        rec=records.setdefault(i,{'facts':{},'roles':{},'semantic_phrases':{}})
        candidates=ecsd.build_candidates([cap])
        roles={x['role'] for x in candidates}
        if any(t.dep_=='amod' for t in doc): roles.add('attribute')
        if any(t.dep_=='prep' for t in doc): roles.add('relation')
        if any(t.lemma_.lower() in ecsd.CONTEXT_WORDS for t in doc): roles.add('context')
        rec['roles'][j]=sorted(roles)
        # Preserve explicit main/action/relation/context source phrases for audit;
        # only nouns and bound attributes become transferable gallery concepts.
        rec['semantic_phrases'][j]=[{'text':x['text'],'role':x['role'],'source_spans':x['source_spans']} for x in candidates if x['candidate_type']!='noun_phrase']
        for f in extract_facts(doc,ecsd):
            k=cocu.normalize_phrase(f['key']); f['key']=k
            rec['facts'][k]=f
            if is_bank:
                g=gallery.setdefault(k,{'key':k,'role':f['role'],'noun':f['noun'],'phrase':f['phrase'],'sources':[],'frequency':0})
                g['frequency']+=1
                g['sources'].append([i,j,cap,f['span']])
    # Frequency = distinct source images; full provenance kept separately.
    for g in gallery.values():
        g['caption_frequency']=g['frequency']; g['frequency']=len({s[0] for s in g['sources']})
    gallery=[g for g in gallery.values() if g['frequency']>=a.min_freq]
    gallery.sort(key=lambda g:g['key'])
    if not gallery: raise ValueError('empty text gallery')
    for i,r in records.items(): image_keys[i]=sorted(r['facts'])
    write(a.out/'text'/'concepts.json',gallery)
    write(a.out/'text'/'image_facts.json',records)
    # CLIP raw feature is kept (projector was trained on unnormalized CLIP outputs).
    model,_=clip.load('ViT-B/16',device=a.device); model.eval()
    from experiments.Caption_Head_Visualization.run import load_projector
    projector=load_projector(a.config,a.teacher,a.device)
    prompts=['a photo of '+g['phrase'] for g in gallery]
    e=encode(model,prompts,a.device,a.text_batch)
    with torch.no_grad():
        p=torch.cat([F.normalize(projector.project_clip_txt(t.to(a.device).float()).float(),dim=-1).cpu() for t in e.split(a.text_batch)])
    torch.save({'clip':e,'projected':p,'keys':[g['key'] for g in gallery]}, a.out/'text'/'features.pt')
    write(a.out/'text'/'summary.json',{'concepts':len(gallery),'role_counts':dict(C.Counter(g['role'] for g in gallery)),'source_images':len(bank),'min_freq':a.min_freq})


@torch.no_grad()
def encode(model, texts, device, bs):
    import clip
    return torch.cat([model.encode_text(clip.tokenize(texts[i:i+bs],truncate=True).to(device)).float().cpu() for i in range(0,len(texts),bs)])


def visual_stage(a):
    from PIL import Image
    from experiments.Caption_Head_Visualization.vision import DinoHeadExtractor
    from experiments.Caption_Head_Visualization.data import resolve_image
    from experiments.Caption_Head_Visualization.core import head_pool
    from src.hooks import feats,process_self_attention
    # Batch adaptation of the existing extractor: same model, transforms, QKV hook and pooling.
    ext=DinoHeadExtractor(device=a.device,size=448,repo=a.dino_repo,hub_source=a.hub_source)
    try:
        for split,root in [('bank',a.train_root),('head_val',a.val_root)]:
            rows=read(a.out/f'{split}.json'); n=len(rows); d=a.out/'visual'/split; d.mkdir(parents=True,exist_ok=True)
            arrays={k:np.lib.format.open_memmap(d/f'{k}.npy',mode='w+',dtype=dt,shape=shape) for k,dt,shape in [
                ('cls','float16',(n,768)),('heads','float32',(n,12,768)),('regions','float16',(n,12,768)),('avg','float32',(n,768)),('masks','uint8',(n,12,128))]}
            if split=='head_val': arrays['attention']=np.lib.format.open_memmap(d/'attention.npy',mode='w+',dtype='float32',shape=(n,12,1024))
            for st in tqdm(range(0,n,a.vision_batch),desc=f'DINO {split}'):
                items=rows[st:st+a.vision_batch]; tensors=[]
                for r in items:
                    with Image.open(resolve_image(root,r)) as im: tensors.append(ext.normalize(ext.crop(ext.resize(im.convert('RGB')))))
                x=torch.stack(tensors).to(a.device); b=len(items)
                with torch.no_grad():
                    feats.pop('self_attn',None); z=ext.model(x,is_training=True); patches=z['x_norm_patchtokens'].float()
                    avg,logits=process_self_attention(feats['self_attn'],b,1029,12,768,64**-0.5,5,True)
                    heads,attn=head_pool(patches,logits.float())
                    # Local regions = top attention patches (not semantic segmentation masks).
                    mask=torch.zeros_like(attn,dtype=torch.bool); mask.scatter_(-1,attn.topk(math.ceil(1024*a.patch_fraction),dim=-1).indices,True)
                    local=(attn*mask).float(); local=local/local.sum(-1,keepdim=True).clamp_min(1e-12)
                    region=F.normalize(local@patches,dim=-1)
                    values={'cls':F.normalize(z['x_norm_clstoken'].float(),dim=-1),'heads':heads,'regions':region,'avg':(avg.unsqueeze(-1)*patches).mean(1),'masks':np.packbits(mask.cpu().numpy(),axis=-1)}
                    if split=='head_val': values['attention']=attn
                    for k,v in values.items(): arrays[k][st:st+b]=v.cpu().numpy() if torch.is_tensor(v) else v
                    feats.pop('self_attn',None)
            for v in arrays.values(): v.flush()
            write(d/'ids.json',[r['id'] for r in rows])
    finally: ext.close()


def arrays(a,split):
    d=a.out/'visual'/split
    data={p.stem:np.load(p,mmap_mode='r') for p in d.glob('*.npy')}
    data['ids']=read(d/'ids.json'); return data


def concept_labels(heads, regions, projected, candidates, sim, margin):
    if not candidates: return []
    # Label against both ORIGINAL pooled heads and localized region features.
    h=norm(heads)@projected[candidates].T; r=norm(regions)@projected[candidates].T
    score=np.minimum(h,r); labels=[]
    for j,row in enumerate(score):
        order=np.argsort(-row,kind='stable'); best=order[0]; runner=row[order[1]] if len(order)>1 else -1.
        if row[best]>=sim and row[best]-runner>=margin:
            labels.append((j,candidates[best],float(row[best]),float(row[best]-runner)))
    return labels


def make_index(v, a):
    import faiss
    faiss.omp_set_num_threads(a.faiss_threads)
    n,d=v.shape
    if n<1: raise ValueError('empty retrieval index')
    if n<20000:
        idx=faiss.IndexFlatIP(d)
    else:
        cells=min(1024,max(32,int(math.sqrt(n))))
        idx=faiss.IndexIVFFlat(faiss.IndexFlatIP(d),d,cells,faiss.METRIC_INNER_PRODUCT)
        sample=np.random.default_rng(a.seed).choice(n,min(n,max(40000,cells*40)),replace=False)
        idx.train(np.ascontiguousarray(norm(v[sample])))
        idx.nprobe=min(cells,a.nprobe)
    for s in range(0,n,16384): idx.add(np.ascontiguousarray(norm(v[s:s+16384])))
    return idx


def index_stage(a):
    import faiss
    g=read(a.out/'text'/'concepts.json'); rec=read(a.out/'text'/'image_facts.json'); p=load(a.out/'text'/'features.pt')['projected'].numpy()
    ids={x['key']:i for i,x in enumerate(g)}; bank=arrays(a,'bank')
    rows=[]
    for i,image_id in enumerate(tqdm(bank['ids'],desc='Bootstrap pseudo labels')):
        # Anchor only to original image facts. Attributes stored as joint phrases, not detached adjectives.
        # Separate attribute competition prevents a noun and its adjective phrase from being false negatives.
        cand=[ids[k] for k in rec[str(image_id)]['facts'] if k in ids]
        for typ in ('object','attribute','scene'):
            c=[k for k in cand if g[k]['role']==typ]
            for h,k,s,m in concept_labels(bank['heads'][i],bank['regions'][i],p,c,a.label_sim,a.label_margin):
                rows.append((i,h,k,s,m))
    if not rows: raise ValueError('no visual labels: inspect teacher and thresholds')
    labels=np.array(rows,dtype=np.float64); d=a.out/'visual'; np.save(d/'labels.npy',labels)
    # Multiple concept associations may share a region; indexed rows retain their exact association.
    regions=np.lib.format.open_memmap(d/'labeled_regions.npy',mode='w+',dtype='float16',shape=(len(labels),768))
    for st in range(0,len(labels),16384):
        x=labels[st:st+16384]; regions[st:st+len(x)]=bank['regions'][x[:,0].astype(int),x[:,1].astype(int)]
    regions.flush()
    faiss.write_index(make_index(bank['cls'],a),str(d/'image.index'))
    faiss.write_index(make_index(regions,a),str(d/'region.index'))
    write(d/'summary.json',{'labeled_rows':len(rows),'labeled_images':len(set(labels[:,0])),'labeled_concepts':len(set(labels[:,2])),'label_sim':a.label_sim,'label_margin':a.label_margin,'region_mask':'top attention patches, packbits; not ground truth','patch_fraction':a.patch_fraction})


def evidence_for(row, bank, concepts, records, projected, idx_map, labels, text_hits, visual_hits, query_heads, query_regions, a):
    """Cross-image candidate discovery followed by target-local verification."""
    i=row['id']; raw=records[str(i)]['facts']; text=C.defaultdict(set); visual=C.defaultdict(dict)
    for j in text_hits:
        if j<0 or bank['ids'][j]==i: continue
        source=bank['ids'][j]
        for k in records[str(source)]['facts']:
            if k in idx_map: text[idx_map[k]].add(source)
    ds, js=visual_hits
    for h in range(len(js)):
        for sim, j in zip(ds[h],js[h]):
            if j<0 or sim<a.neighbor_sim: continue
            b, bh, k, conf, _=labels[j]; source=bank['ids'][int(b)]; k=int(k)
            if source==i: continue
            # Count unique source images, not multiple heads from one image.
            votes=visual[k].setdefault(h,{})
            if source not in votes or votes[source][0]<sim:
                votes[source]=(float(sim),int(bh),float(conf))
    union=set(text)|set(visual)
    raw_ids={idx_map[k] for k in raw if k in idx_map}
    all_ids=sorted(union|raw_ids)
    if not all_ids: return []
    hsim=norm(query_heads)@projected[all_ids].T
    rsim=norm(query_regions)@projected[all_ids].T
    scores=np.minimum(hsim,rsim)
    evidence=[]
    for col,k in enumerate(all_ids):
        g=concepts[k]; key=g['key']; typ=g['role']
        if k not in union or key in raw: continue
        if typ=='attribute' and (not a.allow_attributes or g['noun'] not in raw): continue
        # Additional surface-level guard against parser misses.
        if any(re.search(r'(?<![a-z])'+re.escape(g['phrase'])+r'(?![a-z])',c.lower()) for c in row['captions']): continue
        # Compete only against same-type concepts, and for attributes only against same-noun variants.
        competitors=[c for c,j in enumerate(all_ids) if j!=k and concepts[j]['role']==typ and (typ!='attribute' or concepts[j]['noun']==g['noun'])]
        best=None
        for h in range(12):
            s=float(scores[h,col]); runner=max((float(scores[h,c]) for c in competitors),default=-1.)
            margin=s-runner
            v=visual[k].get(h,{}) if k in visual else {}
            tc=len(text.get(k,()))
            # Text path requires at least 2 sources; visual path requires matching region votes.
            text_ok=tc>=a.min_text_votes
            visual_ok=len(v)>=a.min_visual_votes
            if not (text_ok or visual_ok) or s<a.verify_sim or margin<a.verify_margin: continue
            if typ=='attribute':
                # Joint phrase, matched on same target region; require distinct positive neighbors
                # plus a competing attribute and the noun alone. Default disabled.
                noun_id=idx_map.get(g['noun']); noun_col=all_ids.index(noun_id) if noun_id in all_ids else None
                if not visual_ok or not competitors or noun_col is None or s<float(scores[h,noun_col])+a.attribute_gain: continue
            rank=s+0.03*min(tc,5)+0.04*min(len(v),5)+0.05*max(0,margin)
            item={'key':key,'phrase':g['phrase'],'role':typ,'noun':g['noun'],'head':h,'score':s,'head_cosine':float(hsim[h,col]),'region_cosine':float(rsim[h,col]),'margin':margin,'text_votes':tc,'visual_votes':len(v),'text_ok':text_ok,'visual_ok':visual_ok,'text_sources':sorted(text.get(k,())),'visual_sources':[{'image_id':src,'cosine':v[src][0],'source_head':v[src][1],'teacher_confidence':v[src][2]} for src in sorted(v)],'rank':rank}
            # Keep path-specific best candidates so ablation does not accidentally remove a valid alternative head.
            evidence.append(item)
    return sorted(evidence,key=lambda x:(-x['rank'],x['key'],x['head']))


def compose(row, record, evidence, mode, max_new, ecsd):
    raw=row['captions']; roles=record['roles']; used=set(); seen=set(); chosen=[]; traces=[]
    eligible=[e for e in evidence if (mode=='dgsd' and (e['text_ok'] or e['visual_ok'])) or (mode=='text' and e['text_ok']) or (mode=='visual' and e['visual_ok'])]
    def add(c,role,source,details=None):
        key=' '.join(c.lower().split()); seen.add(key); chosen.append(c)
        traces.append({'role':role,'source':source,'evidence':details})
    def raw_pick(role):
        # Preserve distinct raw sentences where possible; prefer a matching semantic role,
        # then prefer uncovered content words (ECSD's original token normalization).
        covered=set().union(*(ecsd.content_tokens(c) for c in chosen)) if chosen else set()
        avail=[j for j in range(5) if j not in used and ' '.join(raw[j].lower().split()) not in seen]
        if not avail: avail=[j for j in range(5) if j not in used] or list(range(5))
        desired={'main':{'main','action'},'attribute':{'attribute'},'local':{'entity'},'relation':{'relation'},'scene':{'context'}}[role]
        j=max(avail,key=lambda j:(bool(desired & set(roles[str(j)])),len(ecsd.content_tokens(raw[j])-covered),len(ecsd.content_tokens(raw[j])),-j))
        used.add(j); add(raw[j],role,'raw',{'raw_index':j})
    raw_pick('main'); nnew=0; newkeys=set(); newheads=set()
    for role,typ in [('attribute','attribute'),('local','object'),('relation',None),('scene','scene')]:
        # No synthetic actions or relationships; raw sentences preserve existing binding.
        options=[e for e in eligible if e['role']==typ and e['key'] not in newkeys]
        cand=max(options,key=lambda e:e['rank'] + .025*(e['head'] not in newheads),default=None)
        if cand is not None and nnew<max_new:
            # A caption with a single verified phrase never combines unsupported facts.
            cap='Visible in the image: '+cand['phrase']+'.'
            if ' '.join(cap.lower().split()) not in seen:
                add(cap,role,'gallery',cand); newkeys.add(cand['key']); newheads.add(cand['head']); nnew+=1; continue
        raw_pick(role)
    assert len(chosen)==5
    return chosen,traces


def discover(a):
    import faiss
    ecsd=importlib.import_module(ECSD)
    concepts=read(a.out/'text'/'concepts.json'); rec=read(a.out/'text'/'image_facts.json'); projected=load(a.out/'text'/'features.pt')['projected'].numpy()
    idx_map={g['key']:j for j,g in enumerate(concepts)}; bank=arrays(a,'bank'); val=arrays(a,'head_val')
    lookup={i:j for j,i in enumerate(bank['ids'])}; vlookup={i:j for j,i in enumerate(val['ids'])}
    d=a.out/'visual'; labels=np.load(d/'labels.npy',mmap_mode='r'); ii=faiss.read_index(str(d/'image.index')); ri=faiss.read_index(str(d/'region.index'))
    faiss.omp_set_num_threads(a.faiss_threads)
    for ix in (ii,ri):
        if hasattr(ix,'nprobe'): ix.nprobe=a.nprobe
    for split,data,mapping in [('target',bank,lookup),('head_val',val,vlookup)]:
        rows=read(a.out/f'{split}.json'); result=[]; audit=[]
        audit_path=a.out/'captions'/f'{split}_evidence.jsonl'; audit_path.parent.mkdir(parents=True,exist_ok=True)
        audit_tmp=audit_path.with_suffix('.tmp'); audit_tmp.write_text('')
        for st in tqdm(range(0,len(rows),a.query_batch),desc=f'DGSD {split}'):
            batch=rows[st:st+a.query_batch]; inds=[mapping[r['id']] for r in batch]
            _,tidx=ii.search(np.ascontiguousarray(norm(data['cls'][inds])),min(ii.ntotal,a.image_k+1))
            # 12 region queries per image, oversampling to compensate self/duplicate region hits.
            q=norm(data['regions'][inds]).reshape(-1,768); dist,vidx=ri.search(np.ascontiguousarray(q),min(ri.ntotal,a.region_k*3))
            dist=dist.reshape(len(batch),12,-1); vidx=vidx.reshape(len(batch),12,-1)
            for j,r in enumerate(batch):
                # Remove self before enforcing K (including all labels associated with same image).
                t=[int(x) for x in tidx[j] if x>=0 and bank['ids'][int(x)]!=r['id']][:a.image_k]
                vd=[]; vi=[]
                for h in range(12):
                    pairs=[(float(s),int(x)) for s,x in zip(dist[j,h],vidx[j,h]) if x>=0 and bank['ids'][int(labels[x,0])]!=r['id']][:a.region_k]
                    vd.append([s for s,x in pairs]); vi.append([x for s,x in pairs])
                e=evidence_for(r,bank,concepts,rec,projected,idx_map,labels,t,(vd,vi),data['heads'][inds[j]],data['regions'][inds[j]],a)
                out={'image_id':r['id'],'raw_captions':r['captions']}; detail={'image_id':r['id'],'verified_candidates':e}
                if 'rich_diversity' in r: out['rich_diversity_captions']=r['rich_diversity']
                for mode in ('dgsd','text','visual'):
                    ev=e if mode=='dgsd' else evidence_for(r,bank,concepts,rec,projected,idx_map,labels,t if mode=='text' else [],(vd,vi) if mode=='visual' else ([[] for _ in range(12)],[[] for _ in range(12)]),data['heads'][inds[j]],data['regions'][inds[j]],a)
                    caps,trace=compose(r,rec[str(r['id'])],ev,mode,a.max_new,ecsd); out[mode+'_captions']=caps; detail[mode]=trace
                result.append(out)
                with audit_tmp.open('a') as f: f.write(json.dumps(detail,ensure_ascii=False)+'\n')
                audit.append({mode:[{'source':x['source'],'role':x['role']} for x in detail[mode]] for mode in ('dgsd','text','visual')})
        write(a.out/'captions'/f'{split}.json',result)
        # JSONL makes audit inspectable without loading all evidence again.
        audit_tmp.replace(audit_path)
        stats={}
        for mode in ('dgsd','text','visual'):
            counts=[sum(x['source']=='gallery' for x in r[mode]) for r in audit]
            stats[mode]={'images':len(counts),'images_with_new':sum(x>0 for x in counts),'new_captions':sum(counts),'mean_new':float(np.mean(counts)),'roles':dict(C.Counter(x['role'] for r in audit for x in r[mode] if x['source']=='gallery'))}
        write(a.out/'captions'/f'{split}_summary.json',stats)


def feature_stage(a):
    """Materialize original COCO PTH format; call upstream CLIP extraction separately."""
    rows=read(a.out/'captions'/('head_val.json' if a.split=='head_val' else 'target.json'))
    src=read(a.out/('head_val.json' if a.split=='head_val' else 'target.json'))
    data=arrays(a,'head_val' if a.split=='head_val' else 'bank'); index={i:j for j,i in enumerate(data['ids'])}
    images=[]; anns=[]
    for r,meta in zip(rows,src):
        i=r['image_id']; assert i==meta['id']; j=index[i]
        im={'id':i,'file_name':meta['file_name'],'disentangled_self_attn':torch.from_numpy(data['heads'][j].copy()),'avg_self_attn_out':torch.from_numpy(data['avg'][j].copy())}
        if a.split=='head_val': im['self_attn_maps']=torch.from_numpy(data['attention'][j].copy())
        images.append(im)
        caps=r.get(a.arm+'_captions')
        if caps is None or len(caps)!=5: raise ValueError(f'{a.arm} unavailable for image {i}')
        for cap in caps: anns.append({'id':len(anns)+1,'image_id':i,'caption':cap})
    p=a.out/'features'/f'{a.arm}_{a.split}_base.pth'; p.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'images':images,'annotations':anns},p)


def head_stage(a):
    from experiments.Caption_Head_Visualization.core import compute_matches
    from experiments.Caption_Head_Visualization.run import load_projector
    old=importlib.import_module('experiments.subset5k_caption_diversity.cross_head_eval')
    arms=a.arms.split(); cap_arms=[x for x in arms if x!='rich_diversity']; data={x:old.load_data(a.out/'features'/f'{x}_head_val.pth') for x in cap_arms}
    ids=[r['id'] for r in read(a.out/'head_val.json')]; output=a.out/'head_analysis'/f'seed_{a.seed}'; output.mkdir(parents=True,exist_ok=True)
    per_image=[]; per_caption=[]; summary=[]; usages=[]
    for w in arms:
        proj=load_projector(a.config,a.out/'checkpoints'/w/f'seed{a.seed}.pth',a.device)
        for c,(ims,anns) in data.items():
            group=[]; counts=C.Counter()
            for i in ids:
                im=ims[i]; annotations=anns[i]; assert len(annotations)==5
                feats=torch.stack([x['ann_feats'].float().flatten() for x in annotations]); heads=im['disentangled_self_attn']
                m=compute_matches(proj,feats,heads,device=a.device); selected=m['best_heads'].tolist(); counts.update(selected)
                row={'weight_arm':w,'caption_arm':c,'image_id':i,'unique_heads':len(set(selected)),'head_coverage':len(set(selected))/12,'entropy_norm5':old.entropy(selected,5)[1],'top1_cosine':float(m['top1_scores'].mean()),'margin':float(m['margins'].mean()),'patch_union_coverage_top10':old.patch_union_coverage(im['self_attn_maps'],selected,.10)}
                group.append(row); per_image.append(row)
                for j,x in enumerate(annotations): per_caption.append({'weight_arm':w,'caption_arm':c,'image_id':i,'caption':x['caption'],'head_number':selected[j]+1,'cosine':float(m['top1_scores'][j]),'margin':float(m['margins'][j]),'all_head_cosines':json.dumps(m['similarities'][j].tolist())})
            s={'weight_arm':w,'caption_arm':c,'images':len(group)}
            for key in ('unique_heads','head_coverage','entropy_norm5','top1_cosine','margin','patch_union_coverage_top10'): s['mean_'+key]=float(np.mean([r[key] for r in group]))
            s['global_head_entropy_norm12']=old.entropy([h for h,n in counts.items() for _ in range(n)],12)[1]
            summary.append(s)
            for h in range(12): usages.append({'weight_arm':w,'caption_arm':c,'head_number':h+1,'count':counts[h],'proportion':counts[h]/(5*len(ids))})
    for name,rows in [('per_image_metrics',per_image),('per_caption_matches',per_caption),('cross_evaluation_summary',summary),('head_usage_distribution',usages)]: old.write_csv(output/f'{name}.csv',rows)
    # Rectangular heatmap allows a rich-trained weight with no held-out rich captions.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for k in ('mean_unique_heads','mean_head_coverage','global_head_entropy_norm12','mean_patch_union_coverage_top10','mean_top1_cosine','mean_margin'):
        mat=np.array([[next(r[k] for r in summary if r['weight_arm']==w and r['caption_arm']==c) for c in cap_arms] for w in arms])
        fig,ax=plt.subplots(figsize=(6,4)); im=ax.imshow(mat,aspect='auto'); ax.set_xticks(range(len(cap_arms)),cap_arms); ax.set_yticks(range(len(arms)),arms); ax.set_xlabel('Held-out caption'); ax.set_ylabel('Trained weight')
        for i in range(len(arms)):
            for j in range(len(cap_arms)): ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center')
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(output/f'{k}.png',dpi=180); plt.close(fig)
    write(output/'protocol.json',{'ids':ids,'weight_arms':arms,'caption_arms':cap_arms,'num_matches':len(per_caption),'definition':'unique argmax cosine heads among 5 captions; max 5; coverage /12; DINO frozen; patch union is not semantic coverage'})


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','text','visual','index','discover','features','head'])
    p.add_argument('--out',type=Path,required=True); p.add_argument('--teacher'); p.add_argument('--config',default='configs/vitb_mlp_infonce.yaml'); p.add_argument('--device',default='cuda')
    p.add_argument('--train-json'); p.add_argument('--val-json'); p.add_argument('--train-root'); p.add_argument('--val-root'); p.add_argument('--subset'); p.add_argument('--size',type=int,default=5000); p.add_argument('--bank-scope',choices=['full','target'],default='full'); p.add_argument('--seed',type=int,default=123); p.add_argument('--head-seed',type=int,default=20261203); p.add_argument('--head-size',type=int,default=50)
    p.add_argument('--spacy-model',default='en_core_web_sm'); p.add_argument('--min-freq',type=int,default=3); p.add_argument('--text-batch',type=int,default=256); p.add_argument('--vision-batch',type=int,default=8); p.add_argument('--dino-repo',default='facebookresearch/dinov2'); p.add_argument('--hub-source',choices=['github','local'],default='github'); p.add_argument('--patch-fraction',type=float,default=.15)
    p.add_argument('--label-sim',type=float,default=.18); p.add_argument('--label-margin',type=float,default=.015); p.add_argument('--verify-sim',type=float,default=.20); p.add_argument('--verify-margin',type=float,default=.015); p.add_argument('--neighbor-sim',type=float,default=.55); p.add_argument('--min-text-votes',type=int,default=2); p.add_argument('--min-visual-votes',type=int,default=2); p.add_argument('--image-k',type=int,default=20); p.add_argument('--region-k',type=int,default=20); p.add_argument('--query-batch',type=int,default=64); p.add_argument('--faiss-threads',type=int,default=8); p.add_argument('--nprobe',type=int,default=32); p.add_argument('--max-new',type=int,default=2); p.add_argument('--allow-attributes',action='store_true'); p.add_argument('--attribute-gain',type=float,default=.01)
    p.add_argument('--arm',choices=['raw','dgsd','text','visual','rich_diversity'],default='dgsd'); p.add_argument('--arms',default='raw dgsd'); p.add_argument('--split',choices=['target','head_val'],default='target'); a=p.parse_args()
    a.out=a.out.resolve(); output_root=(ROOT/'outputs').resolve()
    if not a.out.is_relative_to(output_root) or a.out==output_root: p.error('--out must be a subdirectory of Talk2DINO/outputs')
    a.out.mkdir(parents=True,exist_ok=True)
    if not 0<a.patch_fraction<=1 or not 0<=a.max_new<=3: p.error('invalid fraction or max-new')
    if a.stage in ('prepare','text') and not a.teacher: p.error('--teacher required')
    if a.stage=='prepare' and (not a.train_json or not a.val_json): p.error('train and val JSON required')
    if a.stage=='visual' and (not a.train_root or not a.val_root): p.error('train and val image roots required')
    # Record actual settings per stage; scripts intentionally do not silently reuse stale results.
    write(a.out/'configs'/f'{a.stage}_{a.arm}_{a.split}.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    stages=['prepare','text','visual','index','discover']
    if a.stage in stages:
        pos=stages.index(a.stage)
        for prev in stages[:pos]:
            if not (a.out/'status'/f'{prev}.done').is_file(): raise RuntimeError(f'Run {prev} successfully first')
        for later in stages[pos:]:
            (a.out/'status'/f'{later}.done').unlink(missing_ok=True)
    elif not (a.out/'status'/'discover.done').is_file(): raise RuntimeError('Run discover successfully first')
    {'prepare':prepare,'text':text_stage,'visual':visual_stage,'index':index_stage,'discover':discover,'features':feature_stage,'head':head_stage}[a.stage](a)
    if a.stage in stages: write(a.out/'status'/f'{a.stage}.done',{'ok':True})

if __name__=='__main__': main()
