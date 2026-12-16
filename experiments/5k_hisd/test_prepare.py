#!/usr/bin/env python3
"""CPU synthetic data regression test. Does not train or require repository imports."""
import json
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from prepare import ARMS, FIELD, load, sha


def main():
    torch.manual_seed(31)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        raw={}
        for split, ids in [('train',range(1,7)),('val',range(7,9))]:
            images=[]; annotations=[]
            for iid in ids:
                heads=torch.randn(12,768); heads[1]=heads[0]+.01*heads[1]
                images.append({'id':iid, 'file_name':str(iid)+'.jpg', FIELD:heads, 'avg_self_attn_out':heads.mean(0), 'self_attn_maps':torch.rand(12,32)})
                raw[iid]=[]
                for c in range(5):
                    caption=f'raw image {iid} caption {c}'; raw[iid].append(caption)
                    annotations.append({'id':iid*10+c,'image_id':iid,'caption':caption,'ann_feats':torch.randn(512)})
            torch.save({'images':images,'annotations':annotations}, root/f'raw_{split}.pth')
        ref=root/'raw.json'; ref.write_text(json.dumps([{'image_id':iid,'raw_captions':v} for iid,v in raw.items()]))
        before=[sha(root/f'raw_{s}.pth') for s in ('train','val')]
        out=root/'result'
        cmd=[sys.executable,str(Path(__file__).with_name('prepare.py')),'--train',str(root/'raw_train.pth'),'--val',str(root/'raw_val.pth'),'--out',str(out),'--raw-reference',str(ref),'--expected-images','8','--val-images','2']
        subprocess.run(cmd,check=True)
        m=json.loads((out/'selection.json').read_text())
        assert m['num_subsets']==792 and m['head_id_base']==0
        source=load(root/'raw_train.pth'); source_val=load(root/'raw_val.pth')
        for s, data in [('train',source),('val',source_val)]:
            for im in data['images']:
                z=F.normalize(im[FIELD],dim=-1); d=1-z@z.T
                brute=[(float(torch.stack([d[i,j] for i,j in combinations(sub,2)]).mean()),sub) for sub in combinations(range(12),5)]
                record=m['splits'][s][str(im['id'])]
                assert abs(record['max_hisd5']['hisd']-max(v for v,_ in brute))<1e-6
                assert abs(record['min_hisd5']['hisd']-min(v for v,_ in brute))<1e-6
                assert record['fixed5']['head_ids']==m['fixed_head_ids']
                assert record['min_hisd5']['hisd']<=record['random5']['hisd']+1e-6<=record['max_hisd5']['hisd']+2e-6
        for arm in ARMS:
            result=load(out/f'{arm}_train.pth')
            for x,y in zip(source['annotations'],result['annotations']):
                assert x['caption']==y['caption'] and x['id']==y['id'] and torch.equal(x['ann_feats'],y['ann_feats'])
            for x,y in zip(source['images'],result['images']):
                sel=m['splits']['train'][str(x['id'])][arm]['head_ids']
                assert torch.equal(x[FIELD][sel],y[FIELD])
                assert torch.equal(x['avg_self_attn_out'],y['avg_self_attn_out'])
        v=load(out/'shared_val.pth')
        for x,y in zip(source_val['images'],v['images']):
            assert torch.equal(x[FIELD],y[FIELD]) and torch.equal(x['avg_self_attn_out'],y['avg_self_attn_out'])
            assert torch.equal(x['self_attn_maps'],y['self_attn_maps'])
        assert before==[sha(root/f'raw_{s}.pth') for s in ('train','val')]
        subprocess.run([*cmd[:cmd.index('--out')+1],str(root/'repeat'),*cmd[cmd.index('--out')+2:]],check=True)
        m2=json.loads((root/'repeat'/'selection.json').read_text())
        assert m==m2
    print('PASS: exact extrema vs brute-force, raw caption/CLIP preservation, shared validation, fixed IDs, reproducibility, source unchanged')

if __name__=='__main__': main()
