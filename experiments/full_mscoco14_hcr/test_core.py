"""CPU checks independent of pretrained models; run python test_core.py."""
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from hcr import Bank, Pairs, raw_matches, exact_search, project


def main():
    torch.manual_seed(7)
    q=F.normalize(torch.randn(9,768),dim=-1); g=F.normalize(torch.randn(17,768),dim=-1)
    ids,ss=exact_search(q,g,4,5); s,i=(q@g.T).topk(2,dim=-1)
    assert torch.equal(ids,i) and torch.allclose(ss,s,atol=1e-6)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'tiny.pth'; v=torch.zeros(2,12,768); v[:,:,:12]=torch.eye(12)
        # two captions select one same head; dynamic uncovered count >7 for real 5 captions too.
        t=torch.zeros(4,512); t[0,0]=1;t[1,0]=1;t[2,1]=1;t[3,2]=1
        torch.save({'images':[{'id':100,'head':v[0]},{'id':101,'head':v[1]}],'annotations':[{'id':j+50,'image_id':100+j//2,'caption':str(j),'ann_feats':x} for j,x in enumerate(t)]},p)
        b=Bank(p,'head'); raw,score,margin=raw_matches(b,F.pad(t,(0,256)),'cpu',2)
        assert raw.tolist()==[[0,0,0],[0,0,1],[1,1,2],[1,2,3]]
        coverage=torch.zeros(2,12,dtype=torch.bool); coverage[raw[:,0],raw[:,1]]=True
        x=(~coverage).nonzero(); assert len(x)==21
        idx,_=exact_search(v[x[:,0],x[:,1]],F.pad(t,(0,256)),4,3)
        pseudo=torch.cat([x,idx[:,:1]],dim=1); coverage[pseudo[:,0],pseudo[:,1]]=True; assert coverage.all()
        ds=Pairs(b,torch.cat([raw,pseudo])); assert ds[0]['image'].shape==(768,) and ds[0]['annotation'].shape==(512,)
        assert Pairs(b,raw,True)[0]['image'].shape==(12,768)
        assert torch.equal(ds[0]['annotation'],t[0])
    print('PASS: full-gallery top2, duplicate raw head selection, uncovered complement, fixed/dynamic samples')

if __name__=='__main__':main()
