import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from hisd import select_heads, restrict_dataset, audit, prepare, read_protocol, H, V, save

class Tests(unittest.TestCase):
    def test_exact(self):
        x=torch.randn(3,12,16,generator=torch.Generator().manual_seed(123))
        lo,hi,ls,hs,all_s=select_heads(x)
        for i in range(3):
            y=F.normalize(x[i],dim=-1); d=1-y@y.T
            pairs=list(itertools.combinations(range(12),5))
            scores=torch.tensor([sum(float(d[a,b]) for a,b in itertools.combinations(c,2))/10 for c in pairs])
            self.assertAlmostEqual(float(ls[i]),float(scores.min()),places=6)
            self.assertAlmostEqual(float(hs[i]),float(scores.max()),places=6)
            self.assertEqual(tuple(lo[i].tolist()),pairs[int(scores.argmin())])
            self.assertEqual(tuple(hi[i].tolist()),pairs[int(scores.argmax())])
            self.assertTrue(ls[i]<=all_s[i]<=hs[i])
    def test_tie_and_invalid(self):
        # Exactly identical unit basis vectors: every candidate has zero distance.
        x=torch.zeros(1,12,4); x[:,:,0]=1
        lo,hi,ls,hs,_=select_heads(x)
        self.assertEqual(lo.tolist(),[[0,1,2,3,4]])
        self.assertTrue(torch.equal(lo,hi)); self.assertEqual(float(ls[0]),0.)
        with self.assertRaises(ValueError): select_heads(torch.zeros(1,12,4))
    def test_dataset(self):
        x=torch.randn(12,768); ds=SimpleNamespace(data={i:{'image_id':1,'image':x,'annotation':i} for i in range(5)})
        out=restrict_dataset(ds,{1:{'max_hisd':[0,2,4,6,8]}},'max_hisd')
        self.assertTrue(torch.equal(out.data[0]['image'],x[[0,2,4,6,8]]))
        self.assertIs(out.data[0]['image'],out.data[1]['image']); self.assertEqual(len(out.data),5)
        self.assertEqual(x.shape,(12,768))
    def test_prepare_cache(self):
        def sample(i,split):
            return {'images':[{'id':i,H if split=='train' else V:torch.randn(12,768) if split=='train' else torch.randn(768)}], 'annotations':[{'id':i*10+j,'image_id':i,'caption':f'cap {j}','ann_feats':torch.randn(512)} for j in range(5)]}
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); tr=td/'train.pth'; va=td/'val.pth'; save(sample(1,'train'),tr); save(sample(2,'val'),va)
            a=SimpleNamespace(out=str(td/'out'),coco_root=str(td/'missing'),raw_train=str(tr),raw_val=str(va),dino_train='',dino_val='',train_ann='',val_ann='',expected_train=1,expected_val=1,k=5,batch=1,device='cpu',dino_batch=1,clip_batch=1,rebuild=False,fresh_raw=False,fresh_dino=False)
            prepare(a); p=read_protocol(a.out); self.assertEqual(p['splits']['train']['captions'],5)
            self.assertTrue((Path(a.out)/'selection/summary.csv').is_file())
            with self.assertRaises(ValueError): audit(sample(1,'train'),'train',2)
            save(sample(1,'train'),tr)
            with self.assertRaises(ValueError): read_protocol(a.out)
if __name__=='__main__': unittest.main(verbosity=2)
