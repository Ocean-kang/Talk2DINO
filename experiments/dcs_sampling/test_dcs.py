"""CPU-only unit checks; no COCO, CLIP, DINO or repository training needed."""
import unittest
import tempfile
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import dcs

class TestDCS(unittest.TestCase):
    def setUp(self):
        caps=[f'Caption number {i}.' for i in range(5)]
        self.cands,rejected=dcs.build_candidates(caps,lambda t: len(t.split())+2)
        self.assertEqual(rejected,0)
        self.pool=[{'image_id':i,'candidates':self.cands if i<4 else self.cands[:5],'raw_captions':caps} for i in range(6)]
        offsets=[0]
        for r in self.pool: offsets.append(offsets[-1]+len(r['candidates']))
        self.c={'ntrain':4,'image_ids':list(range(6)),'offsets':offsets,'text':torch.arange(offsets[-1]).float()[:,None].repeat(1,512),'heads':torch.rand(6,12,768),'avg':torch.rand(6,768),'val_maps':{}}
    def test_pool(self):
        self.assertEqual(len(self.cands),25)
        c,n=dcs.build_candidates(['aa','bb','cc','dd','ee'],lambda t: 80 if len(t.split())>1 else 3)
        self.assertEqual((len(c),n),(5,20))
        g={1:list(range(5)),2:[],3:[]}; self.assertEqual(len(set(dcs.select(g,'balanced',123,0,0))),5)
    def test_sampling(self):
        for arm in dcs.ARMS:
            ds=dcs.DCSData(self.c,self.pool,arm,123)
            p=ds.plan.copy(); ds.set_epoch(1); q=ds.plan.copy(); ds.set_epoch(1)
            self.assertTrue((q==ds.plan).all())
            if arm in ('raw','static_s3'): self.assertTrue((p==q).all())
            else: self.assertFalse((p==q).all())
            self.assertEqual(len(ds),20)
            for row in ds.plan:
                self.assertEqual(len(set(row)),5)
                sizes=[self.cands[k]['size'] for k in row]
                if arm=='dynamic_s2': self.assertLessEqual(max(sizes),2)
                if arm=='balanced': self.assertEqual(sorted(sizes),[1,1,2,2,3])
    def test_workers(self):
        ds=dcs.DCSData(self.c,self.pool,'dynamic_s3',123)
        loader=DataLoader(ds,batch_size=5,shuffle=False,num_workers=2)
        for ep in range(3):
            ds.set_epoch(ep)
            batches=list(loader)
            for j,b in enumerate(batches): self.assertEqual(b['annotation'][:,0].int().tolist(),[self.c['offsets'][j]+int(k) for k in ds.plan[j]])
        val=dcs.DCSData(self.c,self.pool,'raw',123,val=True)
        self.assertEqual(val[0]['image'].shape,(768,)); self.assertEqual(ds[0]['image'].shape,(12,768)); self.assertEqual(val[0]['metadata']['image_id'],4)
    def test_analysis(self):
        ds=dcs.DCSData(self.c,self.pool,'balanced',123); rows=dcs.sampling_rows(ds,3,123,4)
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]['single_ratio'],.4)
        self.assertEqual(rows[0]['double_ratio'],.4)
        self.assertEqual(rows[0]['triple_ratio'],.2)
        self.assertGreaterEqual(rows[-1]['candidate_utilization'],rows[0]['candidate_utilization'])
        self.assertAlmostEqual(dcs.entropy([0,1,2,3,4],5),1)
        self.assertEqual(dcs.entropy([1]*5,5),0)
    def test_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.json'; dcs.dump([{'image_id':1,'raw_captions':['x']*5,'rich_captions':['NOT USED']*5}],p); rows,_=dcs.source(p); self.assertEqual(rows[1],['x']*5)
            dcs.dump({'images':[{'id':1,'file_name':'a.jpg'}],'annotations':[{'image_id':1,'id':i,'caption':str(i)} for i in reversed(range(6))]},p); rows,_=dcs.source(p); self.assertEqual(rows[1],list(map(str,range(6))))
if __name__=='__main__': unittest.main()
