"""CPU tests for DGSD-specific algorithms; no downloaded encoders needed."""
import unittest
from types import SimpleNamespace
import numpy as np
from pipeline import concept_labels, evidence_for, compose

class FakeECSD:
    @staticmethod
    def content_tokens(x): return set(x.lower().split())

class TestDGSD(unittest.TestCase):
    def setUp(self):
        self.r={'id':1,'captions':['A man rides a bike.','A man on a bicycle.','A man wearing a red shirt.','A bike near a wall.','A street scene.']}
        self.g=[{'key':'bike','phrase':'bike','role':'object','noun':'bike'}, {'key':'helmet','phrase':'helmet','role':'object','noun':'helmet'}]
        self.record={'facts':{'bike':{}},'roles':{'0':['action'],'1':['main'],'2':['attribute'],'3':['relation'],'4':['context']}}
        self.records={'1':self.record,'2':{'facts':{'helmet':{}}},'3':{'facts':{'helmet':{}}}}
        self.p=np.eye(2,dtype='float32'); self.h=np.tile([0.,1.],(12,1)); self.reg=self.h.copy()
        self.a=SimpleNamespace(neighbor_sim=.5,allow_attributes=False,min_text_votes=2,min_visual_votes=2,verify_sim=.2,verify_margin=.01,attribute_gain=.01)
    def test_bootstrap(self):
        out=concept_labels(self.h,self.reg,self.p,[0,1],.2,.01)
        self.assertEqual(len(out),12); self.assertTrue(all(x[1]==1 for x in out))
        self.assertEqual(concept_labels(self.h,self.reg,self.p,[0],.2,.01),[])
    def test_evidence_excludes_self_and_deduplicates_sources(self):
        labels=np.array([[0,0,1,.9,.1],[1,0,1,.9,.1],[1,1,1,.9,.1],[2,0,1,.9,.1]])
        hits=([[.9,.8,.8,.7]]+[[]]*11,[[0,1,2,3]]+[[]]*11)
        ev=evidence_for(self.r,{'ids':[1,2,3]},self.g,self.records,self.p,{'bike':0,'helmet':1},labels,[0,1,2],hits,self.h,self.reg,self.a)
        self.assertEqual(ev[0]['key'],'helmet'); self.assertEqual(ev[0]['visual_votes'],2); self.assertEqual(ev[0]['text_votes'],2)
        self.assertNotIn(1,ev[0]['text_sources']); self.assertEqual({x['image_id'] for x in ev[0]['visual_sources']},{2,3})
        caps,trace=compose(self.r,self.record,ev,'dgsd',2,FakeECSD)
        self.assertEqual(len(caps),5); self.assertIn('helmet',caps[2]); self.assertIn(caps[0],self.r['captions']); self.assertIn(caps[3],self.r['captions'])
    def test_no_evidence_fallback(self):
        caps,trace=compose(self.r,self.record,[],'dgsd',2,FakeECSD)
        self.assertEqual(set(caps),set(self.r['captions'])); self.assertTrue(all(x['source']=='raw' for x in trace))
    def test_failed_verification(self):
        ev=evidence_for(self.r,{'ids':[1,2,3]},self.g,self.records,self.p,{'bike':0,'helmet':1},np.zeros((0,5)),[1,2],([[]]*12,[[]]*12),np.tile([1.,0.],(12,1)),np.tile([1.,0.],(12,1)),self.a)
        self.assertEqual(ev,[])

if __name__=='__main__': unittest.main()
