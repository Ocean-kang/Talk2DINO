"""CPU-only synthetic tests. No model weights, dataset or CUDA required."""
import unittest
import numpy as np
import torch
from regions import generate, kmeans, affinity_graph, grid_labels, pool

class TestRegions(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.h,self.w=8,8
        self.x=torch.randn(64,768,generator=torch.Generator().manual_seed(123))

    def test_shape_and_pool(self):
        a=generate(self.x,self.h,self.w,123,iterations=4)
        b=generate(self.x,self.h,self.w,123,iterations=4)
        for m,(features,labels) in a.items():
            self.assertEqual(features.shape,(12,768))
            self.assertEqual(labels.shape,(64,))
            self.assertTrue(torch.equal(labels,b[m][1]))
            self.assertTrue(torch.all(torch.bincount(labels.long(),minlength=12)>0))
            for k in range(12):
                torch.testing.assert_close(features[k],self.x[labels==k].mean(0),atol=2e-6,rtol=2e-5)

    def test_zero_spatial_reduces_to_v2(self):
        a=generate(self.x,8,8,123,spatial_weight=0,iterations=4)
        self.assertTrue(torch.equal(a['V2'][1],a['V3'][1]))

    def test_empty_clusters(self):
        z=torch.ones(64,16)
        for spherical in (True,False):
            labels=kmeans(z,seed=5,iterations=3,spherical=spherical)
            self.assertTrue(torch.all(torch.bincount(labels,minlength=12)>0))

    def test_graph_connectivity(self):
        labels=affinity_graph(self.x.numpy(),8,8).numpy().reshape(8,8)
        for k in range(12):
            pixels=set(map(tuple,np.argwhere(labels==k)))
            q=[next(iter(pixels))]; seen=set(q)
            while q:
                y,x=q.pop()
                for p in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
                    if p in pixels and p not in seen: seen.add(p); q.append(p)
            self.assertEqual(seen,pixels)

    def test_full_grid(self):
        a=generate(torch.randn(1024,768,generator=torch.Generator().manual_seed(42)),32,32,123,iterations=2)
        for m,(x,l) in a.items():
            self.assertEqual(x.shape,(12,768)); self.assertEqual(l.numel(),1024)
            self.assertEqual(torch.unique(l).numel(),12)

if __name__=='__main__': unittest.main()
