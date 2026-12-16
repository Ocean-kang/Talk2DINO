import unittest
import numpy as np
from .metrics import masks_from_attention, measure, randomized, independent_distribution, exact_growth


class MetricsTest(unittest.TestCase):
    def test_identical(self):
        x=np.zeros((12,4,4),bool); x[:,:2,:]=True
        s,p,i,u,a=measure(x)
        self.assertEqual(s['union'],.5); self.assertEqual(s['overlap'],.5)
        self.assertEqual(s['mean_iou'],1); self.assertEqual(p[12],.5)
        self.assertTrue(np.all(u==0))
        self.assertEqual(exact_growth(x)[-1],(12,.5,.5,.5))

    def test_disjoint(self):
        x=np.eye(12,dtype=bool).reshape(12,3,4)
        s,p,i,u,a=measure(x)
        self.assertEqual(s['union'],1); self.assertEqual(s['exclusive'],1)
        self.assertEqual(s['mean_iou'],0)
        self.assertTrue(np.allclose(u,1/12))
        for k,lo,avg,hi in exact_growth(x):
            self.assertTrue(np.allclose([lo,avg,hi],k/12))

    def test_thresholds_and_baselines(self):
        a=np.random.default_rng(123).random((12,32,32)); a/=a.sum((1,2),keepdims=True)
        x=masks_from_attention(a,'top',.2)
        self.assertTrue(np.all(x.sum((1,2))==205))
        mass=masks_from_attention(a,'mass',.6)
        self.assertTrue(np.all((a*mass).sum((1,2))>=.6-1e-12))
        self.assertTrue(np.all((a*mass).sum((1,2))-np.min(np.where(mass,a,np.inf),axis=(1,2))<.6+1e-12))
        for kind in ['random','shift']:
            b=randomized(x,np.random.default_rng(7),kind)
            self.assertTrue(np.all(b.sum((1,2))==x.sum((1,2))))
        s,p,_,u,areas=measure(x)
        self.assertAlmostEqual(p.sum(),1); self.assertAlmostEqual(np.dot(np.arange(13),p),12*205/1024)
        self.assertAlmostEqual(u.sum(),s['exclusive'])
        d=independent_distribution(areas)
        self.assertAlmostEqual(d.sum(),1); self.assertAlmostEqual(1-d[0],1-(1-205/1024)**12)

if __name__=='__main__': unittest.main()
