"""Small CPU regression checks. No datasets, downloads or checkpoints."""

import unittest
from types import SimpleNamespace
import torch
from torch.nn import functional as F
import mining as m


class V8Test(unittest.TestCase):
    def test_neighbors(self):
        x = torch.tensor([[1.0, 0], [0.99, 0.01], [0.0, 1], [0.01, 0.99]])
        self.assertEqual(m.nearest(x, 1, "cpu", batch=2).flatten().tolist(), [1, 0, 3, 2])
        for i, row in enumerate(m.random_neighbors(10, 7, 123).tolist()):
            self.assertNotIn(i, row)
            self.assertEqual(len(set(row)), 7)

    def test_support(self):
        own = torch.tensor([[True, False, True, False]])
        # Per-image binary presence, independent of the number of caption mentions.
        presence = torch.tensor([[1.0, 1, 0, 1], [1.0, 1, 0, 0], [0.0, 0, 0, 0]])
        counts = F.embedding_bag(torch.tensor([[0, 1, 2]]), presence, mode="sum")
        for mode, want in dict(
            visual=[1, 1, 0, 0],
            random=[1, 1, 0, 0],
            new=[0, 1, 0, 0],
            union=[1, 1, 1, 0],
            original=[1, 0, 1, 0],
            **{"global": [1, 1, 1, 1]},
        ).items():
            self.assertEqual(m.candidate_mask(mode, own, counts, 2).int().tolist(), [want])

    def test_reverse_uses_occupied_heads(self):
        scores = torch.zeros(1, 12, 3)
        scores[0, :3] = torch.tensor([[0.95, 0.3, 0.2], [0.9, 0.5, 0.99], [0.4, 0.8, 0.91]])
        used = torch.ones(1, 12, dtype=torch.bool)
        used[0, 1:3] = False
        mask = torch.tensor([[True, True, False]])
        keep, ids, _, dh, dc, n, mut = m.match_block(scores, mask, used, True, True)
        self.assertEqual((n.item(), mut.item()), (2, 1))
        self.assertEqual(keep.nonzero().tolist(), [[0, 2]])
        self.assertEqual(ids[keep].tolist(), [1])
        self.assertAlmostEqual(dh[keep].item(), 0.4, places=5)
        self.assertAlmostEqual(dc[keep].item(), 0.3, places=5)
        for invalid in (torch.tensor([[True, False, False]]), mask & False):
            self.assertFalse(m.match_block(scores, invalid, used, True, True)[0].any())

    def test_thresholds(self):
        h = torch.tensor([[1.0, 4, 3, 5]])
        c = torch.tensor([[5.0, 1, 4, 3]])
        cfg = dict(margins=True, qh=0.5, qc=0.5, max_heads=1)
        keep, th, tc = m.choose(h.bool(), h, c, h, cfg)
        self.assertEqual((th, tc), (3.5, 3.5))
        self.assertFalse(keep.any())
        cfg.update(qh=0, qc=0)
        keep, _, _ = m.choose(h.bool(), h, c, h, cfg)
        self.assertEqual(keep.nonzero().tolist(), [[0, 2]])

    def test_id_order(self):
        cache = {"12": torch.ones(768), "11": 2 * torch.ones(768)}
        loader = SimpleNamespace(load=lambda _: cache)
        x = m.read_cls(None, torch.tensor([11, 12]), loader)
        self.assertEqual(x[:, 0].tolist(), [2, 1])
        with self.assertRaises(ValueError):
            m.read_cls(None, torch.tensor([23]), loader)


if __name__ == "__main__":
    unittest.main()
