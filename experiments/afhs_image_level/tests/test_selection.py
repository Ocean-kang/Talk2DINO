import unittest
import torch
from experiments.afhs_image_level.selection import select_heads, assignment_metrics

CFG = {"softmax_temperature": 0.07, "similarity_margin_delta": 0.05,
       "ema_beta": 0.5, "ema_iterations": 5, "frequency_lambda": 0.025,
       "frequency_threshold": 1.0, "duplicate_mu": 0.02, "duplicate_slots_per_head": 5}


class SelectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.sim = torch.randn(5, 12) * 0.08
        self.heads = torch.randn(12, 768)
        self.texts = torch.randn(5, 512)

    def test_e0_is_original_max_score(self):
        selected, _ = select_heads(self.sim, "E0", CFG, head_features=self.heads, caption_features=self.texts)
        self.assertTrue(torch.equal(selected, self.sim.argmax(dim=1)))

    def test_hungarian_allows_duplicate_head_when_guard_requires_it(self):
        sim = torch.full((5, 12), -0.4)
        sim[:, 0] = 0.5
        heads = torch.randn(12, 768)
        texts = torch.randn(5, 512)
        selected, _ = select_heads(sim, "E3", {**CFG, "similarity_margin_delta": 0.01},
                                   head_features=heads, caption_features=texts)
        self.assertEqual(selected.tolist(), [0, 0, 0, 0, 0])

    def test_margin_guard_keeps_each_caption_within_delta(self):
        selected, details = select_heads(self.sim, "E3", CFG,
                                         head_features=self.heads, caption_features=self.texts)
        top = self.sim.max(dim=1).values
        chosen = self.sim[torch.arange(5), selected]
        self.assertTrue(torch.all(chosen >= top - CFG["similarity_margin_delta"] - 1e-6))
        self.assertEqual(len(details["candidate_counts"]), 5)

    def test_caption_permutation_equivariance(self):
        original, _ = select_heads(self.sim, "E3", CFG, head_features=self.heads, caption_features=self.texts)
        perm = torch.tensor([3, 0, 4, 1, 2])
        permuted, _ = select_heads(self.sim[perm], "E3", CFG,
                                   head_features=self.heads, caption_features=self.texts[perm])
        recovered = torch.empty_like(permuted)
        recovered[perm] = permuted
        self.assertTrue(torch.equal(original, recovered))

    def test_head_permutation_equivariance(self):
        original, _ = select_heads(self.sim, "E3", CFG, head_features=self.heads, caption_features=self.texts)
        perm = torch.tensor([7, 2, 10, 0, 11, 4, 1, 9, 5, 3, 8, 6])
        permuted, _ = select_heads(self.sim[:, perm], "E3", CFG,
                                   head_features=self.heads[perm], caption_features=self.texts)
        recovered = perm[permuted]
        self.assertTrue(torch.equal(original, recovered))

    def test_no_cross_image_frequency_state(self):
        first, _ = select_heads(self.sim, "E3", CFG, head_features=self.heads, caption_features=self.texts)
        other = torch.randn(5, 12)
        select_heads(other, "E3", CFG, head_features=torch.randn(12, 768), caption_features=torch.randn(5, 512))
        repeated, _ = select_heads(self.sim, "E3", CFG, head_features=self.heads, caption_features=self.texts)
        self.assertTrue(torch.equal(first, repeated))


    def test_frequency_penalty_only_activates_overused_heads(self):
        uniform = torch.zeros(5, 12)
        _, uniform_details = select_heads(uniform, "E1", CFG,
                                          head_features=self.heads, caption_features=self.texts)
        self.assertTrue(all(abs(x) < 1e-8 for x in uniform_details["frequency_penalty"]))
        dominant = torch.full((5, 12), -0.5)
        dominant[:, 3] = 0.8
        _, dominant_details = select_heads(dominant, "E1", CFG,
                                           head_features=self.heads, caption_features=self.texts)
        positive = [x for x in dominant_details["frequency_penalty"] if x > 1e-6]
        self.assertEqual(len(positive), 1)

    def test_e4_removes_only_the_margin_candidate_mask(self):
        _, e3 = select_heads(self.sim, "E3", CFG, head_features=self.heads, caption_features=self.texts)
        _, e4 = select_heads(self.sim, "E4", CFG, head_features=self.heads, caption_features=self.texts)
        self.assertTrue(all(1 <= x <= 12 for x in e3["candidate_counts"]))
        self.assertEqual(e4["candidate_counts"], [12] * 5)

    def test_50_image_activation_counter_accounts_for_all_captions(self):
        torch.manual_seed(31)
        total = torch.zeros(12, dtype=torch.long)
        uniques = []
        for _ in range(50):
            sim = torch.randn(5, 12)
            heads = torch.randn(12, 768)
            texts = torch.randn(5, 512)
            selected, _ = select_heads(sim, "E3", CFG, head_features=heads, caption_features=texts)
            total += torch.bincount(selected, minlength=12)
            uniques.append(assignment_metrics(sim, selected)["unique_heads"])
        self.assertEqual(int(total.sum()), 250)
        self.assertTrue(all(1 <= x <= 5 for x in uniques))

    def test_metrics_are_bounded(self):
        selected, _ = select_heads(self.sim, "E4", CFG, head_features=self.heads, caption_features=self.texts)
        metrics = assignment_metrics(self.sim, selected)
        self.assertGreaterEqual(metrics["head_coverage"], 0.0)
        self.assertLessEqual(metrics["head_coverage"], 5 / 12 + 1e-9)
        self.assertGreaterEqual(metrics["duplicate_rate"], 0.0)
        self.assertLessEqual(metrics["duplicate_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
