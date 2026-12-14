import unittest

import numpy as np
import torch

from experiments.object_dino_agrp.core import (
    affinity_maps_from_qkv,
    baseline_cls_attention_features,
    discover_image_heads,
    object_dino_similarity,
    pool_patch_tokens,
    rank_global_heads,
    selected_head_features,
    split_qkv,
)


class ObjectDinoCoreTests(unittest.TestCase):
    def test_similarity_rows_sum_to_one(self):
        x = torch.randn(1, 3, 7, 4)
        attn, logits = object_dino_similarity(x)
        self.assertEqual(tuple(attn.shape), (1, 3, 7, 7))
        self.assertEqual(tuple(logits.shape), (1, 3, 7, 7))
        self.assertTrue(torch.allclose(attn.sum(-1), torch.ones(1, 3, 7), atol=1e-5))

    def test_split_qkv_excludes_special_tokens(self):
        raw = torch.randn(2, 9, 3 * 8)
        q, k, v = split_qkv(raw, num_heads=2, num_special_tokens=1)
        self.assertEqual(tuple(q.shape), (2, 2, 8, 4))
        self.assertEqual(tuple(k.shape), tuple(q.shape))
        self.assertEqual(tuple(v.shape), tuple(q.shape))

    def test_pooling_shape(self):
        patches = torch.randn(2, 8, 16)
        maps = torch.softmax(torch.randn(2, 4, 8), dim=-1)
        pooled = pool_patch_tokens(patches, maps)
        self.assertEqual(tuple(pooled.shape), (2, 4, 16))

    def test_selected_head_features(self):
        torch.manual_seed(7)
        batch, tokens, heads, head_dim = 1, 9, 2, 4
        qkv_by_layer = {
            0: torch.randn(batch, tokens, 3 * heads * head_dim),
            1: torch.randn(batch, tokens, 3 * heads * head_dim),
        }
        patches = torch.randn(batch, 8, 8)
        selected = [(0, 1), (1, 0), (1, 1)]
        features, maps = selected_head_features(
            qkv_by_layer, patches, selected, num_heads=heads, num_special_tokens=1
        )
        for key in ("q", "k", "v", "qkv"):
            self.assertEqual(tuple(features[key].shape), (1, 3, 8))
        self.assertEqual(tuple(maps.shape), (1, 3, 8))

    def test_baseline_features_shape(self):
        batch, tokens, heads, head_dim = 1, 9, 2, 4
        raw = torch.randn(batch, tokens, 3 * heads * head_dim)
        patches = torch.randn(batch, 8, 8)
        per_head, mean_head, maps = baseline_cls_attention_features(
            raw, patches, num_heads=heads, num_special_tokens=1
        )
        self.assertEqual(tuple(per_head.shape), (1, 2, 8))
        self.assertEqual(tuple(mean_head.shape), (1, 8))
        self.assertEqual(tuple(maps.shape), (1, 2, 8))

    def test_discovery_and_global_ranking(self):
        torch.manual_seed(3)
        # Tiny synthetic two-layer ViT: 2 heads, 8 patch tokens, head dim 4.
        qkv = {
            0: torch.randn(1, 9, 3 * 2 * 4),
            1: torch.randn(1, 9, 3 * 2 * 4),
        }
        result = discover_image_heads(
            qkv, num_heads=2, num_special_tokens=1, num_clusters=2, n_init=2
        )
        self.assertTrue(result["selected_heads"])
        ranked = rank_global_heads({"a": result, "b": result}, num_layers=2, num_heads=2, top_k=3, final_top_k=1)
        self.assertEqual(len(ranked["selected_heads"]), 3)
        self.assertEqual(len(ranked["selected_final_heads"]), 1)


if __name__ == "__main__":
    unittest.main()
