import tempfile
import unittest
from pathlib import Path

import torch

from experiments.full_mscoco14_ocagrp.prepare_full import _load_feature_chunks


class PrepareFullTests(unittest.TestCase):
    def test_load_feature_chunks_and_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rank = root / "rank_000"
            rank.mkdir()
            rows = []
            for iid in (10, 11):
                rows.append({
                    "image_id": iid,
                    "baseline_cls": torch.zeros(12, 768, dtype=torch.float16),
                    "object_qkv": torch.ones(12, 768, dtype=torch.float16),
                })
            torch.save({"features": rows}, rank / "chunk_000000.pt")
            feature_map, files = _load_feature_chunks(root)
            self.assertEqual(set(feature_map), {10, 11})
            self.assertEqual(len(files), 1)
            self.assertEqual(tuple(feature_map[10][0].shape), (12, 768))
            self.assertEqual(tuple(feature_map[11][1].shape), (12, 768))

    def test_duplicate_feature_id_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rank = root / "rank_000"
            rank.mkdir()
            row = {
                "image_id": 10,
                "baseline_cls": torch.zeros(12, 768),
                "object_qkv": torch.ones(12, 768),
            }
            torch.save({"features": [row]}, rank / "chunk_000000.pt")
            torch.save({"features": [row]}, rank / "chunk_000001.pt")
            with self.assertRaises(ValueError):
                _load_feature_chunks(root)


if __name__ == "__main__":
    unittest.main()
