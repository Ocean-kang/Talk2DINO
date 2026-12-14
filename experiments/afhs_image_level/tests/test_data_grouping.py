import json
import tempfile
import unittest
from pathlib import Path
import torch
from experiments.afhs_image_level.data import GroupedImageDataset
from experiments.afhs_image_level.prepare import load_caption_map


class GroupedDataTests(unittest.TestCase):
    def test_one_image_is_one_five_caption_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw_train.pth"
            image = {"id": 100, "file_name": "COCO_train2014_000000000100.jpg",
                     "disentangled_self_attn": torch.randn(12, 768)}
            annotations = [{"id": 1000 + i, "image_id": 100, "caption": f"raw caption {i}",
                            "ann_feats": torch.randn(512)} for i in range(5)]
            torch.save({"images": [image], "annotations": annotations}, path)
            dataset = GroupedImageDataset(path)
            self.assertEqual(len(dataset), 1)
            sample = dataset[0]
            self.assertEqual(sample["heads"].shape, (12, 768))
            self.assertEqual(sample["texts"].shape, (5, 512))
            self.assertEqual(len(sample["captions"]), 5)

    def test_rejects_not_five_captions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pth"
            image = {"id": 100, "disentangled_self_attn": torch.randn(12, 768)}
            anns = [{"id": i, "image_id": 100, "caption": f"c{i}", "ann_feats": torch.randn(512)} for i in range(4)]
            torch.save({"images": [image], "annotations": anns}, path)
            with self.assertRaisesRegex(ValueError, "expected 5 captions"):
                GroupedImageDataset(path)

    def test_accepts_standard_coco_caption_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "captions.json"
            payload = {"annotations": [
                {"id": iid * 10 + i, "image_id": iid, "caption": f"raw {i}"}
                for iid in (100, 200) for i in range(5)
            ]}
            path.write_text(json.dumps(payload), encoding="utf-8")
            rows = load_caption_map(path)
            self.assertEqual(rows[100], [f"raw {i}" for i in range(5)])
            self.assertEqual(rows[200], [f"raw {i}" for i in range(5)])


if __name__ == "__main__":
    unittest.main()
