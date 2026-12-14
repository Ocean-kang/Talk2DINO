"""Integration checks run inside the Talk2DINO environment/repository."""
import tempfile
import unittest
from pathlib import Path
import torch
from src.model import ProjectionLayer
from src.loss import ContrastiveLoss
from experiments.afhs_image_level.selection import select_heads


class ProjectionCompatibilityTests(unittest.TestCase):
    def test_state_dict_roundtrip_and_gradient(self):
        cfg = Path("configs/vitb_mlp_infonce.yaml")
        model = ProjectionLayer.from_config(str(cfg))
        original_keys = set(model.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "projector.pth"
            torch.save(model.state_dict(), path)
            restored = ProjectionLayer.from_config(str(cfg))
            restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=True)
            self.assertEqual(original_keys, set(restored.state_dict()))
            heads = torch.randn(2, 12, 768)
            texts = torch.randn(2, 5, 512)
            selections = []
            with torch.no_grad():
                projected = restored.project_clip_txt(texts.reshape(-1, 512)).reshape(2, 5, 768)
                sims = torch.nn.functional.normalize(projected, dim=-1) @ torch.nn.functional.normalize(heads, dim=-1).transpose(1, 2)
                for i in range(2):
                    idx, _ = select_heads(sims[i], "E3", {"softmax_temperature": 0.07,
                        "similarity_margin_delta": 0.05, "ema_beta": 0.5, "ema_iterations": 5,
                        "frequency_lambda": 0.025, "frequency_threshold": 1.0,
                        "duplicate_mu": 0.02, "duplicate_slots_per_head": 5},
                        head_features=heads[i], caption_features=texts[i])
                    selections.append(idx)
            selected = torch.stack(selections)
            batch_idx = torch.arange(2).unsqueeze(1).expand(-1, 5)
            visual_pairs = heads[batch_idx, selected].reshape(-1, 768)
            text_pairs = texts.reshape(-1, 512)
            criterion = ContrastiveLoss(restored, ltype="infonce").to("cpu")
            loss = criterion(visual_pairs, text_pairs)
            loss.backward()
            self.assertIsNotNone(restored.linear_layer.weight.grad)
            self.assertGreater(float(restored.linear_layer.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
