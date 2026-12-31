"""Keep the exact ProjectionLayer type expected by the repository segmenter."""

from types import MethodType
from torch import nn
from torch.nn import functional as F


def project(self, x):
    z = self.base_project(x)
    if self.alpha == 0:
        return z
    r = self.adapter(x.float())
    r = r / r.norm(dim=-1, keepdim=True).clamp_min(1.0)
    # Talk2DINO normalizes this output before both max_score and segmentation.
    return F.normalize(z, dim=-1) + self.alpha * r


def attach(model, alpha, width=64):
    if not 0 <= alpha < 1:
        raise ValueError("Expected 0 <= alpha < 1")
    model.requires_grad_(False)
    model.alpha = alpha
    model.base_project = model.project_clip_txt
    model.adapter = nn.Sequential(nn.Linear(512, width), nn.GELU(), nn.Linear(width, 768))
    nn.init.zeros_(model.adapter[-1].weight)
    nn.init.zeros_(model.adapter[-1].bias)
    model.adapter.to(next(model.parameters()).device)
    model.project_clip_txt = MethodType(project, model)
    return model


def restore(model, state, load_base, alpha=None):
    if "v7_adapter" not in state:
        return load_base(model, state)
    load_base(model, state["base"])
    attach(model, state["alpha"] if alpha is None else alpha, state["width"])
    model.adapter.load_state_dict(state["v7_adapter"])
    model.eval()


if __name__ == "__main__":
    # Executed only in a fresh torchrun worker. V1 redirects checkpoint and JSON locations.
    import os
    import runpy
    from pathlib import Path
    from unittest.mock import patch
    from src.model import ProjectionLayer

    original = ProjectionLayer.load_state_dict
    loaded = []

    def hook(self, state, strict=True):
        if "v7_adapter" not in state:
            return original(self, state, strict)
        restore(self, state, original, float(os.environ["V7_EVAL_ALPHA"]))
        loaded.append(self.alpha)
        print("Loaded HCR-V8 residual adapter, alpha =", self.alpha, flush=True)

    entry = Path(__file__).resolve().parents[1] / "full_mscoco14_hcr/eval_adapter.py"
    with patch.object(ProjectionLayer, "load_state_dict", hook):
        runpy.run_path(str(entry), run_name="__main__")
    if os.environ["V7_EXPECT_ADAPTER"] == "1" and not loaded:
        raise RuntimeError("OVSS did not load the HCR-V7 adapter")
