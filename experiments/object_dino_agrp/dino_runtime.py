"""DINOv2 ViT-B/14-reg runtime using Talk2DINO's preprocessing contract."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torchvision.transforms as T
from PIL import Image


class DinoV2MultiLayerExtractor:
    def __init__(
        self,
        device: str = "cuda",
        image_size: int = 448,
        repo: str = "facebookresearch/dinov2",
        hub_source: str = "github",
        selected_layers: Optional[Sequence[int]] = None,
    ):
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        self.device = torch.device(device)
        if hub_source == "local":
            self.model = torch.hub.load(repo, "dinov2_vitb14_reg", source="local")
        else:
            self.model = torch.hub.load(repo, "dinov2_vitb14_reg")
        self.model.eval().to(self.device)
        self.num_layers = len(self.model.blocks)
        self.num_heads = int(self.model.num_heads)
        self.embed_dim = int(getattr(self.model, "embed_dim", 768))
        self.num_register_tokens = int(getattr(self.model, "num_register_tokens", 4))
        self.num_special_tokens = 1 + self.num_register_tokens
        self.image_size = int(image_size)
        self.transform = T.Compose([
            T.Resize(self.image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(self.image_size),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self.selected_layers = set(range(self.num_layers)) if selected_layers is None else set(int(x) for x in selected_layers)
        self.qkv_cache: Dict[int, torch.Tensor] = {}
        self.handles = []
        for layer_idx, block in enumerate(self.model.blocks):
            if layer_idx in self.selected_layers:
                handle = block.attn.qkv.register_forward_hook(self._make_hook(layer_idx))
                self.handles.append(handle)
        if not self.handles:
            raise ValueError("No DINOv2 QKV hooks registered")

    def _make_hook(self, layer_idx: int):
        def hook(_module, _inputs, output):
            # Keep every layer's raw QKV off GPU; this bounds activation memory.
            self.qkv_cache[layer_idx] = output.detach().to(device="cpu", dtype=torch.float32)
        return hook

    def forward(self, pil_images: Sequence[Image.Image]):
        tensors = [self.transform(im.convert("RGB")) for im in pil_images]
        batch = torch.stack(tensors, dim=0).to(self.device)
        self.qkv_cache = {}
        with torch.no_grad():
            output = self.model(batch, is_training=True)
        if not isinstance(output, dict) or "x_norm_patchtokens" not in output:
            raise RuntimeError("DINOv2 forward did not return x_norm_patchtokens; check torch.hub DINOv2 version")
        patches = output["x_norm_patchtokens"].detach().to(device="cpu", dtype=torch.float32)
        missing = self.selected_layers.difference(self.qkv_cache)
        if missing:
            raise RuntimeError(f"Missing QKV hooks for layers: {sorted(missing)}")
        return dict(self.qkv_cache), patches

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def resolve_staged_image(image_root: str | Path, file_name: str) -> Path:
    root = Path(image_root).resolve()
    name = Path(file_name).name
    candidates = [
        root / "train2014" / name,
        root / "val2014" / name,
        root / name,
        root / "images" / "train2014" / name,
        root / "images" / "val2014" / name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Cannot resolve {file_name} under {root}. Checked: " + ", ".join(str(x) for x in candidates)
    )


def load_pil_batch(image_root: str | Path, image_records: Sequence[dict]):
    images, paths = [], []
    for record in image_records:
        path = resolve_staged_image(image_root, record["file_name"])
        with Image.open(path) as im:
            images.append(im.convert("RGB").copy())
        paths.append(str(path))
    return images, paths
