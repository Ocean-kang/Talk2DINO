#!/usr/bin/env python3
"""Image-level AFHS trainer reusing Talk2DINO ProjectionLayer and InfoNCE."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import yaml
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.model import ProjectionLayer
from src.loss import ContrastiveLoss
from src.train_util import set_seed
from .data import GroupedImageDataset
from .selection import METHODS, select_heads, assignment_metrics

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def mean_dict(rows):
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def image_selection(model, heads, texts, method, selection_cfg):
    batch_size, captions = texts.shape[:2]
    with torch.no_grad():
        projected = model.project_clip_txt(texts.reshape(-1, texts.shape[-1])).reshape(batch_size, captions, -1)
        projected = F.normalize(projected.float(), dim=-1)
        normalized_heads = F.normalize(heads.float(), dim=-1)
        similarities = torch.einsum("bcd,bhd->bch", projected, normalized_heads)
        selections = []
        metric_rows = []
        for i in range(batch_size):
            selected, _ = select_heads(similarities[i], method, selection_cfg,
                                       head_features=heads[i], caption_features=texts[i])
            selections.append(selected)
            metric_rows.append(assignment_metrics(similarities[i], selected))
        selected = torch.stack(selections, dim=0)
    return similarities, selected, metric_rows


def run_epoch(model, criterion, loader, method, selection_cfg, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, rows = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            heads = batch["heads"].to(device, non_blocking=True)
            texts = batch["texts"].to(device, non_blocking=True)
            similarities, selected, metric_rows = image_selection(model, heads, texts, method, selection_cfg)
            batch_size, captions = selected.shape
            batch_index = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, captions)
            visual_pairs = heads[batch_index, selected].reshape(-1, heads.shape[-1])
            text_pairs = texts.reshape(-1, texts.shape[-1])
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(visual_pairs, text_pairs)
                loss.backward()
                optimizer.step()
            else:
                loss = criterion(visual_pairs, text_pairs)
            losses.append(float(loss.detach().cpu()))
            rows.extend(metric_rows)
    return float(np.mean(losses)), mean_dict(rows)


def verify_checkpoint_compatibility(model_config, checkpoint, device="cpu"):
    probe = ProjectionLayer.from_config(str(model_config)).to(device)
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=False)
    except TypeError:
        state = torch.load(checkpoint, map_location=device)
    # ProjectionLayer overrides load_state_dict for legacy key migration and
    # does not return IncompatibleKeys; strict=True raises on any mismatch.
    probe.load_state_dict(state, strict=True)
    return True


def train_one(args, train_ds, val_ds, method, seed, base_train_cfg, selection_cfg):
    set_seed(seed)
    device = torch.device(args.device)
    model = ProjectionLayer.from_config(str(args.model_config)).to(device)
    if model.weight_attn_heads is not None:
        raise ValueError("AFHS requires the original unweighted ProjectionLayer (weight_attn_heads=None)")
    model.num_attn_head = 12  # metadata only; no new parameter/state-dict key
    criterion = ContrastiveLoss(model, margin=base_train_cfg.get("margin", 0.2),
                                max_violation=base_train_cfg.get("max_violation", True),
                                ltype=base_train_cfg.get("ltype", "infonce")).to(device)
    pair_batch_size = int(base_train_cfg.get("batch_size", 128))
    batch_images = args.batch_size_images or max(1, pair_batch_size // 5)
    generator = torch.Generator(); generator.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_images, shuffle=True,
                              num_workers=args.workers, generator=generator, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=batch_images, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=float(base_train_cfg["lr"]))
    epochs = args.epochs or int(base_train_cfg.get("num_epochs", 100))
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = run_epoch(model, criterion, train_loader, method, selection_cfg, device, optimizer)
        val_loss, val_metrics = run_epoch(model, criterion, val_loader, method, selection_cfg, device, optimizer=None)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)
        print(f"[{method} seed={seed}] epoch {epoch:03d}/{epochs}: train={train_loss:.6f} val={val_loss:.6f} "
              f"val_unique={val_metrics.get('unique_heads', float('nan')):.3f} "
              f"val_drop={val_metrics.get('similarity_drop', float('nan')):.5f}", flush=True)

    out_dir = Path(args.out_dir).resolve()
    ckpt_dir = out_dir / "checkpoints"; log_dir = out_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True); log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ckpt_dir / f"afhs_image_level_{method}_seed{seed}.pth"
    torch.save(model.state_dict(), checkpoint)
    verify_checkpoint_compatibility(args.model_config, checkpoint, device="cpu")
    payload = {"method": method, "seed": seed, "epochs": epochs,
               "model_config": str(args.model_config), "train_dataset": str(args.train),
               "val_dataset": str(args.val), "selection_config": selection_cfg,
               "checkpoint": str(checkpoint), "history": history}
    log_path = log_dir / f"train_{method}_seed{seed}.json"
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = log_dir / f"train_{method}_seed{seed}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader(); writer.writerows(history)
    print(f"[SAVE] checkpoint={checkpoint}; history={log_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("outputs/afhs_image_level/work/raw_train.pth"))
    p.add_argument("--val", type=Path, default=Path("outputs/afhs_image_level/work/raw_val.pth"))
    p.add_argument("--model-config", type=Path, default=Path("configs/vitb_mlp_infonce.yaml"))
    p.add_argument("--selection-config", type=Path, default=Path("experiments/afhs_image_level/configs/afhs.yaml"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/afhs_image_level"))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[123, 456, 789])
    p.add_argument("--epochs", type=int, default=0, help="0 means use original config (100 epochs)")
    p.add_argument("--batch-size-images", type=int, default=0, help="0 means original 128 caption-pair batch / 5")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if not args.train.is_file() or not args.val.is_file():
        raise FileNotFoundError("Missing grouped train/val PTH. Run run_preprocess.sh first.")
    model_cfg = load_yaml(args.model_config)
    train_cfg = model_cfg["train"]
    selection_cfg = load_yaml(args.selection_config)["selection"]
    snapshot_dir = Path(args.out_dir).resolve() / "config_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.model_config, snapshot_dir / "vitb_mlp_infonce.yaml")
    shutil.copy2(args.selection_config, snapshot_dir / "afhs.yaml")
    train_ds = GroupedImageDataset(args.train)
    val_ds = GroupedImageDataset(args.val)
    if train_ds.rows[0]["heads"].shape != (12, 768) or train_ds.rows[0]["texts"].shape != (5, 512):
        raise ValueError("AFHS expects 12x768 DINO heads and 5x512 CLIP raw-caption features")
    for method in args.methods:
        for seed in args.seeds:
            train_one(args, train_ds, val_ds, method, seed, train_cfg, selection_cfg)


if __name__ == "__main__":
    main()
