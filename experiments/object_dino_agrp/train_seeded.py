#!/usr/bin/env python3
"""Seed-correct adapter around the original Talk2DINO train.py entry logic.

The original train.py hard-codes set_seed(123) inside train_and_eval and its
train_and_eval calls do_train without forwarding a seed. This adapter imports
and reuses the original train_and_eval / ProjectionLayer / do_train unchanged,
patching only the seed arguments at runtime (no repository source edits).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/vitb_mlp_infonce.yaml")
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--feature-name", required=True)
    parser.add_argument("--weight-suffix", required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--optimizer", default="Adam")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--scheduler", default="linear")
    parser.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    import train as original_train
    from src.dataset import DinoClipDataset
    for path in (args.config, args.train, args.val):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    val_feature_name = "avg_self_attn_out" if args.feature_name == "disentangled_self_attn" else args.feature_name
    train_dataset = DinoClipDataset(
        args.train,
        features_name=args.feature_name,
        text_features="ann_feats",
        load_attn_maps=False,
    )
    val_dataset = DinoClipDataset(
        args.val,
        features_name=val_feature_name,
        text_features="ann_feats",
        load_attn_maps=False,
    )

    # Model initialization happens after train_and_eval's set_seed call, so
    # patch that call as well as the seed forwarded into src.train_util.do_train.
    original_set_seed = original_train.set_seed
    original_do_train = original_train.do_train

    def seeded_set_seed(_seed):
        return original_set_seed(args.seed)

    def seeded_do_train(model, train_ds, val_ds, train_cfg, **kwargs):
        kwargs["seed"] = args.seed
        return original_do_train(model, train_ds, val_ds, train_cfg, **kwargs)

    original_train.set_seed = seeded_set_seed
    original_train.do_train = seeded_do_train
    original_train.device = args.device
    Path("weights").mkdir(exist_ok=True)
    try:
        original_train.train_and_eval(
            args.config,
            train_dataset,
            val_dataset,
            texts=None,
            images=None,
            model_type="",
            optimizer=args.optimizer,
            weight_decay=args.weight_decay,
            scheduler=args.scheduler,
            warmup=args.warmup,
            name_pedix=args.weight_suffix,
            save_head_activations=None,
        )
    finally:
        original_train.set_seed = original_set_seed
        original_train.do_train = original_do_train

    expected = Path("weights") / (Path(args.config).stem + "_" + args.weight_suffix + ".pth")
    if not expected.is_file():
        raise RuntimeError("Training returned but expected checkpoint is missing: {}".format(expected))
    print("[DONE] Seed {} checkpoint: {}".format(args.seed, expected))


if __name__ == "__main__":
    main()
