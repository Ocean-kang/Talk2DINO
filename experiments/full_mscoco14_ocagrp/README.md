# Full MSCOCO14: Talk2DINO Raw Baseline vs OC-AGRP Hybrid

This is a Ponytail-style, isolated full-data experiment. It adds only `experiments/full_mscoco14_ocagrp/` and reuses:

- the previous Object-DINO implementation: `experiments/object_dino_agrp/core.py` and `dino_runtime.py`;
- the full-data Raw PTHs produced by `experiments/full_mscoco14_ecsd/run_preprocess.sh`;
- the existing seeded Talk2DINO training adapter: `experiments/full_mscoco14_ecsd/train_seeded.py`;
- original `configs/vitb_mlp_infonce.yaml`, `src/model.py`, `src/dataset.py`, `src/train_util.py`;
- original OVSS evaluator and VOC20 / Context59 / COCO-Stuff / ADE20K configs.

No original Talk2DINO source file is modified.

## 1. Research question

Compare the original Talk2DINO visual candidates against the Hybrid candidate bank on the complete MSCOCO14 protocol:

- **Raw Baseline**: original five COCO captions/image; original DINOv2 `disentangled_self_attn` train features and `avg_self_attn_out` validation features.
- **OC-AGRP Hybrid**: the same five Raw captions and same images; 12 original CLS-to-patch Attention candidates concatenated with 12 Object-DINO-inspired QKV-affinity pooled candidates, producing `[24, 768]` visual candidates.

The CLIP text encoder, text embeddings, projector, InfoNCE, optimizer, training configuration, and OVSS evaluator remain unchanged.

## 2. Full-data protocol

The default inputs are the Raw PTHs from the existing full-MSCoco14 preprocessing:

```text
outputs/full_mscoco14_ecsd/work/raw_train.pth
outputs/full_mscoco14_ecsd/work/raw_val.pth
```

Expected official counts:

| Split | Images | Captions |
|---|---:|---:|
| Train2014 | 82,783 | 413,915 |
| Val2014 | 40,504 | 202,520 |

Each image must have exactly five non-empty Raw captions and every annotation must already contain a 512-D CLIP ViT-B/16 `ann_feats` tensor. Train PTH must contain `disentangled_self_attn` with shape `[12,768]`; Val PTH must contain `avg_self_attn_out` with shape `[768]`.

The script defaults to `COCO_ROOT=data/coco2014`. Expected COCO image layout:

```text
data/coco2014/
├── train2014/
├── val2014/
└── annotations/
    ├── captions_train2014.json
    └── captions_val2014.json
```

If your repository has the previous `coco/` symlink instead, set `COCO_ROOT=coco`.

### Why the pipeline consumes existing Raw PTHs

The existing full-data Raw PTHs already contain the official captions, original DINOv2 features, and CLIP `ann_feats`. Reusing them avoids redoing the original baseline feature extraction and guarantees that Raw Baseline and Hybrid use the same caption/image/CLIP data. The only new full-split extraction is the DINOv2 QKV-based Hybrid branch.

If the Raw PTHs do not exist yet, first run the existing full-data preprocessing once:

```bash
bash experiments/full_mscoco14_ecsd/run_preprocess.sh
```

That existing script prepares both Raw and ECSD arms; this OC-AGRP experiment consumes only its `raw_train.pth` and `raw_val.pth` outputs.

## 3. Method and extraction policy

### Stage A: dataset-level Object-DINO Head Discovery

- Sample **4,500 Train2014 images** deterministically (`DISCOVERY_SEED=123`). This matches the 4,500-image training portion used by the earlier 5K OC-AGRP experiment.
- Validation images are never used for Head Discovery.
- Per image, extract all 12 DINOv2 ViT-B/14-Reg transformer blocks and 12 heads.
- Apply the existing Object-DINO-inspired Q/Q, K/K, V/V self-similarity, StandardScaler + KMeans (`K=12`), and winning-cluster selection.
- Aggregate selected `(layer, head)` frequency over the discovery sample and choose a fixed global Top-12 head bank.

The 4,500-image discovery sample is an explicit compute/consistency choice. The subsequent Region extraction and Talk2DINO training still cover the complete Train2014 and Val2014 splits. Set `DISCOVERY_LIMIT=0` only if you deliberately want discovery over all Train2014 images (much more expensive).

### Stage B: full-split Hybrid Region extraction

For every image in both Train2014 and Val2014:

1. Run DINOv2 ViT-B/14-Reg at 448 x 448.
2. Compute the original final-layer CLS-to-patch Attention pooled features `[12,768]`.
3. Compute the selected global Top-12 heads' QKV affinity maps.
4. Use those maps to pool the final-layer normalized Patch Features, producing `[12,768]` Object-DINO candidates.
5. Concatenate the two groups:

\[
Z_{hybrid}=[Z_{CLS};Z_{QKV}]\in\mathbb{R}^{24\times768}.
\]

Only QKV from selected layers is retained. Pooling always uses the final-layer DINOv2 patch tokens, so all 24 candidates stay in the same 768-D feature space.

Extraction is distributed with `torchrun`, split by image ID across local ranks, and saved as resumable chunks. Default `DINO_BATCH_SIZE=1`, `CHUNK_IMAGES=256` prioritizes memory stability. The resulting `object_hybrid` features are stored as FP16 to reduce disk use; Talk2DINO's existing `ProjectionLayer` converts visual inputs to FP32 before projection.

### Train/validation feature detail

- Hybrid Train2014 uses the exact cached original `disentangled_self_attn` for the first 12 candidates, concatenated with the 12 newly extracted QKV candidates. The extraction also recomputes CLS features for an audit comparison.
- The original full-data Val2014 PTH stores only `avg_self_attn_out`, not 12 per-head features. Hybrid Val2014 therefore uses the freshly recomputed 12 per-head CLS candidates plus 12 QKV candidates. Raw Baseline validation continues to use the original `avg_self_attn_out`, exactly as the original Talk2DINO full-data recipe does.

The validation contrastive losses are therefore method-specific candidate-bank losses and should not be treated as a directly matched metric. The configured Talk2DINO recipe has `save_best_model: False`, so validation loss is reported but does not select the checkpoint. OVSS mIoU is the primary comparison.

## 4. Placement

Unzip at the Talk2DINO repository root:

```bash
cd /path/to/Talk2DINO
unzip full_mscoco14_baseline_hybrid_ocagrp.zip -d .
```

Required existing folders:

```text
experiments/object_dino_agrp/       # from the previous OC-AGRP 5K experiment
experiments/full_mscoco14_ecsd/     # supplies Raw PTHs and seeded train adapter
```

New folder:

```text
experiments/full_mscoco14_ocagrp/
├── prepare_full.py
├── extract_discovery_ddp.py
├── merge_discovery.py
├── extract_hybrid_ddp.py
├── collect_results.py
├── configs/experiment.json
├── run_preprocess.sh
├── run_train.sh
├── run_seg_eval.sh
├── run_all.sh
├── tests/
└── README.md
```

## 5. Environment check

Use the same Talk2DINO Conda environment:

```bash
conda activate talk2dino
python -c 'import torch, clip, sklearn; from src.model import ProjectionLayer; print(torch.__version__, torch.cuda.is_available())'
python -m compileall -q experiments/full_mscoco14_ocagrp
bash -n experiments/full_mscoco14_ocagrp/*.sh
python -m unittest discover -s experiments/full_mscoco14_ocagrp/tests -v
```

The previous OC-AGRP package already requires `scikit-learn` and `matplotlib`.

## 6. One-command execution: extraction -> training -> OVSS

From the Talk2DINO repository root:

```bash
conda activate talk2dino

CUDA_VISIBLE_DEVICES=0 \
COCO_ROOT=data/coco2014 \
NPROC_PER_NODE=1 \
SEEDS=123 \
PAMR=0 \
bash experiments/full_mscoco14_ocagrp/run_all.sh
```

This single command performs:

1. Validate the full Raw Train/Val PTHs, image IDs, five captions/image, CLIP features, and COCO image files.
2. Sample 4,500 Train2014 images for Head Discovery.
3. Run distributed Object-DINO Head Discovery and write the global Top-12 head bank.
4. Extract Hybrid features for all 82,783 Train2014 and 40,504 Val2014 images.
5. Merge/audit `hybrid_train.pth` and `hybrid_val.pth`.
6. Train Raw Baseline and Hybrid using the existing full-data Talk2DINO training adapter.
7. Evaluate both checkpoints on VOC20, Context59, COCO-Stuff, and ADE20K with PAMR disabled.
8. Collect per-seed metrics and paired Hybrid-minus-Raw deltas.

### Multi-GPU extraction

If the available GPUs are healthy, extraction can be parallelized. For example, with three visible GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
NPROC_PER_NODE=3 \
DINO_BATCH_SIZE=1 \
DISCOVERY_BATCH_SIZE=1 \
COCO_ROOT=/path/to/coco \
SEEDS=123 PAMR=0 \
bash experiments/full_mscoco14_ocagrp/run_all.sh
```

`NPROC_PER_NODE` controls DINO discovery and feature extraction only. OVSS evaluation uses `EVAL_NPROC_PER_NODE` (default 1).

### Main runtime controls

```bash
# If the COCO image root is not ./coco
COCO_ROOT=/path/to/coco

# If your Raw PTHs are elsewhere
BASE_TRAIN_PTH=/path/to/raw_train.pth
BASE_VAL_PTH=/path/to/raw_val.pth

# More/less discovery images (must be from Train2014)
DISCOVERY_LIMIT=4500
DISCOVERY_SEED=123

# GPU extraction controls
NPROC_PER_NODE=1
DINO_BATCH_SIZE=1
DISCOVERY_BATCH_SIZE=1
CHUNK_IMAGES=256

# Evaluation
PAMR=0
EVAL_NPROC_PER_NODE=1
BENCHMARKS="voc20 context59 coco_stuff ade20k"
```

All can be prefixed to `run_all.sh` or exported in the shell.

## 7. Training protocol and seeds

The original `configs/vitb_mlp_infonce.yaml` is reused unchanged:

| Setting | Value |
|---|---:|
| DINOv2 | ViT-B/14-Reg, 448 |
| CLIP | ViT-B/16, pre-extracted `ann_feats` |
| Epochs | 100 |
| Batch size | 128 |
| Learning rate | 1e-4 |
| Optimizer | Adam |
| Scheduler | linear, warmup 0 (no scheduler step) |
| Loss | InfoNCE |
| Captions | five original COCO captions/image |
| Primary PAMR | OFF |

The first run defaults to `SEEDS=123`. After the single-seed pipeline is verified, run the paired three-seed experiment using the full-data seed convention used in the previous full-MSCoco14 ECSD workflow:

```bash
SEEDS="123 42 2026" PAMR=0 \
bash experiments/full_mscoco14_ocagrp/run_all.sh
```

Raw Baseline and Hybrid use the same seed for each paired run, so their projector initialization is controlled. The existing `weights/vitb_mlp_infonce_full14_s123_raw.pth` Raw checkpoint is reused if present and `SKIP_EXISTING=1` (default). Set `OVERWRITE=1` to retrain existing checkpoints.

## 8. Outputs

```text
outputs/full_mscoco14_ocagrp/
├── work/
│   ├── source_audit.json
│   ├── image_manifest_train.json
│   ├── image_manifest_val.json
│   ├── discovery_base.pth
│   ├── discovery/
│   │   ├── head_discovery.json
│   │   ├── selected_heads.json
│   │   ├── head_frequency.csv
│   │   └── head_frequency_heatmap.png
│   ├── features_train/rank_*/chunk_*.pt
│   ├── features_val/rank_*/chunk_*.pt
│   ├── hybrid_train.pth
│   ├── hybrid_val.pth
│   └── hybrid_{train,val}.meta.json
├── logs/
├── config_snapshot/
├── segmentation/
└── summary/
    ├── per_seed_results.csv
    ├── paired_seed_delta.csv
    └── aggregate_results.csv
```

Checkpoints:

```text
weights/vitb_mlp_infonce_full14_s123_raw.pth
weights/vitb_mlp_infonce_full14_s123_hybrid.pth
```

The main comparison is `summary/paired_seed_delta.csv`, where each benchmark reports `Hybrid - Raw` mIoU.

## 9. Resume / rerun behavior

- Existing discovery output is reused. To rerun Head Discovery and all subsequent Region extraction, set `FORCE_DISCOVERY=1`.
- Existing feature chunks are skipped rank-by-rank/chunk-by-chunk. Set `FORCE_REGIONS=1` to delete and regenerate both full-split feature banks and Hybrid PTHs.
- Set `FORCE_ALL=1` to regenerate discovery and all Hybrid features from scratch.
- Existing checkpoints are skipped by default. Set `OVERWRITE=1` to retrain them.
- If you change the DINO model, image size, discovery sample size/seed, KMeans settings, or pooling implementation, use `FORCE_ALL=1` to avoid stale cached features.

## 10. Disk and runtime notes

The Hybrid bank contains 123,287 images x 24 x 768 FP16 features (about 4.5 GB decimal before PTH serialization overhead). During merging, both feature chunks and final Hybrid PTHs coexist. Keep at least 20-30 GB free in the output filesystem, in addition to the existing full Raw PTHs and COCO dataset. The full DINOv2 pass is compute-intensive; use the healthy GPUs available on the server and begin with one seed.

The scripts intentionally fail fast if full counts, image IDs, caption counts, DINO feature fields, or CLIP `ann_feats` do not match. They do not silently fall back to subset data or non-Raw captions.
