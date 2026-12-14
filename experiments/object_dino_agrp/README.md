# Object-DINO-inspired OC-AGRP for Talk2DINO

**OC-AGRP = Object-Centric Attention Guided Region Pooling**. This is a Ponytail-style side-car experiment: add only `experiments/object_dino_agrp/`; do not edit the original `train.py`, `src/`, `configs/`, DINO extraction code, or OVSS evaluator.

The package reuses the original Talk2DINO training stack:

- `src.dataset.DinoClipDataset`
- `src.model.ProjectionLayer`
- `src.train_util.do_train` through the original `train.py` function
- `text_features_extraction.py` for CLIP ViT-B/16 caption features
- `src/open_vocabulary_segmentation/main.py` and the existing evaluation configs

Repository: <https://github.com/Ocean-kang/Talk2DINO>
Object-DINO reference implementation: <https://github.com/SamyakR99/Object-DINO>

## 1. Research question and method boundary

Can Object-DINO's distributed object-centric Q/K/V head discovery provide better region candidates for Talk2DINO's existing caption-to-head contrastive learning?

The implementation has two deliberately separated stages:

1. **Discover** useful `(layer, head)` pairs using Object-DINO's per-image Q/K/V affinity clustering on the 4,500-image training split only.
2. **Pool** the final DINOv2 patch tokens with affinity maps from a fixed dataset-level head bank, producing 12 (or 6) vectors in the same final-layer 768-D feature space expected by Talk2DINO.

This is not an object segmentation model and the affinity maps are not ground-truth masks. It is a training-free region proposal / pooling mechanism used to construct Talk2DINO's visual candidate set.

### Faithful details from the official Object-DINO code

The public implementation at `unsupervised_object_discovery/object_dino_feature_extraction.py` uses:

- separate self-similarity for Q, K and V;
- feature L2-normalization before pairwise similarity;
- logits multiplied by `head_dim ** -0.5`, followed by row-wise softmax;
- one refinement iteration by default;
- mean of Q/K/V attention matrices, then mean over query positions to form a head descriptor;
- `StandardScaler` and `KMeans(n_clusters=12, random_state=42, n_init=10)` per image;
- selection of the cluster containing the largest number of final-layer heads.

**Important correction to the earlier high-level sketch:** the official code uses `K=12`, not `K=5`. This package follows `K=12` and the official similarity / descriptor logic. For DINOv2 ViT-B/14-reg, it removes CLS + four register tokens before patch-to-patch affinity calculation.

### Talk2DINO-specific adaptation

Object-DINO's winning cluster is image-dependent and has a variable number of heads. Talk2DINO's `ProjectionLayer(alignment_strategy=max_score)` works most cleanly with a fixed candidate count. Therefore, this package:

- discovers winning clusters image by image on **training images only**;
- counts how often each `(layer, head)` appears in a winning cluster;
- selects the global top-12 heads by frequency;
- also records the final-layer top-6 heads for a final-layer-only ablation;
- at feature extraction time, computes each selected head's Q/K/V affinity map and pools the **same final-layer patch tokens**.

The global top-12 bank is our adaptation, not a claim that Object-DINO itself uses dataset-level frequency selection.

## 2. Experiments provided

| Mode | Visual candidates | Purpose |
|---|---:|---|
| `baseline` | 12 | Original Talk2DINO last-layer CLS-to-patch AGRP |
| `qkv_last` | 12 | Q/K/V affinity pooling using all 12 final-layer heads |
| `final_top6` | 6 | Final-layer-only heads ranked by winning-cluster frequency |
| `distributed_q` | 12 | Dataset-level distributed heads, Q affinity only |
| `distributed_k` | 12 | Dataset-level distributed heads, K affinity only |
| `distributed_v` | 12 | Dataset-level distributed heads, V affinity only |
| `distributed_qkv` | 12 | **Main method:** dataset-level distributed heads, Q/K/V ensemble |
| `hybrid` | 24 | Original 12 CLS-AGRP candidates + 12 distributed QKV candidates |

For `hybrid`, the original `ProjectionLayer` receives `[B,24,768]`. Its `max_score` strategy supports a variable candidate axis, so no model-source modification is needed.

## 3. Data contract

Default input:

```text
data/coco2014_subset_50k/5k_diversity.json
```

Expected JSON structure: a list of 5,000 records, each containing:

```json
{
  "image_id": 9,
  "raw_captions": [
    "caption 1",
    "caption 2",
    "caption 3",
    "caption 4",
    "caption 5"
  ]
}
```

Only `raw_captions` are used. Rich / diversity captions are intentionally ignored in this experiment, so caption content is controlled while the visual region representation changes.

If your file uses another field name, set `CAPTION_FIELD`. The script checks unique image IDs, exactly five non-empty captions per image, and all source image files before starting feature extraction.

Image root defaults to `data/coco2014_subset_50k`. Common COCO 2014 layouts are supported: files directly under the root, `train2014/`, `val2014/`, `images/train2014/`, or `images/val2014/`.

## 4. Placement

Unzip at the **Talk2DINO repository root**:

```bash
cd /path/to/Talk2DINO
unzip object_dino_agrp_talk2dino.zip -d .
```

It creates:

```text
Talk2DINO/
└── experiments/
    └── object_dino_agrp/
        ├── core.py
        ├── dino_runtime.py
        ├── prepare.py
        ├── extract_discovery.py
        ├── extract_regions.py
        ├── train_seeded.py
        ├── visualize_regions.py
        ├── collect_results.py
        ├── run_preprocess.sh
        ├── run_train.sh
        ├── run_seg_eval.sh
        ├── tests/test_core.py
        └── README.md
```

Generated data is written to `outputs/object_dino_agrp/`; checkpoints are written to the existing `weights/` directory. Existing Talk2DINO source and old experiment outputs are not overwritten.

## 5. Environment check

Use the same environment as your Talk2DINO experiments. The only additional Python package required by the head-discovery stage is `scikit-learn` (the official Object-DINO code also uses sklearn); `matplotlib` is used for plots and is already used by the Talk2DINO project.

```bash
conda activate talk2dino
python -c 'import torch, clip, sklearn, matplotlib; from src.model import ProjectionLayer; print("environment OK", torch.__version__, torch.cuda.is_available())'
python -m unittest discover -s experiments/object_dino_agrp/tests -v
python -m compileall -q experiments/object_dino_agrp
```

If sklearn is missing in the existing environment:

```bash
pip install scikit-learn
```

No new model architecture or trainable module is introduced.

## 6. Preprocessing and feature extraction

Run from the Talk2DINO root:

```bash
CUDA_VISIBLE_DEVICES=0 \
DATA_DIR=data/coco2014_subset_50k \
CAPTIONS=data/coco2014_subset_50k/5k_diversity.json \
bash experiments/object_dino_agrp/run_preprocess.sh
```

Default settings:

- DINOv2 ViT-B/14-reg, 448 x 448, patch grid 32 x 32;
- 12 transformer layers, 12 attention heads per layer;
- CLS + four register tokens excluded from patch affinity;
- 4,500 train images for head discovery, 500 validation images held out;
- split seed 123;
- Object-DINO KMeans K=12, seed 42, `n_init=10`;
- 12 global distributed heads and 6 final-layer heads;
- CLIP ViT-B/16 raw caption features from the original `text_features_extraction.py`.

### What the preprocessing script does

1. `prepare.py init`: stages 5,000 images as symlinks, creates `base.pth`, and freezes the 4,500/500 split.
2. Original `text_features_extraction.py`: encodes the 25,000 raw captions into CLIP `ann_feats`.
3. `extract_discovery.py`: performs a DINOv2 pass over training images, captures all-layer QKV, runs Object-DINO clustering per image, and creates a global head-frequency table.
4. `extract_regions.py`: performs a second DINOv2 pass over all 5,000 images, captures only the selected layers plus the final layer, and creates baseline / QKV-guided pooled features.
5. `prepare.py assemble/audit`: writes mode-specific train/val PTH files and checks image IDs, captions, CLIP features and tensor dimensions.

The two DINO passes are intentional: we avoid saving all 144 heads' raw QKV tensors for all 5,000 images, which would consume substantial disk space. The second pass only retains the selected head maps and pooled vectors.

### Useful overrides

```bash
# Different input JSON or caption field
CAPTIONS=/path/to/5k_diversity.json CAPTION_FIELD=raw_captions \
  bash experiments/object_dino_agrp/run_preprocess.sh

# More conservative GPU memory use (default is already 1)
DINO_BATCH_SIZE=1 bash experiments/object_dino_agrp/run_preprocess.sh

# Use a local DINOv2 checkout if torch.hub cannot access GitHub
DINO_HUB_SOURCE=local DINO_REPO=/path/to/dinov2 \
  bash experiments/object_dino_agrp/run_preprocess.sh

# Re-run only a stage after intentionally changing its code / parameters
FORCE_CLIP=1 bash experiments/object_dino_agrp/run_preprocess.sh
FORCE_DISCOVERY=1 bash experiments/object_dino_agrp/run_preprocess.sh
FORCE_REGIONS=1 bash experiments/object_dino_agrp/run_preprocess.sh

# Extract only the primary comparison and hybrid feature to reduce disk use
MODES="baseline distributed_qkv hybrid" SAVE_MAPS=1 \
  bash experiments/object_dino_agrp/run_preprocess.sh
```

The default preprocessing extracts all eight modes. The default training below only trains the baseline and main method first.

### Important caching rule

If you change `num_clusters`, the discovery seed, selected-head count, or QKV pooling implementation, rerun both discovery and region extraction. If you only change the train seed, do not rerun DINO extraction.

## 7. Training

### First smoke / main comparison

```bash
CUDA_VISIBLE_DEVICES=0 \
TRAIN_MODES="baseline distributed_qkv" \
SEEDS="123" \
bash experiments/object_dino_agrp/run_train.sh
```

The original Talk2DINO recipe is reused:

- `configs/vitb_mlp_infonce.yaml`;
- `ProjectionLayer` and `max_score` head selection;
- CLIP ViT-B/16 `ann_feats`;
- InfoNCE, Adam, lr 1e-4, 100 epochs, batch size 128;
- the original train/val split and raw captions.

`train_seeded.py` is a small runtime adapter because the original `train.py` hard-codes seed 123. It imports the original `train_and_eval` and `do_train`, then forwards the requested seed without changing any repository source file. The model, loss, optimizer and training loop remain original.

### Formal three-seed run

After the seed-123 smoke run succeeds, run:

```bash
CUDA_VISIBLE_DEVICES=0 \
TRAIN_MODES="baseline distributed_qkv hybrid" \
SEEDS="123 456 789" \
bash experiments/object_dino_agrp/run_train.sh
```

### Train all ablations

```bash
CUDA_VISIBLE_DEVICES=0 \
TRAIN_MODES=all \
SEEDS="123" \
bash experiments/object_dino_agrp/run_train.sh
```

To intentionally replace an existing checkpoint, set `OVERWRITE=1`. Otherwise the script skips existing weights.

Checkpoint names:

```text
weights/
├── vitb_mlp_infonce_ocagrp_baseline_s123.pth
├── vitb_mlp_infonce_ocagrp_distributed_qkv_s123.pth
└── vitb_mlp_infonce_ocagrp_hybrid_s123.pth
```

## 8. OVSS evaluation

No-PAMR is the default, matching the primary comparisons in the earlier subset experiments:

```bash
CUDA_VISIBLE_DEVICES=0 \
EVAL_MODES="baseline distributed_qkv hybrid" \
EVAL_SEEDS="123" PAMR=0 \
BENCHMARKS="voc20 context59 coco_stuff ade20k" \
bash experiments/object_dino_agrp/run_seg_eval.sh
```

PAMR on:

```bash
CUDA_VISIBLE_DEVICES=0 \
EVAL_MODES="baseline distributed_qkv" \
EVAL_SEEDS="123" PAMR=1 \
bash experiments/object_dino_agrp/run_seg_eval.sh
```

All ablations:

```bash
CUDA_VISIBLE_DEVICES=0 EVAL_MODES=all EVAL_SEEDS="123" PAMR=0 \
  bash experiments/object_dino_agrp/run_seg_eval.sh
```

For multi-GPU evaluation, set `NPROC_PER_NODE` as in the original Talk2DINO scripts.

## 9. Head and region analysis

The discovery stage writes:

```text
outputs/object_dino_agrp/work/discovery/
├── head_discovery.json
├── selected_heads.json
├── head_frequency.csv
└── head_frequency_heatmap.png
```

The frequency CSV records, for every `(layer, head)`, its count and fraction of training images whose Object-DINO winning cluster contained it. The heatmap helps answer whether the selected heads are genuinely distributed across layers.

If preprocessing ran with `SAVE_MAPS=1` (the default), create a 50-image visualization:

```bash
python -m experiments.object_dino_agrp.visualize_regions \
  --features outputs/object_dino_agrp/work/all_features.pth \
  --image-root outputs/object_dino_agrp/work/images \
  --out outputs/object_dino_agrp/visualization --limit 50
```

Open `outputs/object_dino_agrp/visualization/index.html` in a browser. Each image compares the original crop, mean baseline CLS map, mean Object-DINO map, and the 12 individual selected maps. These are affinity visualizations, not segmentation masks.

## 10. Outputs

```text
outputs/object_dino_agrp/
├── work/
│   ├── base.pth
│   ├── base_text.pth
│   ├── val_ids.json
│   ├── image_manifest.json
│   ├── discovery/
│   ├── all_features.pth
│   ├── arms/
│   │   ├── baseline/{baseline_train.pth,baseline_val.pth}
│   │   ├── distributed_qkv/{distributed_qkv_train.pth,distributed_qkv_val.pth}
│   │   └── ...
│   └── audit_report.json
├── logs/
├── config_snapshot/
├── segmentation/
├── per_seed_results.csv
└── segmentation_mean_std.csv
```

## 11. Interpretation and cautions

- `distributed_qkv` is the main test of the hypothesis: cross-layer object-centric head discovery provides better candidate regions for text-head alignment.
- `qkv_last` tests whether QKV affinity alone helps without distributed-layer selection.
- `final_top6` tests whether a smaller final-layer object-centric subset is sufficient.
- Q/K/V-only modes test whether their information is complementary.
- `hybrid` tests whether object-centric candidates complement the original CLS-attention candidates, particularly for stuff / scene classes.
- Head frequency is a selection statistic, not a semantic quality score.
- A sharp affinity map is not automatically better. Evaluate spatial coverage, entropy, object/stuff balance, and OVSS mIoU together.
- The main comparison must use the **same raw captions, image split, DINOv2 checkpoint, CLIP features, training recipe, seeds and PAMR setting**.
- This package has not been run on your remote GPU/data environment. Run the smoke test first; it does not contain fabricated mIoU results.
