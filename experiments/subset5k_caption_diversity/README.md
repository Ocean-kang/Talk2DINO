# Subset5K Caption Diversity: Talk2DINO + Attention Head Cross Evaluation

This is an isolated Ponytail-style experiment package for the Talk2DINO fork:

- Repository: https://github.com/Ocean-kang/Talk2DINO
- New experiment directory: `experiments/subset5k_caption_diversity/`
- Original `train.py`, `src/model.py`, `src/dataset.py`, DINO extraction, CLIP extraction and OVSS evaluator are reused.
- No original repository source file is modified.

The experiment has two tracks:

1. **OVSS performance:** train five Talk2DINO projectors from five caption variants and evaluate VOC20 / Context59 / COCO-Stuff / ADE20K.
2. **Head selection mechanism:** use the five trained weights and five input caption variants in a 5x5 cross evaluation on the same 50 held-out COCO images.

## 1. Expected caption JSON

Default:

```text
data/coco2014_subset_50k/5k_diversity.json
```

The default field map is:

| Arm | JSON field |
|---|---|
| raw | `raw_captions` |
| rich | `rich_captions` |
| rich_weaken | `rich_weaken_captions` |
| rich_diversity | `rich_diversity_captions` |
| diversity | `diversity_captions` |

Each record must have a unique `image_id`; each field must contain exactly five nonempty strings.

If the fifth field or any field in your actual `5k_diversity.json` has another name, edit:

```text
experiments/subset5k_caption_diversity/configs/caption_fields.json
```

The loader also tries a few common aliases (`diversity`, `captions_diversity`, etc.). It does not silently synthesize missing captions.

## 2. Placement

Unzip at the **Talk2DINO repository root**, not inside `experiments`:

```bash
cd /path/to/Talking2dino/Talk2DINO
unzip subset5k_caption_diversity_experiment.zip -d .
```

Expected placement:

```text
Talk2DINO/
└── experiments/
    └── subset5k_caption_diversity/
        ├── README.md
        ├── configs/caption_fields.json
        ├── prepare.py
        ├── train_seeded.py
        ├── build_head_manifest.py
        ├── cross_head_eval.py
        ├── collect_results.py
        ├── run_preprocess.sh
        ├── run_train.sh
        ├── run_seg_eval.sh
        ├── run_head_analysis.sh
        └── run_summary.sh
```

All commands below are run from the repository root.

## 3. Environment and paths

Use the existing Talk2DINO environment. No new Python package is required beyond the original experiment environment.

```bash
conda activate talk2dino
cd /path/to/Talking2dino/Talk2DINO

python -c "import torch, clip; from src.model import ProjectionLayer; print(torch.__version__, torch.cuda.is_available())"
```

Default paths:

```text
data/coco2014_subset_50k/5k_diversity.json
data/coco2014_subset_50k/train2014/
outputs/subset5k_caption_diversity/
weights/
```

If your caption JSON or images are elsewhere, pass `CAPTIONS` and/or `DATA_DIR` in the preprocessing command.

## 4. Preprocess: shared DINO features + five CLIP caption arms

Recommended first run:

```bash
CUDA_VISIBLE_DEVICES=1 \
CAPTIONS=/absolute/path/to/5k_diversity.json \
DATA_DIR=data/coco2014_subset_50k \
bash experiments/subset5k_caption_diversity/run_preprocess.sh
```

This does the following:

1. Validates 5,000 unique image IDs and exactly five captions for each of the five arms.
2. Stages image symlinks under `outputs/subset5k_caption_diversity/work/images/train2014/`.
3. Extracts DINOv2 ViT-B/14-reg features once at 448 x 448, including:
   - `disentangled_self_attn` for the 12 head vectors;
   - `avg_self_attn_out` for the original validation path.
4. Creates one shared deterministic 4,500/500 image split using split seed 123.
5. Creates ten original Talk2DINO PTH files: five arms x train/val.
6. Runs the original CLIP ViT-B/16 `text_features_extraction.py` on all ten files.
7. Audits image IDs, caption counts, DINO fields and CLIP `ann_feats`.

### Reuse DINO features from an earlier 5K experiment

To avoid re-extracting the same DINO features, you can point to a compatible existing `dino.pth`:

```bash
DINO_FEATURES=outputs/5k_rich_diversity/work/dino.pth \
CAPTIONS=/absolute/path/to/5k_diversity.json \
DATA_DIR=data/coco2014_subset_50k \
bash experiments/subset5k_caption_diversity/run_preprocess.sh
```

The preparation stage checks that the DINO feature image IDs exactly match the caption JSON IDs. The cached DINO PTH must contain `disentangled_self_attn` and `avg_self_attn_out`.

### Optional spatial attention support coverage

By default, the experiment measures **head coverage** (unique selected heads / 12), which does not require storing full attention maps.

If you also want the auxiliary union of top-attended patches across selected heads, re-extract maps:

```bash
EXTRACT_SELF_ATTN_MAPS=1 FORCE_DINO=1 \
CAPTIONS=/absolute/path/to/5k_diversity.json \
DATA_DIR=data/coco2014_subset_50k \
bash experiments/subset5k_caption_diversity/run_preprocess.sh
```

This stores `self_attn_maps` in the DINO PTH and increases disk use. `patch_union_coverage_top10/20` is only computed when those maps are present. It is an attention-support proxy, **not a semantic segmentation mask**.

Useful preprocessing overrides:

```bash
# Lower GPU memory use
DINO_BATCH_SIZE=4 CLIP_BATCH_SIZE=128 \
CAPTIONS=/absolute/path/to/5k_diversity.json \
bash experiments/subset5k_caption_diversity/run_preprocess.sh

# Change the shared train/validation split
SPLIT_SEED=123 VAL_IMAGES=500 \
CAPTIONS=/absolute/path/to/5k_diversity.json \
bash experiments/subset5k_caption_diversity/run_preprocess.sh
```

Do not change the split between caption arms. All five arms are assembled from the same `val_ids.json`.

## 5. Train five caption variants

Default: 3 seeds x 5 caption arms = 15 trainings.

```bash
CUDA_VISIBLE_DEVICES=1 \
WEIGHT_TAG=subset5kdiv \
SEEDS="123 456 789" \
TRAIN_ARMS="raw rich rich_weaken rich_diversity diversity" \
bash experiments/subset5k_caption_diversity/run_train.sh
```

For a quick one-seed run:

```bash
CUDA_VISIBLE_DEVICES=1 \
SEEDS="123" \
bash experiments/subset5k_caption_diversity/run_train.sh
```

The script reuses the original:

```text
configs/vitb_mlp_infonce.yaml
train.py
src/dataset.py
src/model.py
src/train_util.py
```

The original recipe is preserved: `disentangled_self_attn` for training, `ann_feats` for text, original ProjectionLayer, InfoNCE, Adam, linear scheduler, 100 epochs, batch size 128 and learning rate 1e-4.

**Seed handling:** upstream `train.py` currently calls `set_seed(123)` directly. `train_seeded.py` temporarily overrides the imported seed function at runtime and then executes the original `train.py`. This enables 123/456/789 without editing the original source file.

Expected checkpoint names:

```text
weights/vitb_mlp_infonce_subset5kdiv_raw_s123.pth
weights/vitb_mlp_infonce_subset5kdiv_rich_s123.pth
weights/vitb_mlp_infonce_subset5kdiv_rich_weaken_s123.pth
weights/vitb_mlp_infonce_subset5kdiv_rich_diversity_s123.pth
weights/vitb_mlp_infonce_subset5kdiv_diversity_s123.pth
```

The script defaults to `SKIP_EXISTING=1`. To intentionally replace existing weights:

```bash
OVERWRITE=1 SKIP_EXISTING=0 SEEDS="123" \
bash experiments/subset5k_caption_diversity/run_train.sh
```

## 6. Segmentation evaluation and PAMR switch

Evaluate all five arms, three seeds, four benchmarks, without PAMR:

```bash
CUDA_VISIBLE_DEVICES=1 \
PAMR=0 \
EVAL_SEEDS="123 456 789" \
EVAL_ARMS="raw rich rich_weaken rich_diversity diversity" \
BENCHMARKS="voc20 context59 coco_stuff ade20k" \
bash experiments/subset5k_caption_diversity/run_seg_eval.sh
```

Enable PAMR:

```bash
CUDA_VISIBLE_DEVICES=1 \
PAMR=1 \
EVAL_SEEDS="123 456 789" \
bash experiments/subset5k_caption_diversity/run_seg_eval.sh
```

For a fast smoke test:

```bash
CUDA_VISIBLE_DEVICES=1 \
PAMR=0 EVAL_SEEDS="123" \
EVAL_ARMS="raw rich_diversity" \
BENCHMARKS="voc20" \
bash experiments/subset5k_caption_diversity/run_seg_eval.sh
```

`PAMR=0` selects the original no-PAMR configs (`eval_voc.yml`, `eval_context.yml`, etc.); `PAMR=1` selects the corresponding `_pamr.yml` configs. Keep PAMR identical across all caption arms when comparing results.

Each metric JSON is copied immediately into its own `segmentation/seed_<seed>/<arm>/<benchmark>/metrics.json`, preventing a later PAMR run from overwriting the earlier metric snapshot.

## 7. Attention Head Selection: 5 x 5 cross evaluation on 50 images

Run this **after training all five caption arms for the chosen Head seed**. Default uses seed 123:

```bash
CUDA_VISIBLE_DEVICES=1 \
HEAD_SEED=123 \
HEAD_DEVICE=cuda \
bash experiments/subset5k_caption_diversity/run_head_analysis.sh
```

The script:

1. Samples 50 image IDs from the shared 500-image validation set, using seed 20261203.
2. Saves the exact IDs in `outputs/subset5k_caption_diversity/head_analysis/manifest_50.json`.
3. Loads the five trained projectors for the selected training seed.
4. Uses the same 50 image-level DINO head features for all conditions.
5. For each trained weight, tests all five input caption variants.

| Trained weight ↓ / Input caption → | RAW | RICH | WEAKEN | R-DIV | DIV |
|---|---:|---:|---:|---:|---:|
| RAW | ✓ | ✓ | ✓ | ✓ | ✓ |
| RICH | ✓ | ✓ | ✓ | ✓ | ✓ |
| RICH_WEAKEN | ✓ | ✓ | ✓ | ✓ | ✓ |
| RICH_DIVERSITY | ✓ | ✓ | ✓ | ✓ | ✓ |
| DIVERSITY | ✓ | ✓ | ✓ | ✓ | ✓ |

This produces 25 conditions, 50 images per condition, five captions per image: **6,250 caption-to-head matches**.

The matching code is reused from `experiments/Caption_Head_Visualization/core.py` (`compute_matches`). The checkpoint loader is reused from `experiments/Caption_Head_Visualization/run.py` (`load_projector`). No DINO forward pass is repeated when cached `disentangled_self_attn` features are available.

### Metric definitions

- `unique_heads`: number of distinct selected heads among five captions; maximum is **5**, not 12.
- `head_coverage_ratio`: `unique_heads / 12`.
- `image_head_entropy_norm5`: entropy of the five caption selections normalized by `log(5)`.
- `global_head_entropy_norm12`: entropy over all 250 selections in the 50-image sample, normalized by `log(12)`.
- `mean_top1_cosine`: mean best-head cosine similarity.
- `mean_top1_top2_margin`: mean difference between the best and second-best head similarity.
- `patch_union_coverage_top10/20`: optional union of the top 10% / 20% attended patches for selected heads, available only if `self_attn_maps` were extracted. This is not semantic ground truth.

Important interpretation: with a frozen DINO feature extractor, the raw DINO attention maps do not change between trained weights. This experiment measures whether different learned text projectors select different heads from the same fixed visual head gallery.

To use another seed's five weights:

```bash
HEAD_SEED=456 HEAD_DEVICE=cuda \
bash experiments/subset5k_caption_diversity/run_head_analysis.sh
```

To deliberately regenerate the fixed 50-image sample:

```bash
FORCE_MANIFEST=1 HEAD_SEED=123 \
bash experiments/subset5k_caption_diversity/run_head_analysis.sh
```

## 8. Outputs

```text
outputs/subset5k_caption_diversity/
├── work/
│   ├── dino.pth
│   ├── val_ids.json
│   ├── train_ids.json
│   ├── split_metadata.json
│   ├── audit_report.json
│   ├── raw_train.pth / raw_val.pth
│   ├── rich_train.pth / rich_val.pth
│   ├── rich_weaken_train.pth / rich_weaken_val.pth
│   ├── rich_diversity_train.pth / rich_diversity_val.pth
│   └── diversity_train.pth / diversity_val.pth
├── logs/
├── segmentation/
│   └── seed_<seed>/<arm>/<benchmark>/
│       ├── metrics.json
│       └── evaluator output files
├── head_analysis/
│   ├── manifest_50.json
│   └── seed_123/
│       ├── per_image_metrics.csv
│       ├── per_caption_matches.csv
│       ├── cross_evaluation_summary.csv
│       ├── head_usage_distribution.csv
│       ├── weight_effect_summary.csv
│       ├── caption_effect_summary.csv
│       ├── diagonal_vs_offdiagonal.json
│       ├── heatmap_unique_heads.png
│       ├── heatmap_head_coverage.png
│       ├── heatmap_head_entropy.png
│       ├── heatmap_top1_cosine.png
│       ├── heatmap_matching_margin.png
│       └── heatmap_head_usage_25_conditions.png
└── summary/
    ├── per_seed_results.csv
    ├── segmentation_mean_std.csv
    └── segmentation_summary.json
```

## 9. Recommended execution order

```bash
# 1. Preprocess
CUDA_VISIBLE_DEVICES=1 CAPTIONS=/absolute/path/to/5k_diversity.json \
bash experiments/subset5k_caption_diversity/run_preprocess.sh

# 2. Train five arms
CUDA_VISIBLE_DEVICES=1 SEEDS="123 456 789" \
bash experiments/subset5k_caption_diversity/run_train.sh

# 3. Segmentation evaluation (no PAMR)
CUDA_VISIBLE_DEVICES=1 PAMR=0 \
bash experiments/subset5k_caption_diversity/run_seg_eval.sh

# 4. 5x5 Head Selection on the fixed 50-image sample (seed 123)
CUDA_VISIBLE_DEVICES=1 HEAD_SEED=123 \
bash experiments/subset5k_caption_diversity/run_head_analysis.sh

# 5. Refresh result tables
bash experiments/subset5k_caption_diversity/run_summary.sh
```

Start with one seed and a reduced evaluation (`EVAL_ARMS="raw rich_diversity"`, `BENCHMARKS="voc20"`) as a smoke test. After confirming paths, feature shapes and checkpoint loading, launch the full matrix.

## 10. Ponytail / source reuse map

| New component | Reused original source |
|---|---|
| DINO feature extraction | `dino_extraction_v2.py` |
| CLIP text extraction | `text_features_extraction.py` |
| Train/val dataset loading | `src/dataset.py` |
| Model/projector and InfoNCE | `src/model.py`, `src/loss.py`, `src/train_util.py` |
| Main training loop | `train.py` |
| Projector checkpoint loading | `experiments/Caption_Head_Visualization/run.py` |
| Caption-to-head cosine matching | `experiments/Caption_Head_Visualization/core.py` |
| OVSS segmentation | `src/open_vocabulary_segmentation/main.py` and existing benchmark configs |

The new code only handles the experiment-specific data assembly, multi-seed orchestration, cross-condition bookkeeping and result aggregation.
