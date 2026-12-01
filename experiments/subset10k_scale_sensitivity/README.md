# Talk2DINO Subset-10K Caption Data Scale Sensitivity

Isolated experiment package comparing **Raw captions vs Rich-Diversity captions** on nested MSCOCO2014 training subsets from 1K to 10K images. It follows the structure and training/evaluation protocol of the repository's earlier `experiments/ecsd_scale_sensitivity/` package.

## 1. Experiment design

- Scales: 1K, 2K, 3K, 4K, 5K, 6K, 7K, 8K, 9K, 10K.
- Caption arms: Raw and Rich-Diversity.
- Seeds: 123, 456, 789 (paired across all scales and both arms).
- Total formal runs: 10 scales × 2 caption arms × 3 seeds = 60 models.
- A single seeded permutation (default subset seed 2026) creates nested subsets. Every 1K subset is contained in 2K, 3K, ..., 10K.
- Same image IDs, image features, validation file, model config, and training recipe are used for Raw and Rich-Diversity.

### Fixed Talk2DINO recipe

- `configs/vitb_mlp_infonce.yaml`
- DINOv2 ViT-B/14 reg, 448 × 448
- CLIP ViT-B/16
- `vitb_mlp_infonce` projector, InfoNCE
- 100 epochs, batch size 128, learning rate 1e-4, Adam
- Train image feature: `disentangled_self_attn`
- Validation image feature: `avg_self_attn_out`
- Text feature: `ann_feats`
- Shared Raw Val2014 feature file for all runs

The package reuses the original `dino_extraction_v2.py`, `text_features_extraction.py`, `train.py` through `experiments/full_mscoco14_ecsd/train_seeded.py`, and the original OVSS evaluator. It does not edit original Talk2DINO source files.

## 2. Important source JSON finding

The uploaded `10k_rich_diversity.json` is a JSON list of 10,000 records with:

- `image_id`
- `raw_captions`
- `rich_diversity_captions`

It does **not** use `rich_captions` as the field name. The builder accepts `rich_diversity_captions` by default and also supports an override.

All Rich-Diversity records have five captions. There are 27 Raw records with six captions; for those records the builder preserves source order and keeps the first five. The number of affected images and dropped extra captions are written to `source_manifest.json`. This is necessary because the existing Talk2DINO training setup expects five captions per image.

Image filenames are constructed as `COCO_train2014_{image_id:012d}.jpg` and checked under `data/coco2014_subset_100k/train2014/` before feature extraction.

## 3. Placement

Unzip at the Talk2DINO repository root:

```bash
unzip subset10k_scale_sensitivity.zip -d .
```

Expected path:

```text
Talk2DINO/
└── experiments/
    └── subset10k_scale_sensitivity/
        ├── README.md
        ├── configs/experiment.env.example
        ├── data/prepare_data.py
        ├── analysis/
        ├── scripts/
        └── tests/
```

Do not unzip inside `experiments/full_mscoco14_ecsd/` or `data/`.

## 4. Required repository components

The package expects these existing files:

```text
train.py
configs/vitb_mlp_infonce.yaml
dino_extraction_v2.py
text_features_extraction.py
src/dataset.py
src/train_util.py
src/open_vocabulary_segmentation/main.py
experiments/full_mscoco14_ecsd/train_seeded.py
```

It also expects local CLIP ViT-B/16 weights at `~/.cache/clip/ViT-B-16.pt` (or `.pth`). The package does not download models, images, or segmentation datasets.

## 5. Validation feature requirement

Training uses one shared Val2014 feature file for all scales and both caption arms. The file must contain:

- `images[*].avg_self_attn_out`
- `annotations[*].ann_feats`
- five non-empty captions per validation image
- by default, 40,504 Val2014 images

The feature-preparation script automatically checks these existing paths in order:

1. `outputs/full_mscoco14_ecsd/work/raw_val.pth`
2. `outputs/full_mscoco14_ecsd/work/val_shared.pth`
3. `outputs/ecsd_scale_sensitivity/full_features/val_shared.pth`
4. `outputs/ecsd_scale_sensitivity/work/val_shared.pth`
5. `outputs/coco2014_b14/val.pth`
6. `outputs/coco2014_b14/val_raw.pth`

You can specify an exact source:

```bash
export VAL_FEATURES=/absolute/path/to/val_features.pth
```

If no reusable feature file exists, provide the official Val2014 data:

```text
coco/
├── val2014/
└── annotations/captions_val2014.json
```

Then the script builds Val2014 base annotations, extracts DINO average self-attention features, and extracts CLIP text features. This fallback is expensive and is only run when no existing Val2014 feature file is found.

## 6. Environment and data paths

Run all commands from the Talk2DINO repository root and activate the existing environment:

```bash
conda activate talk2dino
```

Default inputs:

```text
data/coco2014_subset_100k/
├── train2014/
└── 10k_rich_diversity.json
```

If paths differ, export them before running:

```bash
export DATA_ROOT=data/coco2014_subset_100k
export CAPTION_JSON=$DATA_ROOT/10k_rich_diversity.json
export IMAGE_DIR=$DATA_ROOT/train2014
export OUT_ROOT=outputs/subset10k_scale_sensitivity
```

## 7. Execution

### Stage 0: environment and schema check

```bash
bash experiments/subset10k_scale_sensitivity/scripts/00_check_environment.sh
bash experiments/subset10k_scale_sensitivity/tests/smoke_test.sh
```

These commands do not launch GPU training. The smoke test validates all 10,000 records and confirms the 27 Raw six-caption cases are normalized to five.

### Stage 1: build source Talk2DINO files

```bash
bash experiments/subset10k_scale_sensitivity/scripts/01_build_source.sh
```

Outputs:

```text
outputs/subset10k_scale_sensitivity/source/
├── raw_train_base.pth
├── rich_train_base.pth
└── source_manifest.json
```

### Stage 2: extract DINO image features once

```bash
CUDA_VISIBLE_DEVICES=2 DINO_BATCH_SIZE=8 \
bash experiments/subset10k_scale_sensitivity/scripts/02_extract_dino.sh
```

The extractor uses DINOv2 ViT-B/14 reg at 448 and stores both `disentangled_self_attn` and `avg_self_attn_out`. Image features are extracted only once and shared by Raw and Rich-Diversity.

Output: `outputs/subset10k_scale_sensitivity/full_features/dino_train.pth`.

### Stage 3: build Raw/Rich text features and shared validation

```bash
CUDA_VISIBLE_DEVICES=2 CLIP_BATCH_SIZE=256 \
bash experiments/subset10k_scale_sensitivity/scripts/03_build_features.sh
```

This stage:

1. Reuses the one DINO feature file to assemble Raw and Rich-Diversity data files.
2. Runs the original CLIP text feature extractor separately for the two caption arms.
3. Reuses an existing Val2014 feature file when available, otherwise prepares it from official Val2014 annotations and images.

Outputs:

```text
outputs/subset10k_scale_sensitivity/full_features/
├── full_raw_train_no_clip.pth
├── full_rich_train_no_clip.pth
├── val_shared.pth
└── dino_train.pth
```

The two train files are updated in place by `text_features_extraction.py` and contain `ann_feats` when complete.

### Stage 4: build nested 1K–10K subsets

```bash
bash experiments/subset10k_scale_sensitivity/scripts/04_build_nested_subsets.sh
```

Default seed is 2026. The same random permutation is used for every scale and both caption arms.

Outputs:

```text
outputs/subset10k_scale_sensitivity/work/
├── subset_manifest.json
├── audit_report.json
├── val_shared.pth
├── 1k/train_raw.pth
├── 1k/train_rich.pth
├── 2k/...
└── ...
    └── 10k/...
```

The audit checks five captions per image, `ann_feats`, DINO feature availability, identical Raw/Rich IDs, nestedness, and shared validation features. Training refuses to start unless `audit_report.json` reports `status: ok`.

### Stage 5: one-seed pilot

First run a small but representative pilot, not all 60 models:

```bash
CUDA_VISIBLE_DEVICES=2 \
SEEDS="123" SCALES="1k 5k 10k" ARMS="raw rich" \
bash experiments/subset10k_scale_sensitivity/scripts/05_train.sh
```

This trains six pilot models. Check that all six checkpoints and logs are created before starting the full matrix.

### Stage 6: formal three-seed training

```bash
CUDA_VISIBLE_DEVICES=2 \
SEEDS="123 456 789" \
SCALES="1k 2k 3k 4k 5k 6k 7k 8k 9k 10k" \
ARMS="raw rich" SKIP_EXISTING=1 \
bash experiments/subset10k_scale_sensitivity/scripts/05_train.sh
```

Checkpoints are named:

```text
weights/vitb_mlp_infonce_scale1k_s123_raw.pth
weights/vitb_mlp_infonce_scale1k_s123_rich.pth
...
weights/vitb_mlp_infonce_scale10k_s789_rich.pth
```

The script trains sequentially. `SKIP_EXISTING=1` skips completed checkpoints. Use `OVERWRITE=1` only when you intentionally want to replace them. Do not run two jobs that write the same checkpoint name simultaneously.

**Interruption behavior:** the reused original `train.py` writes the final projector checkpoint after training completes; this wrapper does not add per-epoch resume. If a run is interrupted before its final `.pth` is written, rerunning that run starts it again from epoch 1. `SKIP_EXISTING=1` only skips completed checkpoints.

### Stage 7: OVSS evaluation

```bash
CUDA_VISIBLE_DEVICES=2 \
SEEDS="123 456 789" \
SCALES="1k 2k 3k 4k 5k 6k 7k 8k 9k 10k" \
ARMS="raw rich" BENCHMARKS="voc20 context59 coco_stuff ade20k" \
MASTER_PORT=29617 NPROC_PER_NODE=1 SKIP_EXISTING=1 \
bash experiments/subset10k_scale_sensitivity/scripts/06_seg_eval.sh
```

The evaluator reuses the original non-PAMR benchmark configs for VOC20, Context59, COCO-Stuff, and ADE20K. It sets `model.proj_name` to the corresponding checkpoint stem and writes results under `segmentation_results/`.

For a pilot evaluation:

```bash
CUDA_VISIBLE_DEVICES=2 SEEDS="123" SCALES="1k 5k 10k" \
bash experiments/subset10k_scale_sensitivity/scripts/06_seg_eval.sh
```

### Stage 8: collect tables and plots

```bash
SEEDS="123 456 789" \
bash experiments/subset10k_scale_sensitivity/scripts/07_collect_results.sh
```

Outputs:

```text
outputs/subset10k_scale_sensitivity/summary/
├── per_seed_results.csv
├── paired_seed_delta.csv
├── aggregate_results.csv
├── scale_sensitivity_voc20.png
├── scale_delta_voc20.png
├── scale_sensitivity_context59.png
├── scale_delta_context59.png
├── scale_sensitivity_coco_stuff.png
├── scale_delta_coco_stuff.png
├── scale_sensitivity_ade20k.png
└── scale_delta_ade20k.png
```

The main effect is the paired difference `Rich-Diversity mIoU - Raw mIoU` at each scale and seed. Report mean and standard deviation across seeds. Do not infer segmentation benefit from caption diversity metrics alone.

## 8. Important interpretation: epochs vs optimizer steps

The primary protocol deliberately follows the previous scale experiment: every scale receives 100 epochs. Because each image has five captions, the number of optimizer steps per epoch increases with scale. With batch size 128, approximate steps are:

| Scale | Captions | Steps/epoch | Steps/100 epochs |
|---|---:|---:|---:|
| 1K | 5K | 40 | 4,000 |
| 2K | 10K | 79 | 7,900 |
| 3K | 15K | 118 | 11,800 |
| 4K | 20K | 157 | 15,700 |
| 5K | 25K | 196 | 19,600 |
| 6K | 30K | 235 | 23,500 |
| 7K | 35K | 274 | 27,400 |
| 8K | 40K | 313 | 31,300 |
| 9K | 45K | 352 | 35,200 |
| 10K | 50K | 391 | 39,100 |

Therefore the primary curve measures the combined effect of more unique images and more optimization steps under a fixed-epoch protocol. If you later need to isolate pure data diversity from optimizer budget, run a separate fixed-step control. Do not mix the two protocols in one curve.

## 9. Output and overwrite policy

All new artifacts are written under:

```text
outputs/subset10k_scale_sensitivity/
```

The package creates only its own experiment folder and does not edit `train.py`, `src/`, `configs/`, or existing experiment packages. Existing source/DINO outputs are protected by default. Use `OVERWRITE_SOURCE=1` or `OVERWRITE_DINO=1` only when intentional.

## 10. Reproducibility artifacts

Keep `source_manifest.json`, `subset_manifest.json`, `audit_report.json`, repository commit snapshot, training config hash, per-run logs, checkpoint files, segmentation JSON files, CSV summaries, and plots. These make it possible to reconstruct exactly which image IDs and captions were used in each run.
