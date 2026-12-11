# 5K CLIP-Gated CoCu-ECSD: Threshold 0.26 Three-Seed Ablation

## 1. Purpose and ablation design

This follow-up experiment tests whether the Seed-123 gain observed at CLIP similarity threshold **0.26** is stable across random seeds, and whether it is attributable to the CLIP-gated concept selection rather than CoCu concept expansion alone.

The confirmatory comparison contains six arms:

| Arm | Meaning |
|---|---|
| `raw` | Original five MSCOCO raw captions |
| `ecsd` | Raw captions optimized by ECSD, without CoCu injection |
| `cocu_no_gate` | CoCu-ECSD without CLIP threshold filtering |
| `clip_t022` | CLIP-Gated CoCu-ECSD, threshold 0.22 |
| `clip_t024` | CLIP-Gated CoCu-ECSD, threshold 0.24 |
| `clip_t026` | CLIP-Gated CoCu-ECSD, threshold 0.26 |

Seeds: **123, 456, 789**.

- Seed 123 already has training and PAMR=0 OVSS results in the existing `clipgate_v1` experiment. The package imports those 24 result records instead of retraining/re-evaluating them.
- Seeds 456 and 789 are trained and evaluated by this package.
- Thresholds 0.18 and 0.20 remain exploratory sweep points and are not included in this confirmatory ablation. They can be added manually through `TRAIN_ARMS`/`EVAL_ARMS` if required, but they are not part of the default six-arm design.
- Primary evaluation fixes `PAMR=0` to match the imported Seed-123 results.

This gives a paired three-seed comparison: 6 arms × 3 seeds × 4 benchmarks = 72 result records.

## 2. Ponytail and isolation

The package creates a new experiment directory:

```text
experiments/5k_clipgate_t026_3seed/
├── configs/ablation.json
├── inputs/clipgate_v1/
│   ├── datasets/                 # symlinks to verified existing PTH files
│   ├── provenance/               # source config and small audit summaries
│   ├── source_audit_report.json
│   └── input_manifest.json
├── outputs/t026_3seed/
│   ├── weights/                  # new Seed 456/789 weights
│   ├── logs/
│   ├── segmentation/pamr0/       # imported Seed123 + new Seed456/789 results
│   ├── seg_per_seed.csv
│   ├── three_seed_summary.csv
│   └── paired_seed_deltas.csv
├── scripts/
└── src/
```

No original Talk2DINO, CoCu, ECSD, or OVSS source file is modified. The package reuses:

- `experiments/full_mscoco14_ecsd/train_seeded.py` for explicit-seed training;
- original `train.py`, model, dataset, loss and optimizer;
- original OVSS evaluator and its four benchmark configs;
- the already assembled PTH datasets from `5k_clip_gated_cocu_ecsd`.

Large PTH datasets are symlinked into the new `inputs/` folder, not copied. SHA256 checksums are verified against the previous experiment's `audit_report.json`.

## 3. Why the arms are chosen this way

The purpose is not to rerun the full five-point threshold sweep. Seed 123 already showed:

- 0.22 was a strong moderate-threshold result;
- 0.24 was a non-monotonic dip;
- 0.26 was the best single-seed result.

Therefore 0.22 and 0.24 are retained as neighboring-threshold controls, while 0.26 is the primary method. `raw`, `ecsd`, and `cocu_no_gate` isolate the effects of raw baseline, ECSD organization, and ungated CoCu expansion.

The default confirmatory workload is 12 new training runs (6 arms × seeds 456 and 789) and 48 new benchmark evaluations. Seed 123 is imported from existing results.

## 4. Prerequisites

Run on the Talk2DINO repository root, using the same Conda environment as the previous experiment.

Expected existing source directory:

```text
experiments/5k_clip_gated_cocu_ecsd/outputs/clipgate_v1/
```

Required PTH files:

```text
datasets/
├── raw_train.pth
├── ecsd_train.pth
├── cocu_no_gate_train.pth
├── clip_t022_train.pth
├── clip_t024_train.pth
├── clip_t026_train.pth
└── raw_val.pth
```

Required source Seed-123 evaluation results:

```text
segmentation/pamr0/seed_123/
├── raw/
├── ecsd/
├── cocu_no_gate/
├── clip_t022/
├── clip_t024/
└── clip_t026/
```

Each arm must contain `result.json` for `voc20`, `context59`, `coco_stuff`, and `ade20k`.

Required repository files:

- `configs/vitb_mlp_infonce.yaml`
- `experiments/full_mscoco14_ecsd/train_seeded.py`
- `src/open_vocabulary_segmentation/main.py`
- Original OVSS model/evaluation configs.

## 5. Placement

From the Talk2DINO repository root:

```bash
cd /mnt/sda/master/code/oymk/Talking2dino/Talk2DINO
unzip -n /path/to/5k_clipgate_t026_3seed.zip -d experiments/
conda activate talk2dino
```

Check the package code:

```bash
bash experiments/5k_clipgate_t026_3seed/scripts/validate_package.sh
```

## 6. Step-by-step execution

### Step 1: Link and verify the existing PTH datasets

```bash
bash experiments/5k_clipgate_t026_3seed/scripts/prepare_inputs.sh
```

This only creates symlinks and verifies all seven PTH SHA256 values. It does not rerun CoCu, CLIP, ECSD, feature extraction, or dataset assembly.

### Step 2: Import completed Seed-123 PAMR=0 results

```bash
bash experiments/5k_clipgate_t026_3seed/scripts/import_seed123.sh
```

Default source:

```text
experiments/5k_clip_gated_cocu_ecsd/outputs/clipgate_v1/segmentation/pamr0/seed_123/
```

The script copies 24 result JSON files (6 arms × 4 benchmarks) into the new experiment output. It validates `seed=123`, `pamr=0`, arm name, and benchmark name. Existing differing results are never overwritten by default.

If the source result folder is stored elsewhere:

```bash
SEED123_RESULT_ROOT=/absolute/path/to/segmentation/pamr0/seed_123 \
bash experiments/5k_clipgate_t026_3seed/scripts/import_seed123.sh
```

### Step 3: Validate inputs and source configuration

```bash
bash experiments/5k_clipgate_t026_3seed/scripts/validate.sh
```

The script verifies:
- all PTH files exist;
- PTH checksums match the previous experiment's audit report;
- the current `configs/vitb_mlp_infonce.yaml` is byte-identical to the config snapshot used for Seed 123;
- all 24 Seed-123 result records are present;
- the original training adapter and OVSS evaluator exist.

If the training config differs, do not silently proceed. Restore the original config or create a separately named experiment with an explicitly documented config change.

### Step 4: Train Seeds 456 and 789

Default arms: `raw ecsd cocu_no_gate clip_t022 clip_t024 clip_t026`.

```bash
CUDA_VISIBLE_DEVICES=0 \
TRAIN_SEEDS="456 789" \
TRAIN_ARMS="raw ecsd cocu_no_gate clip_t022 clip_t024 clip_t026" \
SKIP_EXISTING=1 \
bash experiments/5k_clipgate_t026_3seed/scripts/run_train.sh
```

The script uses:
- same verified PTH datasets and shared `raw_val.pth`;
- same `configs/vitb_mlp_infonce.yaml`;
- `disentangled_self_attn`;
- `ann_feats`;
- Adam + linear scheduler + warmup 0;
- 100 epochs, matching the existing Seed-123 config;
- explicit seeds passed through `train_seeded.py`.

New weight names use the prefix `clipgate_t026_3seed`, e.g.:

```text
vitb_mlp_infonce_clipgate_t026_3seed_s456_clip_t026.pth
vitb_mlp_infonce_clipgate_t026_3seed_s789_clip_t026.pth
```

New weights are stored only under:

```text
experiments/5k_clipgate_t026_3seed/outputs/t026_3seed/weights/
```

`SKIP_EXISTING=1` skips a complete existing checkpoint. If a previous attempt left a log but no checkpoint, inspect the log first; use `OVERWRITE_INCOMPLETE=1` only when you intentionally want to rerun that incomplete arm.

Seed 123 is protected from accidental retraining. The training script refuses `TRAIN_SEEDS=123` unless `ALLOW_RETRAIN_SEED123=1` is explicitly set.

### Step 5: Evaluate Seeds 456 and 789 on four OVSS benchmarks

```bash
CUDA_VISIBLE_DEVICES=0 \
EVAL_SEEDS="456 789" \
EVAL_ARMS="raw ecsd cocu_no_gate clip_t022 clip_t024 clip_t026" \
BENCHMARKS="voc20 context59 coco_stuff ade20k" \
PAMR=0 \
MASTER_PORT=29627 \
SKIP_EXISTING=1 \
bash experiments/5k_clipgate_t026_3seed/scripts/run_eval.sh
```

The package fixes PAMR=0 to keep the comparison consistent with imported Seed-123 results. Do not run multiple evaluator processes simultaneously with the same repository root because the original evaluator writes a shared `segmentation_results/<weight>.json`.

If a partial benchmark evaluation exists, inspect it first. Set `OVERWRITE_EVAL=1` only to rerun the entire arm.

### Step 6: Collect and verify the complete 3-seed table

```bash
bash experiments/5k_clipgate_t026_3seed/scripts/collect.sh
```

It requires all 72 records to exist.

Outputs:

```text
outputs/t026_3seed/
├── seg_per_seed.csv
├── three_seed_summary.csv
└── paired_seed_deltas.csv
```

`three_seed_summary.csv` contains mean, sample standard deviation, min/max, and paired mean/std deltas against ECSD, CoCu-No-Gate, and Raw.

`paired_seed_deltas.csv` contains per-seed paired differences, which are more informative than comparing unpaired group means.

## 7. One-command execution

After placing the package and confirming the source experiment still exists:

```bash
CUDA_VISIBLE_DEVICES=0 \
TRAIN_SEEDS="456 789" \
EVAL_SEEDS="456 789" \
TRAIN_ARMS="raw ecsd cocu_no_gate clip_t022 clip_t024 clip_t026" \
EVAL_ARMS="raw ecsd cocu_no_gate clip_t022 clip_t024 clip_t026" \
PAMR=0 MASTER_PORT=29627 \
bash experiments/5k_clipgate_t026_3seed/scripts/run_all.sh
```

This runs:
1. link and checksum datasets;
2. import Seed-123 results;
3. validate source config and files;
4. train Seeds 456/789;
5. evaluate Seeds 456/789;
6. collect the three-seed results.

If you prefer separate checkpoints, use the step-by-step commands.

## 8. Expected workload and outputs

| Stage | Work |
|---|---|
| Data preparation | 7 symlinks + SHA256 checks |
| Seed 123 | Import existing 24 result records; no retraining |
| Training | 12 runs × 100 epochs |
| Evaluation | 12 checkpoints × 4 benchmarks |
| Final statistics | 72 result records |

The three-seed comparison should focus on:
- whether `clip_t026` consistently exceeds `ecsd`;
- whether it consistently exceeds `cocu_no_gate`;
- whether `clip_t026` is more stable than `clip_t024`;
- whether gains are concentrated in a subset of benchmarks;
- paired per-seed deltas and standard deviations, not Seed-123 alone.

## 9. Important reproducibility notes

- The Seed-123 results are imported from the existing `clipgate_v1` experiment and are not recomputed.
- Seeds 456/789 use the exact same assembled PTH datasets. Only training randomness changes.
- The validation dataset is shared `raw_val.pth` across all arms and seeds.
- This package does not rerun CoCu, CLIP Gate, ECSD Caption selection, DINO extraction, or PTH assembly.
- The source PTH datasets are symlinked, and their SHA256 values are checked before training.
- The training config is required to match the previous Seed-123 snapshot exactly.
- PAMR is fixed to 0 for this confirmatory comparison.
- No real GPU training or OVSS evaluation has been executed while building this ZIP. Static package checks are run before delivery.
