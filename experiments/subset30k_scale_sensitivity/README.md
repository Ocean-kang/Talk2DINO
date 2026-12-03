# Talk2DINO Subset30K Scale Sensitivity

Raw vs Rich-Diversity, 1K–30K (every 1K), seeds 123/456/789, default No-PAMR. This directory adds isolated experiment code; no changes to core Talk2DINO. The baseline protocol follows subset20k_scale_sensitivity: DINOv2 ViT-B/14-reg 448, CLIP ViT-B/16, original `configs/vitb_mlp_infonce.yaml`, 100 epochs, batch 128, LR 1e-4, Adam, linear scheduler, warmup 0. Actual upstream behavior: Adam ignores weight_decay, linear + warmup=0 uses constant LR, and save_best_model=false selects the last epoch. The original dataset iterates caption rows (five per image), not image rows.

## Install

From the Talk2DINO repository root:

```bash
unzip /path/to/subset30k_scale_sensitivity.zip -d experiments/
conda activate /home/master/software/oymk/talk2dino
E=experiments/subset30k_scale_sensitivity
```

Expected:

```
data/coco2014_subset_300k/train2014/COCO_train2014_000000000009.jpg
data/coco2014_subset_300k/subset_30k.json
experiments/subset30k_scale_sensitivity/scripts/run_preprocess.sh
experiments/full_mscoco14_ecsd/train_seeded.py
```

The last file is the existing seeded wrapper from the repository (also used by the 10K scale experiment). It patches both hard-coded seed references at runtime. It is not copied or edited. If your local checkout lacks it, sync that file from your repository before running; do not substitute unseeded train.py.

Optional: copy `configs/experiment.env.example` to `configs/experiment.env` and edit defaults. Use the same `: "${VAR:=value}"` syntax so shell environment overrides work. `OUTPUT_ROOT` and `TAG_PREFIX` must be unique together when changing data, seed policy or model config. Do not change feature models/resolution/config under an existing output root/tag. Cached files are skipped by existence, not by content hash (source manifest hashes JSON and guards sampling changes). If you intentionally change the protocol, use a new root and tag rather than reusing existing caches.

## Check and preprocess

```bash
bash "$E/tests/smoke_test.sh"
CUDA_VISIBLE_DEVICES=2 bash "$E/scripts/00_check_environment.sh"
CUDA_VISIBLE_DEVICES=2 bash "$E/scripts/run_preprocess.sh"
```

Set `VAL_FEATURES=/absolute/path/val.pth` if the original validation PTH is not auto-detected. It must have `avg_self_attn_out` and `ann_feats` from the same original extraction protocol. Auto-detection order: `outputs/full_mscoco14_ecsd/work/raw_val.pth`, `outputs/coco2014_b14/val.pth`, `outputs/subset10k_scale_sensitivity/work/val_shared.pth`.

Stages:
- 01 validates JSON and file existence; raw first five captions, rich exactly five; no image dropped; writes source manifest and audit. Supplied JSON: 30,000 unique IDs, raw counts {5:29926, 6:73, 7:1}, rich all five. No image bytes included in this archive.
- 02 uses original dino_extraction_v2.py on full image pool once.
- 03 uses original text_features_extraction.py once per arm. Text-only COCO-format PTH avoids copying visual features into both text caches.
- 04 writes all nested manifests using one sorted-ID permutation (`SAMPLE_SEED=2026`), identical across arms and training seeds. Default only writes manifests. `MATERIALIZE=1 SCALES='1k 5k' bash "$E/scripts/04_build_nested_subsets.sh"` optionally packs selected PTHs.
- 05 packs one scale/arm into original COCO-format PTH, runs requested seeds, saves original projector state_dict, then deletes only that temporary PTH unless `KEEP_SUBSET_FEATURES=1`. All full caches and manifests remain.

## Pilot

```bash
CUDA_VISIBLE_DEVICES=2 SEEDS=123 SCALES='1k 10k 20k 30k' ARMS='raw rich' bash "$E/scripts/05_train.sh"
CUDA_VISIBLE_DEVICES=2 SEEDS=123 SCALES='1k 10k 20k 30k' ARMS='raw rich' PAMR=0 MASTER_PORT=29617 bash "$E/scripts/06_seg_eval.sh"
SEEDS=123 SCALES='1k 10k 20k 30k' PAMR=0 bash "$E/scripts/07_collect_results.sh"
```

## Full matrix

```bash
CUDA_VISIBLE_DEVICES=2 SEEDS='123 456 789' SCALES="$(printf '%sk ' {1..30})" ARMS='raw rich' SKIP_EXISTING=1 bash "$E/scripts/05_train.sh"
CUDA_VISIBLE_DEVICES=2 SEEDS='123 456 789' SCALES="$(printf '%sk ' {1..30})" ARMS='raw rich' BENCHMARKS='voc20 context59 coco_stuff ade20k' PAMR=0 MASTER_PORT=29617 NPROC_PER_NODE=1 SKIP_EXISTING=1 bash "$E/scripts/06_seg_eval.sh"
PAMR=0 bash "$E/scripts/07_collect_results.sh"
```

180 checkpoints and 720 benchmark evaluations for one PAMR mode. `PAMR=1` enables the original PAMR configs, `PAMR=both` evaluates both modes without retraining. The evaluator explicitly passes `evaluate.pamr=true/false`, uses mode-specific weight symlinks and JSON names, and verifies every requested metric. Summarize both modes with `PAMR=both bash "$E/scripts/07_collect_results.sh"`. CSVs represent the scope of the most recent collection command; missing_results.csv lists incomplete entries. Plot files are grouped by mode. If only one seed is present, standard deviation is blank, not zero. Data efficiency uses discrete measured points with complete paired seeds; blank means target not reached at observed scales.

## Resume / parallelism

`SKIP_EXISTING=1` is default. Training resumes at model granularity, not mid-epoch. `SKIP_EXISTING=0` reruns the requested stage; rerunning a trained model invalidates both PAMR modes for that model. If changing input/config use new OUTPUT_ROOT and TAG_PREFIX, not an overwrite. Do not run two processes for the same scale/arm, or multiple preprocess jobs writing the same cache. To use multiple GPUs, split by disjoint SCALES, use distinct MASTER_PORT for concurrent evaluators, and aggregate after jobs finish. No core source files are modified. Do not use the 10K/20K curves as a contiguous 30K curve unless image IDs and captions match at each scale.

## Output

```
outputs/subset30k_scale_sensitivity/
  source/   # source_manifest.json, caption_quality.json, full DINO and CLIP caches
  manifests/1k.json ... 30k.json
  work/<scale>/train_<arm>.pth  # temporary by default
  checkpoints/<scale>/<arm>/seed<seed>.pth
  logs/
  segmentation/pamr0/<scale>/<arm>/seed<seed>/<benchmark>/segmentation_results.json
  segmentation/pamr1/...
  summary/metrics_per_seed.csv
  summary/metrics_mean_std.csv
  summary/delta_per_seed.csv
  summary/delta_mean_std.csv
  summary/missing_results.csv
  summary/data_efficiency.csv
  summary/plots/pamr0/<benchmark>_scale_trend.png
  summary/plots/pamr0/<benchmark>_rich_minus_raw.png
```

Original evaluator also writes `segmentation_results/subset30k_<scale>_<arm>_seed<seed>_pamr<0|1>.json` and experiment-specific symlinks in `weights/`. Results collection uses the experiment-local copies, not other experiment JSONs.

## Validation limitations

CPU smoke tests cover synthetic source, nested sampling, feature packing and result aggregation, including both PAMR modes. Shell syntax and Python compilation are checked. No real DINO/CLIP extraction, GPU training or segmentation was run in the packaging environment. Image existence/content and actual validation PTH must be checked on your server. The public repository lacked the prior experiment's data/prepare_data.py at the checked path; this package implements a small adapter against the inspected original extraction and dataset interfaces instead of copying that missing file.
