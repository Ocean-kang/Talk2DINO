# DCS-Talk2DINO (raw-only)

Independent sidecar for Ocean-kang/Talk2DINO. No changes to existing training/model/evaluation files, no external captions, no LLM. This is a FLAIR-inspired adaptation, not an exact FLAIR reimplementation.

## Experiment arms

| arm | five caption slots per image per epoch |
|---|---|
| raw | five original captions, fixed |
| static_s3 | sample five unique candidate indices with S=3 once |
| dynamic_s2 | re-sample with S=2 each epoch |
| dynamic_s3 | re-sample with S=3 each epoch |
| balanced | re-sample 2 single + 2 double + 1 triple each epoch |

Candidates are 5 singles, 10 unordered pairs and 10 unordered triples, concatenated in original order. Duplicate *composite texts* and >77 CLIP-token composite captions are filtered (including special tokens). Raw slots are preserved even if texts repeat; a raw caption exceeding 77 tokens fails explicitly. For official COCO annotations, sort by annotation ID, keep first five; subset records use listed order. An image with fewer than five valid raw captions fails. For non-balanced DCS, choose a feasible group uniformly, then an unused index uniformly within it; if a balanced quota is infeasible, sample from remaining feasible groups. Actual ratios are logged. Static and dynamic S3 share the epoch-0 sample; changing epoch updates RNG independently of DataLoader workers and does not guarantee a different choice for every image.

## 0. Install

Extract ZIP into repository root (the archive contains only `experiments/dcs_sampling/`). Activate your existing Talk2DINO environment. Python dependencies are the original repository dependencies (torch, numpy, CLIP, YAML, matplotlib, mmcv/mmseg etc.). No new dependency or pip install is needed if your previous experiments work. Python 3.9+ and Linux Bash assumed. Run from repo root.

```bash
cd /path/to/Talk2DINO
python experiments/dcs_sampling/test_dcs.py
```

## 1. Preprocess: subset5k (recommended first)

```bash
export OUT_DIR=outputs/dcs_sampling/subset5k
CUDA_VISIBLE_DEVICES=0 bash experiments/dcs_sampling/run.sh prepare \
  --captions data/coco2014_subset_50k/5k_diversity.json \
  --images data/coco2014_subset_50k --val-images 500
```

`--captions` accepts either official COCO JSON (`images`/`annotations`) or a list with `image_id` and `raw_captions`. Any rich/ECSD fields are ignored. A 5k source with 500 held-out images trains on 4500 images; use exactly the same source and split as previous raw baseline for direct historical comparison. A fixed seed-123 split shuffles sorted IDs. For exactly 5000 training images use separate official COCO validation captions, with disjoint IDs. `--limit` randomly limits the input before splitting; leave unset to use the given subset. All arms share a single data cache and raw validation set.

If previous features already contain the exact selected IDs, `disentangled_self_attn` (12x768) and `avg_self_attn_out` (768), reuse them:

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/dcs_sampling/run.sh prepare \
  --captions data/coco2014_subset_50k/5k_diversity.json \
  --images data/coco2014_subset_50k --val-images 500 \
  --dino-features outputs/subset5k_caption_diversity/work/dino.pth
```

Multiple `.pth` feature files can be supplied after `--dino-features`, with no duplicate selected IDs. Extra IDs are ignored; missing selected IDs fail. Confirm backbone, resolution and extraction protocol are DINOv2 ViT-B/14 reg, 448px; shape checks cannot verify provenance. Existing `.pth` inputs are trusted local files only. Without a cache, the sidecar invokes original `dino_extraction_v2.py` once; image symlinks are staged under the experiment folder. `--attn-maps` enables optional spatial head coverage and increases storage; default off. If preparation fails, use a fresh OUT_DIR; completed DINO extraction may be reused via `--dino-features` from the failed directory. No original dataset file is edited. CLIP is encoded in batches into a compact float32 tensor rather than creating millions of per-annotation torch objects; this is the same OpenAI CLIP ViT-B/16 encode_text operation, but long composites are filtered instead of silently truncated.

### Full MSCOCO2014

Paths below are examples, adjust to local storage. For a full 82,783-image training run, use separate official val captions and 500 fixed validation images.

```bash
export OUT_DIR=outputs/dcs_sampling/full_mscoco14
CUDA_VISIBLE_DEVICES=0 bash experiments/dcs_sampling/run.sh prepare \
  --captions data/coco2014/annotations/captions_train2014.json \
  --images data/coco2014 \
  --val-captions data/coco2014/annotations/captions_val2014.json \
  --val-images 500
```

For full-scale use, prefer existing DINO feature caches for both train and val. Text cache upper bound for 82,783 training images: about 3.95 GiB in float32, plus vision cache (~3 GiB), metadata and peak memory during preparation/loading. JSON candidate records and original DINO extraction may require substantial additional RAM and disk. Do not run multiple full-cache training processes concurrently unless memory permits. Smoke test first on a separate output folder with `--limit 100 --val-images 50`, then `--epochs 1 --batch-size 16`.

## 2. Train

```bash
CUDA_VISIBLE_DEVICES=0 SEEDS='123' bash experiments/dcs_sampling/run.sh train
# Optional: short smoke (use a different OUT_DIR)
CUDA_VISIBLE_DEVICES=0 ARMS='raw balanced' SEEDS='123' bash experiments/dcs_sampling/run.sh train --epochs 1 --batch-size 16
# Formal multi-seed
CUDA_VISIBLE_DEVICES=0 SEEDS='123 456 789' bash experiments/dcs_sampling/run.sh train
```

Default matches configs/vitb_mlp_infonce.yaml: 100 epochs, 128 batch, LR=1e-4, final weights (save_best_model=false), Adam, no warmup, original InfoNCE. All arms use N*5 annotation-level slots, same train IDs, validation raw captions with avg_self_attn_out, identical optimizer steps and original shuffle policy. DCSData matches DinoClipDataset sample interface. `src.train_util.do_train()` is called unchanged; a process-local wrapper around its one-epoch `train()` function sets the sampling plan before the nonpersistent workers start. No code is patched on disk. `set_seed` is called before model initialization and passed to do_train. Original annotation-level shuffle can cause same-image false negatives in InfoNCE; this behavior is kept identical across arms rather than changing training semantics in this experiment. Dynamic resampling changes positive caption content but not slot image IDs. Default `SKIP_EXISTING=1` skips completed models; use a fresh OUT_DIR for changed hyperparameters instead of overwriting checkpoints. A partially saved checkpoint is never silently resumed.

## 3. Segmentation evaluation

```bash
CUDA_VISIBLE_DEVICES=0 SEEDS='123' PAMR=0 MASTER_PORT=29617 bash experiments/dcs_sampling/run.sh seg
CUDA_VISIBLE_DEVICES=0 SEEDS='123' PAMR=1 MASTER_PORT=29617 bash experiments/dcs_sampling/run.sh seg
# Select benchmarks and arms
CUDA_VISIBLE_DEVICES=0 ARMS='raw balanced' BENCHMARKS='voc20 context59' PAMR=0 bash experiments/dcs_sampling/run.sh seg
```

Uses the exact original evaluator and VOC20/PC59/COCO-Stuff/ADE20K configs as in `experiments/subset5k_caption_diversity/run_seg_eval.sh`. The evaluator accepts `model.proj_name`; an absolute path without `.pth` allows loading the isolated checkpoint via the existing `os.path.join('weights', ...)` logic. The tiny `seg_entry.py` intercepts only `log_results()` to write `metrics.json` under the per-run output rather than global `segmentation_results/`; rank 0 writes. `PAMR=0` and `PAMR=1` have distinct directories. No weights are placed in the global weights folder. Run sequentially; ensure benchmark datasets are configured as in previous experiments. This wrapper supports the standard `vitb_mlp_infonce` model config for segmentation. mIoU is in percent, per original evaluator. `summary` collects only actual results, no fabricated missing values.

## 4. Sampling + head activation analysis

```bash
SEEDS='123' bash experiments/dcs_sampling/run.sh analysis --sample-size 500
CUDA_VISIBLE_DEVICES=0 SEEDS='123' bash experiments/dcs_sampling/run.sh head --head-images 50
SEEDS='123 456 789' bash experiments/dcs_sampling/run.sh summary
```

Sampling analysis reproduces the exact deterministic epoch plans without training again. Reports all-image size ratios and cumulative candidate utilization (denominator all valid S<=3 candidates, even for Raw/S2), mean CISD (1 - mean pairwise cosine, same definition as previous caption_semantic_diversity experiment), token length, and source-caption coverage on a fixed sample of training images. Five unique *indices* per epoch, not necessarily five semantically distinct texts. CLIP context length is checked at preparation, so selected captions are never truncated.

Head analysis uses the same 50 fixed held-out image IDs and five raw captions per image for *all* weights. `compute_matches` and `load_projector` are imported from `experiments/Caption_Head_Visualization`. Each caption selects one argmax cosine head. Per-image unique heads (1–5), unique/12, normalized per-image entropy, mean top1 score/margin, global usage of 12 heads and entropy are computed, plus paired per-image delta vs raw. If self-attention maps were cached, top-10%-patch union is reported; otherwise blank. This is head selection under fixed DINO features, not a modification of DINO's attention maps. One seed yields 250 matches/weight, 1250 across five weights. Use `--val-captions` if you need true official COCO val rather than held-out COCO train IDs. The manifest prevents accidental changes to probe images. `head` and `summary` regenerate aggregate tables for the requested arms/seeds; pass all desired arms and seeds for the final tables. `analysis` saves independent CSVs per run.

## Output layout

```
outputs/dcs_sampling/subset5k/
  data/
    pool.json                 # source captions, candidate text, indices, token counts
    metadata.json             # fixed split and filtering counts
    cache.pth                 # text features, DINO heads/avg, val maps if available
    base.pth, dino.pth, images/  # only if extracting fresh DINO
  logs/
  runs/<arm>/seed_<seed>/
    config.json
    model.pth
    losses.csv
    sampling.csv
    seg/pamr_0/<benchmark>/metrics.json
    seg/pamr_1/<benchmark>/metrics.json
  head_analysis/
    manifest.json
    weight_summary.csv
    per_image.csv
    per_caption.csv
    head_usage.csv
    paired_delta.csv
    unique_heads.png
    head_usage.png
  summary/
    seg_per_seed.csv
    seg_mean_std.csv
```

## Validation and limitations

The source interface was reviewed against the user's current GitHub repository. CPU tests validate source parsing, filtering, balanced quotas, sampling reproducibility, worker refresh, train/val tensor shapes, CISD and entropy. Python syntax, Bash syntax and archive integrity checked. No real COCO GPU extraction, training, or segmentation was performed in the packaging environment; repository dependencies and dataset paths must be validated on your server. The original evaluator uses GPU/mmcv distributed setup. Use a small fresh smoke run before committing full training. No measured mIoU or head gains are claimed. DCS changes combinations, not new semantic content. Greater head count does not imply greater semantic localization.
