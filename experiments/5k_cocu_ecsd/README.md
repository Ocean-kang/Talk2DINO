# CoCu-ECSD subset5k (v1)

## Goal / experimental controls

Expand evidence beyond the five raw captions through fresh image-level CoCu retrieval, then select complementary captions through ECSD v3. No LLM, RCM loss, bootstrap projector or precomputed CoCu/ECSD results. Only new experiment files are added. Uses the repository's existing frozen CLIP ViT-B/16 and DINOv2 ViT-B/14-reg (448).

| Arm | Train captions/image | Purpose |
|---|---:|---|
| raw | 5 | raw baseline |
| rich_diversity | 5 | existing rich captions, comparison only |
| ecsd | 5 | ECSD v3 candidates + this experiment's B4 selector, raw-only |
| cocu_ranked | 5 | same anchor + up to 2 ranked novel concepts + raw fill |
| cocu_ecsd | 5 | unified candidate pool + B4 |
| cocu_aug (optional) | 5–8 | raw + up to 3 novel concepts, unequal annotation budget |
| cocu_b1/b2/b3 (optional) | 5 | coverage / diversity / coverage+diversity |

All arms share exactly the same image split and raw validation captions. Split seed 123; training seeds 123,456,789. Original config is 100 epochs, batch 128, lr 1e-4, Adam, InfoNCE. `ecsd` is a matched-control version of ECSD v3, NOT a byte-identical reproduction of old ECSD-naive or v3 B4 (uses new shared redundancy penalty and fallback policy). `cocu_aug` changes optimizer updates per epoch and must be reported separately, not as an equal-budget control.

## What is freshly generated

1. Prepare train/val IDs, stage original images with the existing `5k_ecsd/prepare.py` functions, generate train-only COCO JSON. Restrict the existing gallery vocabulary to concepts actually appearing in train raw captions. Existing gallery is only a lexical resource, not a previous extracted feature/result.
2. Run `cocu_imagelevel_compare/build_curated_concepts.py --backend clip --overwrite --exclude-self`: recompute image embeddings, concept text embeddings, nearest neighbors, CoCu scores. Gallery and search bank contain training images only. No validation or rich caption evidence is used. CoCu ranks proposals, not ground-truth entities. Existing scoring can be unstable for near-zero denominators; only finite scores are accepted; no claim of image verification is made. Up to 3 novel concepts after conservative lexical filtering (a candidate whose normalized content tokens are all in raw is rejected); up to 2 selected in five-caption arms. Prompt matches original `a photo of a {concept}` exactly, including possible grammatical awkwardness for plurals.
3. Reuse v3 `build_candidates` (Original/Clause/NP), quality flags, role classifier, fact weights, canonical dedup, and anchor. Add CoCu candidates with separate provenance, no fake raw spans. Regenerate normalized CLIP embeddings for all candidate/comparison texts. Greedy B4 = .4*(.6*delta_raw + .4*delta_cocu) + .4*mean_CLIP_distance + .2*new_roles/5 - .1*max_weighted_Jaccard; delta_raw uses only raw token universe, delta_cocu uses inverse-rank weights over eligible concept identities. With no CoCu candidates coverage is entirely raw. B1/B2/B3 use original v3 weights and no redundancy term. Raw-only B4 uses the same scoring. Retain valid distinct candidates, otherwise fallback to distinct raw then explicit duplicates. `cocu_ranked` uses same anchor and cap, then raw fill. Roles and novelty are lexical proxies, not verified visual facts.
4. By default re-extract DINO features once. Explicit `DINO_SOURCE=...` can reuse only caption-independent features from the identical subset, backbone, resolution; IDs are checked, backbone settings must be verified by the user. Rebuild arm PTHs from fresh selected captions. Run original `text_features_extraction.py` for actual unnormalized `ann_feats` for every arm and common raw val. Normalized candidate embeddings are never used as training features.
5. Reuse `full_mscoco14_ecsd/train_seeded.py` and the original segmentation main. No edits to original files. Separate per-seed checkpoint names and per-PAMR result snapshots. No concurrent evaluations of the same weight (upstream shared result file).

## Install

Unzip into the existing Talk2DINO root (`unzip -n 5k_cocu_ecsd.zip -d /path/to/Talk2DINO`). Requires existing Talk2DINO environment, OpenAI CLIP and upstream ECSD v3, CoCu imagelevel compare, full ECSD experiment code. Existing segmentation datasets/config paths must be valid. Default source `data/coco2014_subset_50k/5k_rich_diversity.json` with list records and 5 raw + 5 rich_diversity captions, images in `train2014/` or other existing 5k_ecsd resolver layouts. If using `5k_diversity.json`, specify `SOURCE_CAPTIONS` explicitly. CLIP default cache `~/.cache/clip/ViT-B-16.pt` is required; existing DINO weights must also be accessible to upstream extractor. Do not run scripts in two terminals with identical RUN_TAG.

## Recommended execution (from repository root)

```bash
conda activate /home/master/software/oymk/talk2dino
export CUDA_VISIBLE_DEVICES=1
EXP=experiments/5k_cocu_ecsd
python "$EXP/test_pipeline.py"

# Optional 30-image smoke test, separate output/checkpoint tag
RUN_TAG=smoke LIMIT=30 VAL_IMAGES=5 bash "$EXP/scripts/run_preprocess.sh"

# Fresh full subset5k generation, selection, extraction and audit
RUN_TAG=v1 bash "$EXP/scripts/run_preprocess.sh"

# First seed
RUN_TAG=v1 SEEDS=123 bash "$EXP/scripts/run_train.sh"
RUN_TAG=v1 SEEDS=123 PAMR=0 MASTER_PORT=29617 bash "$EXP/scripts/run_seg_eval.sh"

# Additional seeds (skip previously completed runs)
RUN_TAG=v1 SEEDS="123 456 789" SKIP_EXISTING=1 bash "$EXP/scripts/run_train.sh"
RUN_TAG=v1 SEEDS="123 456 789" PAMR=0 SKIP_EXISTING=1 MASTER_PORT=29617 bash "$EXP/scripts/run_seg_eval.sh"
RUN_TAG=v1 SEEDS="123 456 789" PAMR=1 SKIP_EXISTING=1 MASTER_PORT=29617 bash "$EXP/scripts/run_seg_eval.sh"

# Optional ablation arms: selection already regenerated in the main preprocess.
export ARMS="cocu_b1 cocu_b2 cocu_b3 cocu_aug"
RUN_TAG=v1 STAGE=features bash "$EXP/scripts/run_preprocess.sh"
RUN_TAG=v1 SEEDS=123 bash "$EXP/scripts/run_train.sh"
RUN_TAG=v1 SEEDS=123 PAMR=0 bash "$EXP/scripts/run_seg_eval.sh"
unset ARMS
```

`STAGE=init|cocu|select|features` can be run individually in order if preprocessing failed. For `LIMIT` / `VAL_IMAGES` custom runs use those variables at `init`; keep `TOP_K`, `MAX_CONCEPTS`, `MAX_SELECTED` consistent across stages. Completed preprocessing is protected; a new `RUN_TAG` is required to regenerate. `STAGE=features` on a completed run only adds new arms, not overwriting validated data. `SKIP_EXISTING=1` skips completed weights/eval results. A failed training run that left a checkpoint without `.done` requires manual inspection/removal of that incomplete new experiment checkpoint or a new tag. `run_all.sh` runs preprocess/train/eval consecutively for a new tag.

Options: `DATA_DIR`, `SOURCE_CAPTIONS`, `GALLERY`, `CLIP_CACHE` (original scripts still require default cache), `DINO_BATCH_SIZE`, `CLIP_BATCH_SIZE`, `COCU_IMAGE_BATCH`, `TOP_K` (8), `MAX_CONCEPTS` (3), `MAX_SELECTED` (2), `ARMS`, `SEEDS`, `PAMR`, `MASTER_PORT`, `NPROC_PER_NODE`, `BENCHMARKS`. Default `DEVICE=cuda` for CoCu and candidate CLIP. The original training/eval needs CUDA. Set `CUDA_VISIBLE_DEVICES` before commands; GPU numbers are examples, choose a healthy card. For fair reproduction use the original config. `RUN_TAG` identifies weights globally; do not reuse it with another OUT_DIR.

## Outputs

`outputs/5k_cocu_ecsd/v1/`

- `work/split.json`, `train_coco.json`, `train_gallery.json`, `cocu_matches.json`, `cocu_cache/`: evidence and freshly generated CoCu features/retrieval.
- `work/candidate_pool.jsonl`, `candidate_embeddings.pt`, `selection_trace.jsonl`, `selected_captions.json`: fresh ECSD artifacts, per-selection provenance and scores.
- `work/metrics_per_image.csv`, `caption_metrics.json`, `manual_audit_100.json`: CISD, weighted raw coverage, explicit CoCu selection coverage (undefined if no eligible concept), lexical CoCu coverage, role coverage, slot share/reach, fallback and duplicates. Metrics computed on train images only; raw and rich explicit CoCu slots are zero by design; lexical coverage is their meaningful novelty comparison. `manual_audit_100.json` is an unlabelled sample for visual audit, not an accuracy result.
- `work/*_train.pth`, `raw_val.pth`, `audit_report.json`: original Talk2DINO format with checksums, common val.
- `logs/`, `config_snapshot/`, `segmentation/pamr0/seed_123/<arm>/<benchmark>/result.json`, `segmentation/pamr1/...`.
- `seg_per_seed.csv`, `seg_summary.csv` (sample SD, paired delta vs raw with paired_n), `caption_summary.csv`.
- `weights/vitb_mlp_infonce_cocu_ecsd5k_v1_s123_cocu_ecsd.pth` etc.

## Evaluation / limitations

Compare cocu_ecsd vs ecsd (new concept supply under matched selection), vs cocu_ranked (selection vs rank), and vs raw / rich_diversity. Verify each arm/seed before comparing means. Manually check retrieved concept correctness on 100 images and report incorrect concepts separately. The code uses the existing image-level CoCu CLIP backend, NOT local attention-head matching or region crop verification; this is a lightweight first controlled experiment. No numerical gains are claimed. Syntax and synthetic selection tests can be run without GPUs; full integration requires the user's repository, model weights and datasets. GPU train/eval have not been executed in the packaging environment.
