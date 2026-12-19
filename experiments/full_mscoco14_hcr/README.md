# Full MSCOCO14 HCR-Talk2DINO

Head-guided Caption Retrieval / fixed Head-Caption supervision with a freshly initialized student.

## Installation and prerequisites

Extract the ZIP at the repository root. This package only adds `experiments/full_mscoco14_hcr/`.
No tracked source file is changed. Use your existing Talk2DINO conda environment (PyTorch, CLIP,
PyYAML, DINOv2, and the original mmcv/mmseg environment for segmentation). No new dependency is
required for the default exact Torch retrieval. Optional FAISS GPU must be separately installed
if `SEARCH=faiss` is selected. All experiment artifacts (including weights) live in
`outputs/full_mscoco14_hcr/`; the pretrained-model download caches remain wherever original DINO/CLIP
place them. No GitHub write or repository commit is needed.

```bash
cd /mnt/sda/master/code/oymk/Talking2dino/Talk2DINO
unzip /path/to/full_mscoco14_hcr.zip -d .
conda activate /home/master/software/oymk/talk2dino
export CUDA_VISIBLE_DEVICES=0
export DEVICE=cuda:0
bash experiments/full_mscoco14_hcr/run.sh prepare
bash experiments/full_mscoco14_hcr/run.sh baseline
bash experiments/full_mscoco14_hcr/run.sh mine
bash experiments/full_mscoco14_hcr/run.sh student
bash experiments/full_mscoco14_hcr/run.sh eval
```

`COCO_ROOT=coco` by default, with `annotations/captions_train2014.json`,
`annotations/captions_val2014.json`, `train2014/`, `val2014/`. Set `COCO_ROOT`, `TRAIN_ANN`,
`VAL_ANN` explicitly if different. Images are only required for DINO re-extraction; the official
annotation JSONs are always required. `prepare` automatically prefers previous Raw ECSD features
(`outputs/full_mscoco14_ecsd/work/raw_{train,val}.pth`), then `outputs/coco2014_b14/{train,val}.pth`.
Override with `TRAIN_SOURCE=/path/train.pth VAL_SOURCE=/path/val.pth`. These sources must be
DINOv2 ViT-B/14-reg at 448 and CLIP ViT-B/16 if they contain text features. Code validates IDs and
shape, but cannot prove model identity from a feature tensor. Existing cached CLIP embeddings
are reused by exact image ID + caption text, not by synthesized annotation ID. All missing
caption embeddings are encoded via the original `text_features_extraction.py`.
Unlike the five-caption normalization in full ECSD, this experiment retains **all** official
captions, even when an image has >5. Both arms share exactly the same raw dataset. The default
requires 82,783 train and 40,504 val images. Gallery is train only; val uses original avg attention
feature for loss. To force DINO re-extraction, use `REEXTRACT_TRAIN_DINO=1` and/or
`REEXTRACT_VAL_DINO=1` with `OVERWRITE=1` (prefer a fresh OUT_DIR if previous training exists).

## Core experiment

- Baseline: original raw max-score matching, `configs/vitb_mlp_infonce.yaml`, Adam, constant LR,
  no warmup. A single 150-epoch run snapshots exact epoch 100 and final epoch 150. Both use same
  optimizer trajectory, no second run or best-val selection.
- Mine: freeze teacher, normalize projected train caption embeddings; calculate original caption
  argmax head per image, then find complement of unique head indices. For each uncovered head,
  perform exact full-gallery cosine top-2, keep top-1 as pseudo positive; top-2 is only for margin.
  Same-image retrieval and repeated captions are allowed. No confidence threshold in HCR-V1.
- Student: concatenate original and retrieved fixed (image row, head index, caption row) triples.
  Randomly initialize same projector with same seed/config; no loading teacher weights or optimizer.
  Reuse original `src.train_util.do_train`, `src.loss.ContrastiveLoss`, `src.model.ProjectionLayer`
  and original training/validation loops. The only change to training inputs is 2-D visual vectors
  instead of 3-D multi-head batches. The original repository loss scales by batch size squared;
  this is retained, not replaced with textbook InfoNCE. The 50 epochs iterate over expanded pairs.
- Evaluate: original OVSS code, original model/base YAML, original PAMR switch. A tiny in-process
  adapter redirects the exact hardcoded projector file and JSON output path to outputs; no symlink
  in `weights/`, no root `segmentation_results/` writes. One GPU per evaluation process.

## Running all / multiple seeds

```bash
CUDA_VISIBLE_DEVICES=0 SEEDS="123 456 789" \
  bash experiments/full_mscoco14_hcr/run.sh all

CUDA_VISIBLE_DEVICES=0 SEEDS="123 456 789" PAMR=1 \
  bash experiments/full_mscoco14_hcr/run.sh eval
```

`SKIP_EXISTING=1` skips completed checkpoints/mining/evals; `OVERWRITE=1` replaces outputs.
If inputs/configs are changed, use a separate `OUT_DIR=outputs/full_mscoco14_hcr_new` rather than
mixing stale artifacts. Provenance checks reject mining if the baseline cache changed, and training
if the pairs' teacher/cache changed. Skipping evaluation does not revalidate old result provenance.
Default `QUERY_BATCH=256 GALLERY_BATCH=32768` limits score-block memory; increase query batch if
GPU resources allow. Exact search is computationally expensive (hundreds of thousands of queries
against hundreds of thousands of captions) and FP32 gallery storage alone is ~1.3 GB. If GPU FAISS
is available, `SEARCH=faiss QUERY_BATCH=1024` uses exact IndexFlatIP, not approximate ANN. The
PyTorch implementation uses chunked matrix multiplication and exact top-2 merging. No global
query-by-gallery matrix is retained. CPU mining is supported but impractical for the full corpus.
Top-1 selection among exact numerical ties may differ across backends; fixed seeds do not promise
bitwise reproducibility across GPUs/library versions.

## Additional controls (optional)

```bash
CUDA_VISIBLE_DEVICES=0 SEEDS="123 456 789" \
  bash experiments/full_mscoco14_hcr/run.sh controls
CUDA_VISIBLE_DEVICES=0 SEEDS="123 456 789" \
  EVAL_ARMS="teacher baseline hcr raw_restart raw_step_matched random" \
  bash experiments/full_mscoco14_hcr/run.sh eval
```

`CONTROL_ARMS` can be `raw_restart raw_step_matched random continue dynamic` (default first three).
- raw_restart: teacher-selected raw fixed pairs only, fresh 50E.
- raw_step_matched: repeat shuffled raw fixed pairs to exactly the HCR dataset length, fresh 50E.
  Matches student optimizer steps and batch sizes, not total end-to-end compute.
- random: same uncovered heads, random train captions, same dataset length and fresh 50E.
- continue: fixed HCR pairs, initialize from teacher but reset optimizer; this is weight warm-start,
  not exact resumption of teacher Adam state.
- dynamic: same captions as HCR, but use all heads and original dynamic max-score selection.

HCR's expanded epoch makes 100+50 not compute-equivalent to baseline 150; compare
`training_budget.csv` and `mining_summary.json` alongside mIoU. Pseudo labels are not verified
semantic ground truth, and assignment coverage=1 does not imply correct or independent head semantics.
Repeated captions can produce false negatives under original InfoNCE. Reverse consistency and
caption reuse are reported but deliberately not used as filters in the first implementation.

## Head coverage on independent validation images

```bash
CUDA_VISIBLE_DEVICES=0 SEEDS=123 \
  bash experiments/full_mscoco14_hcr/run.sh analyze
```

Requires `disentangled_self_attn` in the val feature cache. When the existing val source lacks it,
prepare a new output run from a val source with both avg and disentangled features, or explicitly
re-extract val DINO. The standard segmentation evaluation and validation loss need only avg val
features and do not depend on this optional diagnostic. Head indices in manifests are zero-based.

## CPU unit test / actual small GPU smoke test

```bash
PYTHONDONTWRITEBYTECODE=1 python experiments/full_mscoco14_hcr/test_core.py
```

For a real smoke test, supply two disjoint small official-format JSONs retaining the original
`file_name`, `id`, `caption`, `image_id` fields. Use different output root and shorter epochs:

```bash
export OUT_DIR=outputs/full_mscoco14_hcr_smoke
export TRAIN_ANN=/path/captions_train_smoke.json VAL_ANN=/path/captions_val_smoke.json
export ALLOW_SUBSET=1 TEACHER_EPOCHS=1 BASELINE_EPOCHS=2 STUDENT_EPOCHS=1
export BATCH_SIZE=32 WORKERS=0
for stage in prepare baseline mine student; do bash experiments/full_mscoco14_hcr/run.sh "$stage"; done
BENCHMARKS=voc20 bash experiments/full_mscoco14_hcr/run.sh eval
```

Unset the smoke-test variables before full training. `ALLOW_SUBSET=1` intentionally bypasses
only the full image count requirement; it is not the full experiment. Exact GPU training and
mmseg evaluation have not been run in the authoring environment. Unit tests check exact top-2,
raw duplicate head selections, missing-head complement and indexed data adapter. Python syntax,
Bash syntax and ZIP integrity were checked.

## Output structure

```text
outputs/full_mscoco14_hcr/
  work/{train,val}.pth
  work/{train,val}_source.json
  work/audit.json
  logs/*.log
  seed123/
    weights/{teacher,baseline,hcr,...}.pth
    baseline_training.json
    hcr_training.json
    gallery.pth
    pairs.pth
    mining_summary.json
    retrieval_audit.csv
    *_head_eval.json
    segmentation/<arm>/pamr0/<benchmark>/result.json
    segmentation/<arm>/pamr1/<benchmark>/result.json
  per_seed_results.csv
  segmentation_mean_std.csv
  training_budget.csv
```

`pairs.pth` stores complete raw/pseudo integer-index arrays and row-to-ID tables, teacher hash,
similarities, margins and reverse consistency. `retrieval_audit.csv` contains up to 500 random
pseudo pairs including human-readable captions. `gallery.pth` stores projected caption embeddings;
Student always reads the original 512-D text embeddings, never projected teacher embeddings.

## Repo interfaces inspected

Ocean-kang/Talk2DINO: `train.py`, `src/model.py`, `src/dataset.py`, `src/loss.py`,
`src/train_util.py`, `configs/vitb_mlp_infonce.yaml`, `dino_extraction_v2.py`,
`text_features_extraction.py`, `experiments/full_mscoco14_ecsd/{prepare.py,run_train.sh,run_preprocess.sh,run_seg_eval.sh}`,
and original OVSS `main.py` + `models/dinotext/dinotext.py`. This package targets those interfaces;
if your server checkout differs, verify with the smoke test before full training.
