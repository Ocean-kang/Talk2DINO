# AFHS-Image for Talk2DINO

Image-level EMA Frequency-aware Head Selection for MSCOCO14 **Raw Captions only**.
This is a side-car experiment: it does not edit `train.py`, `src/model.py`,
`src/dataset.py`, or the OVSS framework.

## 1. Experiment definition

Each image is one sample containing exactly five raw captions, five CLIP ViT-B/16
caption features (`ann_feats`, 512-D), and twelve DINOv2 ViT-B/14-reg head
features (`disentangled_self_attn`, 12 x 768-D). Images are split before caption
flattening so no image's captions leak across train/validation.

| Arm | Selection | Image-local frequency | EMA | Similarity margin guard |
|---|---|---|---|---|
| E0 | independent max cosine | none | no | no |
| E1 | independent argmax after one-shot expected-use penalty | yes | no | no |
| E2 | independent argmax after iterative image-local EMA penalty | yes | yes | no |
| E3 | Hungarian repeated-slot assignment | yes | yes | yes |
| E4 | Hungarian repeated-slot assignment | yes | yes | no |

For each image, EMA starts at `1/12` for every head. At each iteration, all five
caption softmax distributions are computed together and averaged. Expected use
is `5 * EMA[h]`; only `relu(expected_use - 1)` is penalized. Thus a head expected
to be used zero or one time receives no frequency penalty. The EMA is discarded
at the end of the image and never shared across images.

E3 candidate guard: caption `i` may use head `h` only if
`sim[i,h] >= max_h(sim[i,h]) - delta`. E3/E4 create five slots per head. The
min-cost Hungarian objective is `-similarity + frequency_penalty + mu*log(r)`,
where `r` is that head's repeat-slot number. Multiple captions may therefore
select the same head; diversity is encouraged, never hard-constrained.

Content fingerprints are used to order head/caption candidates before tie
resolution. This avoids an explicit prior on head number or caption position.
Exact duplicate feature vectors are exchangeable.

## 2. What is reused

- DINO features: original `dino_extraction_v2.py`.
- CLIP text features: original `text_features_extraction.py`.
- Trainable projector: original `src.model.ProjectionLayer`.
- Bidirectional InfoNCE: original `src.loss.ContrastiveLoss`.
- Seed utility: original `src.train_util.set_seed`.
- Raw max-score head matcher: `experiments/Caption_Head_Visualization/core.py`.
- OVSS: original VOC20 / Context59 / COCO-Stuff / ADE20K evaluator and PAMR configs.

The AFHS selector has no parameters. Checkpoints are plain `ProjectionLayer`
state dictionaries and are strict-load compatible with the original OVSS model.
The trainer selects heads under `no_grad`, then reuses the original projector and
InfoNCE for the flattened selected visual-caption pairs. This preserves gradient
flow into `ProjectionLayer` while keeping the discrete assignment non-differentiable.

## 3. Output policy

All generated artifacts go under `outputs/afhs_image_level/` (or the selected
`OUT_DIR`): DINO features, CLIP features, grouped PTH files, manifests, checkpoints,
logs, head metrics/plots, and OVSS outputs. `experiments/afhs_image_level/` contains
only experiment code, configs, tests, and this README. No CoCu concept extraction
is part of AFHS-Image; if later added, its artifacts should also be written under
`outputs/`, not this experiment-code directory.

OVSS's original loader constructs `weights/{proj_name}.pth`. The evaluation
script passes the absolute checkpoint prefix as `model.proj_name`; because it is
absolute, `os.path.join("weights", absolute_path)` resolves directly to the
checkpoint in `outputs/`. No checkpoint is copied into the original `weights/`.

## 4. Placement

Unzip at the Talk2DINO repository root:

```bash
cd /path/to/Talk2DINO
unzip /path/to/afhs_image_level_experiment.zip -d .
```

The package adds only:

```text
experiments/afhs_image_level/
  configs/afhs.yaml
  tests/
  prepare.py
  data.py
  selection.py
  trainer.py
  analyze_heads.py
  collect_results.py
  run_preprocess.sh
  run_smoke.sh
  run_train.sh
  run_head_analysis.sh
  run_seg_eval.sh
  run_summary.sh
  README.md
```

Default input is `data/coco2014_subset_50k/5k_diversity.json`, with an image
folder under `data/coco2014_subset_50k/`. Only `raw_captions` is read. All other
caption fields in the JSON are ignored. Override `CAPTIONS` and `DATA_DIR` if your
paths differ. The input can be either the project's image-level JSON (unique `image_id` and
exactly five non-empty strings in `raw_captions`) or standard COCO captions JSON
(`annotations` rows with `image_id` and `caption`, exactly five rows per image).
In either case, only the original five captions are consumed; rich/CoCu fields are
never read.

Activate the existing environment:

```bash
conda activate talk2dino
```

## 5. First: Seed-123 small-scale closed loop

This is the required smoke run. It stages 64 images, extracts features, audits
five-caption grouping, runs CPU unit/integration checks, trains E0-E4 for two
epochs with seed 123, checks strict checkpoint loading and gradients, and
measures head activation on the small validation split. By default it also runs
VOC20 with PAMR off; set `SMOKE_EVAL=0` to skip the segmentation smoke test.

```bash
CUDA_VISIBLE_DEVICES=0 \
DATA_DIR=data/coco2014_subset_50k \
CAPTIONS=data/coco2014_subset_50k/5k_diversity.json \
SMOKE_EVAL=1 \
bash experiments/afhs_image_level/run_smoke.sh
```

For a smaller/larger smoke subset:

```bash
MAX_IMAGES=32 VAL_IMAGES=4 SMOKE_EVAL=0 \
bash experiments/afhs_image_level/run_smoke.sh
```

Smoke artifacts are isolated under `outputs/afhs_image_level/smoke/`.

## 6. Full preprocessing

For the 5K subset (4,500 train images / 500 validation images):

```bash
CUDA_VISIBLE_DEVICES=0 \
DATA_DIR=data/coco2014_subset_50k \
CAPTIONS=data/coco2014_subset_50k/5k_diversity.json \
EXPECTED_IMAGES=5000 VAL_IMAGES=500 \
bash experiments/afhs_image_level/run_preprocess.sh
```

The script:

1. validates `raw_captions` only;
2. stages image symlinks and writes `outputs/afhs_image_level/work/base.pth`;
3. reuses the original DINO extractor for 12 x 768 head features at 448 px;
4. makes an image-level train/validation split with seed 123;
5. creates `raw_train.pth` and `raw_val.pth` with exactly five captions per image;
6. reuses the original CLIP ViT-B/16 text feature extractor;
7. audits IDs, grouping, dimensions and feature presence.

Useful overrides: `FORCE_DINO=1`, `DINO_BATCH_SIZE=4`, `CLIP_BATCH_SIZE=128`,
`OUT_DIR=outputs/another_run`, and `WORK_DIR=...`.

## 7. Full training: five methods x three seeds

The original `configs/vitb_mlp_infonce.yaml` is used for the projector and base
training hyperparameters. The default is 100 epochs, Adam, learning rate 1e-4,
InfoNCE, and approximately 128 caption pairs per batch (25 image groups x 5
captions). All methods use the same split and seeds.

```bash
CUDA_VISIBLE_DEVICES=0 \
METHODS="E0 E1 E2 E3 E4" \
SEEDS="123 456 789" \
EPOCHS=100 \
bash experiments/afhs_image_level/run_train.sh
```

Checkpoints are written to:

```text
outputs/afhs_image_level/checkpoints/
  afhs_image_level_E0_seed123.pth
  ...
  afhs_image_level_E4_seed789.pth
```

A one-seed run is useful for debugging:

```bash
SEEDS="123" EPOCHS=100 bash experiments/afhs_image_level/run_train.sh
```

## 8. Head activation / utilization analysis

After training, compare all five seed-123 checkpoints on the same deterministic
50-image validation manifest. If the validation split contains fewer than 50
images (e.g. smoke), all available images are used.

```bash
CUDA_VISIBLE_DEVICES=0 \
HEAD_SEED=123 HEAD_IMAGES=50 HEAD_DEVICE=cuda \
bash experiments/afhs_image_level/run_head_analysis.sh
```

Outputs under `outputs/afhs_image_level/head_analysis/seed_123/`:

- `manifest_50.json`: fixed image IDs shared by all methods;
- `per_image_metrics.csv`: Unique Heads, Head Coverage, Normalized Entropy,
  Effective Heads, Duplicate Rate, Similarity Drop and raw Max-Score unique count;
- `per_caption_matches.csv`: selected/raw head and similarity per caption;
- `head_activation_counts.csv`: per-head activation counts for AFHS selection
  and original raw Max-Score matching;
- `summary.csv`, `head_activation_counts.png`, `unique_heads_per_image.png`.

`Unique Heads` is at most five for one image because there are five captions.
`Head Coverage = Unique Heads / 12`. Normalized entropy is the entropy of the
five selected head IDs divided by `log(12)`, and Effective Heads is `exp(entropy)`.
The raw Max-Score count is retained as a diagnostic baseline. This analysis
measures caption-to-pooled-head matching/selection, not a change to DINO's
underlying attention maps.

## 9. OVSS evaluation and PAMR

No-PAMR (default comparison):

```bash
CUDA_VISIBLE_DEVICES=0 PAMR=0 \
EVAL_METHODS="E0 E1 E2 E3 E4" EVAL_SEEDS="123 456 789" \
BENCHMARKS="voc20 context59 coco_stuff ade20k" \
bash experiments/afhs_image_level/run_seg_eval.sh
```

PAMR enabled:

```bash
CUDA_VISIBLE_DEVICES=0 PAMR=1 \
EVAL_METHODS="E0 E1 E2 E3 E4" EVAL_SEEDS="123 456 789" \
BENCHMARKS="voc20 context59 coco_stuff ade20k" \
bash experiments/afhs_image_level/run_seg_eval.sh
```

For a quick evaluation:

```bash
PAMR=0 EVAL_METHODS="E3 E4" EVAL_SEEDS="123" BENCHMARKS="voc20" \
bash experiments/afhs_image_level/run_seg_eval.sh
```

All evaluator output and logs remain under `outputs/afhs_image_level/`.

## 10. Result collection

```bash
bash experiments/afhs_image_level/run_summary.sh
```

This creates `outputs/afhs_image_level/summary/training_summary.csv`,
`segmentation_summary.csv`, and (when head analysis has run)
`head_summary_seed123.csv`.

## 11. Tests and validation status

Run repository-side tests:

```bash
python -m unittest discover -s experiments/afhs_image_level/tests -v
python -m compileall -q experiments/afhs_image_level
for f in experiments/afhs_image_level/*.sh; do bash -n "$f"; done
```

The package includes CPU tests for repeated-slot behavior, margin-guard validity,
caption/head permutation equivariance, image-local state isolation, metric bounds,
ProjectionLayer state-dict compatibility, and projector gradient propagation.
A successful syntax/unit test is not a GPU validation. The actual DINO/CLIP
feature extraction, 100-epoch training, and mmseg OVSS evaluation must be run in
your Talk2DINO GPU environment; this ZIP cannot claim those server-side runs have
already succeeded.
