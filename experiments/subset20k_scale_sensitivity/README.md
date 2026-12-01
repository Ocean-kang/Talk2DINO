# Talk2DINO Subset20K Scale Sensitivity (RAW vs Rich-Diversity)

This package adds an isolated experiment under `experiments/`. It does **not** edit `train.py`, `src/`, the original Talk2DINO configs, or the original segmentation implementation. It reuses the repository's DINO extraction, CLIP text extraction, original InfoNCE training loop, and OVSS evaluation entry point.

## 1. Experiment design

- Dataset: `data/coco2014_subset_200k/subset_20k_diversity.json`
- Images: `data/coco2014_subset_200k/train2014/`
- Scales: 10K, 12K, 14K, 16K, 18K, 20K
- Arms: `raw` = `raw_captions`; `rich` = `rich_diversity_captions`
- Seeds: 123, 456, 789
- Training: original `configs/vitb_mlp_infonce.yaml` (100 epochs, batch 128, LR 1e-4, InfoNCE)
- Vision: DINOv2 ViT-B/14-reg, 448px, `disentangled_self_attn` and `avg_self_attn_out`
- Text: CLIP ViT-B/16, `ann_feats`
- Evaluation: VOC20, Context59, COCO-Stuff, ADE20K
- Evaluation post-processing: explicit `PAMR=0` (off), `PAMR=1` (on), or `PAMR=both`

The image subsets are **nested**: one fixed `SAMPLE_SEED` shuffles the 20K image IDs, and each scale takes a prefix of that order. RAW and Rich use exactly the same image IDs at every scale.

### RAW caption anomaly policy

The supplied JSON was checked: 20,000 unique image records; Rich-Diversity has exactly five captions per image; RAW has 19,947 records with five captions, 52 with six, and one with seven. This package preserves the first five RAW captions in their original order and writes the anomalous image IDs/counts to `source/source_manifest.json` and `source/caption_quality.json`. It does not silently sample captions.

## 2. Place the package

Unzip the archive into the Talk2DINO repository root so the final path is:

```text
Talk2DINO/experiments/subset20k_scale_sensitivity/
```

For example:

```bash
cd /mnt/sda/master/code/oymk/Talking2dino/Talk2DINO
unzip /path/to/subset20k_scale_sensitivity.zip -d experiments/
```

Check that these paths exist:

```text
data/coco2014_subset_200k/train2014/
data/coco2014_subset_200k/subset_20k_diversity.json
experiments/subset20k_scale_sensitivity/
```

## 3. Configure paths and execution

The package ships with `configs/experiment.env.example`. Copy it if you want a persistent local configuration:

```bash
cp experiments/subset20k_scale_sensitivity/configs/experiment.env.example \
   experiments/subset20k_scale_sensitivity/configs/experiment.env
```

Edit `experiment.env` only if your paths or defaults differ. All paths are relative to the Talk2DINO repository root. The scripts automatically load `experiment.env` if present, otherwise they use `experiment.env.example`.

Validation features are reused, not recomputed. The script auto-detects, in order:

1. `outputs/full_mscoco14_ecsd/work/raw_val.pth`
2. `outputs/coco2014_b14/val.pth`

If your validation feature file is elsewhere, set `VAL_FEATURES=/absolute/path/to/val.pth` in `experiment.env`.

## 4. Check the environment

Activate the same Talk2DINO conda environment used by your previous scale experiments, then:

```bash
bash experiments/subset20k_scale_sensitivity/scripts/00_check_environment.sh
bash experiments/subset20k_scale_sensitivity/tests/smoke_test.sh
```

The smoke test checks Python syntax, shell syntax, and the data-preparation invariants. It does not launch GPU extraction or training.

## 5. Preprocess the 20K source once

Run the complete preprocessing pipeline:

```bash
CUDA_VISIBLE_DEVICES=2 bash experiments/subset20k_scale_sensitivity/scripts/run_preprocess.sh
```

The stages are:

1. `01_build_source.sh`: validate the JSON/image files, write the source image `.pth`, and create nested manifests.
2. `02_extract_dino.sh`: extract DINO features once for the full 20K image pool.
3. `03_build_features.sh`: build full 20K RAW/Rich annotation sets and extract CLIP text features once per arm.
4. `04_build_nested_subsets.sh`: materialize each scale's RAW/Rich training `.pth` files.

Outputs are placed under:

```text
outputs/subset20k_scale_sensitivity/
  source/
  manifests/
  work/10k/ ... work/20k/
```

To rerun a stage and overwrite its existing outputs, use `SKIP_EXISTING=0` for the corresponding shell command. `SKIP_EXISTING=1` is the default.

## 6. Training

### Pilot first

The pilot trains the 10K and 20K endpoints with one seed:

```bash
CUDA_VISIBLE_DEVICES=2 \
SEEDS="123" SCALES="10k 20k" ARMS="raw rich" \
bash experiments/subset20k_scale_sensitivity/scripts/05_train.sh
```

### Full 36-run experiment

```bash
CUDA_VISIBLE_DEVICES=2 \
SEEDS="123 456 789" \
SCALES="10k 12k 14k 16k 18k 20k" \
ARMS="raw rich" \
SKIP_EXISTING=1 \
bash experiments/subset20k_scale_sensitivity/scripts/05_train.sh
```

Checkpoints are saved as:

```text
outputs/subset20k_scale_sensitivity/checkpoints/<scale>/<arm>/seed<seed>.pth
```

Training logs are saved under `outputs/subset20k_scale_sensitivity/logs/`. The seed wrapper calls the original `train.train_and_eval` and `src.train_util.do_train`; it only redirects the imported seed setter at runtime because the upstream `train.py` hard-codes seed 123. No original source file is changed.

## 7. Segmentation evaluation and PAMR control

The evaluation script accepts:

- `PAMR=0`: disable PAMR, use the repository's `eval_*.yml` configs.
- `PAMR=1`: enable PAMR, use the repository's `eval_*_pamr.yml` configs.
- `PAMR=both`: run both settings.

PAMR affects **evaluation only**, not training. The script also explicitly overrides `evaluate.pamr` in the config and records results under separate model tags, so PAMR-on and PAMR-off results cannot overwrite one another.

### Main experiment: No-PAMR

```bash
CUDA_VISIBLE_DEVICES=2 \
PAMR=0 MASTER_PORT=29617 NPROC_PER_NODE=1 \
BENCHMARKS="voc20 context59 coco_stuff ade20k" \
bash experiments/subset20k_scale_sensitivity/scripts/06_seg_eval.sh
```

### Optional comparison: PAMR enabled

```bash
CUDA_VISIBLE_DEVICES=2 \
PAMR=1 MASTER_PORT=29617 NPROC_PER_NODE=1 \
BENCHMARKS="voc20 context59 coco_stuff ade20k" \
bash experiments/subset20k_scale_sensitivity/scripts/06_seg_eval.sh
```

Or run both settings:

```bash
CUDA_VISIBLE_DEVICES=2 PAMR=both bash experiments/subset20k_scale_sensitivity/scripts/06_seg_eval.sh
```

The script uses the existing Talk2DINO configs:

| Benchmark | PAMR off | PAMR on |
|---|---|---|
| VOC20 | `voc/eval_voc.yml` | `voc/eval_voc_pamr.yml` |
| Context59 | `context/eval_context.yml` | `context/eval_context_pamr.yml` |
| COCO-Stuff | `stuff/eval_stuff.yml` | `stuff/eval_stuff_pamr.yml` |
| ADE20K | `ade/eval_ade.yml` | `ade/eval_ade_pamr.yml` |

The script creates a temporary `weights/<tag>_pamr{0,1}.pth` symlink to the experiment checkpoint because the upstream `DINOText` evaluator loads `weights/{model.proj_name}.pth`. It does not copy or modify checkpoint contents.

Evaluation outputs are stored under:

```text
outputs/subset20k_scale_sensitivity/segmentation/pamr0/...
outputs/subset20k_scale_sensitivity/segmentation/pamr1/...
```

The upstream evaluator also writes `segmentation_results/subset20k_..._pamr{0,1}.json`; the PAMR suffix keeps the two settings separate.

## 8. Aggregate results and plot trends

After evaluation:

```bash
bash experiments/subset20k_scale_sensitivity/scripts/07_collect_results.sh
```

It writes per-seed metrics, mean/std summaries, paired Rich-minus-RAW deltas, and black/white PNG plots under:

```text
outputs/subset20k_scale_sensitivity/summary/
  metrics_per_seed.csv
  metrics_mean_std.csv
  delta_per_seed.csv
  delta_mean_std.csv
  plots/pamr0/<benchmark>_scale_trend.png
  plots/pamr0/<benchmark>_rich_minus_raw.png
  plots/pamr1/...
```

The delta is paired by scale, seed, benchmark, and PAMR setting:

`delta = Rich-Diversity mIoU - RAW mIoU`.

## 9. Resume and rerun controls

- `SKIP_EXISTING=1` skips completed feature files, checkpoints, or benchmark result keys where supported.
- `SKIP_EXISTING=0` forces feature/training/evaluation reruns.
- `SCALES`, `ARMS`, `SEEDS`, `BENCHMARKS` can be narrowed for a pilot.
- `CUDA_VISIBLE_DEVICES` selects the GPU.
- `MASTER_PORT` and `NPROC_PER_NODE` control distributed evaluation launch.
- `PAMR` controls evaluation post-processing only.

## 10. Important implementation notes

- A scale is sampled by **image ID**, never by caption row. Each selected image contributes exactly five captions to each arm.
- RAW and Rich use the same nested image-ID manifests.
- DINO visual features are extracted once and shared between RAW and Rich.
- CLIP text features are extracted once for the full 20K RAW set and once for the full 20K Rich set, then filtered into scale-specific files.
- Validation data are shared across all runs.
- The package does not include images, features, checkpoints, or model weights.
