#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
P="$ROOT/experiments/5k_hisd"
OLD="$ROOT/experiments/subset5k_caption_diversity"
RUN_NAME="${RUN_NAME:-5k_hisd}"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo 'Invalid RUN_NAME'; exit 1; }
OUT="$ROOT/outputs/$RUN_NAME"
F="$OUT/features"
RT="$OUT/runtime"
ARMS="${ARMS:-all12 random5 fixed5 min_hisd5 max_hisd5}"
SEEDS="${SEEDS:-123 456 789}"
PAMR="${PAMR:-0}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MASTER_PORT="${MASTER_PORT:-29647}"
CONFIG="$ROOT/configs/vitb_mlp_infonce.yaml"
ACTION="${1:-help}"
if [[ "$ACTION" == help || "$ACTION" == --help ]]; then
  echo 'Usage: bash experiments/5k_hisd/run.sh {check|prepare|train|eval|analysis|summary|all}'
  echo 'See README.md for RAW_WORK, CAPTIONS, DATA_DIR, DINO_FEATURES, ARMS, SEEDS, PAMR, RUN_NAME.'
  exit 0
fi
[[ "$PAMR" == 0 || "$PAMR" == 1 ]] || { echo 'PAMR must be 0 or 1'; exit 1; }
[[ "$SKIP_EXISTING" == 0 || "$SKIP_EXISTING" == 1 ]] || { echo 'SKIP_EXISTING must be 0 or 1'; exit 1; }
for arm in $ARMS; do case "$arm" in all12|random5|fixed5|min_hisd5|max_hisd5) ;; *) echo "Unknown arm $arm"; exit 1;; esac; done
for seed in $SEEDS; do [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed $seed"; exit 1; }; done
[[ -n "$ARMS" && -n "$SEEDS" ]] || { echo 'Empty ARMS or SEEDS'; exit 1; }
check() {
  for f in "$CONFIG" "$ROOT/train.py" "$ROOT/src/model.py" "$ROOT/src/dataset.py" "$ROOT/src/open_vocabulary_segmentation/main.py" "$OLD/prepare.py" "$OLD/train_seeded.py" "$OLD/collect_results.py" "$OLD/cross_head_eval.py" "$ROOT/experiments/Caption_Head_Visualization/core.py" "$ROOT/experiments/Caption_Head_Visualization/run.py"; do
    [[ -f "$f" ]] || { echo "Missing upstream file: $f"; exit 1; }
  done
  python -c 'import torch; print("torch", torch.__version__, "CUDA available:", torch.cuda.is_available())'
  echo "Output: $OUT"
}
setup() {
  mkdir -p "$F" "$OUT/logs" "$OUT/weights" "$OUT/config_snapshot" "$RT"
  # All generated files (including upstream hard-coded weights/segmentation_results) stay under outputs.
  # Symlink inputs only; never symlink the global weights or segmentation_results directories.
  for name in src configs data train.py; do
    if [[ -L "$RT/$name" ]]; then
      [[ "$(readlink "$RT/$name")" == "$ROOT/$name" ]] || { echo "Wrong runtime link $name"; exit 1; }
    elif [[ -e "$RT/$name" ]]; then echo "Unexpected runtime entry $name"; exit 1
    else ln -s "$ROOT/$name" "$RT/$name"; fi
  done
  if [[ -L "$RT/weights" ]]; then
    [[ "$(readlink "$RT/weights")" == '../weights' ]] || { echo 'Wrong runtime weights link'; exit 1; }
  elif [[ -e "$RT/weights" ]]; then echo 'Unexpected runtime weights directory'; exit 1
  else ln -s ../weights "$RT/weights"; fi
  if [[ -e "$OUT/config_snapshot/vitb_mlp_infonce.yaml" ]]; then
    cmp -s "$CONFIG" "$OUT/config_snapshot/vitb_mlp_infonce.yaml" || { echo 'Training config changed; use new RUN_NAME'; exit 1; }
  else cp "$CONFIG" "$OUT/config_snapshot/vitb_mlp_infonce.yaml"; fi
}
prepare() {
  if [[ -f "$F/selection.json" ]]; then echo "Already prepared: $F (new RUN_NAME for new inputs)"; return; fi
  local raw_work="${RAW_WORK:-}"
  local data_dir="${DATA_DIR:-data/coco2014_subset_50k}"
  local captions="${CAPTIONS:-}"
  local expected="${EXPECTED_IMAGES:-5000}"
  local val_images="${VAL_IMAGES:-500}"
  if [[ -z "$raw_work" && -z "$captions" && -z "${DINO_FEATURES:-}" ]]; then
    for candidate in outputs/5k_rich_diversity/work outputs/subset5k_caption_diversity/work; do
      if [[ -f "$candidate/raw_train.pth" && -f "$candidate/raw_val.pth" ]]; then raw_work="$candidate"; break; fi
    done
  fi
  if [[ -z "$raw_work" ]]; then
    captions="${captions:-$data_dir/5k_rich_diversity.json}"
    [[ -f "$captions" ]] || { echo "Missing $captions; set RAW_WORK or CAPTIONS"; exit 1; }
    raw_work="$OUT/raw_work"
    mkdir -p "$raw_work"
    local -a common=(--captions "$captions" --work "$raw_work" --expected-images "$expected")
    python "$P/reuse.py" raw_prepare -- init "${common[@]}" --images "$data_dir"
    if [[ -n "${DINO_FEATURES:-}" ]]; then
      [[ -f "$DINO_FEATURES" ]] || { echo "Missing DINO_FEATURES=$DINO_FEATURES"; exit 1; }
      if [[ -e "$raw_work/dino.pth" || -L "$raw_work/dino.pth" ]]; then
        [[ "$(readlink -f "$raw_work/dino.pth")" == "$(readlink -f "$DINO_FEATURES")" ]] || { echo 'Existing dino.pth differs; use new RUN_NAME'; exit 1; }
      else ln -s "$(readlink -f "$DINO_FEATURES")" "$raw_work/dino.pth"; fi
    elif [[ ! -f "$raw_work/dino.pth" ]]; then
      python dino_extraction_v2.py --ann_path "$raw_work/base.pth" --data_dir "$raw_work/images" --out_path "$raw_work/dino.pth" \
        --model dinov2_vitb14_reg --resize_dim 448 --crop_dim 448 --batch_size "${DINO_BATCH_SIZE:-8}" \
        --extract_avg_self_attn --extract_disentangled_self_attn
    fi
    python "$P/reuse.py" raw_prepare -- assemble "${common[@]}" --split-seed "${SPLIT_SEED:-123}" --val-images "$val_images"
    for split in train val; do
      python text_features_extraction.py --ann_path "$raw_work/raw_${split}.pth" --out_path "$raw_work/raw_${split}.pth" --model ViT-B/16 --batch_size "${CLIP_BATCH_SIZE:-256}"
    done
    python "$P/reuse.py" raw_prepare -- audit --work "$raw_work" --expected-images "$expected" --val-images "$val_images"
  fi
  local -a ref=()
  if [[ -n "${RAW_REFERENCE:-}" ]]; then ref=(--raw-reference "$RAW_REFERENCE")
  elif [[ -n "$captions" ]]; then ref=(--raw-reference "$captions"); fi
  python "$P/prepare.py" --train "$raw_work/raw_train.pth" --val "$raw_work/raw_val.pth" --out "$F" \
    --expected-images "$expected" --val-images "$val_images" --selection-seed "${SELECTION_SEED:-123}" \
    --device "${SELECT_DEVICE:-cpu}" --batch "${SELECT_BATCH:-128}" "${ref[@]}"
}
require_prepared() { [[ -f "$F/selection.json" && -f "$F/shared_val.pth" ]] || { echo 'Run prepare first'; exit 1; }; }
train() {
  require_prepared
  for seed in $SEEDS; do for arm in $ARMS; do
    local name="vitb_mlp_infonce_hisd_${arm}_s${seed}"
    local weight="$OUT/weights/$name.pth"
    if [[ -f "$weight" ]]; then
      if [[ "$SKIP_EXISTING" == 1 ]]; then echo "Skip $weight"; continue; fi
      [[ "${OVERWRITE:-0}" == 1 ]] || { echo 'Set OVERWRITE=1 to retrain existing weights'; exit 1; }
      # Invalidate dependent artifacts only for the explicitly overwritten run.
      rm -f "$weight"
      rm -rf "$OUT/segmentation/pamr0/seed_$seed/$arm" "$OUT/segmentation/pamr1/seed_$seed/$arm" "$OUT/head_analysis/seed_$seed/$arm"
      rm -f "$OUT/head_analysis/summary.csv"
    fi
    [[ -f "$F/${arm}_train.pth" ]] || { echo "Missing feature file for $arm"; exit 1; }
    # Relative config path is deliberate: upstream tests the string for 'dino'.
    python "$P/reuse.py" train --runtime "$RT" -- --seed "$seed" -- \
      --model_config ../config_snapshot/vitb_mlp_infonce.yaml --feature_name disentangled_self_attn --text_features ann_feats \
      --train_dataset "$F/${arm}_train.pth" --val_dataset "$F/shared_val.pth" \
      --optimizer Adam --scheduler linear --warmup 0 --name_pedix "hisd_${arm}_s${seed}" \
      2>&1 | tee "$OUT/logs/train_${arm}_seed${seed}.log"
    [[ -s "$weight" ]] || { echo "Missing checkpoint $weight"; exit 1; }
  done; done
}
summary() {
  local seg="$OUT/segmentation/pamr$PAMR"
  python "$OLD/collect_results.py" --root "$OUT" --seg-root "$seg" --seg-results-dir "$OUT/no_fallback" \
    --weights-dir "$OUT/weights" --weight-tag hisd --seeds "$SEEDS" --arms "$ARMS" --benchmarks "$BENCHMARKS"
  mkdir -p "$OUT/summary/pamr$PAMR"
  for file in per_seed_results.csv segmentation_mean_std.csv segmentation_summary.json; do
    mv "$OUT/summary/$file" "$OUT/summary/pamr$PAMR/$file"
  done
}
eval_seg() {
  local suffix=''; if [[ "$PAMR" == 1 ]]; then suffix=_pamr; fi
  for seed in $SEEDS; do for arm in $ARMS; do for requested in $BENCHMARKS; do
    local bench="$requested" dir stem
    case "$bench" in
      voc20) dir=voc; stem=voc;; context59|pc59) dir=context; stem=context; bench=context59;;
      coco_stuff) dir=stuff; stem=stuff;; ade20k) dir=ade; stem=ade;;
      *) echo "Unknown benchmark $bench"; exit 1;;
    esac
    local name="vitb_mlp_infonce_hisd_${arm}_s${seed}"
    local runout="$OUT/segmentation/pamr$PAMR/seed_$seed/$arm/$bench"
    local base="src/open_vocabulary_segmentation/configs/$dir"
    local cfg="$base/dinotext_${stem}_vitb_mlp_infonce.yml"
    local evalcfg="$base/eval_${stem}${suffix}.yml"
    [[ -f "$OUT/weights/$name.pth" && -f "$ROOT/$cfg" && -f "$ROOT/$evalcfg" ]] || { echo "Missing checkpoint/config: $name $cfg $evalcfg"; exit 1; }
    if [[ "$SKIP_EXISTING" == 1 && -s "$runout/metrics.json" ]]; then echo "Skip $runout"; continue; fi
    mkdir -p "$runout" "$RT/segmentation_results"
    rm -f "$RT/segmentation_results/$name.json" "$runout/metrics.json"
    (cd "$RT"; MASTER_ADDR=127.0.0.1 python -m torch.distributed.run --nproc_per_node=1 --master_port="$MASTER_PORT" \
      "$ROOT/src/open_vocabulary_segmentation/main.py" --eval --eval_cfg "$cfg" --eval_base_cfg "$evalcfg" \
      --output "$runout" --opts "model.proj_name=$name") 2>&1 | tee "$OUT/logs/seg_${arm}_seed${seed}_${bench}_pamr${PAMR}.log"
    python - "$RT/segmentation_results/$name.json" "$runout/metrics.json" "$bench" <<'PY'
import json, math, shutil, sys
source, dest, bench = sys.argv[1:]
with open(source) as f: data = json.load(f)
if bench not in data or not math.isfinite(float(data[bench])):
    raise RuntimeError(f'Missing or invalid {bench} metric: {data}')
shutil.copyfile(source, dest)
PY
  done; done; done
  summary
}
analysis() {
  require_prepared
  python "$P/analyze.py" --out "$OUT" --seeds "$SEEDS" --arms "$ARMS" --device "${HEAD_DEVICE:-cuda}" \
    --num-images "${HEAD_IMAGES:-50}" --sample-seed "${HEAD_SAMPLE_SEED:-123}" 2>&1 | tee "$OUT/logs/head_analysis.log"
}
check
[[ "$ACTION" == check ]] && exit 0
mkdir -p "$OUT"
# Keep runtime metrics and outputs safe from simultaneous writers to the same RUN_NAME.
exec 9>"$OUT/.run.lock"
flock -n 9 || { echo "Another process holds $OUT/.run.lock; use a different RUN_NAME"; exit 1; }
setup
case "$ACTION" in
  prepare) prepare 2>&1 | tee "$OUT/logs/prepare.log";;
  train) train;; eval) eval_seg;; analysis) analysis;; summary) summary;;
  all) prepare 2>&1 | tee "$OUT/logs/prepare.log"; train; eval_seg; analysis;;
  *) echo "Unknown action: $ACTION"; exit 1;;
esac
