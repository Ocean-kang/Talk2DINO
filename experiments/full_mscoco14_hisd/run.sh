#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
EXP="$ROOT/experiments/full_mscoco14_hisd"
OUT_DIR="$(realpath -m "${OUT_DIR:-outputs/full_mscoco14_hisd}")"
PREP_DIR="$(realpath -m "${PREP_DIR:-$OUT_DIR}")"
case "$OUT_DIR/" in "$ROOT/outputs/"*) ;; *) echo 'OUT_DIR must be inside repository outputs/' >&2; exit 2;; esac
case "$PREP_DIR/" in "$ROOT/outputs/"*) ;; *) echo 'PREP_DIR must be inside repository outputs/' >&2; exit 2;; esac
ARMS="${ARMS:-raw min_hisd max_hisd}"; SEEDS="${SEEDS:-123}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
DEVICE="${DEVICE:-cuda}"; PAMR="${PAMR:-0}"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
COCO_ROOT="${COCO_ROOT:-coco}"
if [[ ! -d "$COCO_ROOT" && -d data/coco2014 && "$COCO_ROOT" == coco ]]; then COCO_ROOT=data/coco2014; fi
for arm in $ARMS; do case "$arm" in raw|min_hisd|max_hisd) ;; *) echo "Unknown arm: $arm" >&2; exit 2;; esac; done
for seed in $SEEDS; do [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed $seed"; exit 2; }; done
mkdir -p "$OUT_DIR/logs"
stage="${1:-help}"
case "$stage" in
check)
  for f in src/model.py src/dataset.py src/train_util.py src/loss.py dino_extraction_v2.py text_features_extraction.py experiments/full_mscoco14_ecsd/build_raw_captions.py experiments/full_mscoco14_ecsd/caption_policy.py experiments/dcs_sampling/seg_entry.py experiments/Caption_Head_Visualization/core.py "$CONFIG"; do
    [[ -f "$f" ]] || { echo "Missing repository file: $f"; exit 1; }; done
  python -B "$EXP/test_hisd.py"
  ;;
prepare)
  [[ "$PREP_DIR" == "$OUT_DIR" ]] || { echo 'prepare requires PREP_DIR=OUT_DIR'; exit 2; }
  extra=(); [[ "${REBUILD:-0}" != 1 ]] || extra+=(--rebuild); [[ "${FRESH_RAW:-0}" != 1 ]] || extra+=(--fresh-raw); [[ "${FRESH_DINO:-0}" != 1 ]] || extra+=(--fresh-dino --fresh-raw)
  python -B "$EXP/hisd.py" prepare --out "$OUT_DIR" --coco-root "$COCO_ROOT" \
    --raw-train "${RAW_TRAIN:-}" --raw-val "${RAW_VAL:-}" \
    --dino-train "${DINO_TRAIN_SOURCE:-}" --dino-val "${DINO_VAL_SOURCE:-}" \
    --train-ann "${TRAIN_ANN:-}" --val-ann "${VAL_ANN:-}" \
    --expected-train "${EXPECTED_TRAIN_IMAGES:-82783}" --expected-val "${EXPECTED_VAL_IMAGES:-40504}" \
    --k 5 --batch "${HISD_BATCH_SIZE:-256}" --device "$DEVICE" \
    --dino-batch "${DINO_BATCH_SIZE:-8}" --clip-batch "${CLIP_BATCH_SIZE:-256}" "${extra[@]}" \
    2>&1 | tee "$OUT_DIR/logs/prepare.log"
  ;;
train)
  extra=(); [[ "${OVERWRITE:-0}" != 1 ]] || extra+=(--overwrite)
  for seed in $SEEDS; do for arm in $ARMS; do
    python -B "$EXP/hisd.py" train --out "$OUT_DIR" --prep "$PREP_DIR" --arm "$arm" --seed "$seed" \
      --config "$CONFIG" --device "$DEVICE" --epochs "${EPOCHS:-0}" \
      --train-limit "${TRAIN_LIMIT:-0}" --val-limit "${VAL_LIMIT:-0}" "${extra[@]}" \
      2>&1 | tee "$OUT_DIR/logs/train_${arm}_s${seed}.log"
  done; done
  ;;
seg|eval)
  [[ "$PAMR" == 0 || "$PAMR" == 1 ]] || { echo 'PAMR must be 0 or 1'; exit 2; }
  suffix=""; [[ "$PAMR" != 1 ]] || suffix=_pamr
  for seed in $SEEDS; do for arm in $ARMS; do
    run="$OUT_DIR/runs/$arm/seed_$seed"
    [[ -s "$run/model.pth" && -s "$run/run.json" && -s "$run/losses.csv" ]] || { echo "Incomplete training: $run"; exit 1; }
    # OVSS uses the standard vitb_mlp_infonce projector architecture.
    python -B - "$run/run.json" <<'PY'
import json,sys,yaml
r=json.load(open(sys.argv[1])); cfg=yaml.safe_load(open('configs/vitb_mlp_infonce.yaml'))
if r['config']['model'] != cfg['model']: raise SystemExit('OVSS requires original projector model config')
PY
    proj="$run/model"
    for bench in $BENCHMARKS; do
      case "$bench" in voc20) dir=voc;; context59|pc59) dir=context; bench=context59;; coco_stuff) dir=stuff;; ade20k) dir=ade;; *) echo "Unknown benchmark $bench"; exit 2;; esac
      cfgroot="src/open_vocabulary_segmentation/configs/$dir"
      model_cfg="$cfgroot/dinotext_${dir}_vitb_mlp_infonce.yml"; eval_cfg="$cfgroot/eval_${dir}${suffix}.yml"
      [[ -f "$model_cfg" && -f "$eval_cfg" ]] || { echo "Missing $model_cfg or $eval_cfg"; exit 1; }
      target="$run/seg/pamr_$PAMR/$bench"; mkdir -p "$target"
      if [[ "${SKIP_EXISTING:-1}" == 1 && -s "$target/metrics.json" ]]; then echo "[SKIP] $target"; continue; fi
      rm -f "$target/metrics.json"
      # Reuse existing DCS wrapper, redirects original evaluator's log_results.
      DCS_METRICS_PATH="$target/metrics.json" MASTER_ADDR=127.0.0.1 python -B -m torch.distributed.run \
        --nproc_per_node="${NPROC_PER_NODE:-1}" --master_port="${MASTER_PORT:-29617}" \
        experiments/dcs_sampling/seg_entry.py --eval --eval_cfg "$model_cfg" --eval_base_cfg "$eval_cfg" \
        --output "$target" --opts "model.proj_name=$proj" 2>&1 | tee "$target/eval.log"
      [[ -s "$target/metrics.json" ]] || { echo "Missing metrics: $target"; exit 1; }
    done
  done; done
  ;;
head)
  python -B "$EXP/hisd.py" head --out "$OUT_DIR" --prep "$PREP_DIR" --arms "$ARMS" --seeds "${HEAD_SEEDS:-123}" \
    --device "$DEVICE" --head-images "${HEAD_IMAGES:-50}" --dino-batch "${DINO_BATCH_SIZE:-8}" 2>&1 | tee "$OUT_DIR/logs/head.log"
  ;;
summary)
  python -B "$EXP/hisd.py" summary --out "$OUT_DIR" --arms "$ARMS" --seeds "$SEEDS" --benchmarks "$BENCHMARKS"
  ;;
all)
  for step in prepare train seg head summary; do bash "$EXP/run.sh" "$step"; done
  ;;
*) echo "Usage: bash experiments/full_mscoco14_hisd/run.sh {check|prepare|train|seg|head|summary|all}"; exit 2;;
esac
