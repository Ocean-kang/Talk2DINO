#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
EXP=experiments/dcs_sampling
OUT_DIR="${OUT_DIR:-outputs/dcs_sampling/subset5k}"
ARMS="${ARMS:-raw static_s3 dynamic_s2 dynamic_s3 balanced}"
SEEDS="${SEEDS:-123}"
DEVICE="${DEVICE:-cuda}"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
PAMR="${PAMR:-0}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
mkdir -p "$OUT_DIR/logs"
for arm in $ARMS; do case "$arm" in raw|static_s3|dynamic_s2|dynamic_s3|balanced) ;; *) echo "Invalid arm $arm" >&2; exit 2;; esac; done
stage="${1:-}"; shift || true
case "$stage" in
prepare)
  args=(--out "$OUT_DIR" --device "$DEVICE")
  python "$EXP/dcs.py" prepare "${args[@]}" "$@" 2>&1 | tee "$OUT_DIR/logs/prepare.log"
  ;;
train)
  for seed in $SEEDS; do for arm in $ARMS; do
    run="$OUT_DIR/runs/$arm/seed_$seed"
    if [[ "$SKIP_EXISTING" == 1 && -s "$run/model.pth" && -s "$run/losses.csv" ]]; then echo "[SKIP] $run"; continue; fi
    python "$EXP/dcs.py" train --out "$OUT_DIR" --arm "$arm" --seed "$seed" --device "$DEVICE" --config "$CONFIG" "$@" 2>&1 | tee "$OUT_DIR/logs/train_${arm}_s${seed}.log"
  done; done
  ;;
seg)
  [[ "$PAMR" == 0 || "$PAMR" == 1 ]] || { echo 'PAMR must be 0 or 1'; exit 2; }
  # The original evaluator loads the config by proj_class, not from an arbitrary path.
  [[ "$(realpath "$CONFIG")" == "$(realpath configs/vitb_mlp_infonce.yaml)" ]] || { echo 'Seg wrapper currently supports standard vitb_mlp_infonce config only'; exit 2; }
  suffix=""; [[ "$PAMR" == 1 ]] && suffix=_pamr
  port="${MASTER_PORT:-29617}"
  for seed in $SEEDS; do for arm in $ARMS; do
    run="$OUT_DIR/runs/$arm/seed_$seed"; [[ -s "$run/model.pth" ]] || { echo "Missing $run/model.pth"; exit 1; }
    proj="$(realpath "$run/model.pth")"; proj="${proj%.pth}"
    for bench in $BENCHMARKS; do
      case "$bench" in
        voc20) dir=voc; ;;
        context59|pc59) dir=context; bench=context59; ;;
        coco_stuff) dir=stuff; ;;
        ade20k) dir=ade; ;;
        *) echo "Unknown benchmark $bench"; exit 2;;
      esac
      cfgroot="src/open_vocabulary_segmentation/configs/$dir"
      model_cfg="$cfgroot/dinotext_${dir}_vitb_mlp_infonce.yml"
      eval_cfg="$cfgroot/eval_${dir}${suffix}.yml"
      [[ -f "$model_cfg" && -f "$eval_cfg" ]] || { echo "Missing $model_cfg or $eval_cfg"; exit 1; }
      target="$run/seg/pamr_$PAMR/$bench"; mkdir -p "$target"
      if [[ "$SKIP_EXISTING" == 1 && -s "$target/metrics.json" ]]; then echo "[SKIP] $target"; continue; fi
      rm -f "$target/metrics.json"
      DCS_METRICS_PATH="$(realpath "$target")/metrics.json" MASTER_ADDR=127.0.0.1 python -m torch.distributed.run \
        --nproc_per_node="${NPROC_PER_NODE:-1}" --master_port="$port" "$EXP/seg_entry.py" \
        --eval --eval_cfg "$model_cfg" --eval_base_cfg "$eval_cfg" --output "$target" --opts "model.proj_name=$proj" "$@" 2>&1 | tee "$target/eval.log"
      [[ -s "$target/metrics.json" ]] || { echo "Missing metrics: $target"; exit 1; }
    done
  done; done
  python "$EXP/dcs.py" summary --out "$OUT_DIR" --arms "$ARMS" --seeds "$SEEDS"
  ;;
analysis|summary)
  python "$EXP/dcs.py" "$stage" --out "$OUT_DIR" --arms "$ARMS" --seeds "$SEEDS" "$@"
  ;;
head)
  python "$EXP/dcs.py" head --out "$OUT_DIR" --arms "$ARMS" --seeds "$SEEDS" --device "$DEVICE" --config "$CONFIG" "$@"
  ;;
*) echo "Usage: bash $EXP/run.sh {prepare|train|seg|analysis|head|summary} [options]"; exit 2;;
esac
