#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
VAL_PATH="$(resolve_val_features)" || { echo "[ERROR] Set VAL_FEATURES to an existing Talk2DINO validation feature .pth" >&2; exit 2; }
require_file "$VAL_PATH"

for scale in $SCALES; do
  for arm in $ARMS; do
    train_file="${WORK_DIR}/${scale}/train_${arm}.pth"
    require_file "$train_file"
    for seed in $SEEDS; do
      tag="subset20k_${scale}_${arm}_seed${seed}"
      ckpt="${OUTPUT_ROOT}/checkpoints/${scale}/${arm}/seed${seed}.pth"
      log="${OUTPUT_ROOT}/logs/train_${scale}_${arm}_seed${seed}.log"
      mkdir -p "$(dirname "$ckpt")" "$(dirname "$log")"
      if [[ "$SKIP_EXISTING" == "1" && -f "$ckpt" ]]; then
        echo "[SKIP] $ckpt"
        continue
      fi
      echo "[TRAIN] scale=$scale arm=$arm seed=$seed"
      set +e
      python "${EXP_DIR}/data/run_train.py" \
        --train-dataset "$train_file" \
        --val-dataset "$VAL_PATH" \
        --seed "$seed" \
        --tag "$tag" \
        --output-checkpoint "$ckpt" \
        --model-config "$MODEL_CONFIG" \
        --feature-name "$FEATURE_NAME" \
        --text-features "$TEXT_FEATURES" \
        --optimizer Adam --weight-decay 0.05 --scheduler linear --warmup 0 \
        --skip-existing "$SKIP_EXISTING" 2>&1 | tee "$log"
      status=${PIPESTATUS[0]}
      set -e
      if [[ $status -ne 0 ]]; then echo "[ERROR] training failed: $tag" >&2; exit "$status"; fi
    done
  done
done
echo "[DONE] requested training runs finished"
