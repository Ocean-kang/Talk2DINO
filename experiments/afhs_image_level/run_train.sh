#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT_DIR="${OUT_DIR:-outputs/afhs_image_level}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work}"
METHODS="${METHODS:-E0 E1 E2 E3 E4}"
SEEDS="${SEEDS:-123 456 789}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE_IMAGES="${BATCH_SIZE_IMAGES:-0}"
WORKERS="${WORKERS:-0}"
DEVICE="${DEVICE:-cuda}"
for f in "$WORK_DIR/raw_train.pth" "$WORK_DIR/raw_val.pth"; do
  [[ -f "$f" ]] || { echo "[ERROR] Missing $f; run run_preprocess.sh" >&2; exit 1; }
done
mkdir -p "$OUT_DIR/logs"
read -r -a METHOD_ARR <<< "$METHODS"
read -r -a SEED_ARR <<< "$SEEDS"
python -m experiments.afhs_image_level.trainer \
  --train "$WORK_DIR/raw_train.pth" --val "$WORK_DIR/raw_val.pth" \
  --out-dir "$OUT_DIR" --methods "${METHOD_ARR[@]}" --seeds "${SEED_ARR[@]}" \
  --epochs "$EPOCHS" --batch-size-images "$BATCH_SIZE_IMAGES" \
  --workers "$WORKERS" --device "$DEVICE" \
  2>&1 | tee "$OUT_DIR/logs/training_all.log"
echo "[DONE] AFHS training completed. Checkpoints are under $OUT_DIR/checkpoints"
