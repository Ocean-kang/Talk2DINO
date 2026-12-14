#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT_DIR="${OUT_DIR:-outputs/afhs_image_level}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work}"
HEAD_SEED="${HEAD_SEED:-123}"
HEAD_IMAGES="${HEAD_IMAGES:-50}"
HEAD_DEVICE="${HEAD_DEVICE:-cuda}"
METHODS="${METHODS:-E0 E1 E2 E3 E4}"
mkdir -p "$OUT_DIR/logs"
read -r -a METHOD_ARR <<< "$METHODS"
python -m experiments.afhs_image_level.analyze_heads \
  --val "$WORK_DIR/raw_val.pth" --val-ids "$WORK_DIR/val_ids.json" \
  --weights-dir "$OUT_DIR/checkpoints" --seed "$HEAD_SEED" \
  --num-images "$HEAD_IMAGES" --methods "${METHOD_ARR[@]}" \
  --device "$HEAD_DEVICE" --out-dir "$OUT_DIR/head_analysis/seed_${HEAD_SEED}" \
  2>&1 | tee "$OUT_DIR/logs/head_analysis_seed${HEAD_SEED}.log"
