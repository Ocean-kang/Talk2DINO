#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
EXP="experiments/full_mscoco14_clip_gated_cocu_ecsd"
BASE_GATE="experiments/5k_clip_gated_cocu_ecsd"
FULL_ECSD="experiments/full_mscoco14_ecsd"
RUN_TAG="${RUN_TAG:-full14_v1}"
[[ "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid RUN_TAG=$RUN_TAG" >&2; exit 2; }
OUT_DIR="${OUT_DIR:-outputs/full_mscoco14_clip_gated_cocu_ecsd/$RUN_TAG}"
INPUT_DIR="${INPUT_DIR:-$OUT_DIR/inputs}"
RAW_DIR="${RAW_DIR:-$OUT_DIR/raw}"
RAW_TRAIN="${RAW_TRAIN:-$RAW_DIR/raw_train.json}"
RAW_VAL="${RAW_VAL:-$RAW_DIR/raw_val.json}"
COCO_ROOT="${COCO_ROOT:-coco}"
TRAIN_ANN="${TRAIN_ANN:-$COCO_ROOT/annotations/captions_train2014.json}"
VAL_ANN="${VAL_ANN:-$COCO_ROOT/annotations/captions_val2014.json}"
GALLERY="${GALLERY:-experiments/cocu_imagelevel_compare/MSCOCO14_train_gallery_exactmatch.json}"
EXPECTED_TRAIN_IMAGES="${EXPECTED_TRAIN_IMAGES:-82783}"
EXPECTED_VAL_IMAGES="${EXPECTED_VAL_IMAGES:-40504}"
LIMIT_TRAIN="${LIMIT_TRAIN:-0}"
LIMIT_VAL="${LIMIT_VAL:-0}"
DEVICE="${DEVICE:-cuda}"
CLIP_CACHE="${CLIP_CACHE:-$HOME/.cache/clip}"
THRESHOLDS="${THRESHOLDS:-0.18 0.20 0.22 0.24 0.26}"
COCU_TOP_K="${COCU_TOP_K:-8}"
COCU_TOP_CONCEPTS="${COCU_TOP_CONCEPTS:-20}"
MAX_CONCEPTS="${MAX_CONCEPTS:-10}"
MAX_SELECTED="${MAX_SELECTED:-2}"
MIN_UTILITY_GAIN="${MIN_UTILITY_GAIN:-0.0}"
CLIP_BATCH_SIZE="${CLIP_BATCH_SIZE:-256}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-8}"
DINO_TRAIN_SOURCE="${DINO_TRAIN_SOURCE:-outputs/coco2014_b14/train.pth}"
DINO_VAL_SOURCE="${DINO_VAL_SOURCE:-outputs/coco2014_b14/val.pth}"
WEIGHT_TAG="${WEIGHT_TAG:-full14gate_${RUN_TAG}}"
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/weights" "$OUT_DIR/config_snapshot" "$OUT_DIR/summary"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

threshold_arms() {
  python - "$THRESHOLDS" <<'PY'
import sys
for item in sys.argv[1].split():
    print("clip_t{:03d}".format(int(round(float(item) * 100))), end=" ")
PY
}
all_caption_arms() { echo "raw ecsd cocu_no_gate $(threshold_arms)"; }
