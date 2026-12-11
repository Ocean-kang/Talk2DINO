#!/usr/bin/env bash
# Shared environment. Source this file from the experiment scripts.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
EXP="experiments/5k_clip_gated_cocu_ecsd"
RUN_TAG="${RUN_TAG:-clipgate_v1}"
[[ "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid RUN_TAG=$RUN_TAG" >&2; exit 2; }
INPUT_DIR="${INPUT_DIR:-$EXP/inputs/$RUN_TAG}"
OUT_DIR="${OUT_DIR:-$EXP/outputs/$RUN_TAG}"
WEIGHT_TAG="${WEIGHT_TAG:-clipgate5k_${RUN_TAG}}"
DATA_DIR="${DATA_DIR:-data/coco2014_subset_50k}"
if [[ -z "${SOURCE_CAPTIONS:-}" ]]; then
  if [[ -f "$DATA_DIR/5k_diversity.json" ]]; then
    SOURCE_CAPTIONS="$DATA_DIR/5k_diversity.json"
  else
    SOURCE_CAPTIONS="$DATA_DIR/5k_rich_diversity.json"
  fi
fi
GALLERY="${GALLERY:-experiments/cocu_imagelevel_compare/MSCOCO14_train_gallery_exactmatch.json}"
EXPECTED_IMAGES="${EXPECTED_IMAGES:-5000}"
LIMIT="${LIMIT:-0}"
VAL_IMAGES="${VAL_IMAGES:-500}"
SPLIT_SEED="${SPLIT_SEED:-123}"
DEVICE="${DEVICE:-cuda}"
CLIP_CACHE="${CLIP_CACHE:-$HOME/.cache/clip}"
THRESHOLDS="${THRESHOLDS:-0.18 0.20 0.22 0.24 0.26}"
COCU_TOP_K="${COCU_TOP_K:-8}"
COCU_TOP_CONCEPTS="${COCU_TOP_CONCEPTS:-20}"
MAX_CONCEPTS="${MAX_CONCEPTS:-10}"
MAX_SELECTED="${MAX_SELECTED:-2}"
MIN_UTILITY_GAIN="${MIN_UTILITY_GAIN:-0.0}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-8}"
CLIP_BATCH_SIZE="${CLIP_BATCH_SIZE:-256}"
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/config_snapshot" "$OUT_DIR/weights"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

threshold_arms() {
  python - "$THRESHOLDS" <<'PY'
import sys
for item in sys.argv[1].split():
    value=float(item)
    print("clip_t{:03d}".format(int(round(value*100))), end=" ")
PY
}
all_caption_arms() {
  echo "raw ecsd cocu_no_gate $(threshold_arms)"
}
