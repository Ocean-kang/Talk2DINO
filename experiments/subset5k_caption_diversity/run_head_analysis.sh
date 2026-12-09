#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-outputs/subset5k_caption_diversity}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work}"
WEIGHT_TAG="${WEIGHT_TAG:-subset5kdiv}"
HEAD_SEED="${HEAD_SEED:-123}"
HEAD_SAMPLE_SIZE="${HEAD_SAMPLE_SIZE:-50}"
HEAD_SAMPLE_SEED="${HEAD_SAMPLE_SEED:-20261203}"
HEAD_DEVICE="${HEAD_DEVICE:-cuda}"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
MANIFEST="${MANIFEST:-${OUT_DIR}/head_analysis/manifest_50.json}"
HEAD_OUT="${HEAD_OUT:-${OUT_DIR}/head_analysis/seed_${HEAD_SEED}}"

mkdir -p "$(dirname "$MANIFEST")"
FORCE_MANIFEST_ARGS=()
if [[ "${FORCE_MANIFEST:-0}" == "1" ]]; then
  FORCE_MANIFEST_ARGS+=(--force)
fi

python experiments/subset5k_caption_diversity/build_head_manifest.py \
  --val-ids "$WORK_DIR/val_ids.json" \
  --output "$MANIFEST" \
  --sample-size "$HEAD_SAMPLE_SIZE" \
  --seed "$HEAD_SAMPLE_SEED" \
  "${FORCE_MANIFEST_ARGS[@]}"

python experiments/subset5k_caption_diversity/cross_head_eval.py \
  --work-dir "$WORK_DIR" \
  --weights-dir weights \
  --weight-tag "$WEIGHT_TAG" \
  --seed "$HEAD_SEED" \
  --config "$CONFIG" \
  --manifest "$MANIFEST" \
  --output "$HEAD_OUT" \
  --device "$HEAD_DEVICE"

echo "[DONE] Head selection/cross evaluation -> $HEAD_OUT"
