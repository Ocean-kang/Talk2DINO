#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_TAG="${RUN_TAG:-clipgate_smoke}"
RUN_TAG="$RUN_TAG" \
LIMIT="${LIMIT:-30}" \
VAL_IMAGES="${VAL_IMAGES:-5}" \
EXPECTED_IMAGES="${EXPECTED_IMAGES:-5000}" \
COCU_TOP_K="${COCU_TOP_K:-8}" \
COCU_TOP_CONCEPTS="${COCU_TOP_CONCEPTS:-10}" \
MAX_CONCEPTS="${MAX_CONCEPTS:-5}" \
MAX_SELECTED="${MAX_SELECTED:-2}" \
THRESHOLDS="${THRESHOLDS:-0.18 0.22}" \
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-4}" \
STAGE=all \
bash "$HERE/run_preprocess.sh"
echo "[SMOKE] Preprocessing only. Review outputs under experiments/5k_clip_gated_cocu_ecsd/outputs/$RUN_TAG."
