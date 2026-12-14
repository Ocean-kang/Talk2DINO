#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SMOKE_TAG="${SMOKE_TAG:-smoke_$(date +%Y%m%d_%H%M%S)}"
RUN_TAG="$SMOKE_TAG" LIMIT_TRAIN="${LIMIT_TRAIN:-100}" LIMIT_VAL="${LIMIT_VAL:-20}" \
EXPECTED_TRAIN_IMAGES=0 EXPECTED_VAL_IMAGES=0 REUSE_DINO=0 \
THRESHOLDS="${THRESHOLDS:-0.18 0.26}" DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-8}" \
STAGE=all bash "$EXP/scripts/run_preprocess.sh"
echo "[SMOKE] Preprocessing-only smoke test finished. No Talk2DINO training was started."
