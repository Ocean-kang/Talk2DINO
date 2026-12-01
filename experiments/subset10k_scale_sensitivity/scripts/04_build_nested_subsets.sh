#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PKG="experiments/subset10k_scale_sensitivity"
OUT_ROOT="${OUT_ROOT:-outputs/subset10k_scale_sensitivity}"
WORK="$OUT_ROOT/full_features"
SUBSET_DIR="$OUT_ROOT/work"
python "$PKG/data/prepare_data.py" build-subsets \
  --raw-full "$WORK/full_raw_train_no_clip.pth" \
  --rich-full "$WORK/full_rich_train_no_clip.pth" \
  --val-shared "$WORK/val_shared.pth" \
  --out-dir "$SUBSET_DIR" \
  --sizes "${SUBSET_SIZES:-1000,2000,3000,4000,5000,6000,7000,8000,9000,10000}" \
  --seed "${SUBSET_SEED:-2026}" --expected-images 10000 \
  --expected-val-images "${EXPECTED_VAL_IMAGES:-40504}"
