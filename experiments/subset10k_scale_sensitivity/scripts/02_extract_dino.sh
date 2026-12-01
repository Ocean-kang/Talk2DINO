#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PKG="experiments/subset10k_scale_sensitivity"
DATA_ROOT="${DATA_ROOT:-data/coco2014_subset_100k}"
OUT_ROOT="${OUT_ROOT:-outputs/subset10k_scale_sensitivity}"
SOURCE="$OUT_ROOT/source/raw_train_base.pth"
DINO_OUT="$OUT_ROOT/full_features/dino_train.pth"
mkdir -p "$OUT_ROOT/full_features" "$OUT_ROOT/logs"
[[ -f "$SOURCE" ]] || { echo "[ERROR] Run 01_build_source.sh first." >&2; exit 1; }
if [[ -f "$DINO_OUT" ]]; then
  [[ "${OVERWRITE_DINO:-0}" == "1" ]] || { echo "[SKIP] DINO features already exist: $DINO_OUT (set OVERWRITE_DINO=1 to redo)"; exit 0; }
  rm -f "$DINO_OUT"
fi
python dino_extraction_v2.py --ann_path "$SOURCE" --data_dir "$DATA_ROOT" --out_path "$DINO_OUT" \
  --model dinov2_vitb14_reg --resize_dim 448 --crop_dim 448 \
  --batch_size "${DINO_BATCH_SIZE:-8}" --extract_avg_self_attn --extract_disentangled_self_attn \
  2>&1 | tee "$OUT_ROOT/logs/dino_train.log"
[[ -f "$DINO_OUT" ]] || { echo "[ERROR] DINO extraction did not create $DINO_OUT" >&2; exit 1; }
echo "[DONE] DINO features saved: $DINO_OUT"
