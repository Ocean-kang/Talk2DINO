#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_file "$SOURCE_IMAGES"
if [[ "$SKIP_EXISTING" == "1" && -f "$DINO_FEATURES" ]]; then
  echo "[SKIP] DINO features already exist: $DINO_FEATURES"
else
  mkdir -p "$SOURCE_DIR"
  python dino_extraction_v2.py \
    --ann_path "$SOURCE_IMAGES" \
    --data_dir "$DATA_ROOT" \
    --model "$DINO_MODEL" \
    --resize_dim "$DINO_RESIZE" \
    --crop_dim "$DINO_CROP" \
    --batch_size "$DINO_BATCH_SIZE" \
    --extract_avg_self_attn \
    --extract_disentangled_self_attn \
    --out_path "$DINO_FEATURES"
fi
