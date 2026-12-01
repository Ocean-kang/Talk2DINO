#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_file "$DINO_FEATURES"

if [[ "$SKIP_EXISTING" != "1" || ! -f "$RAW_BASE" || ! -f "$RICH_BASE" ]]; then
  python "${EXP_DIR}/data/prepare_data.py" assemble \
    --json-path "$JSON_PATH" --dino-features "$DINO_FEATURES" --out-root "$OUTPUT_ROOT"
else
  echo "[SKIP] full-scale RAW/RICH base datasets already assembled"
fi

if [[ "$SKIP_EXISTING" != "1" || ! -f "$RAW_TEXT" ]]; then
  python text_features_extraction.py --ann_path "$RAW_BASE" --out_path "$RAW_TEXT" --model "$CLIP_MODEL" --batch_size "$CLIP_BATCH_SIZE"
else
  echo "[SKIP] RAW CLIP features already exist: $RAW_TEXT"
fi
if [[ "$SKIP_EXISTING" != "1" || ! -f "$RICH_TEXT" ]]; then
  python text_features_extraction.py --ann_path "$RICH_BASE" --out_path "$RICH_TEXT" --model "$CLIP_MODEL" --batch_size "$CLIP_BATCH_SIZE"
else
  echo "[SKIP] Rich CLIP features already exist: $RICH_TEXT"
fi
