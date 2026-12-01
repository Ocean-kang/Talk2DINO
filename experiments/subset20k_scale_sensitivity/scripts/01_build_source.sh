#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
mkdir -p "$SOURCE_DIR" "$WORK_DIR" "$SUMMARY_DIR"
if [[ "$SKIP_EXISTING" == "1" && -f "$SOURCE_IMAGES" && -f "$SOURCE_DIR/source_manifest.json" ]]; then
  echo "[SKIP] source metadata already exists: $SOURCE_IMAGES"
else
  python "${EXP_DIR}/data/prepare_data.py" source \
    --json-path "$JSON_PATH" \
    --image-dir "$IMAGE_DIR" \
    --out-root "$OUTPUT_ROOT" \
    --sample-seed "$SAMPLE_SEED" \
    --expected-images "$EXPECTED_IMAGES"
fi
