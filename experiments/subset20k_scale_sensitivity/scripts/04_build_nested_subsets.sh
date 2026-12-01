#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_file "$RAW_TEXT"
require_file "$RICH_TEXT"
python "${EXP_DIR}/data/prepare_data.py" scales \
  --raw-features "$RAW_TEXT" \
  --rich-features "$RICH_TEXT" \
  --out-root "$OUTPUT_ROOT" \
  --scales "$SCALES"
