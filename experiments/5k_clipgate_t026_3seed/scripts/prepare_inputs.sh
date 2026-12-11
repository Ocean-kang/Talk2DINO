#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

python "$EXP/src/link_inputs.py" \
  --source-out "$SOURCE_OUT" \
  --input-dir "$INPUT_DIR"

echo "[DONE] Input datasets linked and checksummed."
