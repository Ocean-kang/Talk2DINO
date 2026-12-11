#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SOURCE_SEED_DIR="${SEED123_RESULT_ROOT:-$SOURCE_OUT/segmentation/pamr0/seed_123}"
ARGS=(--source-seed-dir "$SOURCE_SEED_DIR" --output-dir "$OUT_DIR")
if [[ "${FORCE_IMPORT:-0}" == "1" ]]; then
  ARGS+=(--force)
fi
python "$EXP/src/import_seed123.py" "${ARGS[@]}"
echo "[DONE] Seed-123 PAMR=0 results imported."
