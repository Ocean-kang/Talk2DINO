#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
python "$EXP/src/collect_results.py" --output-dir "$OUT_DIR" --require-three-seeds
