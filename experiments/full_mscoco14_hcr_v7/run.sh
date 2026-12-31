#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OUT_DIR="$(realpath -m "${OUT_DIR:-outputs/full_mscoco14_hcr_v7}")"
export HCR_DIR="$(realpath -m "${HCR_DIR:-outputs/full_mscoco14_hcr}")"
root="$(realpath -m outputs)"
[[ "$OUT_DIR" == "$root/"* && "$HCR_DIR" == "$root/"* && "$OUT_DIR/" != "$HCR_DIR/"* && "$HCR_DIR/" != "$OUT_DIR/"* ]] || {
  echo 'Set OUT_DIR and HCR_DIR to separate subdirectories of Talk2DINO/outputs/' >&2
  exit 2
}
mkdir -p "$OUT_DIR/logs"
"${PYTHON:-python}" -B -u experiments/full_mscoco14_hcr_v7/run.py "$@" 2>&1 | tee -a "$OUT_DIR/logs/v7.log"
