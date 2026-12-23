#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OUT_DIR="$(realpath -m "${OUT_DIR:-outputs/full_mscoco14_hcr_v6}")"
[[ "$OUT_DIR" == "$(realpath -m outputs)/"* ]] || { echo 'OUT_DIR must be inside Talk2DINO/outputs/' >&2; exit 2; }
mkdir -p "$OUT_DIR/logs"
"${PYTHON:-python}" -B -u experiments/full_mscoco14_hcr_v6/run.py "$@" 2>&1 | tee -a "$OUT_DIR/logs/v6.log"
