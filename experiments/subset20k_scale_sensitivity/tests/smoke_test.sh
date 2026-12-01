#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EXP_DIR}/../.." && pwd)"
cd "$REPO_ROOT"
python -m py_compile \
  "${EXP_DIR}/data/prepare_data.py" \
  "${EXP_DIR}/data/run_train.py" \
  "${EXP_DIR}/analysis/collect_scale_results.py" \
  "${EXP_DIR}/analysis/plot_scale_sensitivity.py"
for f in "${EXP_DIR}"/scripts/*.sh; do bash -n "$f"; done
python "${EXP_DIR}/data/prepare_data.py" --self-test
SCALES="10k 20k" EXP_DIR="$EXP_DIR" bash -c 'set -e; source "$EXP_DIR/scripts/_common.sh"; [[ "$SCALES" == "10k 20k" ]]'
echo "[PASS] Subset20K package smoke test"
