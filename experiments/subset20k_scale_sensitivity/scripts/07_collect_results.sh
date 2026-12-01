#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
python "${EXP_DIR}/analysis/collect_scale_results.py" --results-dir segmentation_results --output-dir "$SUMMARY_DIR"
python "${EXP_DIR}/analysis/plot_scale_sensitivity.py" --summary-dir "$SUMMARY_DIR"
echo "[DONE] summaries and PNG plots saved under $SUMMARY_DIR"
