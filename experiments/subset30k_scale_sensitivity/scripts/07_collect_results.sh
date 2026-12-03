#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
python "$EXP_DIR/analysis/collect_scale_results.py" --out-root "$OUTPUT_ROOT" --scales "$SCALES" --arms "$ARMS" --seeds "$SEEDS" --benchmarks "$BENCHMARKS" --pamr "$PAMR"
python "$EXP_DIR/analysis/plot_scale_sensitivity.py" --summary-dir "$OUTPUT_ROOT/summary"
