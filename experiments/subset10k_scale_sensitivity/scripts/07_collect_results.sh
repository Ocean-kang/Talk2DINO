#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PKG="experiments/subset10k_scale_sensitivity"
OUT_ROOT="${OUT_ROOT:-outputs/subset10k_scale_sensitivity}"
python "$PKG/analysis/collect_scale_results.py" --seg-results-dir "${SEG_RESULTS_DIR:-segmentation_results}" \
  --summary-dir "$OUT_ROOT/summary" --scales "${SCALES:-1k 2k 3k 4k 5k 6k 7k 8k 9k 10k}" \
  --seeds "${SEEDS:-123 456 789}" --benchmarks "${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
python "$PKG/analysis/plot_scale_sensitivity.py" --summary-dir "$OUT_ROOT/summary" \
  --benchmarks "${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
