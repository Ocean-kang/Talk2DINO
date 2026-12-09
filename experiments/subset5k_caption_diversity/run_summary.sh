#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

python experiments/subset5k_caption_diversity/collect_results.py \
  --root "${OUT_DIR:-outputs/subset5k_caption_diversity}" \
  --seg-root "${SEG_OUT:-outputs/subset5k_caption_diversity/segmentation}" \
  --seg-results-dir "${SEG_RESULTS_DIR:-segmentation_results}" \
  --weight-tag "${WEIGHT_TAG:-subset5kdiv}" \
  --seeds "${EVAL_SEEDS:-123 456 789}" \
  --arms "${EVAL_ARMS:-raw rich rich_weaken rich_diversity diversity}" \
  --benchmarks "${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
