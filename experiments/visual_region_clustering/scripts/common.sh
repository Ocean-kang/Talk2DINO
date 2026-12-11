#!/usr/bin/env bash
# Source from a stage script. All paths relative to repository root unless absolute.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PKG="$ROOT/experiments/visual_region_clustering"
PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-outputs/visual_region_clustering}"
CAPTION_TAG="${CAPTION_TAG:-raw}"
DATA_DIR="${DATA_DIR:-data/coco2014_subset_50k}"
CAPTIONS="${CAPTIONS:-$DATA_DIR/5k_rich_diversity.json}"
CAPTION_FIELD="${CAPTION_FIELD:-raw_captions}"
SEEDS="${SEEDS:-123}"
VERSIONS="${VERSIONS:-V1 V2 V3 V4 V5}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
read -r -a SEED_ARGS <<< "$SEEDS"
read -r -a VERSION_ARGS <<< "$VERSIONS"
read -r -a BENCH_ARGS <<< "$BENCHMARKS"
COMMON=(--out-root "$OUT_ROOT" --caption-tag "$CAPTION_TAG")
SKIP_ARGS=(); if [[ "${SKIP_EXISTING:-0}" == 1 ]]; then SKIP_ARGS+=(--skip-existing); fi
run_stage(){ "$PYTHON" -u "$PKG/pipeline.py" "$@" "${COMMON[@]}"; }
