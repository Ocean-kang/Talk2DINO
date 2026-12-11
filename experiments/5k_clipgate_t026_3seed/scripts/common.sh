#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

EXP="experiments/5k_clipgate_t026_3seed"
SOURCE_EXP="${SOURCE_EXP:-experiments/5k_clip_gated_cocu_ecsd}"
SOURCE_RUN_TAG="${SOURCE_RUN_TAG:-clipgate_v1}"
SOURCE_OUT="${SOURCE_OUT:-$SOURCE_EXP/outputs/$SOURCE_RUN_TAG}"
INPUT_DIR="${INPUT_DIR:-$EXP/inputs/$SOURCE_RUN_TAG}"
RUN_TAG="${RUN_TAG:-t026_3seed}"
OUT_DIR="${OUT_DIR:-$EXP/outputs/$RUN_TAG}"
WEIGHT_TAG="${WEIGHT_TAG:-clipgate_t026_3seed}"

ARMS_DEFAULT="raw ecsd cocu_no_gate clip_t022 clip_t024 clip_t026"
BENCHMARKS_DEFAULT="voc20 context59 coco_stuff ade20k"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
PAMR="${PAMR:-0}"

mkdir -p "$OUT_DIR/logs" "$OUT_DIR/weights" "$OUT_DIR/config_snapshot"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

require_repo_file() {
  [[ -f "$1" ]] || { echo "Missing required repository file: $1" >&2; exit 1; }
}
