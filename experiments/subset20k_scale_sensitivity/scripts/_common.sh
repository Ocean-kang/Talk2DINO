#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EXP_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

ENV_FILE="${ENV_FILE:-${EXP_DIR}/configs/experiment.env}"
if [[ ! -f "$ENV_FILE" ]]; then
  ENV_FILE="${EXP_DIR}/configs/experiment.env.example"
fi
# shellcheck disable=SC1090
set -a
source "$ENV_FILE"
set +a

DATA_ROOT="${DATA_ROOT:-data/coco2014_subset_200k}"
JSON_PATH="${JSON_PATH:-${DATA_ROOT}/subset_20k_diversity.json}"
IMAGE_DIR="${IMAGE_DIR:-${DATA_ROOT}/train2014}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/subset20k_scale_sensitivity}"
SAMPLE_SEED="${SAMPLE_SEED:-2026}"
EXPECTED_IMAGES="${EXPECTED_IMAGES:-20000}"
SCALES="${SCALES:-10k 12k 14k 16k 18k 20k}"
ARMS="${ARMS:-raw rich}"
SEEDS="${SEEDS:-123 456 789}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/vitb_mlp_infonce.yaml}"
FEATURE_NAME="${FEATURE_NAME:-disentangled_self_attn}"
TEXT_FEATURES="${TEXT_FEATURES:-ann_feats}"
DINO_MODEL="${DINO_MODEL:-dinov2_vitb14_reg}"
DINO_RESIZE="${DINO_RESIZE:-448}"
DINO_CROP="${DINO_CROP:-448}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-64}"
CLIP_MODEL="${CLIP_MODEL:-ViT-B/16}"
CLIP_BATCH_SIZE="${CLIP_BATCH_SIZE:-256}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MASTER_PORT="${MASTER_PORT:-29617}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
PAMR="${PAMR:-0}"

SOURCE_DIR="${OUTPUT_ROOT}/source"
WORK_DIR="${OUTPUT_ROOT}/work"
SUMMARY_DIR="${OUTPUT_ROOT}/summary"
SOURCE_IMAGES="${SOURCE_DIR}/source_images.pth"
DINO_FEATURES="${SOURCE_DIR}/dino_20k.pth"
RAW_BASE="${SOURCE_DIR}/raw_20k_base.pth"
RICH_BASE="${SOURCE_DIR}/rich_20k_base.pth"
RAW_TEXT="${SOURCE_DIR}/raw_20k_text.pth"
RICH_TEXT="${SOURCE_DIR}/rich_20k_text.pth"

resolve_val_features() {
  if [[ -n "${VAL_FEATURES:-}" && -f "$VAL_FEATURES" ]]; then
    printf '%s\n' "$VAL_FEATURES"
    return 0
  fi
  local candidates=(
    "outputs/full_mscoco14_ecsd/work/raw_val.pth"
    "outputs/coco2014_b14/val.pth"
  )
  local p
  for p in "${candidates[@]}"; do
    if [[ -f "$p" ]]; then
      printf '%s\n' "$p"
      return 0
    fi
  done
  return 1
}

scale_to_count() {
  local s="$1"
  if [[ "$s" =~ ^([0-9]+)k$ ]]; then
    echo "$(( ${BASH_REMATCH[1]} * 1000 ))"
  else
    echo "Invalid scale: $s" >&2
    return 2
  fi
}

require_file() {
  [[ -f "$1" ]] || { echo "[ERROR] Required file not found: $1" >&2; exit 2; }
}
