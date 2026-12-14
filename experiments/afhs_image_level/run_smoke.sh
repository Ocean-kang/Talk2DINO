#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
SMOKE_OUT="${SMOKE_OUT:-outputs/afhs_image_level/smoke}"
DATA_DIR="${DATA_DIR:-data/coco2014_subset_50k}"
CAPTIONS="${CAPTIONS:-${DATA_DIR}/5k_diversity.json}"
MAX_IMAGES="${MAX_IMAGES:-64}"
VAL_IMAGES="${VAL_IMAGES:-8}"
SMOKE_EVAL="${SMOKE_EVAL:-1}"

python -m unittest discover -s experiments/afhs_image_level/tests -v
OUT_DIR="$SMOKE_OUT" WORK_DIR="$SMOKE_OUT/work" DATA_DIR="$DATA_DIR" CAPTIONS="$CAPTIONS" \
  MAX_IMAGES="$MAX_IMAGES" EXPECTED_IMAGES="$MAX_IMAGES" VAL_IMAGES="$VAL_IMAGES" \
  DINO_BATCH_SIZE=4 CLIP_BATCH_SIZE=32 \
  bash experiments/afhs_image_level/run_preprocess.sh
python -m experiments.afhs_image_level.trainer \
  --train "$SMOKE_OUT/work/raw_train.pth" --val "$SMOKE_OUT/work/raw_val.pth" \
  --out-dir "$SMOKE_OUT" --methods E0 E1 E2 E3 E4 --seeds 123 \
  --epochs 2 --batch-size-images 4 --workers 0 --device "${DEVICE:-cuda}" \
  2>&1 | tee "$SMOKE_OUT/logs/smoke_training.log"
python -m experiments.afhs_image_level.analyze_heads \
  --val "$SMOKE_OUT/work/raw_val.pth" --val-ids "$SMOKE_OUT/work/val_ids.json" \
  --weights-dir "$SMOKE_OUT/checkpoints" --seed 123 --num-images "$VAL_IMAGES" \
  --device "${HEAD_DEVICE:-${DEVICE:-cuda}}" --out-dir "$SMOKE_OUT/head_analysis/seed_123" \
  2>&1 | tee "$SMOKE_OUT/logs/smoke_head_analysis.log"
if [[ "$SMOKE_EVAL" == "1" ]]; then
  OUT_DIR="$SMOKE_OUT" EVAL_METHODS="E0 E1 E2 E3 E4" EVAL_SEEDS="123" \
    BENCHMARKS="${SMOKE_BENCHMARKS:-voc20}" PAMR=0 \
    bash experiments/afhs_image_level/run_seg_eval.sh
fi
OUT_DIR="$SMOKE_OUT" bash experiments/afhs_image_level/run_summary.sh
echo "[SMOKE DONE] Inspect $SMOKE_OUT/audit_report.json, checkpoints, logs and head_analysis/"
