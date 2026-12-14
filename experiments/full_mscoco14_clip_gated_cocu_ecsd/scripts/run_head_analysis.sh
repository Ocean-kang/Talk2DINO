#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
HEAD_SEED="${HEAD_SEED:-123}"
HEAD_ARMS="${HEAD_ARMS:-raw ecsd cocu_no_gate clip_t026}"
HEAD_DEVICE="${HEAD_DEVICE:-cuda}"
HEAD_SAMPLE_SIZE="${HEAD_SAMPLE_SIZE:-50}"
HEAD_SAMPLE_SEED="${HEAD_SAMPLE_SEED:-123}"
DATASET_ROOT="${DATASET_ROOT:-$OUT_DIR}"
HEAD_OUT="$OUT_DIR/head_analysis/seed_${HEAD_SEED}"
mkdir -p "$HEAD_OUT"

# Training-image 4x4 cross evaluation: isolates weight effect and caption effect.
python "$EXP/src/cross_head_eval.py" \
  --dataset-root "$DATASET_ROOT" --weights-dir "$OUT_DIR/weights" \
  --weight-tag "$WEIGHT_TAG" --config "${CONFIG:-configs/vitb_mlp_infonce.yaml}" \
  --weight-arms $HEAD_ARMS --caption-arms $HEAD_ARMS --split train \
  --feature-key disentangled_self_attn --seed "$HEAD_SEED" \
  --sample-size "$HEAD_SAMPLE_SIZE" --sample-seed "$HEAD_SAMPLE_SEED" \
  --device "$HEAD_DEVICE" --output "$HEAD_OUT/train_cross" \
  2>&1 | tee "$OUT_DIR/logs/head_analysis_train_seed${HEAD_SEED}.log"

# Held-out Val2014: same 50 Raw captions for every trained weight.
VAL_HEAD_ROOT="$HEAD_OUT/val_raw_dataset"
mkdir -p "$VAL_HEAD_ROOT/datasets"
python "$EXP/src/build_val_head_pth.py" \
  --dino-val "$OUT_DIR/features/dino_val.pth" \
  --raw-val "$OUT_DIR/datasets/raw_val.pth" \
  --output "$VAL_HEAD_ROOT/datasets/raw_train.pth" \
  2>&1 | tee "$OUT_DIR/logs/build_val_head_pth.log"
python "$EXP/src/cross_head_eval.py" \
  --dataset-root "$VAL_HEAD_ROOT" --weights-dir "$OUT_DIR/weights" \
  --weight-tag "$WEIGHT_TAG" --config "${CONFIG:-configs/vitb_mlp_infonce.yaml}" \
  --weight-arms $HEAD_ARMS --caption-arms raw --split train \
  --feature-key disentangled_self_attn --seed "$HEAD_SEED" \
  --sample-size "$HEAD_SAMPLE_SIZE" --sample-seed "$HEAD_SAMPLE_SEED" \
  --device "$HEAD_DEVICE" --output "$HEAD_OUT/val_raw" \
  2>&1 | tee "$OUT_DIR/logs/head_analysis_val_seed${HEAD_SEED}.log"
echo "[DONE] Head analyses: $HEAD_OUT/train_cross and $HEAD_OUT/val_raw"
