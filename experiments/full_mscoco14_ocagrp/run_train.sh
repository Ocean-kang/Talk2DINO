#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-outputs/full_mscoco14_ocagrp}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work}"
BASE_TRAIN_PTH="${BASE_TRAIN_PTH:-outputs/full_mscoco14_ecsd/work/raw_train.pth}"
BASE_VAL_PTH="${BASE_VAL_PTH:-outputs/full_mscoco14_ecsd/work/raw_val.pth}"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
SEEDS="${SEEDS:-123}"
TRAIN_ARMS="${TRAIN_ARMS:-raw hybrid}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

TRAIN_ADAPTER="experiments/full_mscoco14_ecsd/train_seeded.py"
[[ -f "$TRAIN_ADAPTER" ]] || { echo "[ERROR] Missing reusable Talk2DINO full-data train adapter: $TRAIN_ADAPTER" >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "[ERROR] Missing config: $CONFIG" >&2; exit 1; }
[[ -f "$BASE_TRAIN_PTH" && -f "$BASE_VAL_PTH" ]] || { echo "[ERROR] Missing Raw full-data PTH inputs" >&2; exit 1; }
[[ -f "$WORK_DIR/hybrid_train.pth" && -f "$WORK_DIR/hybrid_val.pth" ]] || { echo "[ERROR] Missing Hybrid PTHs; run run_preprocess.sh first" >&2; exit 1; }

mkdir -p "$OUT_DIR/logs" "$OUT_DIR/config_snapshot" weights
cp "$CONFIG" "$OUT_DIR/config_snapshot/$(basename "$CONFIG")"
sha256sum "$CONFIG" > "$OUT_DIR/config_snapshot/$(basename "$CONFIG").sha256"

for seed in $SEEDS; do
  for arm in $TRAIN_ARMS; do
    case "$arm" in
      raw)
        train_file="$BASE_TRAIN_PTH"; val_file="$BASE_VAL_PTH"; feature_name="disentangled_self_attn" ;;
      hybrid)
        train_file="$WORK_DIR/hybrid_train.pth"; val_file="$WORK_DIR/hybrid_val.pth"; feature_name="object_hybrid" ;;
      *) echo "[ERROR] Unknown TRAIN_ARMS item: $arm (allowed: raw hybrid)" >&2; exit 2 ;;
    esac
    suffix="full14_s${seed}_${arm}"
    weight="weights/$(basename "$CONFIG" .yaml)_${suffix}.pth"
    log="$OUT_DIR/logs/train_s${seed}_${arm}.log"
    if [[ -f "$weight" && "$SKIP_EXISTING" == "1" && "${OVERWRITE:-0}" != "1" ]]; then
      echo "[SKIP] Existing checkpoint $weight"
      continue
    fi
    if [[ -f "$weight" && "${OVERWRITE:-0}" != "1" ]]; then
      echo "[ERROR] Refusing to overwrite $weight; set SKIP_EXISTING=1 or OVERWRITE=1" >&2
      exit 2
    fi
    echo "============================================================"
    echo "[TRAIN] seed=$seed arm=$arm feature=$feature_name"
    echo "train=$train_file"
    echo "val=$val_file"
    echo "============================================================"
    python "$TRAIN_ADAPTER" \
      --model_config "$CONFIG" \
      --feature_name "$feature_name" \
      --text_features ann_feats \
      --train_dataset "$train_file" \
      --val_dataset "$val_file" \
      --optimizer Adam --scheduler linear --warmup 0 \
      --name_pedix "$suffix" --seed "$seed" \
      2>&1 | tee "$log"
    [[ -f "$weight" ]] || { echo "[ERROR] Training did not create $weight" >&2; exit 1; }
  done
done

echo "[DONE] Full MSCOCO14 Raw Baseline / OC-AGRP Hybrid training completed."
