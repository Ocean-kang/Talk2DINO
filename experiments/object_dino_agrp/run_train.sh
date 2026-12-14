#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-outputs/object_dino_agrp}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work}"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
WEIGHT_TAG="${WEIGHT_TAG:-ocagrp}"
TRAIN_MODES="${TRAIN_MODES:-baseline distributed_qkv}"
SEEDS="${SEEDS:-123}"
DEVICE="${DEVICE:-cuda}"

if [[ "$TRAIN_MODES" == "all" ]]; then
  TRAIN_MODES="baseline qkv_last final_top6 distributed_q distributed_k distributed_v distributed_qkv hybrid"
fi
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/config_snapshot" weights
cp "$CONFIG" "$OUT_DIR/config_snapshot/$(basename "$CONFIG")"
sha256sum "$CONFIG" > "$OUT_DIR/config_snapshot/$(basename "$CONFIG").sha256"

feature_for_mode() {
  case "$1" in
    baseline) echo "disentangled_self_attn" ;;
    qkv_last) echo "object_qkv_last" ;;
    final_top6) echo "object_final_top6" ;;
    distributed_q) echo "object_distributed_q" ;;
    distributed_k) echo "object_distributed_k" ;;
    distributed_v) echo "object_distributed_v" ;;
    distributed_qkv) echo "object_distributed_qkv" ;;
    hybrid) echo "object_hybrid" ;;
    *) echo "[ERROR] Unknown mode: $1" >&2; exit 2 ;;
  esac
}

for mode in $TRAIN_MODES; do
  feature_name="$(feature_for_mode "$mode")"
  for split in train val; do
    file="$WORK_DIR/arms/$mode/${mode}_${split}.pth"
    [[ -f "$file" ]] || { echo "[ERROR] Missing $file. Run run_preprocess.sh first." >&2; exit 1; }
  done
done

for mode in $TRAIN_MODES; do
  feature_name="$(feature_for_mode "$mode")"
  for seed in $SEEDS; do
    suffix="${WEIGHT_TAG}_${mode}_s${seed}"
    weight="weights/$(basename "$CONFIG" .yaml)_${suffix}.pth"
    log="$OUT_DIR/logs/train_${mode}_s${seed}.log"
    if [[ -f "$weight" && "${OVERWRITE:-0}" != "1" ]]; then
      echo "[SKIP] Existing $weight (set OVERWRITE=1 to replace)"
      continue
    fi
    echo "---------------- TRAIN mode=$mode seed=$seed feature=$feature_name ----------------"
    python -m experiments.object_dino_agrp.train_seeded \
      --config "$CONFIG" \
      --train "$WORK_DIR/arms/$mode/${mode}_train.pth" \
      --val "$WORK_DIR/arms/$mode/${mode}_val.pth" \
      --feature-name "$feature_name" \
      --weight-suffix "$suffix" --seed "$seed" --device "$DEVICE" \
      --optimizer Adam --scheduler linear --warmup 0 \
      2>&1 | tee "$log"
    [[ -f "$weight" ]] || { echo "[ERROR] Training did not create $weight" >&2; exit 1; }
  done
done

python experiments/object_dino_agrp/collect_results.py \
  --root "$OUT_DIR" --weight-tag "$WEIGHT_TAG" \
  --modes "$TRAIN_MODES" --seeds "$SEEDS" --benchmarks "voc20 context59 coco_stuff ade20k"
echo "[DONE] Training complete."
