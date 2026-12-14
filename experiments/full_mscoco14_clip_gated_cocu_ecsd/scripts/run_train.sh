#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
SEEDS="${SEEDS:-123}"
TRAIN_ARMS="${TRAIN_ARMS:-raw ecsd cocu_no_gate clip_t026}"
DATASET_ROOT="${DATASET_ROOT:-$OUT_DIR}"
[[ -f "$DATASET_ROOT/audit_report.json" ]] || { echo "Missing dataset audit: $DATASET_ROOT/audit_report.json; run preprocessing first" >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 1; }
mkdir -p weights "$OUT_DIR/weights" "$OUT_DIR/config_snapshot"
if [[ ! -f "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml" ]]; then
  cp "$CONFIG" "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml"
  sha256sum "$CONFIG" > "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml.sha256"
else
  cmp "$CONFIG" "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml" || { echo "Config changed for this RUN_TAG; use a new RUN_TAG" >&2; exit 2; }
fi
for seed in $SEEDS; do
  for arm in $TRAIN_ARMS; do
    dataset="$DATASET_ROOT/datasets/${arm}_train.pth"
    [[ -s "$dataset" ]] || { echo "Missing train dataset: $dataset" >&2; exit 1; }
    tag="${WEIGHT_TAG}_s${seed}_${arm}"
    weight_name="vitb_mlp_infonce_${tag}"
    root_weight="$ROOT/weights/${weight_name}.pth"
    saved_weight="$OUT_DIR/weights/${weight_name}.pth"
    if [[ -s "$saved_weight" && "${SKIP_EXISTING:-0}" == "1" ]]; then echo "[SKIP] $saved_weight"; continue; fi
    if [[ -e "$root_weight" || -L "$root_weight" || -e "$saved_weight" ]]; then
      if [[ "${OVERWRITE:-0}" != "1" ]]; then echo "Refusing to overwrite $weight_name; use SKIP_EXISTING=1 or a new RUN_TAG" >&2; exit 2; fi
      rm -f "$root_weight" "$saved_weight"
    fi
    echo "[TRAIN] seed=$seed arm=$arm"
    python "$FULL_ECSD/train_seeded.py" --model_config "$CONFIG" \
      --feature_name disentangled_self_attn --text_features ann_feats \
      --train_dataset "$dataset" --val_dataset "$DATASET_ROOT/datasets/raw_val.pth" \
      --optimizer Adam --scheduler linear --warmup 0 --name_pedix "$tag" --seed "$seed" \
      2>&1 | tee "$OUT_DIR/logs/train_s${seed}_${arm}.log"
    [[ -s "$root_weight" ]] || { echo "Training did not create $root_weight" >&2; exit 1; }
    mv "$root_weight" "$saved_weight"
    echo "[TRAIN] checkpoint isolated at $saved_weight"
  done
done
echo "[DONE] Requested Talk2DINO training runs completed."
