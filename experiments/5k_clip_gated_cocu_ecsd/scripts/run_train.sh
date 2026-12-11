#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
SEEDS="${SEEDS:-123}"
TRAIN_ARMS="${TRAIN_ARMS:-ecsd clip_t022}"
[[ "$(basename "$CONFIG")" == "vitb_mlp_infonce.yaml" ]] || {
  echo "CONFIG basename must be vitb_mlp_infonce.yaml so the original evaluator can resolve the weight." >&2
  exit 2
}
[[ -f "$OUT_DIR/audit_report.json" ]] || { echo "Run run_preprocess.sh first; missing $OUT_DIR/audit_report.json" >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 1; }
mkdir -p weights "$OUT_DIR/weights" "$OUT_DIR/config_snapshot"
if [[ ! -f "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml" ]]; then
  cp "$CONFIG" "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml"
  sha256sum "$CONFIG" > "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml.sha256"
else
  cmp "$CONFIG" "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml" || {
    echo "Training config changed for this RUN_TAG. Use a new RUN_TAG." >&2; exit 2;
  }
fi

for seed in $SEEDS; do
  for arm in $TRAIN_ARMS; do
    dataset="$OUT_DIR/datasets/${arm}_train.pth"
    [[ -s "$dataset" ]] || { echo "Missing dataset: $dataset" >&2; exit 1; }
    tag="${WEIGHT_TAG}_s${seed}_${arm}"
    weight_name="vitb_mlp_infonce_${tag}"
    root_weight="weights/${weight_name}.pth"
    saved_weight="$OUT_DIR/weights/${weight_name}.pth"
    donefile="$OUT_DIR/logs/train_s${seed}_${arm}.done"
    if [[ -s "$saved_weight" && "${SKIP_EXISTING:-0}" == "1" ]]; then
      echo "[SKIP] Existing experiment weight: $saved_weight"
      continue
    fi
    if [[ -e "$saved_weight" || -e "$root_weight" || -L "$root_weight" ]]; then
      echo "Refusing to overwrite an existing weight. Use a new RUN_TAG or inspect the old run." >&2
      exit 2
    fi
    echo "[TRAIN] seed=$seed arm=$arm"
    python experiments/full_mscoco14_ecsd/train_seeded.py \
      --model_config "$CONFIG" \
      --feature_name disentangled_self_attn \
      --text_features ann_feats \
      --train_dataset "$dataset" \
      --val_dataset "$OUT_DIR/datasets/raw_val.pth" \
      --optimizer Adam --scheduler linear --warmup 0 \
      --name_pedix "$tag" --seed "$seed" \
      2>&1 | tee "$OUT_DIR/logs/train_s${seed}_${arm}.log"
    [[ -s "$root_weight" ]] || { echo "Training did not create $root_weight" >&2; exit 1; }
    mv "$root_weight" "$saved_weight"
    touch "$donefile"
    echo "[TRAIN] saved isolated checkpoint: $saved_weight"
  done
done

echo "[DONE] Requested Talk2DINO training arms completed."
