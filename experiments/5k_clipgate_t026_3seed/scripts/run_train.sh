#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

TRAIN_SEEDS="${TRAIN_SEEDS:-456 789}"
TRAIN_ARMS="${TRAIN_ARMS:-$ARMS_DEFAULT}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
OVERWRITE_INCOMPLETE="${OVERWRITE_INCOMPLETE:-0}"

python "$EXP/src/check_inputs.py" --input-dir "$INPUT_DIR" --config "$CONFIG"
require_repo_file experiments/full_mscoco14_ecsd/train_seeded.py
require_repo_file "$CONFIG"

SNAPSHOT="$INPUT_DIR/provenance/vitb_mlp_infonce.yaml"
if [[ ! -f "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml" ]]; then
  cp "$SNAPSHOT" "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml"
  sha256sum "$SNAPSHOT" > "$OUT_DIR/config_snapshot/source_config.sha256"
fi
cmp "$CONFIG" "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml" || {
  echo "Training config differs from the Seed-123 source config. Aborting." >&2
  exit 2
}

mkdir -p weights "$OUT_DIR/weights" "$OUT_DIR/logs"

for seed in $TRAIN_SEEDS; do
  if [[ "$seed" == "123" && "${ALLOW_RETRAIN_SEED123:-0}" != "1" ]]; then
    echo "Seed 123 is imported from the completed v2 run. Set ALLOW_RETRAIN_SEED123=1 only if intentional." >&2
    exit 2
  fi
  for arm in $TRAIN_ARMS; do
    case "$arm" in raw|ecsd|cocu_no_gate|clip_t022|clip_t024|clip_t026) ;;
      *) echo "Unsupported arm: $arm" >&2; exit 2 ;;
    esac
    dataset="$INPUT_DIR/datasets/${arm}_train.pth"
    [[ -s "$dataset" ]] || { echo "Missing dataset: $dataset" >&2; exit 1; }

    tag="${WEIGHT_TAG}_s${seed}_${arm}"
    weight_name="vitb_mlp_infonce_${tag}"
    root_weight="weights/${weight_name}.pth"
    saved_weight="$OUT_DIR/weights/${weight_name}.pth"
    log_file="$OUT_DIR/logs/train_s${seed}_${arm}.log"
    donefile="$OUT_DIR/logs/train_s${seed}_${arm}.done"

    if [[ -s "$saved_weight" && "$SKIP_EXISTING" == "1" ]]; then
      echo "[SKIP] existing weight: $saved_weight"
      continue
    fi
    if [[ -e "$saved_weight" || -e "$root_weight" || -L "$root_weight" ]]; then
      echo "Refusing to overwrite existing weight: $saved_weight or $root_weight" >&2
      exit 2
    fi
    if [[ -e "$log_file" && "$OVERWRITE_INCOMPLETE" != "1" ]]; then
      echo "Log exists but weight is absent: $log_file. Inspect it or set OVERWRITE_INCOMPLETE=1." >&2
      exit 2
    fi
    rm -f "$donefile"
    echo "[TRAIN] seed=$seed arm=$arm"
    python experiments/full_mscoco14_ecsd/train_seeded.py \
      --model_config "$CONFIG" \
      --feature_name disentangled_self_attn \
      --text_features ann_feats \
      --train_dataset "$dataset" \
      --val_dataset "$INPUT_DIR/datasets/raw_val.pth" \
      --optimizer Adam --scheduler linear --warmup 0 \
      --name_pedix "$tag" --seed "$seed" \
      2>&1 | tee "$log_file"

    [[ -s "$root_weight" ]] || { echo "Training did not create $root_weight" >&2; exit 1; }
    mv "$root_weight" "$saved_weight"
    touch "$donefile"
    echo "[TRAIN] isolated checkpoint: $saved_weight"
  done
done

echo "[DONE] Requested training seeds and arms completed."
