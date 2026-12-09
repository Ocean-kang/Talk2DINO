#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-outputs/subset5k_caption_diversity}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work}"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
WEIGHT_TAG="${WEIGHT_TAG:-subset5kdiv}"
TRAIN_ARMS="${TRAIN_ARMS:-raw rich rich_weaken rich_diversity diversity}"
SEEDS="${SEEDS:-123 456 789}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
OVERWRITE="${OVERWRITE:-0}"

if [[ ! -f "$CONFIG" ]]; then
  echo "[ERROR] Missing original Talk2DINO config: $CONFIG" >&2
  exit 1
fi
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/config_snapshot" weights
cp "$CONFIG" "$OUT_DIR/config_snapshot/$(basename "$CONFIG")"
sha256sum "$CONFIG" > "$OUT_DIR/config_snapshot/$(basename "$CONFIG").sha256"

read -r -a ARMS <<< "$TRAIN_ARMS"
read -r -a SEED_LIST <<< "$SEEDS"
for arm in "${ARMS[@]}"; do
  case "$arm" in raw|rich|rich_weaken|rich_diversity|diversity) ;; *)
    echo "[ERROR] Unknown arm: $arm" >&2; exit 1 ;;
  esac
  for seed in "${SEED_LIST[@]}"; do
    for split in train val; do
      if [[ ! -f "$WORK_DIR/${arm}_${split}.pth" ]]; then
        echo "[ERROR] Missing $WORK_DIR/${arm}_${split}.pth. Run run_preprocess.sh first." >&2
        exit 1
      fi
    done
  done
done

echo "============================================================"
echo "Original Talk2DINO train.py via runtime seed adapter"
echo "Config     : $CONFIG"
echo "Train arms : ${ARMS[*]}"
echo "Seeds      : ${SEED_LIST[*]}"
echo "Weight tag : $WEIGHT_TAG"
echo "============================================================"

for seed in "${SEED_LIST[@]}"; do
  for arm in "${ARMS[@]}"; do
    SUFFIX="${WEIGHT_TAG}_${arm}_s${seed}"
    WEIGHT_NAME="vitb_mlp_infonce_${SUFFIX}"
    WEIGHT_PATH="weights/${WEIGHT_NAME}.pth"
    LOG_PATH="$OUT_DIR/logs/train_${arm}_seed${seed}.log"

    if [[ -f "$WEIGHT_PATH" && "$SKIP_EXISTING" == "1" ]]; then
      echo "[SKIP] Existing checkpoint: $WEIGHT_PATH"
      continue
    fi
    if [[ -f "$WEIGHT_PATH" && "$OVERWRITE" != "1" ]]; then
      echo "[ERROR] Refusing to overwrite $WEIGHT_PATH. Set OVERWRITE=1 or SKIP_EXISTING=1." >&2
      exit 2
    fi

    echo
    echo "-------------------- TRAIN: ${arm} / seed ${seed} --------------------"
    python experiments/subset5k_caption_diversity/train_seeded.py \
      --seed "$seed" -- \
      --model_config "$CONFIG" \
      --feature_name disentangled_self_attn \
      --text_features ann_feats \
      --train_dataset "$WORK_DIR/${arm}_train.pth" \
      --val_dataset "$WORK_DIR/${arm}_val.pth" \
      --optimizer Adam \
      --scheduler linear \
      --warmup 0 \
      --name_pedix "$SUFFIX" \
      2>&1 | tee "$LOG_PATH"

    if [[ ! -f "$WEIGHT_PATH" ]]; then
      echo "[ERROR] Training ended without producing $WEIGHT_PATH" >&2
      exit 1
    fi
  done
done

echo "[DONE] Requested caption arms and seeds completed."
