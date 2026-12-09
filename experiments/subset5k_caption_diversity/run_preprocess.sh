#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATA_DIR="${DATA_DIR:-data/coco2014_subset_50k}"
CAPTIONS="${CAPTIONS:-${DATA_DIR}/5k_diversity.json}"
FIELD_MAP="${FIELD_MAP:-experiments/subset5k_caption_diversity/configs/caption_fields.json}"
WORK_DIR="${WORK_DIR:-outputs/subset5k_caption_diversity/work}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-8}"
CLIP_BATCH_SIZE="${CLIP_BATCH_SIZE:-256}"
SPLIT_SEED="${SPLIT_SEED:-123}"
VAL_IMAGES="${VAL_IMAGES:-500}"
EXPECTED_IMAGES="${EXPECTED_IMAGES:-5000}"
EXTRACT_SELF_ATTN_MAPS="${EXTRACT_SELF_ATTN_MAPS:-0}"

if [[ ! -f "$CAPTIONS" ]]; then
  echo "[ERROR] Caption JSON not found: $CAPTIONS" >&2
  echo "Set CAPTIONS=/absolute/path/to/5k_diversity.json" >&2
  exit 1
fi
if [[ ! -f "$FIELD_MAP" ]]; then
  echo "[ERROR] Caption field map not found: $FIELD_MAP" >&2
  exit 1
fi

mkdir -p "$WORK_DIR"
echo "============================================================"
echo "Talk2DINO Subset5K Caption Diversity preprocessing"
echo "Repository : $ROOT"
echo "Data root  : $DATA_DIR"
echo "Captions   : $CAPTIONS"
echo "Field map  : $FIELD_MAP"
echo "Work dir   : $WORK_DIR"
echo "============================================================"

python experiments/subset5k_caption_diversity/prepare.py init \
  --captions "$CAPTIONS" \
  --field-map "$FIELD_MAP" \
  --images "$DATA_DIR" \
  --work "$WORK_DIR" \
  --expected-images "$EXPECTED_IMAGES"

if [[ -n "${DINO_FEATURES:-}" ]]; then
  if [[ ! -f "$DINO_FEATURES" ]]; then
    echo "[ERROR] DINO_FEATURES does not exist: $DINO_FEATURES" >&2
    exit 1
  fi
  if [[ "${FORCE_DINO:-0}" == "1" ]]; then
    echo "[ERROR] Do not combine DINO_FEATURES with FORCE_DINO=1." >&2
    exit 1
  fi
  if [[ -e "$WORK_DIR/dino.pth" || -L "$WORK_DIR/dino.pth" ]]; then
    if [[ "$(readlink -f "$WORK_DIR/dino.pth")" != "$(readlink -f "$DINO_FEATURES")" ]]; then
      echo "[ERROR] $WORK_DIR/dino.pth already exists and points elsewhere." >&2
      echo "Remove it manually or use a fresh WORK_DIR." >&2
      exit 1
    fi
  else
    ln -s "$(readlink -f "$DINO_FEATURES")" "$WORK_DIR/dino.pth"
  fi
  echo "[DINO] Reusing external feature file: $DINO_FEATURES"
elif [[ ! -f "$WORK_DIR/dino.pth" || "${FORCE_DINO:-0}" == "1" ]]; then
  if [[ -L "$WORK_DIR/dino.pth" ]]; then
    rm "$WORK_DIR/dino.pth"
  fi
  echo "[DINO] Extracting shared DINOv2 ViT-B/14-reg features once..."
  DINO_EXTRA_ARGS=()
  if [[ "$EXTRACT_SELF_ATTN_MAPS" == "1" ]]; then
    DINO_EXTRA_ARGS+=(--extract_self_attn_maps)
  fi
  python dino_extraction_v2.py \
    --ann_path "$WORK_DIR/base.pth" \
    --data_dir "$WORK_DIR/images" \
    --out_path "$WORK_DIR/dino.pth" \
    --model dinov2_vitb14_reg \
    --resize_dim 448 \
    --crop_dim 448 \
    --batch_size "$DINO_BATCH_SIZE" \
    --extract_avg_self_attn \
    --extract_disentangled_self_attn \
    "${DINO_EXTRA_ARGS[@]}"
else
  echo "[DINO] Reusing existing $WORK_DIR/dino.pth"
fi

python experiments/subset5k_caption_diversity/prepare.py assemble \
  --captions "$CAPTIONS" \
  --field-map "$FIELD_MAP" \
  --work "$WORK_DIR" \
  --split-seed "$SPLIT_SEED" \
  --val-images "$VAL_IMAGES" \
  --expected-images "$EXPECTED_IMAGES"

echo "[CLIP] Extracting ViT-B/16 text features for five caption arms..."
for arm in raw rich rich_weaken rich_diversity diversity; do
  for split in train val; do
    FILE="$WORK_DIR/${arm}_${split}.pth"
    python text_features_extraction.py \
      --ann_path "$FILE" \
      --out_path "$FILE" \
      --model ViT-B/16 \
      --batch_size "$CLIP_BATCH_SIZE"
  done
done

python experiments/subset5k_caption_diversity/prepare.py audit \
  --work "$WORK_DIR" \
  --expected-images "$EXPECTED_IMAGES" \
  --val-images "$VAL_IMAGES"

echo "[DONE] Preprocessing and data audit completed."
