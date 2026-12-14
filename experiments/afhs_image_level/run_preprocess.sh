#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT_DIR="${OUT_DIR:-outputs/afhs_image_level}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work}"
DATA_DIR="${DATA_DIR:-data/coco2014_subset_50k}"
CAPTIONS="${CAPTIONS:-${DATA_DIR}/5k_diversity.json}"
MAX_IMAGES="${MAX_IMAGES:-0}"
EXPECTED_IMAGES="${EXPECTED_IMAGES:-0}"
VAL_IMAGES="${VAL_IMAGES:-500}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-8}"
CLIP_BATCH_SIZE="${CLIP_BATCH_SIZE:-256}"

if [[ ! -f "$CAPTIONS" ]]; then
  echo "[ERROR] Caption JSON not found: $CAPTIONS" >&2
  echo "Set CAPTIONS=/path/to/COCO14_JSON. Required field: raw_captions (five per image)." >&2
  exit 1
fi
mkdir -p "$WORK_DIR" "$OUT_DIR/logs"
PREP_ARGS=(--captions "$CAPTIONS" --images "$DATA_DIR" --work "$WORK_DIR" --max-images "$MAX_IMAGES")
if [[ "$EXPECTED_IMAGES" != "0" ]]; then PREP_ARGS+=(--expected-images "$EXPECTED_IMAGES"); fi

echo "[AFHS] Raw-caption-only preprocessing"
echo "[AFHS] output=$OUT_DIR work=$WORK_DIR images=$DATA_DIR captions=$CAPTIONS"
python experiments/afhs_image_level/prepare.py init "${PREP_ARGS[@]}"
if [[ ! -f "$WORK_DIR/dino.pth" || "${FORCE_DINO:-0}" == "1" ]]; then
  python dino_extraction_v2.py \
    --ann_path "$WORK_DIR/base.pth" --data_dir "$WORK_DIR/images" \
    --out_path "$WORK_DIR/dino.pth" --model dinov2_vitb14_reg \
    --resize_dim 448 --crop_dim 448 --batch_size "$DINO_BATCH_SIZE" \
    --extract_avg_self_attn --extract_disentangled_self_attn \
    2>&1 | tee "$OUT_DIR/logs/dino_extraction.log"
else
  echo "[DINO] Reusing $WORK_DIR/dino.pth"
fi
ASSEMBLE_ARGS=(--captions "$CAPTIONS" --work "$WORK_DIR" --seed 123 --val-images "$VAL_IMAGES" --max-images "$MAX_IMAGES")
if [[ "$EXPECTED_IMAGES" != "0" ]]; then ASSEMBLE_ARGS+=(--expected-images "$EXPECTED_IMAGES"); fi
python experiments/afhs_image_level/prepare.py assemble "${ASSEMBLE_ARGS[@]}"
for split in train val; do
  FILE="$WORK_DIR/raw_${split}.pth"
  python text_features_extraction.py --ann_path "$FILE" --out_path "$FILE" \
    --model ViT-B/16 --batch_size "$CLIP_BATCH_SIZE" \
    2>&1 | tee "$OUT_DIR/logs/clip_${split}.log"
done
python experiments/afhs_image_level/prepare.py audit --work "$WORK_DIR" \
  2>&1 | tee "$OUT_DIR/logs/data_audit.log"
echo "[DONE] AFHS Raw Caption features ready under $WORK_DIR"
