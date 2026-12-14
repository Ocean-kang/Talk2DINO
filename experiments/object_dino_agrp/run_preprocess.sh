#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATA_DIR="${DATA_DIR:-data/coco2014_subset_50k}"
CAPTIONS="${CAPTIONS:-${DATA_DIR}/5k_diversity.json}"
CAPTION_FIELD="${CAPTION_FIELD:-raw_captions}"
WORK_DIR="${WORK_DIR:-outputs/object_dino_agrp/work}"
EXPECTED_IMAGES="${EXPECTED_IMAGES:-5000}"
VAL_IMAGES="${VAL_IMAGES:-500}"
SPLIT_SEED="${SPLIT_SEED:-123}"
CLIP_BATCH_SIZE="${CLIP_BATCH_SIZE:-256}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-1}"
DINO_DEVICE="${DINO_DEVICE:-cuda}"
DINO_REPO="${DINO_REPO:-facebookresearch/dinov2}"
DINO_HUB_SOURCE="${DINO_HUB_SOURCE:-github}"
MODES="${MODES:-baseline qkv_last final_top6 distributed_q distributed_k distributed_v distributed_qkv hybrid}"
SAVE_MAPS="${SAVE_MAPS:-1}"

if [[ ! -f "$CAPTIONS" ]]; then
  echo "[ERROR] Caption JSON not found: $CAPTIONS" >&2
  echo "Set CAPTIONS=/path/to/5k_diversity.json" >&2
  exit 1
fi
mkdir -p "$WORK_DIR" "$WORK_DIR/discovery"
if [[ "${FORCE_ALL:-0}" == "1" ]]; then
  rm -f "$WORK_DIR/base_text.pth" "$WORK_DIR/all_features.pth" "$WORK_DIR/all_features.meta.json"
  rm -rf "$WORK_DIR/discovery" "$WORK_DIR/arms"
fi
if [[ "${FORCE_CLIP:-0}" == "1" || "${FORCE_DISCOVERY:-0}" == "1" ]]; then
  FORCE_REGIONS=1
fi

echo "============================================================"
echo "Object-DINO-inspired Talk2DINO OC-AGRP preprocessing"
echo "Root      : $ROOT"
echo "Captions  : $CAPTIONS ($CAPTION_FIELD)"
echo "Images    : $DATA_DIR"
echo "Work      : $WORK_DIR"
echo "Modes     : $MODES"
echo "============================================================"

python -m experiments.object_dino_agrp.prepare init \
  --captions "$CAPTIONS" --images "$DATA_DIR" --work "$WORK_DIR" \
  --caption-field "$CAPTION_FIELD" --expected-images "$EXPECTED_IMAGES" \
  --captions-per-image 5 --val-images "$VAL_IMAGES" --split-seed "$SPLIT_SEED"

if [[ ! -f "$WORK_DIR/base_text.pth" || "${FORCE_CLIP:-0}" == "1" ]]; then
  echo "[CLIP] Extracting original CLIP ViT-B/16 caption features..."
  python text_features_extraction.py \
    --ann_path "$WORK_DIR/base.pth" \
    --out_path "$WORK_DIR/base_text.pth" \
    --model ViT-B/16 --batch_size "$CLIP_BATCH_SIZE"
else
  echo "[CLIP] Reusing $WORK_DIR/base_text.pth"
fi

if [[ ! -f "$WORK_DIR/discovery/head_discovery.json" || "${FORCE_DISCOVERY:-0}" == "1" ]]; then
  echo "[DISCOVERY] Per-image Q/K/V clustering on training images only..."
  python -m experiments.object_dino_agrp.extract_discovery \
    --base "$WORK_DIR/base.pth" \
    --image-root "$WORK_DIR/images" \
    --val-ids "$WORK_DIR/val_ids.json" \
    --out "$WORK_DIR/discovery/head_discovery.json" \
    --device "$DINO_DEVICE" --image-size 448 --batch-size "$DINO_BATCH_SIZE" \
    --num-clusters 12 --top-k 12 --final-top-k 6 \
    --kmeans-seed 42 --n-init 10 --iters 1 \
    --hub-source "$DINO_HUB_SOURCE" --dinov2-repo "$DINO_REPO"
else
  echo "[DISCOVERY] Reusing $WORK_DIR/discovery/head_discovery.json"
fi

if [[ ! -f "$WORK_DIR/all_features.pth" || "${FORCE_REGIONS:-0}" == "1" ]]; then
  echo "[REGION] Extracting final patch tokens and pooling selected Object-DINO maps..."
  MAP_ARGS=()
  if [[ "$SAVE_MAPS" == "1" ]]; then MAP_ARGS+=(--save-maps); fi
  python -m experiments.object_dino_agrp.extract_regions \
    --base-text "$WORK_DIR/base_text.pth" \
    --image-root "$WORK_DIR/images" \
    --discovery "$WORK_DIR/discovery/head_discovery.json" \
    --out "$WORK_DIR/all_features.pth" \
    --device "$DINO_DEVICE" --image-size 448 --batch-size "$DINO_BATCH_SIZE" \
    --iters 1 --modes "$MODES" \
    --hub-source "$DINO_HUB_SOURCE" --dinov2-repo "$DINO_REPO" \
    "${MAP_ARGS[@]}"
else
  echo "[REGION] Reusing $WORK_DIR/all_features.pth"
fi

python -m experiments.object_dino_agrp.prepare assemble \
  --features "$WORK_DIR/all_features.pth" --work "$WORK_DIR" --modes "$MODES"
python -m experiments.object_dino_agrp.prepare audit \
  --work "$WORK_DIR" --modes "$MODES" --captions-per-image 5

echo "[DONE] Feature extraction, assembly, and audit complete."
