#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PKG="experiments/subset10k_scale_sensitivity"
DATA_ROOT="${DATA_ROOT:-data/coco2014_subset_100k}"
OUT_ROOT="${OUT_ROOT:-outputs/subset10k_scale_sensitivity}"
WORK="$OUT_ROOT/full_features"
mkdir -p "$WORK" "$OUT_ROOT/logs"
[[ -f "$OUT_ROOT/source/rich_train_base.pth" && -f "$WORK/dino_train.pth" ]] || { echo "[ERROR] Run source and DINO stages first." >&2; exit 1; }
if [[ "${REBUILD_FEATURE_BASES:-0}" == "1" || ! -f "$WORK/full_raw_train_no_clip.pth" || ! -f "$WORK/full_rich_train_no_clip.pth" ]]; then
  python "$PKG/data/prepare_data.py" assemble-features --dino-train "$WORK/dino_train.pth" \
    --rich-base "$OUT_ROOT/source/rich_train_base.pth" --out-dir "$WORK"
else
  echo "[REUSE] Existing Raw/Rich feature bases found. Set REBUILD_FEATURE_BASES=1 to rebuild."
fi
for arm in raw rich; do
  file="$WORK/full_${arm}_train_no_clip.pth"
  if [[ "${FORCE_CLIP:-0}" == "1" ]] || ! python "$PKG/data/prepare_data.py" check-clip --file "$file" >/dev/null 2>&1; then
    echo "[CLIP] Extracting text features: $file"
    python text_features_extraction.py --ann_path "$file" --out_path "$file" --model ViT-B/16 \
      --batch_size "${CLIP_BATCH_SIZE:-256}" 2>&1 | tee "$OUT_ROOT/logs/clip_${arm}_train.log"
  fi
  python "$PKG/data/prepare_data.py" check-clip --file "$file"
done

# Reuse a previously extracted official Val2014 feature file whenever possible.
VAL_SOURCE="${VAL_FEATURES:-}"
if [[ -z "$VAL_SOURCE" ]]; then
  for candidate in \
    outputs/full_mscoco14_ecsd/work/raw_val.pth \
    outputs/full_mscoco14_ecsd/work/val_shared.pth \
    outputs/ecsd_scale_sensitivity/full_features/val_shared.pth \
    outputs/ecsd_scale_sensitivity/work/val_shared.pth \
    outputs/coco2014_b14/val.pth \
    outputs/coco2014_b14/val_raw.pth; do
    if [[ -f "$candidate" ]]; then VAL_SOURCE="$candidate"; break; fi
  done
fi
if [[ -n "$VAL_SOURCE" && -f "$VAL_SOURCE" ]]; then
  python "$PKG/data/prepare_data.py" prepare-val --source "$VAL_SOURCE" --out "$WORK/val_shared.pth"
  if ! python "$PKG/data/prepare_data.py" check-clip --file "$WORK/val_shared.pth" >/dev/null 2>&1; then
    python text_features_extraction.py --ann_path "$WORK/val_shared.pth" --out_path "$WORK/val_shared.pth" \
      --model ViT-B/16 --batch_size "${CLIP_BATCH_SIZE:-256}" \
      2>&1 | tee "$OUT_ROOT/logs/clip_val.log"
  fi
  python "$PKG/data/prepare_data.py" check-clip --file "$WORK/val_shared.pth"
else
  COCO_ROOT="${COCO_ROOT:-coco}"
  VAL_ANN="${COCO_VAL_ANN:-$COCO_ROOT/annotations/captions_val2014.json}"
  if [[ -f "$VAL_ANN" && -d "$COCO_ROOT/val2014" ]]; then
    echo "[VAL] No reusable Val2014 feature file found; extracting the shared validation features."
    python "$PKG/data/prepare_data.py" build-val-base --annotations "$VAL_ANN" \
      --image-dir "$COCO_ROOT/val2014" --out "$WORK/val_base.pth"
    python dino_extraction_v2.py --ann_path "$WORK/val_base.pth" --data_dir "$COCO_ROOT" \
      --out_path "$WORK/val_dino.pth" --model dinov2_vitb14_reg --resize_dim 448 --crop_dim 448 \
      --batch_size "${DINO_BATCH_SIZE:-8}" --extract_avg_self_attn \
      2>&1 | tee "$OUT_ROOT/logs/dino_val.log"
    cp "$WORK/val_dino.pth" "$WORK/val_shared.pth"
    python text_features_extraction.py --ann_path "$WORK/val_shared.pth" --out_path "$WORK/val_shared.pth" \
      --model ViT-B/16 --batch_size "${CLIP_BATCH_SIZE:-256}" \
      2>&1 | tee "$OUT_ROOT/logs/clip_val.log"
  else
    echo "[ERROR] No usable Val2014 feature file found. Set VAL_FEATURES=/path/to/val_features.pth, or provide COCO_ROOT with val2014/ and annotations/captions_val2014.json." >&2
    exit 1
  fi
fi

echo "[DONE] Raw/Rich train and shared Val2014 features are ready under $WORK"
