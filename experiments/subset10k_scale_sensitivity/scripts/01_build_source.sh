#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PKG="experiments/subset10k_scale_sensitivity"
DATA_ROOT="${DATA_ROOT:-data/coco2014_subset_100k}"
JSON="${CAPTION_JSON:-$DATA_ROOT/10k_rich_diversity.json}"
IMAGE_DIR="${IMAGE_DIR:-$DATA_ROOT/train2014}"
OUT="${OUT_ROOT:-outputs/subset10k_scale_sensitivity}/source"
if [[ -f "$OUT/raw_train_base.pth" || -f "$OUT/rich_train_base.pth" ]]; then
  [[ "${OVERWRITE_SOURCE:-0}" == "1" ]] || { echo "[ERROR] Source outputs exist; set OVERWRITE_SOURCE=1 to rebuild." >&2; exit 2; }
  rm -f "$OUT/raw_train_base.pth" "$OUT/rich_train_base.pth" "$OUT/source_manifest.json"
fi
python "$PKG/data/prepare_data.py" build-source --input "$JSON" --image-dir "$IMAGE_DIR" --out-dir "$OUT" --expected-images 10000 --filename-template 'COCO_train2014_{image_id:012d}.jpg'
