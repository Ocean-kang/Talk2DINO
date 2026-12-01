#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PKG="experiments/subset10k_scale_sensitivity"
DATA_ROOT="${DATA_ROOT:-data/coco2014_subset_100k}"
JSON="${CAPTION_JSON:-$DATA_ROOT/10k_rich_diversity.json}"
IMAGE_DIR="${IMAGE_DIR:-$DATA_ROOT/train2014}"
required=(train.py configs/vitb_mlp_infonce.yaml dino_extraction_v2.py text_features_extraction.py src/dataset.py src/train_util.py experiments/full_mscoco14_ecsd/train_seeded.py src/open_vocabulary_segmentation/main.py "$PKG/data/prepare_data.py")
for f in "${required[@]}"; do [[ -f "$f" ]] || { echo "[ERROR] Missing repository file: $f" >&2; exit 1; }; done
[[ -f "$JSON" ]] || { echo "[ERROR] Missing caption JSON: $JSON" >&2; exit 1; }
[[ -d "$IMAGE_DIR" ]] || { echo "[ERROR] Missing image directory: $IMAGE_DIR" >&2; exit 1; }
CLIP_CACHE="${CLIP_CACHE:-$HOME/.cache/clip}"
[[ -f "$CLIP_CACHE/ViT-B-16.pt" || -f "$CLIP_CACHE/ViT-B-16.pth" ]] || { echo "[ERROR] CLIP ViT-B/16 weights not found in $CLIP_CACHE" >&2; exit 1; }
python - <<'PY'
import torch
print('[ENV] torch:', torch.__version__)
print('[ENV] CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
 print('[ENV] GPU:', torch.cuda.get_device_name(0))
PY
mkdir -p outputs/subset10k_scale_sensitivity/{logs,config_snapshot}
git rev-parse HEAD > outputs/subset10k_scale_sensitivity/config_snapshot/repository_commit.txt 2>/dev/null || true
sha256sum configs/vitb_mlp_infonce.yaml > outputs/subset10k_scale_sensitivity/config_snapshot/training_config.sha256
python "$PKG/data/prepare_data.py" build-source --input "$JSON" --out-dir /tmp/subset10k_scale_check --expected-images 10000 --skip-image-check
rm -rf /tmp/subset10k_scale_check
echo "[PASS] environment and 10k caption schema check passed."
