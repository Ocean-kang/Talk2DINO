#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
for f in "$JSON_PATH" "$MODEL_CONFIG" "$SEEDED_TRAIN" train.py dino_extraction_v2.py text_features_extraction.py src/open_vocabulary_segmentation/main.py; do require_file "$f"; done
[[ -d "$IMAGE_DIR" ]] || { echo "Missing image directory: $IMAGE_DIR" >&2; exit 2; }
# The upstream COCO extractor constructs DATA_ROOT/train2014/file_name.
[[ "$(realpath "$IMAGE_DIR")" == "$(realpath "$DATA_ROOT/train2014")" ]] || { echo 'IMAGE_DIR must resolve to DATA_ROOT/train2014' >&2; exit 2; }
resolve_val_features
python - <<'PY'
import torch, clip, yaml
print('torch:',torch.__version__,'CUDA:',torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:',torch.cuda.get_device_name(0))
PY
