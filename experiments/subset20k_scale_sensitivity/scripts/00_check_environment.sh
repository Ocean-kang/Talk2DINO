#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

for f in train.py dino_extraction_v2.py text_features_extraction.py "$MODEL_CONFIG"; do require_file "$f"; done
require_file "$JSON_PATH"
[[ -d "$IMAGE_DIR" ]] || { echo "[ERROR] image directory not found: $IMAGE_DIR" >&2; exit 2; }
for f in \
  src/open_vocabulary_segmentation/main.py \
  src/open_vocabulary_segmentation/configs/voc/dinotext_voc_vitb_mlp_infonce.yml \
  src/open_vocabulary_segmentation/configs/context/dinotext_context_vitb_mlp_infonce.yml \
  src/open_vocabulary_segmentation/configs/stuff/dinotext_stuff_vitb_mlp_infonce.yml \
  src/open_vocabulary_segmentation/configs/ade/dinotext_ade_vitb_mlp_infonce.yml; do require_file "$f"; done
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available(): print("CUDA device:", torch.cuda.get_device_name(0))
PY
if VAL_PATH="$(resolve_val_features)"; then echo "Validation features: $VAL_PATH"; else echo "[WARN] Validation feature file not auto-detected. Set VAL_FEATURES before training."; fi
echo "[OK] Talk2DINO repository and Subset20K inputs look present."
