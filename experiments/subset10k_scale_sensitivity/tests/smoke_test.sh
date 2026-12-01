#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python -m py_compile experiments/subset10k_scale_sensitivity/data/prepare_data.py \
  experiments/subset10k_scale_sensitivity/analysis/collect_scale_results.py \
  experiments/subset10k_scale_sensitivity/analysis/plot_scale_sensitivity.py
python experiments/subset10k_scale_sensitivity/data/prepare_data.py build-source \
  --input "${CAPTION_JSON:-data/coco2014_subset_100k/10k_rich_diversity.json}" \
  --out-dir /tmp/subset10k_scale_sensitivity_smoke --expected-images 10000 --skip-image-check
python - <<'PY'
import json, torch
p='/tmp/subset10k_scale_sensitivity_smoke'
x=json.load(open(p+'/source_manifest.json'))
assert x['num_images']==10000
assert x['raw_caption_normalization']['raw_images_with_six_captions']==27
raw=torch.load(p+'/raw_train_base.pth',map_location='cpu',weights_only=False)
rich=torch.load(p+'/rich_train_base.pth',map_location='cpu',weights_only=False)
assert len(raw['images'])==10000 and len(rich['images'])==10000
assert len(raw['annotations'])==50000 and len(rich['annotations'])==50000
print('[PASS] 10k source schema smoke test')
PY
rm -rf /tmp/subset10k_scale_sensitivity_smoke
