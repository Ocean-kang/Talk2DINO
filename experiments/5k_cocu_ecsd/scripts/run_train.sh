#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
CONFIG="${CONFIG:-configs/vitb_mlp_infonce.yaml}"
[[ "$(basename "$CONFIG")" == vitb_mlp_infonce.yaml ]] || { echo 'CONFIG basename must be vitb_mlp_infonce.yaml to match evaluator.' >&2; exit 2; }
[[ -f "$WORK_DIR/audit_report.json" ]] || { echo 'Run preprocessing first' >&2; exit 1; }
mkdir -p weights "$OUT_DIR/config_snapshot"
if [[ -f "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml" ]]; then
  cmp "$CONFIG" "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml" || { echo 'Config changed; use another RUN_TAG' >&2; exit 2; }
else cp "$CONFIG" "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml"; fi
python - "$WORK_DIR/audit_report.json" $ARMS <<'PY'
import sys,json,hashlib,pathlib
p=pathlib.Path(sys.argv[1]);r=json.loads(p.read_text()); assert r['status']=='ok'
for key in ['raw_val']+[arm+'_train' for arm in sys.argv[2:]]:
    assert key in r['datasets'], f'{key} not audited'
    h=hashlib.sha256()
    with (p.parent/(key+'.pth')).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    assert h.hexdigest()==r['datasets'][key]['sha256'], f'{key} changed after audit' 
PY
for seed in $SEEDS; do
  [[ "$seed" =~ ^[0-9]+$ ]] || exit 2
  for arm in $ARMS; do
    tag="${WEIGHT_TAG}_s${seed}_${arm}"
    weight="weights/vitb_mlp_infonce_${tag}.pth"
    donefile="$OUT_DIR/logs/train_s${seed}_${arm}.done"
    if [[ -e "$weight" ]]; then
      if [[ "${SKIP_EXISTING:-0}" == 1 && -f "$donefile" ]]; then echo "Skip $weight"; continue; fi
      echo "Existing weight $weight; use a new RUN_TAG (or SKIP_EXISTING=1 for completed runs)." >&2; exit 2
    fi
    python experiments/full_mscoco14_ecsd/train_seeded.py --model_config "$CONFIG" --feature_name disentangled_self_attn --text_features ann_feats --train_dataset "$WORK_DIR/${arm}_train.pth" --val_dataset "$WORK_DIR/raw_val.pth" --optimizer Adam --scheduler linear --warmup 0 --seed "$seed" --name_pedix "$tag" 2>&1 | tee "$OUT_DIR/logs/train_s${seed}_${arm}.log"
    [[ -s "$weight" ]] || { echo "Missing trained weight $weight" >&2; exit 1; }
    touch "$donefile"
  done
done
