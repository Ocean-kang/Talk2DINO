#!/usr/bin/env bash
set -euo pipefail
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"
cd "$REPO_ROOT"
ENV_FILE="${ENV_FILE:-$EXP_DIR/configs/experiment.env}"
set -a
if [[ -f "$ENV_FILE" ]]; then source "$ENV_FILE"; fi
source "$EXP_DIR/configs/experiment.env.example"
set +a
SOURCE_DIR="$OUTPUT_ROOT/source"
WORK_DIR="$OUTPUT_ROOT/work"
PREP="$EXP_DIR/data/prepare_data.py"
SEEDED_TRAIN="experiments/full_mscoco14_ecsd/train_seeded.py"
require_file(){ [[ -f "$1" ]] || { echo "[ERROR] Missing: $1" >&2; exit 2; }; }
resolve_val_features(){
 if [[ -n "$VAL_FEATURES" ]]; then require_file "$VAL_FEATURES"; printf '%s\n' "$VAL_FEATURES"; return; fi
 for f in outputs/full_mscoco14_ecsd/work/raw_val.pth outputs/coco2014_b14/val.pth outputs/subset10k_scale_sensitivity/work/val_shared.pth; do
  if [[ -f "$f" ]]; then printf '%s\n' "$f"; return; fi
 done
 echo '[ERROR] Set VAL_FEATURES to your existing raw validation feature PTH' >&2; return 2
}
[[ "$TAG_PREFIX" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid TAG_PREFIX' >&2; exit 2; }
[[ "$PAMR" =~ ^(0|1|both)$ && "$SKIP_EXISTING" =~ ^[01]$ && "$KEEP_SUBSET_FEATURES" =~ ^[01]$ ]] || { echo 'Invalid PAMR/SKIP_EXISTING/KEEP_SUBSET_FEATURES' >&2; exit 2; }
for scale in $SCALES; do [[ "$scale" =~ ^([1-9]|[12][0-9]|30)k$ ]] || { echo "Invalid scale $scale" >&2; exit 2; }; done
for arm in $ARMS; do [[ "$arm" == raw || "$arm" == rich ]] || { echo "Invalid arm $arm" >&2; exit 2; }; done
for seed in $SEEDS; do [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed $seed" >&2; exit 2; }; done
mkdir -p "$OUTPUT_ROOT/logs"
