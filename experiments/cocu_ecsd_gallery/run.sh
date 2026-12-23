#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
scale="${SCALE:-5k}"
tag="${RUN_TAG:-v1}"
stage="${1:-check}"
[[ "$scale" =~ ^(5k|full|smoke)$ && "$tag" =~ ^[a-zA-Z0-9_-]+$ && "$stage" =~ ^[a-z]+$ ]] || exit 2
out="outputs/cocu_ecsd_gallery/$scale/$tag"
mkdir -p "$out/logs"
python -B experiments/cocu_ecsd_gallery/run.py "$stage" "$scale" 2>&1 | tee -a "$out/logs/$stage.log"
