#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
stage=${1:-help}
case "$stage" in
  smoke) export SMOKE=1; for step in check diagnose prepare train head; do bash experiments/full_mscoco14_sha/run.sh "$step"; done; exit 0;;
  all) for step in check diagnose prepare train seg head summary; do bash experiments/full_mscoco14_sha/run.sh "$step"; done; exit 0;;
  check|diagnose|prepare|train|seg|head|summary) ;;
  *) echo 'bash experiments/full_mscoco14_sha/run.sh {check|smoke|diagnose|prepare|train|seg|head|summary|all}'; exit 2;;
esac
tag=${TAG:-default}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ && "${SMOKE:-0}" =~ ^[01]$ ]] || exit 2
out="outputs/full_mscoco14_sha/$tag"
if [[ ${SMOKE:-0} == 1 ]]; then out="$out/smoke"; else out="$out/full"; fi
export SHA_OUT="$PWD/$out"
export MPLCONFIGDIR="$SHA_OUT/.mpl"
mkdir -p "$SHA_OUT/logs"
python -B experiments/full_mscoco14_sha/experiment.py "$stage" 2>&1 | tee -a "$SHA_OUT/logs/$stage.log"
