#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash experiments/head_spatial_coverage/run.sh COCO_IMAGE_ROOT [options]' >&2
    exit 2
fi
IMAGE_ROOT="$1"
shift
export PYTHONDONTWRITEBYTECODE=1
python -B -m experiments.head_spatial_coverage.run --image-root "$IMAGE_ROOT" "$@"
