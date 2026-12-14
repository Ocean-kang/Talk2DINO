#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
python experiments/afhs_image_level/collect_results.py --root "${OUT_DIR:-outputs/afhs_image_level}"
