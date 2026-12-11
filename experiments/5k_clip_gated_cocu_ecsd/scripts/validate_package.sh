#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PKG="$ROOT/experiments/5k_clip_gated_cocu_ecsd"
python -m compileall -q "$PKG/src"
for script in "$PKG"/scripts/*.sh; do bash -n "$script"; done
python -m json.tool "$PKG/configs/default.json" >/dev/null
python -m json.tool "$PKG/PACKAGE_MANIFEST.json" >/dev/null
echo "[validate] Python, Bash and JSON syntax checks passed. No GPU run was performed."
