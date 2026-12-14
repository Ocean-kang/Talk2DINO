#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PKG="$ROOT/experiments/5k_clip_gated_cocu_ecsd"
python -m compileall -q "$PKG/src"
for script in "$PKG"/scripts/*.sh; do bash -n "$script"; done
python -m json.tool "$PKG/configs/default.json" >/dev/null
python -m json.tool "$PKG/PACKAGE_MANIFEST.json" >/dev/null
PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}" python -m unittest discover -s "$PKG/tests" -p 'test_*.py' -v
echo "[validate] Python, Bash, JSON and embedding-coverage tests passed. No GPU run was performed."
