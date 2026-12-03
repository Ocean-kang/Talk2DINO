#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for f in "$HERE"/scripts/*.sh "$HERE"/tests/*.sh; do bash -n "$f"; done
python -m py_compile "$HERE"/data/*.py "$HERE"/analysis/*.py "$HERE"/tests/*.py
python "$HERE/tests/smoke_test.py"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
OUTPUT_ROOT="$TMP" SCALES='1k 30k' PAMR=both bash -c 'source "$1"; [[ "$SCALES" == "1k 30k" && "$PAMR" == both && "$EXPECTED_IMAGES" == 30000 ]]' _ "$HERE/scripts/_common.sh"
echo '[PASS] shell configuration overrides'
