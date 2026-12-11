#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EXP="$ROOT/experiments/5k_clipgate_t026_3seed"
python -m compileall -q "$EXP/src"
for script in "$EXP"/scripts/*.sh; do bash -n "$script"; done
python -m json.tool "$EXP/configs/ablation.json" >/dev/null
echo "[validate] Python, Bash and JSON syntax checks passed."
