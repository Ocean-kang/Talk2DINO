#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
EXP="experiments/full_mscoco14_clip_gated_cocu_ecsd"
python - "$EXP/src" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
for path in root.rglob("*.py"):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
print("[VALIDATION] Python syntax PASS (no __pycache__ generated).")
PY
for f in "$EXP"/scripts/*.sh; do bash -n "$f"; done
for f in \
  experiments/5k_clip_gated_cocu_ecsd/src/clip_gate.py \
  experiments/5k_clip_gated_cocu_ecsd/src/select_captions.py \
  experiments/5k_clip_gated_cocu_ecsd/src/assemble_datasets.py \
  experiments/cocu_imagelevel_compare/build_curated_concepts.py \
  experiments/full_mscoco14_ecsd/build_raw_captions.py \
  experiments/full_mscoco14_ecsd/train_seeded.py \
  experiments/Caption_Head_Visualization/core.py; do
  [[ -f "$f" ]] || { echo "Missing required reusable repository module: $f" >&2; exit 1; }
done
echo "[VALIDATION] Python and Bash syntax PASS; all required reusable modules found."
