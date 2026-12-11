#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

python -m compileall -q "$EXP/src"
for script in "$EXP"/scripts/*.sh; do bash -n "$script"; done
python -m json.tool "$EXP/configs/ablation.json" >/dev/null
python "$EXP/src/check_inputs.py" --input-dir "$INPUT_DIR" --config "$CONFIG"

python - "$OUT_DIR" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]) / "segmentation" / "pamr0" / "seed_123"
arms = ["raw", "ecsd", "cocu_no_gate", "clip_t022", "clip_t024", "clip_t026"]
benches = ["voc20", "context59", "coco_stuff", "ade20k"]
missing = [str(root/a/b/"result.json") for a in arms for b in benches if not (root/a/b/"result.json").is_file()]
if missing:
    raise SystemExit("Seed-123 import incomplete:\n" + "\n".join(missing))
print("[validate] Seed-123 baseline results present (24/24).")
PY

require_repo_file experiments/full_mscoco14_ecsd/train_seeded.py
require_repo_file src/open_vocabulary_segmentation/main.py
echo "[validate] package, inputs, source training adapter and evaluator are ready."
