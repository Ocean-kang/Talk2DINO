#!/usr/bin/env bash
# From the repository root: bash experiments/full_mscoco14_hcr_v5/run.sh check
# Existing HCR-v1: check -> train -> eval -> analyze, or just all.
# New run: prepare -> baseline -> mine -> all. Optional: student (random V1).
# ARMS="ft lowlr"  SEEDS=123  PAMR=0  EVAL_EPOCHS=150
# For the matched-step Raw control: ARMS=rawstep bash .../run.sh train
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" -B -u experiments/full_mscoco14_hcr_v5/run.py "$@"
