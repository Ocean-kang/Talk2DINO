#!/usr/bin/env bash
# From Talk2DINO root, with the original experiment environment active:
#   RUN=experiments/full_mscoco14_hcr_v4/run.sh
#   export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0 SEEDS=123 PAMR=0
#   bash "$RUN" test
# If outputs/full_mscoco14_hcr has work/ and seed123/weights/teacher.pth
# plus baseline_training.json, skip prepare and teacher. Otherwise:
#   COCO_ROOT=data/coco2014 bash "$RUN" prepare   # only if work/ is missing
#   bash "$RUN" teacher                          # train original W100
#   bash "$RUN" check
#   bash "$RUN" all
# To stage the run separately:
#   STOP_EPOCH=102 bash "$RUN" train             # optional pilot, both arms
#   bash "$RUN" train                            # resumes through 150
#   bash "$RUN" analyze                          # optional val head features
#   EVAL_EPOCHS="110 120 130 140 150" bash "$RUN" eval
#   bash "$RUN" summary
# ARMS=dynamic or ARMS=static restricts the run. Default runs both sequentially.
# OUT_DIR defaults to outputs/full_mscoco14_hcr_v4. Keep it fixed on resume.
# Only load trusted checkpoints. Do not run concurrent writers for one seed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -B -u experiments/full_mscoco14_hcr_v4/run.py "${1:-check}"
