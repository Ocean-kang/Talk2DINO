#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bash "$EXP/scripts/run_preprocess.sh"
bash "$EXP/scripts/run_train.sh"
bash "$EXP/scripts/run_seg_eval.sh"
bash "$EXP/scripts/run_head_analysis.sh"
