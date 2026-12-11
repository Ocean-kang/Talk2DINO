#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/run_preprocess.sh"
bash "$HERE/run_train.sh"
bash "$HERE/run_seg_eval.sh"
