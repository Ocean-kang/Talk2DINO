#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/prepare_inputs.sh"
bash "$HERE/import_seed123.sh"
bash "$HERE/validate.sh"
bash "$HERE/run_train.sh"
bash "$HERE/run_eval.sh"
bash "$HERE/collect.sh"
