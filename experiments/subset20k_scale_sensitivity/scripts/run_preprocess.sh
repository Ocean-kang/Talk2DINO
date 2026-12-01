#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for script in 00_check_environment.sh 01_build_source.sh 02_extract_dino.sh 03_build_features.sh 04_build_nested_subsets.sh; do
  echo "========== ${script} =========="
  bash "${SCRIPT_DIR}/${script}"
done
echo "[DONE] preprocessing complete"
