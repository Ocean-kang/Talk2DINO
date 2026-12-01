#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
bash experiments/subset10k_scale_sensitivity/scripts/00_check_environment.sh
bash experiments/subset10k_scale_sensitivity/scripts/01_build_source.sh
bash experiments/subset10k_scale_sensitivity/scripts/02_extract_dino.sh
bash experiments/subset10k_scale_sensitivity/scripts/03_build_features.sh
bash experiments/subset10k_scale_sensitivity/scripts/04_build_nested_subsets.sh
