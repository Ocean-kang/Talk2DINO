#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for stage in 00_check_environment 01_build_source 02_extract_dino 03_build_features 04_build_nested_subsets; do bash "$HERE/$stage.sh"; done
