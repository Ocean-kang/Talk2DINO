#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$DIR/01_prepare.sh"
bash "$DIR/02_extract_regions.sh"
bash "$DIR/03_build_features.sh"
