#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_stage train --config "${CONFIG:-configs/vitb_mlp_infonce.yaml}" --seeds "${SEED_ARGS[@]}" --versions "${VERSION_ARGS[@]}" "${SKIP_ARGS[@]}"
