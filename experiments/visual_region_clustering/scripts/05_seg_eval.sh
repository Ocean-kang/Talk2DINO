#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_stage eval --pamr "${PAMR:-0}" --master-port "${MASTER_PORT:-29617}" --nproc "${NPROC_PER_NODE:-1}" \
 --seeds "${SEED_ARGS[@]}" --versions "${VERSION_ARGS[@]}" --benchmarks "${BENCH_ARGS[@]}" "${SKIP_ARGS[@]}"
