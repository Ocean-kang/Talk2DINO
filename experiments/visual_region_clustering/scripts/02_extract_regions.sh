#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
EXTRA=(); if [[ "${KEEP_DENSE:-0}" == 1 ]]; then EXTRA+=(--keep-dense); fi
run_stage regions --dino-batch-size "${DINO_BATCH_SIZE:-8}" --region-device "${REGION_DEVICE:-cuda}" \
 --spatial-weight "${SPATIAL_WEIGHT:-0.3}" --iterations "${KMEANS_ITERS:-20}" \
 --region-seed "${REGION_SEED:-123}" --cpu-threads "${CPU_THREADS:-2}" "${EXTRA[@]}"
