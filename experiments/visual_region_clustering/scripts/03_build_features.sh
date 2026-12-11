#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_stage build --clip-batch-size "${CLIP_BATCH_SIZE:-256}"
