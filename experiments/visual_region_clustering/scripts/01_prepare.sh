#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_stage prepare --data-dir "$DATA_DIR" --captions "$CAPTIONS" --caption-field "$CAPTION_FIELD" \
 --expected-images "${EXPECTED_IMAGES:-5000}" --val-images "${VAL_IMAGES:-500}" \
 --split-seed "${SPLIT_SEED:-123}" --analysis-images "${ANALYSIS_IMAGES:-50}" --shard-size "${SHARD_SIZE:-500}"
