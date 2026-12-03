#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
python "$PREP" source --json-path "$JSON_PATH" --image-dir "$IMAGE_DIR" --out-root "$OUTPUT_ROOT" --sample-seed "$SAMPLE_SEED" --expected-images "$EXPECTED_IMAGES" --skip-existing "$SKIP_EXISTING"
