#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
for arm in raw rich; do
 base="$SOURCE_DIR/${arm}_base.pth"; out="$SOURCE_DIR/${arm}_text.pth"; require_file "$base"
 if [[ "$SKIP_EXISTING" == 1 && -f "$out" ]]; then echo "[SKIP] $out"; continue; fi
 python text_features_extraction.py --ann_path "$base" --out_path "$out.tmp.pth" --model "$CLIP_MODEL" --batch_size "$CLIP_BATCH_SIZE" 2>&1 | tee "$OUTPUT_ROOT/logs/extract_clip_${arm}.log"
 mv -f "$out.tmp.pth" "$out"
done
