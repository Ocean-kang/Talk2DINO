#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_file "$SOURCE_DIR/source_images.pth"
[[ "$(realpath "$IMAGE_DIR")" == "$(realpath "$DATA_ROOT/train2014")" ]] || { echo 'IMAGE_DIR must resolve to DATA_ROOT/train2014' >&2; exit 2; }
out="$SOURCE_DIR/dino_30k.pth"
if [[ "$SKIP_EXISTING" == 1 && -f "$out" ]]; then echo "[SKIP] $out"; exit 0; fi
python dino_extraction_v2.py --ann_path "$SOURCE_DIR/source_images.pth" --data_dir "$DATA_ROOT" --model "$DINO_MODEL" --resize_dim "$DINO_RESIZE" --crop_dim "$DINO_CROP" --batch_size "$DINO_BATCH_SIZE" --extract_avg_self_attn --extract_disentangled_self_attn --out_path "$out.tmp.pth" 2>&1 | tee "$OUTPUT_ROOT/logs/extract_dino.log"
mv -f "$out.tmp.pth" "$out"
