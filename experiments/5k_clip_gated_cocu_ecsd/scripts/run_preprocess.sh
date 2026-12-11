#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
STAGE="${STAGE:-all}"

if [[ "$STAGE" == "all" && -f "$OUT_DIR/audit_report.json" && "${OVERWRITE:-0}" != "1" ]]; then
  echo "Completed preprocessing exists at $OUT_DIR. Use a new RUN_TAG or OVERWRITE=1." >&2
  exit 2
fi
[[ -f "$SOURCE_CAPTIONS" ]] || { echo "Missing raw-caption source: $SOURCE_CAPTIONS" >&2; exit 1; }
[[ -d "$DATA_DIR" ]] || { echo "Missing COCO image directory: $DATA_DIR" >&2; exit 1; }
[[ -f "$GALLERY" ]] || { echo "Missing CoCu exact gallery: $GALLERY" >&2; exit 1; }
[[ -f "$HOME/.cache/clip/ViT-B-16.pt" ]] || {
  echo "Missing OpenAI CLIP ViT-B/16 cache: $HOME/.cache/clip/ViT-B-16.pt" >&2
  echo "The existing CoCu extraction script uses the default ~/.cache/clip directory." >&2
  exit 1
}
if [[ "$DEVICE" == cuda* ]]; then
  python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
fi
case "$STAGE" in all|init|cocu|gate|select|dino|assemble) ;; *) echo "Invalid STAGE=$STAGE" >&2; exit 2;; esac

run_init() {
  extra=()
  [[ "${OVERWRITE:-0}" == "1" ]] && extra+=(--overwrite)
  python "$EXP/src/prepare_inputs.py" \
    --captions "$SOURCE_CAPTIONS" --images "$DATA_DIR" --gallery "$GALLERY" \
    --input-dir "$INPUT_DIR" --expected-images "$EXPECTED_IMAGES" \
    --limit "$LIMIT" --val-images "$VAL_IMAGES" --split-seed "$SPLIT_SEED" "${extra[@]}" \
    2>&1 | tee "$OUT_DIR/logs/prepare_inputs.log"
}

run_cocu() {
  mkdir -p "$OUT_DIR/cocu/cache"
  # This is a fresh extraction: new raw-only train gallery, new image/text
  # features, new neighbor retrieval and a new CoCu result file for this RUN_TAG.
  python experiments/cocu_imagelevel_compare/build_curated_concepts.py \
    --backend clip \
    --captions-json "$INPUT_DIR/train_coco.json" \
    --gallery "$INPUT_DIR/train_gallery.json" \
    --images-dir "$INPUT_DIR/images/train2014" \
    --output "$OUT_DIR/cocu/fresh_cocu_matches.json" \
    --cache-dir "$OUT_DIR/cocu/cache" \
    --clip-model ViT-B/16 --device "$DEVICE" \
    --top-k "$COCU_TOP_K" --num-curated "$COCU_TOP_CONCEPTS" \
    --exclude-self --overwrite \
    --image-batch "${COCU_IMAGE_BATCH:-128}" --text-batch "$CLIP_BATCH_SIZE" \
    2>&1 | tee "$OUT_DIR/logs/fresh_cocu.log"
}

run_gate() {
  python "$EXP/src/clip_gate.py" \
    --cocu "$OUT_DIR/cocu/fresh_cocu_matches.json" \
    --cache-dir "$OUT_DIR/cocu/cache" \
    --output "$OUT_DIR/clip_gate/clip_gate_scores.json" \
    --audit-csv "$OUT_DIR/clip_gate/manual_audit_candidates.csv" \
    --summary-csv "$OUT_DIR/clip_gate/clip_gate_summary.csv" \
    --thresholds $THRESHOLDS \
    --audit-images "${AUDIT_IMAGES:-100}" --audit-topk "${AUDIT_TOPK:-5}" \
    2>&1 | tee "$OUT_DIR/logs/clip_gate.log"
}

run_select() {
  python "$EXP/src/select_captions.py" \
    --input-dir "$INPUT_DIR" \
    --cocu "$OUT_DIR/cocu/fresh_cocu_matches.json" \
    --gate-scores "$OUT_DIR/clip_gate/clip_gate_scores.json" \
    --output-dir "$OUT_DIR/captions" \
    --ecsd-config experiments/5k_ecsd_v3/configs/default.json \
    --clip-cache "$CLIP_CACHE" \
    --embedding-cache "$OUT_DIR/clip_text_embedding_cache" \
    --device "$DEVICE" --batch-size "$CLIP_BATCH_SIZE" \
    --thresholds $THRESHOLDS \
    --max-concepts "$MAX_CONCEPTS" --max-selected "$MAX_SELECTED" \
    --min-utility-gain "$MIN_UTILITY_GAIN" \
    2>&1 | tee "$OUT_DIR/logs/select_captions.log"
}

run_dino() {
  mkdir -p "$OUT_DIR/features"
  if [[ ! -s "$OUT_DIR/features/dino.pth" || "${FORCE_DINO:-0}" == "1" || "${OVERWRITE:-0}" == "1" ]]; then
    python dino_extraction_v2.py \
      --ann_path "$INPUT_DIR/base.pth" \
      --data_dir "$INPUT_DIR/images" \
      --out_path "$OUT_DIR/features/dino.tmp.pth" \
      --model dinov2_vitb14_reg --resize_dim 448 --crop_dim 448 \
      --batch_size "$DINO_BATCH_SIZE" \
      --extract_avg_self_attn --extract_disentangled_self_attn \
      2>&1 | tee "$OUT_DIR/logs/dino_extraction.log"
    mv "$OUT_DIR/features/dino.tmp.pth" "$OUT_DIR/features/dino.pth"
  else
    echo "[DINO] Reusing this RUN_TAG's existing $OUT_DIR/features/dino.pth"
  fi
}

run_assemble() {
  ARMS="$(all_caption_arms)"
  python "$EXP/src/assemble_datasets.py" assemble \
    --input-dir "$INPUT_DIR" --output-dir "$OUT_DIR" --arms "$ARMS" \
    2>&1 | tee "$OUT_DIR/logs/assemble_datasets.log"
  for arm in $ARMS; do
    file="$OUT_DIR/datasets/${arm}_train.pth"
    python text_features_extraction.py --ann_path "$file" --out_path "$file" \
      --model ViT-B/16 --batch_size "$CLIP_BATCH_SIZE" \
      2>&1 | tee "$OUT_DIR/logs/clip_text_${arm}_train.log"
  done
  file="$OUT_DIR/datasets/raw_val.pth"
  python text_features_extraction.py --ann_path "$file" --out_path "$file" \
    --model ViT-B/16 --batch_size "$CLIP_BATCH_SIZE" \
    2>&1 | tee "$OUT_DIR/logs/clip_text_raw_val.log"
  python "$EXP/src/assemble_datasets.py" audit --output-dir "$OUT_DIR" \
    2>&1 | tee "$OUT_DIR/logs/dataset_audit.log"
}

case "$STAGE" in
  init) run_init ;;
  cocu) run_cocu ;;
  gate) run_gate ;;
  select) run_select ;;
  dino) run_dino ;;
  assemble) run_assemble ;;
  all)
    run_init
    run_cocu
    run_gate
    run_select
    run_dino
    run_assemble
    ;;
esac

echo "[DONE] CLIP-Gated CoCu-ECSD preprocessing stage '$STAGE' completed."
echo "Inputs : $INPUT_DIR"
echo "Outputs: $OUT_DIR"
