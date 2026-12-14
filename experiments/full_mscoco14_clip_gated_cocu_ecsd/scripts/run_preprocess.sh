#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
STAGE="${STAGE:-all}"
cp "$EXP/configs/default.json" "$OUT_DIR/config_snapshot/experiment_default.json"
sha256sum "$EXP/configs/default.json" > "$OUT_DIR/config_snapshot/experiment_default.json.sha256"

for f in "$TRAIN_ANN" "$VAL_ANN" "$COCO_ROOT/train2014" "$COCO_ROOT/val2014" "$GALLERY"; do
  [[ -e "$f" ]] || { echo "[ERROR] Missing COCO input: $f" >&2; exit 1; }
done
[[ -f "$HOME/.cache/clip/ViT-B-16.pt" ]] || {
  echo "[ERROR] Missing OpenAI CLIP ViT-B/16 cache: $HOME/.cache/clip/ViT-B-16.pt (the existing CoCu extractor uses the default OpenAI CLIP cache path)" >&2
  exit 1
}
if [[ "$DEVICE" == cuda* ]]; then python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'; fi
case "$STAGE" in all|init|cocu|gate|select|dino|assemble) ;; *) echo "Invalid STAGE=$STAGE" >&2; exit 2;; esac

build_raw() {
  if [[ -n "${RAW_TRAIN_SOURCE:-}" || -n "${RAW_VAL_SOURCE:-}" ]]; then
    [[ -f "${RAW_TRAIN_SOURCE:-}" && -f "${RAW_VAL_SOURCE:-}" ]] || { echo "Set both RAW_TRAIN_SOURCE and RAW_VAL_SOURCE" >&2; exit 1; }
    mkdir -p "$RAW_DIR"
    cp "$RAW_TRAIN_SOURCE" "$RAW_TRAIN"
    cp "$RAW_VAL_SOURCE" "$RAW_VAL"
  elif [[ "${REBUILD_RAW:-0}" == "1" || ! -s "$RAW_TRAIN" || ! -s "$RAW_VAL" ]]; then
    mkdir -p "$RAW_DIR"
    python "$FULL_ECSD/build_raw_captions.py" \
      --train-annotations "$TRAIN_ANN" --val-annotations "$VAL_ANN" --output-dir "$RAW_DIR" \
      2>&1 | tee "$OUT_DIR/logs/build_raw.log"
  else
    echo "[RAW] Reusing existing output snapshot: $RAW_DIR"
  fi
}

run_init() {
  if [[ -s "$INPUT_DIR/input_manifest.json" && "${SKIP_EXISTING:-0}" == "1" && "${OVERWRITE:-0}" != "1" ]]; then
    echo "[SKIP] Input snapshot exists: $INPUT_DIR"; return
  fi
  extra=(); [[ "${OVERWRITE:-0}" == "1" ]] && extra+=(--overwrite)
  python "$EXP/src/prepare_full_inputs.py" \
    --raw-train "$RAW_TRAIN" --raw-val "$RAW_VAL" \
    --train-annotations "$TRAIN_ANN" --val-annotations "$VAL_ANN" \
    --gallery "$GALLERY" --input-dir "$INPUT_DIR" \
    --expected-train-images "$EXPECTED_TRAIN_IMAGES" --expected-val-images "$EXPECTED_VAL_IMAGES" \
    --limit-train "$LIMIT_TRAIN" --limit-val "$LIMIT_VAL" "${extra[@]}" \
    2>&1 | tee "$OUT_DIR/logs/prepare_inputs.log"
}

run_cocu() {
  local output="$OUT_DIR/cocu/fresh_cocu_matches.json"
  if [[ -s "$output" && "${SKIP_EXISTING:-0}" == "1" && "${OVERWRITE:-0}" != "1" ]]; then echo "[SKIP] CoCu output exists"; return; fi
  mkdir -p "$OUT_DIR/cocu/cache"
  python experiments/cocu_imagelevel_compare/build_curated_concepts.py \
    --backend clip --captions-json "$INPUT_DIR/train_coco.json" \
    --gallery "$INPUT_DIR/train_gallery.json" --images-dir "$COCO_ROOT/train2014" \
    --output "$output" --cache-dir "$OUT_DIR/cocu/cache" \
    --clip-model ViT-B/16 --device "$DEVICE" --top-k "$COCU_TOP_K" \
    --num-curated "$COCU_TOP_CONCEPTS" --exclude-self --overwrite \
    --image-batch "${COCU_IMAGE_BATCH:-128}" --text-batch "$CLIP_BATCH_SIZE" \
    2>&1 | tee "$OUT_DIR/logs/fresh_cocu.log"
}

run_gate() {
  local output="$OUT_DIR/clip_gate/clip_gate_scores.json"
  if [[ -s "$output" && "${SKIP_EXISTING:-0}" == "1" && "${OVERWRITE:-0}" != "1" ]]; then echo "[SKIP] Gate scores exist"; return; fi
  python "$BASE_GATE/src/clip_gate.py" \
    --cocu "$OUT_DIR/cocu/fresh_cocu_matches.json" --cache-dir "$OUT_DIR/cocu/cache" \
    --output "$output" --audit-csv "$OUT_DIR/clip_gate/manual_audit_candidates.csv" \
    --summary-csv "$OUT_DIR/clip_gate/clip_gate_summary.csv" \
    --thresholds $THRESHOLDS --audit-images "${AUDIT_IMAGES:-200}" --audit-topk "${AUDIT_TOPK:-5}" \
    2>&1 | tee "$OUT_DIR/logs/clip_gate.log"
}

run_select() {
  if [[ -s "$OUT_DIR/captions/selected_captions.json" && "${SKIP_EXISTING:-0}" == "1" && "${OVERWRITE:-0}" != "1" ]]; then echo "[SKIP] Caption selection exists"; return; fi
  python "$BASE_GATE/src/select_captions.py" \
    --input-dir "$INPUT_DIR" --cocu "$OUT_DIR/cocu/fresh_cocu_matches.json" \
    --gate-scores "$OUT_DIR/clip_gate/clip_gate_scores.json" \
    --output-dir "$OUT_DIR/captions" \
    --ecsd-config experiments/5k_ecsd_v3/configs/default.json \
    --clip-cache "$CLIP_CACHE" --embedding-cache "$OUT_DIR/clip_text_embedding_cache" \
    --device "$DEVICE" --batch-size "$CLIP_BATCH_SIZE" --thresholds $THRESHOLDS \
    --max-concepts "$MAX_CONCEPTS" --max-selected "$MAX_SELECTED" \
    --min-utility-gain "$MIN_UTILITY_GAIN" \
    2>&1 | tee "$OUT_DIR/logs/select_captions.log"
}

run_dino() {
  if [[ -s "$OUT_DIR/features/dino.pth" && "${SKIP_EXISTING:-0}" == "1" && "${OVERWRITE:-0}" != "1" ]]; then echo "[SKIP] Merged DINO features exist"; return; fi
  mkdir -p "$OUT_DIR/features"
  for split in train val; do
    if [[ "$split" == train ]]; then base="$INPUT_DIR/base_train.pth"; source="$DINO_TRAIN_SOURCE"; feature="disentangled_self_attn"; else base="$INPUT_DIR/base_val.pth"; source="$DINO_VAL_SOURCE"; feature="avg_self_attn_out"; fi
    target="$OUT_DIR/features/dino_${split}.pth"
    if [[ -s "$target" && "${SKIP_EXISTING:-0}" == "1" && "${OVERWRITE:-0}" != "1" ]]; then echo "[DINO] Reusing $target"; continue; fi
    if [[ "${REUSE_DINO:-1}" == "1" && -s "$source" ]]; then
      echo "[DINO] Validating/reusing $source"
      python "$FULL_ECSD/prepare.py" reuse-dino --base "$base" --source "$source" --out "$target" --required-feature "$feature" \
        2>&1 | tee "$OUT_DIR/logs/dino_${split}_reuse.log"
    else
      echo "[DINO] Extracting $split features"
      python dino_extraction_v2.py --ann_path "$base" --data_dir "$COCO_ROOT" --out_path "$target" \
        --model dinov2_vitb14_reg --resize_dim 448 --crop_dim 448 --batch_size "$DINO_BATCH_SIZE" \
        --extract_avg_self_attn --extract_disentangled_self_attn \
        2>&1 | tee "$OUT_DIR/logs/dino_${split}.log"
    fi
  done
  python "$EXP/src/merge_dino.py" --train "$OUT_DIR/features/dino_train.pth" \
    --val "$OUT_DIR/features/dino_val.pth" --input-dir "$INPUT_DIR" --output "$OUT_DIR/features/dino.pth" \
    2>&1 | tee "$OUT_DIR/logs/merge_dino.log"
}

run_assemble() {
  local arms; arms="$(all_caption_arms)"
  python "$BASE_GATE/src/assemble_datasets.py" assemble --input-dir "$INPUT_DIR" --output-dir "$OUT_DIR" --arms "$arms" \
    2>&1 | tee "$OUT_DIR/logs/assemble_datasets.log"
  for arm in $arms; do
    local file="$OUT_DIR/datasets/${arm}_train.pth"
    if [[ "${SKIP_EXISTING:-0}" == "1" ]] && python "$FULL_ECSD/prepare.py" check-clip --file "$file" >/dev/null 2>&1; then
      echo "[CLIP] Reusing ann_feats: $file"
    else
      python text_features_extraction.py --ann_path "$file" --out_path "$file" --model ViT-B/16 --batch_size "$CLIP_BATCH_SIZE" \
        2>&1 | tee "$OUT_DIR/logs/clip_text_${arm}_train.log"
    fi
  done
  local val_file="$OUT_DIR/datasets/raw_val.pth"
  if [[ "${SKIP_EXISTING:-0}" != "1" ]] || ! python "$FULL_ECSD/prepare.py" check-clip --file "$val_file" >/dev/null 2>&1; then
    python text_features_extraction.py --ann_path "$val_file" --out_path "$val_file" --model ViT-B/16 --batch_size "$CLIP_BATCH_SIZE" \
      2>&1 | tee "$OUT_DIR/logs/clip_text_raw_val.log"
  fi
  python "$BASE_GATE/src/assemble_datasets.py" audit --output-dir "$OUT_DIR" \
    2>&1 | tee "$OUT_DIR/logs/dataset_audit.log"
}

case "$STAGE" in
  init) build_raw; run_init ;;
  cocu) run_cocu ;;
  gate) run_gate ;;
  select) run_select ;;
  dino) run_dino ;;
  assemble) run_assemble ;;
  all) build_raw; run_init; run_cocu; run_gate; run_select; run_dino; run_assemble ;;
esac

echo "[DONE] Full MSCOCO14 preprocessing stage '$STAGE' completed."
echo "Inputs : $INPUT_DIR"
echo "Outputs: $OUT_DIR"
