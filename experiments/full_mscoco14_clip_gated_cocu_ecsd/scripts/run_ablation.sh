#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ -s "$OUT_DIR/cocu/fresh_cocu_matches.json" && -s "$OUT_DIR/clip_gate/clip_gate_scores.json" && -s "$OUT_DIR/features/dino.pth" ]] || {
  echo "Run full preprocessing first: run_preprocess.sh" >&2; exit 1;
}
ABLATION_CAPS="${ABLATION_CAPS:-1 2 3}"
ABLATION_SEEDS="${ABLATION_SEEDS:-123}"
ABLATION_ARMS="${ABLATION_ARMS:-raw ecsd clip_t026}"
for cap in $ABLATION_CAPS; do
  ab_root="$OUT_DIR/ablation/max_selected_${cap}"
  mkdir -p "$ab_root/features"
  if [[ ! -e "$ab_root/features/dino.pth" ]]; then ln -s "$(realpath "$OUT_DIR/features/dino.pth")" "$ab_root/features/dino.pth"; fi
  if [[ ! -s "$ab_root/audit_report.json" || "${OVERWRITE:-0}" == "1" ]]; then
    python "$BASE_GATE/src/select_captions.py" --input-dir "$INPUT_DIR" \
      --cocu "$OUT_DIR/cocu/fresh_cocu_matches.json" --gate-scores "$OUT_DIR/clip_gate/clip_gate_scores.json" \
      --output-dir "$ab_root/captions" --ecsd-config experiments/5k_ecsd_v3/configs/default.json \
      --clip-cache "$CLIP_CACHE" --embedding-cache "$OUT_DIR/clip_text_embedding_cache" \
      --device "$DEVICE" --batch-size "$CLIP_BATCH_SIZE" --thresholds 0.26 \
      --max-concepts "$MAX_CONCEPTS" --max-selected "$cap" --min-utility-gain "$MIN_UTILITY_GAIN" \
      2>&1 | tee "$OUT_DIR/logs/ablation_select_cap${cap}.log"
    python "$BASE_GATE/src/assemble_datasets.py" assemble --input-dir "$INPUT_DIR" --output-dir "$ab_root" \
      --arms "raw ecsd cocu_no_gate clip_t026" 2>&1 | tee "$OUT_DIR/logs/ablation_assemble_cap${cap}.log"
    for arm in raw ecsd cocu_no_gate clip_t026; do
      file="$ab_root/datasets/${arm}_train.pth"
      python text_features_extraction.py --ann_path "$file" --out_path "$file" --model ViT-B/16 --batch_size "$CLIP_BATCH_SIZE" \
        2>&1 | tee "$OUT_DIR/logs/ablation_clip_cap${cap}_${arm}.log"
    done
    val_file="$ab_root/datasets/raw_val.pth"
    python text_features_extraction.py --ann_path "$val_file" --out_path "$val_file" --model ViT-B/16 --batch_size "$CLIP_BATCH_SIZE" \
      2>&1 | tee "$OUT_DIR/logs/ablation_clip_cap${cap}_val.log"
    python "$BASE_GATE/src/assemble_datasets.py" audit --output-dir "$ab_root" \
      2>&1 | tee "$OUT_DIR/logs/ablation_audit_cap${cap}.log"
  else
    echo "[SKIP] injection cap $cap datasets already prepared"
  fi
  cap_tag="${WEIGHT_TAG}_cap${cap}"
  DATASET_ROOT="$ab_root" WEIGHT_TAG="$cap_tag" TRAIN_ARMS="$ABLATION_ARMS" SEEDS="$ABLATION_SEEDS" \
    bash "$EXP/scripts/run_train.sh"
  if [[ "${RUN_EVAL:-0}" == "1" ]]; then
    WEIGHT_TAG="$cap_tag" SEG_TAG="ablation_cap${cap}" EVAL_ARMS="$ABLATION_ARMS" SEEDS="$ABLATION_SEEDS" PAMR="${PAMR:-0}" \
      bash "$EXP/scripts/run_seg_eval.sh"
  fi
done
echo "[DONE] Injection-cap ablation outputs: $OUT_DIR/ablation"
