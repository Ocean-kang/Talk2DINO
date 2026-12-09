#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATA_DIR="${DATA_DIR:-data/coco2014_subset_50k}"
SOURCE_CAPTIONS="${SOURCE_CAPTIONS:-$DATA_DIR/5k_rich_diversity.json}"
GALLERY="${GALLERY:-experiments/cocu_imagelevel_compare/MSCOCO14_train_gallery_exactmatch.json}"
CLIP_CACHE="${CLIP_CACHE:-$HOME/.cache/clip}"
DEVICE="${DEVICE:-cuda}"
TOP_K="${TOP_K:-8}"
MAX_CONCEPTS="${MAX_CONCEPTS:-3}"
MAX_SELECTED="${MAX_SELECTED:-2}"
STAGE="${STAGE:-all}"
# Refuse changing a finished experiment's data in place. Use a new RUN_TAG.
if [[ -f "$WORK_DIR/audit_report.json" && "$STAGE" != "features" ]]; then
  echo "Completed preprocessing exists. Use a new RUN_TAG to regenerate (or STAGE=features to add arms)." >&2; exit 2
fi
case "$STAGE" in all|init|cocu|select|features) ;; *) echo "Invalid STAGE=$STAGE" >&2; exit 2;; esac
[[ -f "$CLIP_CACHE/ViT-B-16.pt" ]] || { echo "Missing cached CLIP: $CLIP_CACHE/ViT-B-16.pt" >&2; exit 1; }
# Both original extraction scripts use default ~/.cache/clip. Custom cache
# must contain the same weights; require default cache to avoid downloading.
[[ -f "$HOME/.cache/clip/ViT-B-16.pt" ]] || { echo 'Original CLIP scripts require ~/.cache/clip/ViT-B-16.pt' >&2; exit 1; }
if [[ "$DEVICE" == cuda* ]]; then
  python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
fi
if [[ "$STAGE" == all || "$STAGE" == init ]]; then
  python "$EXP/pipeline.py" init --work "$WORK_DIR" --captions "$SOURCE_CAPTIONS" --images "$DATA_DIR" --gallery "$GALLERY" --expected-images "${EXPECTED_IMAGES:-5000}" --limit "${LIMIT:-0}" --val-images "${VAL_IMAGES:-500}" --split-seed 123 --top-k "$TOP_K" 2>&1 | tee "$OUT_DIR/logs/init.log"
fi
if [[ "$STAGE" == all || "$STAGE" == cocu ]]; then
  # Explicit overwrite forces fresh image/text embeddings and neighbor retrieval.
  python experiments/cocu_imagelevel_compare/build_curated_concepts.py --backend clip --captions-json "$WORK_DIR/train_coco.json" --gallery "$WORK_DIR/train_gallery.json" --images-dir "$WORK_DIR/images/train2014" --output "$WORK_DIR/cocu_matches.json" --cache-dir "$WORK_DIR/cocu_cache" --clip-model ViT-B/16 --device "$DEVICE" --top-k "$TOP_K" --num-curated 0 --exclude-self --overwrite --image-batch "${COCU_IMAGE_BATCH:-128}" --text-batch "${CLIP_BATCH_SIZE:-256}" 2>&1 | tee "$OUT_DIR/logs/cocu.log"
fi
if [[ "$STAGE" == all || "$STAGE" == select ]]; then
  python "$EXP/pipeline.py" select --work "$WORK_DIR" --device "$DEVICE" --clip-cache "$CLIP_CACHE" --max-concepts "$MAX_CONCEPTS" --max-selected "$MAX_SELECTED" --batch-size "${CLIP_BATCH_SIZE:-256}" 2>&1 | tee "$OUT_DIR/logs/select.log"
fi
if [[ "$STAGE" == all || "$STAGE" == features ]]; then
  # Only shared, caption-independent DINO features may be reused explicitly.
  if [[ ! -f "$WORK_DIR/dino.pth" ]]; then
    if [[ -n "${DINO_SOURCE:-}" ]]; then
      [[ -f "$DINO_SOURCE" ]] || { echo "Missing DINO_SOURCE=$DINO_SOURCE" >&2; exit 1; }
      ln -s "$(realpath "$DINO_SOURCE")" "$WORK_DIR/dino.pth"
    else
      python dino_extraction_v2.py --ann_path "$WORK_DIR/base.pth" --data_dir "$WORK_DIR/images" --out_path "$WORK_DIR/dino.tmp.pth" --model dinov2_vitb14_reg --resize_dim 448 --crop_dim 448 --batch_size "${DINO_BATCH_SIZE:-8}" --extract_avg_self_attn --extract_disentangled_self_attn 2>&1 | tee "$OUT_DIR/logs/dino.log"
      mv "$WORK_DIR/dino.tmp.pth" "$WORK_DIR/dino.pth"
    fi
  fi
  # On a finished run, only new arms can be added, so already trained weights
  # never silently become stale. raw_val stays unchanged.
  new_arms="$ARMS"
  val_flag=()
  if [[ -f "$WORK_DIR/audit_report.json" ]]; then
    new_arms=""
    for arm in $ARMS; do
      if ! python - "$WORK_DIR/audit_report.json" "$arm" <<'PY'
import json,sys
raise SystemExit(0 if sys.argv[2]+'_train' in json.load(open(sys.argv[1]))['datasets'] else 1)
PY
      then new_arms="$new_arms $arm"; fi
    done
    [[ -n "$new_arms" ]] || { echo 'All requested arms already prepared.'; exit 0; }
    val_flag=(--skip-val)
  fi
  python "$EXP/pipeline.py" assemble --work "$WORK_DIR" --arms $new_arms "${val_flag[@]}"
  if [[ -f "$WORK_DIR/audit_report.json" ]]; then files=""; else files="raw_val"; fi
  for arm in $new_arms; do files="$files ${arm}_train"; done
  for name in $files; do
    python text_features_extraction.py --ann_path "$WORK_DIR/$name.pth" --out_path "$WORK_DIR/$name.tmp.pth" --model ViT-B/16 --batch_size "${CLIP_BATCH_SIZE:-256}" 2>&1 | tee "$OUT_DIR/logs/clip_${name}.log"
    mv "$WORK_DIR/$name.tmp.pth" "$WORK_DIR/$name.pth"
  done
  # Audit union of requested and previously validated arms.
  audit_arms=$(python - "$WORK_DIR/audit_report.json" $ARMS <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]); arms=set(sys.argv[2:]);
if p.exists(): arms.update(k[:-6] for k in json.loads(p.read_text())['datasets'] if k.endswith('_train'))
print(' '.join(sorted(arms)))
PY
)
  python "$EXP/pipeline.py" audit --work "$WORK_DIR" --arms $audit_arms
fi
