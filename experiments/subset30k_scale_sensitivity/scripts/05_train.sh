#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_file "$SEEDED_TRAIN"; require_file "$MODEL_CONFIG"
val="$(resolve_val_features)"
mkdir -p weights "$OUTPUT_ROOT/config_snapshot"
cp "$MODEL_CONFIG" "$OUTPUT_ROOT/config_snapshot/"
for scale in $SCALES; do
 require_file "$OUTPUT_ROOT/manifests/$scale.json"
 for arm in $ARMS; do
  train_file="$WORK_DIR/$scale/train_${arm}.pth"
  need=0
  for seed in $SEEDS; do
   ckpt="$OUTPUT_ROOT/checkpoints/$scale/$arm/seed${seed}.pth"
   if [[ "$SKIP_EXISTING" != 1 || ! -f "$ckpt" ]]; then need=1; fi
  done
  if [[ "$need" == 0 ]]; then echo "[SKIP] $scale $arm all requested checkpoints"; continue; fi
  if [[ "$SKIP_EXISTING" != 1 || ! -f "$train_file" ]]; then
   python "$PREP" materialize --out-root "$OUTPUT_ROOT" --scale "$scale" --arm "$arm"
  fi
  for seed in $SEEDS; do
   tag="${TAG_PREFIX}_${scale}_${arm}_seed${seed}"
   ckpt="$OUTPUT_ROOT/checkpoints/$scale/$arm/seed${seed}.pth"
   if [[ "$SKIP_EXISTING" == 1 && -f "$ckpt" ]]; then echo "[SKIP] $ckpt"; continue; fi
   generated="weights/$(basename "$MODEL_CONFIG" | cut -d. -f1)_${tag}.pth"
   mkdir -p "$(dirname "$ckpt")"
   # The original training entry point saves to weights/. Move only its new output.
   rm -f "$generated"
   PYTHONHASHSEED="$seed" python "$SEEDED_TRAIN" --model_config "$MODEL_CONFIG" --feature_name disentangled_self_attn --text_features ann_feats --train_dataset "$train_file" --val_dataset "$val" --optimizer Adam --weight_decay 0.05 --scheduler linear --warmup 0 --name_pedix "$tag" --seed "$seed" 2>&1 | tee "$OUTPUT_ROOT/logs/train_${scale}_${arm}_seed${seed}.log"
   require_file "$generated"; mv -f "$generated" "$ckpt"
   # A retrained checkpoint invalidates both evaluation modes (even if requested later).
   for p in 0 1; do rm -f "segmentation_results/${tag}_pamr${p}.json"; rm -rf "$OUTPUT_ROOT/segmentation/pamr${p}/$scale/$arm/seed${seed}"; done
  done
  if [[ "$KEEP_SUBSET_FEATURES" == 0 ]]; then rm -f "$train_file"; fi
 done
done
