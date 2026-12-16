#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
EXP="$ROOT/experiments/dgsd_diversity"
OUT_ROOT="${OUT_ROOT:-outputs/dgsd_diversity/5k_fullbank}"
OUT_ROOT="$(realpath -m "$OUT_ROOT")"
[[ "$OUT_ROOT" == "$(realpath -m "$ROOT/outputs")/"* ]] || { echo 'OUT_ROOT must be inside repository outputs/' >&2; exit 2; }
mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/runtime/weights" "$OUT_ROOT/runtime/segmentation_results"
RUN="$OUT_ROOT/runtime"
for x in src data configs; do
  [[ ! -e "$RUN/$x" ]] && ln -s "$ROOT/$x" "$RUN/$x" || true
done
SIZE="${SIZE:-5000}"; BANK_SCOPE="${BANK_SCOPE:-full}"; SEEDS="${SEEDS:-123}"; ARMS="${ARMS:-raw dgsd}"; HEAD_SEED="${HEAD_SEED:-123}"
DEVICE="${DEVICE:-cuda}"; CONFIG="$(realpath -m "${CONFIG:-configs/vitb_mlp_infonce.yaml}")"
TRAIN_JSON="${TRAIN_JSON:-data/coco2014/annotations/captions_train2014.json}"
VAL_JSON="${VAL_JSON:-data/coco2014/annotations/captions_val2014.json}"
TRAIN_ROOT="${TRAIN_ROOT:-data/coco2014}"; VAL_ROOT="${VAL_ROOT:-data/coco2014}"
PAMR="${PAMR:-0}"; BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"; MASTER_PORT="${MASTER_PORT:-29617}"; NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
EXTRA=(); [[ -z "${SUBSET:-}" ]] || EXTRA+=(--subset "$SUBSET")
[[ "${ALLOW_ATTRIBUTES:-0}" != 1 ]] || EXTRA+=(--allow-attributes)
[[ "$PAMR" =~ ^(0|1|both)$ ]] || exit 2
for arm in $ARMS; do [[ "$arm" =~ ^(raw|dgsd|text|visual|rich_diversity)$ ]] || exit 2; done
for seed in $SEEDS $HEAD_SEED; do [[ "$seed" =~ ^[0-9]+$ ]] || exit 2; done
# No silent SKIP_EXISTING for gallery data: stage re-runs replace artifacts. Use a new OUT_ROOT when changing inputs/thresholds.
base=(--out "$OUT_ROOT" --config "$CONFIG" --device "$DEVICE" --size "$SIZE" --bank-scope "$BANK_SCOPE" --seed "${DATA_SEED:-123}" --head-seed "${HEAD_SAMPLE_SEED:-20261203}" --head-size "${HEAD_SAMPLE_SIZE:-50}" --train-json "$TRAIN_JSON" --val-json "$VAL_JSON" --train-root "$TRAIN_ROOT" --val-root "$VAL_ROOT" --vision-batch "${VISION_BATCH:-8}" --text-batch "${TEXT_BATCH:-256}" --dino-repo "${DINO_REPO:-facebookresearch/dinov2}" --hub-source "${HUB_SOURCE:-github}" --min-freq "${MIN_FREQ:-3}" --patch-fraction "${PATCH_FRACTION:-.15}" --label-sim "${LABEL_SIM:-.18}" --label-margin "${LABEL_MARGIN:-.015}" --verify-sim "${VERIFY_SIM:-.20}" --verify-margin "${VERIFY_MARGIN:-.015}" --neighbor-sim "${NEIGHBOR_SIM:-.55}" --min-text-votes "${MIN_TEXT_VOTES:-2}" --min-visual-votes "${MIN_VISUAL_VOTES:-2}" --max-new "${MAX_NEW:-2}" --image-k "${IMAGE_K:-20}" --region-k "${REGION_K:-20}" --nprobe "${NPROBE:-32}" --faiss-threads "${FAISS_THREADS:-8}" "${EXTRA[@]}")
[[ -z "${TEACHER:-}" ]] || base+=(--teacher "$(realpath -m "$TEACHER")")
py(){ python "$EXP/pipeline.py" "$1" "${base[@]}" "${@:2}"; }
stage(){ py "$1" 2>&1 | tee "$OUT_ROOT/logs/$1.log"; }
features(){
 for arm in $ARMS; do
  for split in target head_val; do
   [[ "$split" != head_val || "$arm" != rich_diversity ]] || continue
   py features --arm "$arm" --split "$split"
   python "$ROOT/text_features_extraction.py" --model ViT-B/16 --ann_path "$OUT_ROOT/features/${arm}_${split}_base.pth" --out_path "$OUT_ROOT/features/${arm}_${split}.pth" --batch_size "${TEXT_BATCH:-256}" 2>&1 | tee "$OUT_ROOT/logs/clip_${arm}_${split}.log"
   rm "$OUT_ROOT/features/${arm}_${split}_base.pth"
  done
 done
}
train(){
 test -f "$OUT_ROOT/status/discover.done"
 local val="${VAL_FEATURES:-}"
 if [[ -z "$val" ]]; then
  for v in outputs/full_mscoco14_ecsd/work/raw_val.pth outputs/coco2014_b14/val.pth outputs/subset10k_scale_sensitivity/work/val_shared.pth; do
   if [[ -f "$v" ]]; then val="$v"; break; fi
  done
 fi
 [[ -n "$val" && -f "$val" ]] || { echo 'Set VAL_FEATURES to existing raw validation PTH (avg_self_attn_out + ann_feats)' >&2; exit 2; }
 val="$(realpath "$val")"
 for arm in $ARMS; do for seed in $SEEDS; do
  tag="dgsd_${arm}_s${seed}"; target="$OUT_ROOT/checkpoints/$arm/seed${seed}.pth"; mkdir -p "$(dirname "$target")"
  [[ ! -e "$target" || "${OVERWRITE:-0}" == 1 ]] || { echo "Checkpoint exists: $target; set OVERWRITE=1 or use new OUT_ROOT" >&2; exit 2; }
  generated="$RUN/weights/$(basename "$CONFIG" | cut -d. -f1)_${tag}.pth"
  rm -f "$generated"
  (cd "$RUN"; PYTHONHASHSEED="$seed" python "$ROOT/experiments/full_mscoco14_ecsd/train_seeded.py" --model_config "$CONFIG" --feature_name disentangled_self_attn --text_features ann_feats --train_dataset "$OUT_ROOT/features/${arm}_target.pth" --val_dataset "$val" --optimizer Adam --weight_decay 0.05 --scheduler linear --warmup 0 --name_pedix "$tag" --seed "$seed") 2>&1 | tee "$OUT_ROOT/logs/train_${arm}_s${seed}.log"
  test -s "$generated"; mv -f "$generated" "$target"
 done; done
}
eval_seg(){
 local modes="$PAMR"; [[ "$PAMR" != both ]] || modes='0 1'
 export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
 for arm in $ARMS; do for seed in $SEEDS; do for p in $modes; do
  ckpt="$OUT_ROOT/checkpoints/$arm/seed${seed}.pth"; test -s "$ckpt"
  tag="dgsd_${arm}_s${seed}_pamr${p}"; link="$RUN/weights/$tag.pth"
  [[ ! -e "$link" || -L "$link" ]] || { echo "Refusing to replace $link"; exit 2; }
  ln -sfn "$ckpt" "$link"; result="$RUN/segmentation_results/$tag.json"; rm -f "$result"
  suffix=''; flag=false; [[ "$p" != 1 ]] || { suffix='_pamr'; flag=true; }
  for b in $BENCHMARKS; do
   case "$b" in voc20) folder=voc;; context59) folder=context;; coco_stuff) folder=stuff;; ade20k) folder=ade;; *) echo "Unknown benchmark $b" >&2; exit 2;; esac
   cfg="$ROOT/src/open_vocabulary_segmentation/configs/$folder"; out="$OUT_ROOT/segmentation/pamr$p/$arm/seed$seed/$b"; mkdir -p "$out"; rm -f "$out/segmentation_results.json"
   (cd "$RUN"; python -m torch.distributed.run --nproc_per_node="$NPROC_PER_NODE" --master_port="$MASTER_PORT" "$ROOT/src/open_vocabulary_segmentation/main.py" --eval --eval_cfg "$cfg/dinotext_${folder}_vitb_mlp_infonce.yml" --eval_base_cfg "$cfg/eval_${folder}${suffix}.yml" --output "$out" --opts "model.proj_name=$tag" "evaluate.pamr=$flag") 2>&1 | tee "$OUT_ROOT/logs/eval_${tag}_${b}.log"
   python - "$result" "$b" "$out/segmentation_results.json" <<'PY'
import json,math,sys
from pathlib import Path
v=json.load(open(sys.argv[1]))[sys.argv[2]]
assert type(v) in (float,int) and math.isfinite(v)
Path(sys.argv[3]).write_text(json.dumps({sys.argv[2]:v},indent=2))
PY
  done
 done; done; done
}
head_eval(){ py head --seed "$HEAD_SEED" --arms "$ARMS" 2>&1 | tee "$OUT_ROOT/logs/head_s${HEAD_SEED}.log"; }
summary(){ python "$EXP/summarize.py" "$OUT_ROOT"; }
case "${1:-help}" in
 prepare|text|visual|index|discover) stage "$1";;
 preprocess) for s in prepare text visual index discover; do stage "$s"; done; features;;
 features) features;; train) train;; eval) eval_seg;; head) head_eval;; summary) summary;;
 all) for s in prepare text visual index discover; do stage "$s"; done; features; train; eval_seg; head_eval; summary;;
 *) echo 'Usage: run.sh {prepare|text|visual|index|discover|preprocess|features|train|eval|head|summary|all}'; exit 2;;
esac
