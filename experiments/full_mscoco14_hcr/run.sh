#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
EXP=experiments/full_mscoco14_hcr
OUT="$(realpath -m "${OUT_DIR:-outputs/full_mscoco14_hcr}")"
OUTPUT_ROOT="$(realpath -m "$ROOT/outputs")"
[[ "$OUT" == "$OUTPUT_ROOT/"* ]] || { echo 'OUT_DIR must be under repository outputs/'; exit 1; }
mkdir -p "$OUT/logs"
SEEDS="${SEEDS:-123}"
PYTHON="${PYTHON:-python}"
common=(--out "$OUT" --device "${DEVICE:-cuda:0}" --teacher-epochs "${TEACHER_EPOCHS:-100}" --baseline-epochs "${BASELINE_EPOCHS:-150}" --student-epochs "${STUDENT_EPOCHS:-50}" --batch-size "${BATCH_SIZE:-0}" --workers "${WORKERS:-8}" --search "${SEARCH:-torch}" --query-batch "${QUERY_BATCH:-256}" --gallery-batch "${GALLERY_BATCH:-32768}")
[[ "${OVERWRITE:-0}" == 1 ]] && common+=(--overwrite)
launch(){ local log="$1"; shift; "$PYTHON" "$EXP/hcr.py" "$@" "${common[@]}" 2>&1 | tee "$OUT/logs/$log.log"; }
prepare(){
  local ts="${TRAIN_SOURCE:-}" vs="${VAL_SOURCE:-}"
  if [[ -z "$ts" && -f outputs/full_mscoco14_ecsd/work/raw_train.pth ]]; then ts=outputs/full_mscoco14_ecsd/work/raw_train.pth; fi
  if [[ -z "$vs" && -f outputs/full_mscoco14_ecsd/work/raw_val.pth ]]; then vs=outputs/full_mscoco14_ecsd/work/raw_val.pth; fi
  if [[ -z "$ts" && -f outputs/coco2014_b14/train.pth ]]; then ts=outputs/coco2014_b14/train.pth; fi
  if [[ -z "$vs" && -f outputs/coco2014_b14/val.pth ]]; then vs=outputs/coco2014_b14/val.pth; fi
  [[ "${REEXTRACT_TRAIN_DINO:-0}" == 1 ]] && ts=""
  [[ "${REEXTRACT_VAL_DINO:-0}" == 1 ]] && vs=""
  local extra=(--coco-root "${COCO_ROOT:-data/coco2014}" --dino-batch "${DINO_BATCH:-8}" --clip-batch "${CLIP_BATCH:-256}")
  [[ -n "$ts" ]] && extra+=(--train-source "$ts")
  [[ -n "$vs" ]] && extra+=(--val-source "$vs")
  [[ -n "${TRAIN_ANN:-}" ]] && extra+=(--train-ann "$TRAIN_ANN")
  [[ -n "${VAL_ANN:-}" ]] && extra+=(--val-ann "$VAL_ANN")
  [[ "${ALLOW_SUBSET:-0}" == 1 ]] && extra+=(--allow-subset)
  launch prepare prepare "${extra[@]}"
}
train_arm(){ local seed="$1" arm="$2"; if [[ "${SKIP_EXISTING:-0}" == 1 && "${OVERWRITE:-0}" != 1 && -f "$OUT/seed$seed/weights/$arm.pth" && -f "$OUT/seed$seed/${arm}_training.json" ]]; then echo "Skip $seed $arm"; else launch "train_s${seed}_$arm" train --seed "$seed" --arm "$arm"; fi; }
mine_one(){ local seed="$1"; if [[ "${SKIP_EXISTING:-0}" == 1 && "${OVERWRITE:-0}" != 1 && -f "$OUT/seed$seed/pairs.pth" && -f "$OUT/seed$seed/mining_summary.json" && -f "$OUT/seed$seed/gallery.pth" ]]; then echo "Skip mining $seed (training checks provenance)"; else launch "mine_s$seed" mine --seed "$seed"; fi; }
eval_all(){
  local pamr="${PAMR:-0}" suffix="" seed arm bench dir m e result
  [[ "$pamr" == 0 || "$pamr" == 1 ]] || exit 2
  [[ "$pamr" == 1 ]] && suffix=_pamr
  for seed in $SEEDS; do for arm in ${EVAL_ARMS:-teacher baseline hcr}; do for bench in ${BENCHMARKS:-voc20 context59 coco_stuff ade20k}; do
    case "$bench" in voc20) dir=voc;; context59|pc59) dir=context; bench=context59;; coco_stuff) dir=stuff;; ade20k) dir=ade;; *) echo "Unknown benchmark $bench"; exit 2;; esac
    m="src/open_vocabulary_segmentation/configs/$dir/dinotext_${dir}_vitb_mlp_infonce.yml"
    e="src/open_vocabulary_segmentation/configs/$dir/eval_${dir}${suffix}.yml"
    result="$OUT/seed$seed/segmentation/$arm/pamr$pamr/$bench"
    mkdir -p "$result"
    [[ -f "$m" && -f "$e" && -f "$OUT/seed$seed/weights/$arm.pth" ]] || { echo "Missing eval config or weights: $m $e $arm"; exit 1; }
    if [[ "${SKIP_EXISTING:-0}" == 1 && "${OVERWRITE:-0}" != 1 && -f "$result/result.json" ]]; then continue; fi
    rm -f "$result/result.json"
    HCR_WEIGHT="$OUT/seed$seed/weights/$arm.pth" HCR_RESULT="$result/result.json" \
      "$PYTHON" -m torch.distributed.run --nproc_per_node=1 --master_port="${MASTER_PORT:-29517}" "$EXP/eval_adapter.py" --eval --eval_cfg "$m" --eval_base_cfg "$e" --output "$result" --opts model.proj_name=hcr_external 2>&1 | tee "$OUT/logs/eval_s${seed}_${arm}_${bench}_pamr$pamr.log"
    [[ -f "$result/result.json" ]]
  done; done; done
  "$PYTHON" "$EXP/summarize.py" "$OUT"
}
case "${1:-all}" in
 prepare) prepare;;
 baseline) for s in $SEEDS; do train_arm "$s" baseline; done;;
 mine) for s in $SEEDS; do mine_one "$s"; done;;
 student) for s in $SEEDS; do train_arm "$s" hcr; done;;
 controls) for s in $SEEDS; do for arm in ${CONTROL_ARMS:-raw_restart raw_step_matched random}; do train_arm "$s" "$arm"; done; done;;
 analyze) for s in $SEEDS; do for arm in ${EVAL_ARMS:-teacher baseline hcr}; do launch "head_s${s}_$arm" analyze --seed "$s" --arm "$arm"; done; done;;
 eval) eval_all;;
 summary) "$PYTHON" "$EXP/summarize.py" "$OUT";;
 all) prepare; for s in $SEEDS; do train_arm "$s" baseline; mine_one "$s"; train_arm "$s" hcr; done; eval_all;;
 *) echo 'Usage: run.sh {prepare|baseline|mine|student|controls|analyze|eval|summary|all}'; exit 2;;
esac
