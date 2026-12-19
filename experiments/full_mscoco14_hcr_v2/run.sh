#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$ROOT"
EXP=experiments/full_mscoco14_hcr_v2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
BASE="$(realpath -m "$ROOT/outputs")"
OUT="$(realpath -m "${OUT_DIR:-outputs/full_mscoco14_hcr_v2}")"
OLD="$(realpath -m "${HCR_DIR:-outputs/full_mscoco14_hcr}")"
[[ "$OUT" == "$BASE/"* && "$OUT/" != "$OLD/"* && "$OLD/" != "$OUT/"* ]] || {
  echo "Choose a separate OUT_DIR below $BASE, outside HCR_DIR ($OLD)." >&2; exit 2; }
export OUT_DIR="$OUT" HCR_DIR="$OLD"
SEEDS="${SEEDS:-123}"
[[ "$SEEDS" =~ ^(0|[1-9][0-9]*)([[:space:]]+(0|[1-9][0-9]*))*$ ]] || { echo 'Use space-separated seeds'; exit 2; }
mkdir -p "$OUT/logs"
launch(){
  "$PYTHON" -u "$EXP/hcr_v2.py" "$1" --seed "$2" 2>&1 | tee -a "$OUT/logs/${1}_s${2}.log"
}
summary(){ "$PYTHON" "$EXP/summarize.py" "$OUT"; }
evaluate(){
  local seed="$1" bench dir pamr suffix m e result weight
  weight="$OUT/seed$seed/weights/hcr_v2.pth"
  for pamr in ${PAMR:-0 1}; do
    case "$pamr" in 0) suffix="";; 1) suffix="_pamr";; *) echo 'PAMR must be 0 or 1'; exit 2;; esac
    for bench in ${BENCHMARKS:-voc20 context59 coco_stuff ade20k}; do
      case "$bench" in voc20) dir=voc;; context59) dir=context;; coco_stuff) dir=stuff;; ade20k) dir=ade;; *) echo "Unknown benchmark $bench"; exit 2;; esac
      m="src/open_vocabulary_segmentation/configs/$dir/dinotext_${dir}_vitb_mlp_infonce.yml"
      e="src/open_vocabulary_segmentation/configs/$dir/eval_${dir}${suffix}.yml"
      for path in "$weight" "$m" "$e"; do [[ -f "$path" ]] || { echo "Missing $path"; exit 1; }; done
      result="$OUT/seed$seed/segmentation/hcr_v2/pamr$pamr/$bench"
      if [[ -f "$result/result.json" && "${REEVAL:-0}" != 1 ]]; then echo "Already evaluated $result"; continue; fi
      mkdir -p "$result"
      HCR_WEIGHT="$weight" HCR_RESULT="$result/result.json" \
        "$PYTHON" -m torch.distributed.run --nproc_per_node=1 --master_port="${MASTER_PORT:-29517}" "$EXP/eval_adapter.py" --eval --eval_cfg "$m" --eval_base_cfg "$e" --output "$result" --opts model.proj_name=hcr_external 2>&1 | tee "$OUT/logs/eval_s${seed}_${bench}_pamr$pamr.log"
      [[ -s "$result/result.json" ]] || { echo "Missing $result/result.json"; exit 1; }
    done
  done
}
case "${1:-check}" in
  test) "$PYTHON" "$EXP/test_core.py";;
  prepare) launch prepare 123;;
  check|teacher|mine|student|analyze) for seed in $SEEDS; do launch "$1" "$seed"; done;;
  summary) summary;;
  all|eval)
    for seed in $SEEDS; do
      if [[ "$1" == all ]]; then
        launch check "$seed"
        [[ -f "$OUT/seed$seed/pairs.pth" ]] || launch mine "$seed"
        [[ -f "$OUT/seed$seed/weights/hcr_v2.pth" ]] || launch student "$seed"
      fi
      evaluate "$seed"
    done
    summary;;
  *) echo 'Usage: run.sh {test|check|prepare|teacher|mine|student|eval|summary|analyze|all}'; exit 2;;
esac
