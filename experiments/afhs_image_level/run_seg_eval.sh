#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT_DIR="${OUT_DIR:-outputs/afhs_image_level}"
SEG_OUT="${SEG_OUT:-${OUT_DIR}/segmentation}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
PAMR="${PAMR:-0}"
EVAL_METHODS="${EVAL_METHODS:-E0 E1 E2 E3 E4}"
EVAL_SEEDS="${EVAL_SEEDS:-123 456 789}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
[[ "$PAMR" == "0" || "$PAMR" == "1" ]] || { echo "[ERROR] PAMR must be 0 or 1" >&2; exit 2; }
mkdir -p "$SEG_OUT" "$OUT_DIR/logs"
read -r -a METHOD_ARR <<< "$EVAL_METHODS"
read -r -a SEED_ARR <<< "$EVAL_SEEDS"

run_one() {
  local method="$1" seed="$2" benchmark="$3" suffix="" model_cfg="" eval_cfg=""
  [[ "$PAMR" == "1" ]] && suffix="_pamr"
  case "$benchmark" in
    voc20) model_cfg="src/open_vocabulary_segmentation/configs/voc/dinotext_voc_vitb_mlp_infonce.yml"; eval_cfg="src/open_vocabulary_segmentation/configs/voc/eval_voc${suffix}.yml" ;;
    context59|pc59) model_cfg="src/open_vocabulary_segmentation/configs/context/dinotext_context_vitb_mlp_infonce.yml"; eval_cfg="src/open_vocabulary_segmentation/configs/context/eval_context${suffix}.yml"; benchmark="context59" ;;
    coco_stuff) model_cfg="src/open_vocabulary_segmentation/configs/stuff/dinotext_stuff_vitb_mlp_infonce.yml"; eval_cfg="src/open_vocabulary_segmentation/configs/stuff/eval_stuff${suffix}.yml" ;;
    ade20k) model_cfg="src/open_vocabulary_segmentation/configs/ade/dinotext_ade_vitb_mlp_infonce.yml"; eval_cfg="src/open_vocabulary_segmentation/configs/ade/eval_ade${suffix}.yml" ;;
    *) echo "[ERROR] Unknown benchmark: $benchmark" >&2; return 2 ;;
  esac
  local ckpt="$OUT_DIR/checkpoints/afhs_image_level_${method}_seed${seed}.pth"
  [[ -f "$ckpt" ]] || { echo "[ERROR] Missing checkpoint $ckpt" >&2; return 1; }
  local ckpt_abs; ckpt_abs="$(realpath "$ckpt")"
  local proj_prefix="${ckpt_abs%.pth}"
  local run_out="$SEG_OUT/pamr_${PAMR}/${method}/seed_${seed}/${benchmark}"
  local log="$OUT_DIR/logs/seg_${method}_s${seed}_${benchmark}_pamr${PAMR}.log"
  mkdir -p "$run_out"
  echo "[SEG] method=$method seed=$seed benchmark=$benchmark PAMR=$PAMR"
  python -m torch.distributed.run --nproc_per_node="$NPROC_PER_NODE" \
    src/open_vocabulary_segmentation/main.py --eval \
    --eval_cfg "$model_cfg" --eval_base_cfg "$eval_cfg" --output "$run_out" \
    --opts "model.proj_name=${proj_prefix}" \
    2>&1 | tee "$log"
}
for method in "${METHOD_ARR[@]}"; do
  for seed in "${SEED_ARR[@]}"; do
    for benchmark in $BENCHMARKS; do run_one "$method" "$seed" "$benchmark"; done
  done
done
python experiments/afhs_image_level/collect_results.py --root "$OUT_DIR"
echo "[DONE] AFHS OVSS evaluation completed (PAMR=$PAMR)."
