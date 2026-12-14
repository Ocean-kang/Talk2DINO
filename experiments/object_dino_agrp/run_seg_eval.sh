#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-outputs/object_dino_agrp}"
SEG_OUT="${SEG_OUT:-${OUT_DIR}/segmentation}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
PAMR="${PAMR:-0}"
WEIGHT_TAG="${WEIGHT_TAG:-ocagrp}"
EVAL_MODES="${EVAL_MODES:-baseline distributed_qkv}"
SEEDS="${EVAL_SEEDS:-123}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"

if [[ "$EVAL_MODES" == "all" ]]; then
  EVAL_MODES="baseline qkv_last final_top6 distributed_q distributed_k distributed_v distributed_qkv hybrid"
fi
if [[ "$PAMR" != "0" && "$PAMR" != "1" ]]; then
  echo "[ERROR] PAMR must be 0 or 1" >&2; exit 1
fi
mkdir -p "$SEG_OUT" "$OUT_DIR/logs" segmentation_results
suffix=""
[[ "$PAMR" == "1" ]] && suffix="_pamr"

for mode in $EVAL_MODES; do
  case "$mode" in baseline|qkv_last|final_top6|distributed_q|distributed_k|distributed_v|distributed_qkv|hybrid) ;; *) echo "[ERROR] Unknown mode $mode" >&2; exit 2 ;; esac
  for seed in $SEEDS; do
    weight_name="vitb_mlp_infonce_${WEIGHT_TAG}_${mode}_s${seed}"
    [[ -f "weights/${weight_name}.pth" ]] || { echo "[ERROR] Missing weights/${weight_name}.pth" >&2; exit 1; }
    for benchmark in $BENCHMARKS; do
      case "$benchmark" in
        voc20)
          model_cfg="src/open_vocabulary_segmentation/configs/voc/dinotext_voc_vitb_mlp_infonce.yml"
          eval_cfg="src/open_vocabulary_segmentation/configs/voc/eval_voc${suffix}.yml" ;;
        context59|pc59)
          model_cfg="src/open_vocabulary_segmentation/configs/context/dinotext_context_vitb_mlp_infonce.yml"
          eval_cfg="src/open_vocabulary_segmentation/configs/context/eval_context${suffix}.yml"
          benchmark="context59" ;;
        coco_stuff)
          model_cfg="src/open_vocabulary_segmentation/configs/stuff/dinotext_stuff_vitb_mlp_infonce.yml"
          eval_cfg="src/open_vocabulary_segmentation/configs/stuff/eval_stuff${suffix}.yml" ;;
        ade20k)
          model_cfg="src/open_vocabulary_segmentation/configs/ade/dinotext_ade_vitb_mlp_infonce.yml"
          eval_cfg="src/open_vocabulary_segmentation/configs/ade/eval_ade${suffix}.yml" ;;
        *) echo "[ERROR] Unsupported benchmark: $benchmark" >&2; exit 2 ;;
      esac
      [[ -f "$model_cfg" && -f "$eval_cfg" ]] || { echo "[ERROR] Missing eval config $model_cfg / $eval_cfg" >&2; exit 1; }
      run_out="$SEG_OUT/$mode/s${seed}/$benchmark"
      log="$OUT_DIR/logs/seg_${mode}_s${seed}_${benchmark}_pamr${PAMR}.log"
      mkdir -p "$run_out"
      echo "---------------- EVAL $mode seed=$seed benchmark=$benchmark PAMR=$PAMR ----------------"
      python -m torch.distributed.run \
        --nproc_per_node="$NPROC_PER_NODE" \
        src/open_vocabulary_segmentation/main.py \
        --eval --eval_cfg "$model_cfg" --eval_base_cfg "$eval_cfg" \
        --output "$run_out" \
        --opts "model.proj_name=${weight_name}" \
        2>&1 | tee "$log"
    done
  done
done

python experiments/object_dino_agrp/collect_results.py \
  --root "$OUT_DIR" --weight-tag "$WEIGHT_TAG" \
  --modes "$EVAL_MODES" --seeds "$SEEDS" --benchmarks "$BENCHMARKS" --pamr "$PAMR"
echo "[DONE] Segmentation evaluation complete."
