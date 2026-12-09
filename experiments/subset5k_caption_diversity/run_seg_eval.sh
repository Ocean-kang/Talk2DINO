#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-outputs/subset5k_caption_diversity}"
SEG_OUT="${SEG_OUT:-${OUT_DIR}/segmentation}"
SEG_RESULTS_DIR="${SEG_RESULTS_DIR:-segmentation_results}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
PAMR="${PAMR:-0}"
WEIGHT_TAG="${WEIGHT_TAG:-subset5kdiv}"
EVAL_SEEDS="${EVAL_SEEDS:-123 456 789}"
EVAL_ARMS="${EVAL_ARMS:-raw rich rich_weaken rich_diversity diversity}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29617}"

if [[ "$PAMR" != "0" && "$PAMR" != "1" ]]; then
  echo "[ERROR] PAMR must be 0 or 1." >&2
  exit 1
fi
mkdir -p "$SEG_OUT" "$OUT_DIR/logs" "$SEG_RESULTS_DIR"
read -r -a ARMS <<< "$EVAL_ARMS"
read -r -a SEEDS <<< "$EVAL_SEEDS"
PORT_OFFSET=0

run_one_eval() {
  local seed="$1"
  local arm="$2"
  local benchmark="$3"
  local weight_name="vitb_mlp_infonce_${WEIGHT_TAG}_${arm}_s${seed}"
  local model_cfg=""
  local eval_cfg=""
  local suffix=""
  local normalized_benchmark="$benchmark"
  local port=$((MASTER_PORT_BASE + PORT_OFFSET))
  PORT_OFFSET=$((PORT_OFFSET + 1))
  [[ "$PAMR" == "1" ]] && suffix="_pamr"

  case "$benchmark" in
    voc20)
      model_cfg="src/open_vocabulary_segmentation/configs/voc/dinotext_voc_vitb_mlp_infonce.yml"
      eval_cfg="src/open_vocabulary_segmentation/configs/voc/eval_voc${suffix}.yml"
      ;;
    context59|pc59)
      model_cfg="src/open_vocabulary_segmentation/configs/context/dinotext_context_vitb_mlp_infonce.yml"
      eval_cfg="src/open_vocabulary_segmentation/configs/context/eval_context${suffix}.yml"
      normalized_benchmark="context59"
      ;;
    coco_stuff)
      model_cfg="src/open_vocabulary_segmentation/configs/stuff/dinotext_stuff_vitb_mlp_infonce.yml"
      eval_cfg="src/open_vocabulary_segmentation/configs/stuff/eval_stuff${suffix}.yml"
      ;;
    ade20k)
      model_cfg="src/open_vocabulary_segmentation/configs/ade/dinotext_ade_vitb_mlp_infonce.yml"
      eval_cfg="src/open_vocabulary_segmentation/configs/ade/eval_ade${suffix}.yml"
      ;;
    *) echo "[ERROR] Unsupported benchmark '$benchmark'." >&2; return 2 ;;
  esac

  if [[ ! -f "weights/${weight_name}.pth" ]]; then
    echo "[ERROR] Missing checkpoint weights/${weight_name}.pth" >&2
    return 1
  fi
  if [[ ! -f "$model_cfg" || ! -f "$eval_cfg" ]]; then
    echo "[ERROR] Missing evaluation config: $model_cfg or $eval_cfg" >&2
    return 1
  fi

  local run_out="$SEG_OUT/seed_${seed}/${arm}/${normalized_benchmark}"
  local log_path="$OUT_DIR/logs/seg_${arm}_seed${seed}_${normalized_benchmark}_pamr${PAMR}.log"
  mkdir -p "$run_out"
  echo
  echo "-------------------- SEG: seed=${seed} / ${arm} / ${normalized_benchmark} (PAMR=${PAMR}) --------------------"
  rm -f "$SEG_RESULTS_DIR/${weight_name}.json"
  MASTER_ADDR=127.0.0.1 python -m torch.distributed.run \
    --nproc_per_node="$NPROC_PER_NODE" \
    --master_port="$port" \
    src/open_vocabulary_segmentation/main.py \
    --eval \
    --eval_cfg "$model_cfg" \
    --eval_base_cfg "$eval_cfg" \
    --output "$run_out" \
    --opts "model.proj_name=${weight_name}" \
    2>&1 | tee "$log_path"

  # The repository evaluator also writes segmentation_results/<proj_name>.json.
  # Copy it immediately so PAMR=0/1 runs cannot overwrite each other's metrics.
  if [[ -f "$SEG_RESULTS_DIR/${weight_name}.json" ]]; then
    cp "$SEG_RESULTS_DIR/${weight_name}.json" "$run_out/metrics.json"
  else
    echo "[WARN] Evaluator did not create $SEG_RESULTS_DIR/${weight_name}.json" >&2
  fi
}

for seed in "${SEEDS[@]}"; do
  for arm in "${ARMS[@]}"; do
    case "$arm" in raw|rich|rich_weaken|rich_diversity|diversity) ;; *)
      echo "[ERROR] Unknown arm: $arm" >&2; exit 1 ;;
    esac
    for benchmark in $BENCHMARKS; do
      run_one_eval "$seed" "$arm" "$benchmark"
    done
  done
done

python experiments/subset5k_caption_diversity/collect_results.py \
  --root "$OUT_DIR" \
  --seg-root "$SEG_OUT" \
  --seg-results-dir "$SEG_RESULTS_DIR" \
  --weight-tag "$WEIGHT_TAG" \
  --seeds "$EVAL_SEEDS" \
  --arms "$EVAL_ARMS" \
  --benchmarks "$BENCHMARKS"

echo "[DONE] Segmentation evaluation completed (PAMR=${PAMR})."
