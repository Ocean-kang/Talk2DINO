#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
mkdir -p weights segmentation_results

if [[ "$PAMR" == "both" ]]; then PAMR_VALUES="0 1"; else PAMR_VALUES="$PAMR"; fi
for p in $PAMR_VALUES; do
  [[ "$p" == "0" || "$p" == "1" ]] || { echo "[ERROR] PAMR must be 0, 1, or both (got $PAMR)" >&2; exit 2; }
done

for scale in $SCALES; do
  for arm in $ARMS; do
    for seed in $SEEDS; do
      tag="subset20k_${scale}_${arm}_seed${seed}"
      ckpt="${OUTPUT_ROOT}/checkpoints/${scale}/${arm}/seed${seed}.pth"
      require_file "$ckpt"
      for pamr in $PAMR_VALUES; do
        if [[ "$pamr" == "1" ]]; then pamr_bool=true; else pamr_bool=false; fi
        eval_tag="${tag}_pamr${pamr}"
        weight_link="weights/${eval_tag}.pth"
        ln -sfn "$(realpath "$ckpt")" "$weight_link"

        for benchmark in $BENCHMARKS; do
          case "$benchmark" in
            voc20)
              eval_cfg="src/open_vocabulary_segmentation/configs/voc/dinotext_voc_vitb_mlp_infonce.yml"
              if [[ "$pamr" == "1" ]]; then eval_base="src/open_vocabulary_segmentation/configs/voc/eval_voc_pamr.yml"; else eval_base="src/open_vocabulary_segmentation/configs/voc/eval_voc.yml"; fi
              ;;
            context59)
              eval_cfg="src/open_vocabulary_segmentation/configs/context/dinotext_context_vitb_mlp_infonce.yml"
              if [[ "$pamr" == "1" ]]; then eval_base="src/open_vocabulary_segmentation/configs/context/eval_context_pamr.yml"; else eval_base="src/open_vocabulary_segmentation/configs/context/eval_context.yml"; fi
              ;;
            coco_stuff)
              eval_cfg="src/open_vocabulary_segmentation/configs/stuff/dinotext_stuff_vitb_mlp_infonce.yml"
              if [[ "$pamr" == "1" ]]; then eval_base="src/open_vocabulary_segmentation/configs/stuff/eval_stuff_pamr.yml"; else eval_base="src/open_vocabulary_segmentation/configs/stuff/eval_stuff.yml"; fi
              ;;
            ade20k)
              eval_cfg="src/open_vocabulary_segmentation/configs/ade/dinotext_ade_vitb_mlp_infonce.yml"
              if [[ "$pamr" == "1" ]]; then eval_base="src/open_vocabulary_segmentation/configs/ade/eval_ade_pamr.yml"; else eval_base="src/open_vocabulary_segmentation/configs/ade/eval_ade.yml"; fi
              ;;
            *) echo "[ERROR] unsupported benchmark: $benchmark" >&2; exit 2 ;;
          esac
          require_file "$eval_cfg"
          require_file "$eval_base"
          result_json="segmentation_results/${eval_tag}.json"
          if [[ "$SKIP_EXISTING" == "1" && -f "$result_json" ]]; then
            if python - "$result_json" "$benchmark" <<'PY'
import json,sys
try:
 d=json.load(open(sys.argv[1])); sys.exit(0 if sys.argv[2] in d else 1)
except Exception: sys.exit(1)
PY
            then echo "[SKIP] $eval_tag / $benchmark already in $result_json"; continue; fi
          fi
          eval_out="${OUTPUT_ROOT}/segmentation/pamr${pamr}/${scale}/${arm}/seed${seed}/${benchmark}"
          log="${OUTPUT_ROOT}/logs/eval_pamr${pamr}_${scale}_${arm}_seed${seed}_${benchmark}.log"
          mkdir -p "$eval_out" "$(dirname "$log")"
          echo "[EVAL] $eval_tag benchmark=$benchmark PAMR=$pamr"
          set +e
          python -m torch.distributed.run \
            --nproc_per_node="$NPROC_PER_NODE" \
            --master_port="$MASTER_PORT" \
            src/open_vocabulary_segmentation/main.py \
            --eval \
            --eval_cfg "$eval_cfg" \
            --eval_base_cfg "$eval_base" \
            --output "$eval_out" \
            --opts "model.proj_name=${eval_tag}" "evaluate.pamr=${pamr_bool}" 2>&1 | tee "$log"
          status=${PIPESTATUS[0]}
          set -e
          if [[ $status -ne 0 ]]; then echo "[ERROR] evaluation failed: $eval_tag / $benchmark" >&2; exit "$status"; fi
          if [[ -f "$result_json" ]]; then cp "$result_json" "${eval_out}/segmentation_results.json"; fi
        done
      done
    done
  done
done
echo "[DONE] requested segmentation evaluations finished (PAMR=$PAMR)"
