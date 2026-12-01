#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

OUT_ROOT="${OUT_ROOT:-outputs/subset10k_scale_sensitivity}"

PAMR="${PAMR:-0}"

if [[ "$PAMR" != "0" && "$PAMR" != "1" ]]; then
    echo "[ERROR] PAMR must be 0 or 1, got: $PAMR" >&2
    exit 1
fi

PAMR_TAG="pamr${PAMR}"
PAMR_BOOL="false"

if [[ "$PAMR" == "1" ]]; then
    PAMR_BOOL="true"
fi

SEG_OUT="$OUT_ROOT/segmentation/$PAMR_TAG"
LOG_OUT="$OUT_ROOT/logs/$PAMR_TAG"
RESULT_OUT="$OUT_ROOT/results/$PAMR_TAG"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29617}"
SEEDS="${SEEDS:-123 456 789}"
SCALES="${SCALES:-1k 2k 3k 4k 5k 6k 7k 8k 9k 10k}"
ARMS="${ARMS:-raw rich}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"

mkdir -p "$SEG_OUT" "$LOG_OUT" "$RESULT_OUT" segmentation_results

echo "============================================"
echo "[EVAL] Talk2DINO subset10k OVSS"
echo "[PAMR] $PAMR_BOOL"
echo "[PAMR_TAG] $PAMR_TAG"
echo "[SEEDS] $SEEDS"
echo "[SCALES] $SCALES"
echo "[ARMS] $ARMS"
echo "[BENCHMARKS] $BENCHMARKS"
echo "============================================"

run_one() {
    local scale="$1"
    local seed="$2"
    local arm="$3"
    local benchmark="$4"

    local proj="vitb_mlp_infonce_scale${scale}_s${seed}_${arm}"
    local model_cfg eval_cfg

    case "$benchmark" in
        voc20)
            model_cfg="src/open_vocabulary_segmentation/configs/voc/dinotext_voc_vitb_mlp_infonce.yml"
            eval_cfg="src/open_vocabulary_segmentation/configs/voc/eval_voc.yml"
            ;;
        context59)
            model_cfg="src/open_vocabulary_segmentation/configs/context/dinotext_context_vitb_mlp_infonce.yml"
            eval_cfg="src/open_vocabulary_segmentation/configs/context/eval_context.yml"
            ;;
        coco_stuff)
            model_cfg="src/open_vocabulary_segmentation/configs/stuff/dinotext_stuff_vitb_mlp_infonce.yml"
            eval_cfg="src/open_vocabulary_segmentation/configs/stuff/eval_stuff.yml"
            ;;
        ade20k)
            model_cfg="src/open_vocabulary_segmentation/configs/ade/dinotext_ade_vitb_mlp_infonce.yml"
            eval_cfg="src/open_vocabulary_segmentation/configs/ade/eval_ade.yml"
            ;;
        *)
            echo "[ERROR] Unsupported benchmark: $benchmark" >&2
            return 2
            ;;
    esac

    # PAMR=1 selects the original PAMR-specific YAML.
    if [[ "$PAMR" == "1" ]]; then
        eval_cfg="${eval_cfg%.yml}_pamr.yml"
    fi

    [[ -f "weights/${proj}.pth" ]] || {
        echo "[ERROR] Missing weights/${proj}.pth" >&2
        return 1
    }

    [[ -f "$model_cfg" && -f "$eval_cfg" ]] || {
        echo "[ERROR] Missing config: $eval_cfg" >&2
        return 1
    }

    local result="$RESULT_OUT/${proj}.json"
    local global_result="segmentation_results/${proj}.json"

    # Check results independently for PAMR=0 and PAMR=1.
    if [[ "$SKIP_EXISTING" == "1" && -f "$result" ]] && \
       python - "$result" "$benchmark" <<'PY'
import json, sys
try:
    with open(sys.argv[1]) as f:
        data = json.load(f)
    sys.exit(0 if sys.argv[2] in data else 1)
except Exception:
    sys.exit(1)
PY
    then
        cp "$result" "$global_result"
        echo "[SKIP] $PAMR_TAG $proj / $benchmark"
        return 0
    fi

    local run_out="$SEG_OUT/$scale/seed${seed}/${arm}/${benchmark}"
    local log_file="$LOG_OUT/seg_${scale}_s${seed}_${arm}_${benchmark}.log"

    mkdir -p "$run_out"

    echo "--------------------------------------------"
    echo "[EVAL] scale=$scale seed=$seed arm=$arm benchmark=$benchmark"
    echo "[PAMR] $PAMR_BOOL"
    echo "[CONFIG] $eval_cfg"
    echo "[OUTPUT] $run_out"
    echo "--------------------------------------------"

    python -m torch.distributed.run \
        --nproc_per_node="$NPROC_PER_NODE" \
        --master_port="$MASTER_PORT" \
        src/open_vocabulary_segmentation/main.py \
        --eval \
        --eval_cfg "$model_cfg" \
        --eval_base_cfg "$eval_cfg" \
        --output "$run_out" \
        --opts \
            "model.proj_name=${proj}" \
            "evaluate.pamr=${PAMR_BOOL}" \
        2>&1 | tee "$log_file"

    # Save this benchmark result into the PAMR-specific result directory.
    python - "$global_result" "$result" "$benchmark" <<'PY'
import json, sys, os

src, dst, benchmark = sys.argv[1:]

if not os.path.isfile(src):
    raise SystemExit(f"[ERROR] Missing evaluator result: {src}")

with open(src) as f:
    source = json.load(f)

if benchmark not in source:
    raise SystemExit(f"[ERROR] Benchmark {benchmark} missing in {src}")

data = {}
if os.path.isfile(dst):
    with open(dst) as f:
        data = json.load(f)

data[benchmark] = source[benchmark]

os.makedirs(os.path.dirname(dst), exist_ok=True)
tmp = dst + ".tmp"

with open(tmp, "w") as f:
    json.dump(data, f, indent=4)

os.replace(tmp, dst)

print(f"[SAVED] {dst}")
PY

    # Keep the legacy result path compatible with the existing collector.
    # It reflects the currently selected PAMR setting only.
    cp "$result" "$global_result"
}

for seed in $SEEDS; do
    for scale in $SCALES; do
        for arm in $ARMS; do
            for benchmark in $BENCHMARKS; do
                run_one "$scale" "$seed" "$arm" "$benchmark"
            done
        done
    done
done

echo "============================================"
echo "[DONE] OVSS evaluation finished."
echo "[PAMR] $PAMR_BOOL"
echo "[RESULTS] $RESULT_OUT"
echo "[LOGS] $LOG_OUT"
echo "============================================"
