#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

EVAL_SEEDS="${EVAL_SEEDS:-456 789}"
EVAL_ARMS="${EVAL_ARMS:-$ARMS_DEFAULT}"
BENCHMARKS="${BENCHMARKS:-$BENCHMARKS_DEFAULT}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29627}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

[[ "$PAMR" == "0" ]] || { echo "This confirmatory package fixes PAMR=0 to match the imported Seed-123 results." >&2; exit 2; }
mkdir -p weights segmentation_results "$OUT_DIR/segmentation"

for seed in $EVAL_SEEDS; do
  if [[ "$seed" == "123" && "${ALLOW_REEVAL_SEED123:-0}" != "1" ]]; then
    echo "Seed 123 results are imported from v2. Set ALLOW_REEVAL_SEED123=1 only if intentional." >&2
    exit 2
  fi
  for arm in $EVAL_ARMS; do
    tag="${WEIGHT_TAG}_s${seed}_${arm}"
    weight_name="vitb_mlp_infonce_${tag}"
    stored_weight="$OUT_DIR/weights/${weight_name}.pth"
    root_link="$ROOT/weights/${weight_name}.pth"
    [[ -s "$stored_weight" ]] || { echo "Missing checkpoint: $stored_weight" >&2; exit 1; }

    arm_out="$OUT_DIR/segmentation/pamr0/seed_${seed}/${arm}"
    complete=1
    for bench in $BENCHMARKS; do
      [[ -s "$arm_out/$bench/result.json" ]] || complete=0
    done
    if [[ "$complete" == "1" && "$SKIP_EXISTING" == "1" ]]; then
      echo "[SKIP] evaluation already complete: seed=$seed arm=$arm"
      continue
    fi
    if [[ -e "$root_link" || -L "$root_link" ]]; then
      echo "Root weight path already exists; refusing to replace: $root_link" >&2
      exit 2
    fi
    if [[ -d "$arm_out" && "$complete" != "1" ]]; then
      echo "Partial evaluation exists at $arm_out. Set OVERWRITE_EVAL=1 to rerun this arm." >&2
      [[ "${OVERWRITE_EVAL:-0}" == "1" ]] || exit 2
      rm -rf "$arm_out"
    fi

    (
      ln -s "$(realpath "$stored_weight")" "$root_link"
      trap 'rm -f "$root_link"' EXIT
      shared="segmentation_results/${weight_name}.json"
      rm -f "$shared"
      for requested_benchmark in $BENCHMARKS; do
        benchmark="$requested_benchmark"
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
          *) echo "Unsupported benchmark: $benchmark" >&2; exit 2 ;;
        esac
        [[ -f "$model_cfg" && -f "$eval_cfg" ]] || { echo "Missing eval config for $benchmark" >&2; exit 1; }
        run_out="$arm_out/$benchmark"
        mkdir -p "$run_out"
        echo "[EVAL] seed=$seed arm=$arm benchmark=$benchmark PAMR=0"
        python -m torch.distributed.run \
          --nproc_per_node="$NPROC_PER_NODE" --master_port="$MASTER_PORT" \
          src/open_vocabulary_segmentation/main.py --eval \
          --eval_cfg "$model_cfg" --eval_base_cfg "$eval_cfg" \
          --output "$run_out" --opts "model.proj_name=${weight_name}" \
          2>&1 | tee "$run_out/eval.log"
      done
      [[ -s "$shared" ]] || { echo "Evaluator did not produce $shared" >&2; exit 1; }
      python - "$shared" "$arm_out" "$BENCHMARKS" "$seed" "$arm" <<'PY'
import json, math, pathlib, sys
src, root, benchmarks, seed, arm = sys.argv[1:]
data = json.loads(pathlib.Path(src).read_text(encoding="utf-8"))
if not isinstance(data, dict):
    raise SystemExit("Expected benchmark dictionary")
root = pathlib.Path(root)
for benchmark in benchmarks.split():
    if benchmark not in data:
        raise SystemExit(f"Missing benchmark {benchmark}; available={sorted(data)}")
    value = float(data[benchmark])
    if not math.isfinite(value):
        raise SystemExit(f"Non-finite mIoU for {benchmark}")
    out = {"benchmark": benchmark, "seed": int(seed), "arm": arm, "pamr": 0, "miou": value}
    path = root / benchmark / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(path)
PY
      cp "$shared" "$arm_out/all_benchmarks.json"
      rm -f "$shared"
    )
  done
done

python "$EXP/src/collect_results.py" --output-dir "$OUT_DIR"
echo "[DONE] OVSS evaluation completed."
