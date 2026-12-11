#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
PAMR="${PAMR:-0}"
case "$PAMR" in 0) suffix="";; 1) suffix="_pamr";; *) echo "PAMR must be 0 or 1" >&2; exit 2;; esac
SEEDS="${SEEDS:-123}"
EVAL_ARMS="${EVAL_ARMS:-ecsd clip_t022}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29617}"
mkdir -p weights segmentation_results "$OUT_DIR/segmentation"

for seed in $SEEDS; do
  for arm in $EVAL_ARMS; do
    tag="${WEIGHT_TAG}_s${seed}_${arm}"
    weight_name="vitb_mlp_infonce_${tag}"
    stored_weight="$OUT_DIR/weights/${weight_name}.pth"
    root_link="$ROOT/weights/${weight_name}.pth"
    [[ -s "$stored_weight" ]] || { echo "Missing experiment checkpoint: $stored_weight" >&2; exit 1; }
    if [[ -e "$root_link" || -L "$root_link" ]]; then
      echo "Root weight path already exists, refusing to replace it: $root_link" >&2
      exit 2
    fi
    (
      ln -s "$(realpath "$stored_weight")" "$root_link"
      trap 'rm -f "$root_link"' EXIT
      shared="segmentation_results/${weight_name}.json"
      # main.py log_results() accumulates benchmark keys in this one JSON file.
      # Remove it once per weight, not once per benchmark.
      rm -f "$shared"
      for requested_benchmark in $BENCHMARKS; do
        benchmark="$requested_benchmark"
        case "$benchmark" in
          voc20)
            model_cfg="src/open_vocabulary_segmentation/configs/voc/dinotext_voc_vitb_mlp_infonce.yml"
            eval_cfg="src/open_vocabulary_segmentation/configs/voc/eval_voc${suffix}.yml"
            ;;
          context59|pc59)
            benchmark="context59"
            model_cfg="src/open_vocabulary_segmentation/configs/context/dinotext_context_vitb_mlp_infonce.yml"
            eval_cfg="src/open_vocabulary_segmentation/configs/context/eval_context${suffix}.yml"
            ;;
          coco_stuff)
            model_cfg="src/open_vocabulary_segmentation/configs/stuff/dinotext_stuff_vitb_mlp_infonce.yml"
            eval_cfg="src/open_vocabulary_segmentation/configs/stuff/eval_stuff${suffix}.yml"
            ;;
          ade20k)
            model_cfg="src/open_vocabulary_segmentation/configs/ade/dinotext_ade_vitb_mlp_infonce.yml"
            eval_cfg="src/open_vocabulary_segmentation/configs/ade/eval_ade${suffix}.yml"
            ;;
          *) echo "Unsupported benchmark: $benchmark" >&2; exit 2 ;;
        esac
        [[ -f "$model_cfg" && -f "$eval_cfg" ]] || { echo "Missing eval config: $model_cfg or $eval_cfg" >&2; exit 1; }
        run_out="$OUT_DIR/segmentation/pamr${PAMR}/seed_${seed}/${arm}/${benchmark}"
        mkdir -p "$run_out"
        echo "[EVAL] seed=$seed arm=$arm benchmark=$benchmark PAMR=$PAMR"
        python -m torch.distributed.run \
          --nproc_per_node="$NPROC_PER_NODE" --master_port="$MASTER_PORT" \
          src/open_vocabulary_segmentation/main.py --eval \
          --eval_cfg "$model_cfg" --eval_base_cfg "$eval_cfg" \
          --output "$run_out" --opts "model.proj_name=${weight_name}" \
          2>&1 | tee "$run_out/eval.log"
      done
      [[ -s "$shared" ]] || { echo "Evaluator did not produce $shared" >&2; exit 1; }
      python - "$shared" "$OUT_DIR/segmentation/pamr${PAMR}/seed_${seed}/${arm}" "$BENCHMARKS" "$seed" "$arm" "$PAMR" <<'PY'
import json, math, pathlib, sys
src, root, benchmarks, seed, arm, pamr = sys.argv[1:]
data = json.loads(pathlib.Path(src).read_text(encoding="utf-8"))
if not isinstance(data, dict):
    raise SystemExit("Expected benchmark dictionary in shared result file")
root = pathlib.Path(root)
for requested in benchmarks.split():
    benchmark = "context59" if requested == "pc59" else requested
    if benchmark not in data:
        raise SystemExit("Missing benchmark {!r} in {}. Available: {}".format(benchmark, src, sorted(data)))
    value = float(data[benchmark])
    if not math.isfinite(value):
        raise SystemExit("Non-finite mIoU for {}: {}".format(benchmark, value))
    out = {
        "benchmark": benchmark,
        "seed": int(seed),
        "arm": arm,
        "pamr": int(pamr),
        "miou": value,
    }
    path = root / benchmark / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(path)
PY
      cp "$shared" "$OUT_DIR/segmentation/pamr${PAMR}/seed_${seed}/${arm}/all_benchmarks.json"
      rm -f "$shared"
    )
  done
done
python "$EXP/src/collect_results.py" --output-dir "$OUT_DIR"
echo "[DONE] Segmentation evaluation completed."
