#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
PAMR="${PAMR:-0}"
case "$PAMR" in 0) suffix="";; 1) suffix="_pamr";; *) exit 2;; esac
mkdir -p segmentation_results
for seed in $SEEDS; do
  for arm in $ARMS; do
    weight="vitb_mlp_infonce_${WEIGHT_TAG}_s${seed}_${arm}"
    [[ -s "weights/$weight.pth" ]] || { echo "Missing weight $weight" >&2; exit 1; }
    for bench in $BENCHMARKS; do
      case "$bench" in voc20) name=voc;; context59) name=context;; coco_stuff) name=stuff;; ade20k) name=ade;; *) echo "Unknown benchmark $bench" >&2; exit 2;; esac
      dir="$OUT_DIR/segmentation/pamr${PAMR}/seed_${seed}/$arm/$bench"
      mkdir -p "$dir"
      if [[ "${SKIP_EXISTING:-0}" == 1 && -s "$dir/result.json" ]]; then continue; fi
      # Source evaluator writes a shared file per weight. Remove old file
      # so stale results cannot leak between PAMR modes. Do not run the
      # same weight concurrently in multiple evaluation processes.
      shared="segmentation_results/$weight.json"
      if [[ -f "$shared" ]]; then cp "$shared" "$dir/previous_shared.json"; rm "$shared"; fi
      python -m torch.distributed.run --nproc_per_node="${NPROC_PER_NODE:-1}" --master_port="${MASTER_PORT:-29617}" src/open_vocabulary_segmentation/main.py --eval --eval_cfg "src/open_vocabulary_segmentation/configs/$name/dinotext_${name}_vitb_mlp_infonce.yml" --eval_base_cfg "src/open_vocabulary_segmentation/configs/$name/eval_${name}${suffix}.yml" --output "$dir" --opts "model.proj_name=$weight" 2>&1 | tee "$dir/eval.log"
      python - "$shared" "$dir/result.json" "$bench" "$seed" "$arm" "$PAMR" <<'PY'
import json,sys,pathlib,math
src,dst,bench,seed,arm,pamr=sys.argv[1:]; data=json.load(open(src));
assert len(data)==1, f'Expected one fresh metric: {data}'
key,value=next(iter(data.items())); assert isinstance(value,(int,float)) and math.isfinite(value),data
p=pathlib.Path(dst); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(benchmark=bench,source_key=key,seed=int(seed),arm=arm,pamr=int(pamr),miou=value),indent=2)); tmp.replace(p)
PY
    done
  done
done
python "$EXP/collect_results.py" --root "$OUT_DIR"
