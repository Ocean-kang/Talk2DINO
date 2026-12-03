#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
mkdir -p weights segmentation_results
modes="$PAMR"; [[ "$PAMR" != both ]] || modes='0 1'
valid_result(){ python - "$1" "$2" <<'PY'
import json, math, sys
try:
    v=json.load(open(sys.argv[1]))[sys.argv[2]]
    assert type(v) in (float,int) and math.isfinite(v)
except (OSError, ValueError, KeyError, TypeError, AssertionError):
    sys.exit(1)
PY
}
for scale in $SCALES; do for arm in $ARMS; do for seed in $SEEDS; do
 ckpt="$OUTPUT_ROOT/checkpoints/$scale/$arm/seed${seed}.pth"; require_file "$ckpt"
 for p in $modes; do
  tag="${TAG_PREFIX}_${scale}_${arm}_seed${seed}_pamr${p}"
  link="weights/$tag.pth"
  if [[ -e "$link" && ! -L "$link" ]]; then echo "Refusing to replace real weight $link" >&2; exit 2; fi
  ln -sfn "$(realpath "$ckpt")" "$link"
  result="segmentation_results/$tag.json"
  suffix=''; flag=false; if [[ "$p" == 1 ]]; then suffix='_pamr'; flag=true; fi
  for b in $BENCHMARKS; do
   case "$b" in voc20) folder=voc;; context59) folder=context;; coco_stuff) folder=stuff;; ade20k) folder=ade;; *) echo "Unknown benchmark $b" >&2; exit 2;; esac
   cfg_dir="src/open_vocabulary_segmentation/configs/$folder"
   cfg="$cfg_dir/dinotext_${folder}_vitb_mlp_infonce.yml"
   base="$cfg_dir/eval_${folder}${suffix}.yml"
   require_file "$cfg"; require_file "$base"
   out="$OUTPUT_ROOT/segmentation/pamr$p/$scale/$arm/seed$seed/$b"
   mkdir -p "$out"
   # Only skip if the experiment-local result and upstream result both exist.
   if [[ "$SKIP_EXISTING" == 1 && -f "$out/segmentation_results.json" && -f "$result" ]] && valid_result "$out/segmentation_results.json" "$b" && valid_result "$result" "$b"; then
    echo "[SKIP] $tag $b"; continue
   fi
   # Clear this benchmark key so stale output cannot be mistaken for a new success.
   rm -f "$out/segmentation_results.json"
   python - "$result" "$b" <<'PY'
import json,sys,os
from pathlib import Path
p=Path(sys.argv[1]); b=sys.argv[2]
if p.exists():
    d=json.loads(p.read_text()); d.pop(b,None)
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(d)); os.replace(tmp,p)
PY
   python -m torch.distributed.run --nproc_per_node="$NPROC_PER_NODE" --master_port="$MASTER_PORT" src/open_vocabulary_segmentation/main.py --eval --eval_cfg "$cfg" --eval_base_cfg "$base" --output "$out" --opts "model.proj_name=$tag" "evaluate.pamr=$flag" 2>&1 | tee "$OUTPUT_ROOT/logs/eval_${tag}_${b}.log"
   valid_result "$result" "$b" || { echo "[ERROR] Missing valid result $tag $b" >&2; exit 2; }
   cp "$result" "$out/segmentation_results.json"
  done
 done
done; done; done
