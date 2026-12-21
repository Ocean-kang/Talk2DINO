#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
E=experiments/full_mscoco14_hcr_v3
V=experiments/full_mscoco14_hcr_v2
py=${PYTHON:-python}
stage=${1:-check}
[[ -f $V/hcr_v2.py && -f $V/retrieval.py ]] || { echo "Install the repository HCR-v2 directory first"; exit 1; }
if [[ $stage == test ]]; then exec "$py" "$E/test_local.py"; fi
base=$(realpath -m outputs)
root=$(realpath -m "${RUN_DIR:-outputs/full_mscoco14_hcr_v3}")
export HCR_DIR=$(realpath -m "${HCR_DIR:-outputs/full_mscoco14_hcr}")
[[ $root == "$base/"* && "$root/" != "$HCR_DIR/"* && "$HCR_DIR/" != "$root/"* ]] || exit 2
export PAMR=${PAMR:-0} DEVICE=${DEVICE:-cuda:0}
arms=${ARMS:-dino_k50 dino_k200 random_k50}
seeds=${SEEDS:-123}
mkdir -p "$root/work"
summary(){
 "$py" - "$root" "$HCR_DIR" "${V2_DIR:-outputs/full_mscoco14_hcr_v2}" <<'PY'
import csv,sys,json
from pathlib import Path
root,old,v2=map(Path,sys.argv[1:])
data={}
for path in (old,v2):
    file=path/"per_seed_results.csv"
    if file.exists():
        for r in csv.DictReader(file.open(encoding="utf-8-sig")):
            data.setdefault((r["arm"],r["seed"],r["pamr"]),{})[r["benchmark"]]=float(r["miou"])
for p in root.glob("*_k*/seed*/segmentation/*/*/*/result.json"):
    arm,seed,_,_,pamr,bench,_=p.relative_to(root).parts
    data.setdefault((arm,seed[4:],pamr),{})[bench]=float(json.loads(p.read_text())["miou"])
cols=["voc20","context59","coco_stuff","ade20k"]
with (root/"summary.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["arm","seed","pamr",*cols,"avg4"])
    for key,d in sorted(data.items()):
        vals=[d.get(c,"") for c in cols]
        w.writerow([*key,*vals,sum(vals)/4 if "" not in vals else ""])
print(root/"summary.csv")
PY
}
case $stage in
 summary) summary; exit;;
 check|mine|student|eval|all|cls) ;;
 *) echo "Use test/check/cls/mine/student/eval/summary/all"; exit 2;;
esac
extract(){
 if [[ -n ${CLS_FILE:-} ]]; then [[ -s $CLS_FILE ]] || { echo "Missing $CLS_FILE"; exit 1; }; return; fi
 if [[ ! -s $root/work/dino_cls.pt ]]; then
   coco=${COCO_ROOT:-data/coco2014}
   "$py" experiments/local_cocu/extract_dino_cls_features.py --caption "$coco/annotations/captions_train2014.json" --image_dir "$coco/train2014" --output "$root/work"
 fi
}
if [[ $stage == cls ]]; then extract; exit; fi
run(){
 "$py" -u "$E/local.py" "$1" --seed "$seed" 2>&1 | tee -a "$OUT_DIR/logs/${1}_s$seed.log"
}
for arm in $arms; do
 [[ $arm =~ ^(dino|random)_k[1-9][0-9]*$ ]] || exit 2
 export OUT_DIR="$root/$arm"
 mkdir -p "$OUT_DIR/logs"
 for seed in $seeds; do
   [[ $seed =~ ^(0|[1-9][0-9]*)$ ]] || exit 2
   echo "=== $arm seed $seed ==="
   run check
   if [[ $stage == mine || $stage == all ]]; then
     if [[ $arm == dino_* ]]; then extract; fi
     run mine
   fi
   if [[ $stage == student || $stage == all ]]; then run student; fi
   if [[ $stage == eval || $stage == all ]]; then
     SEEDS=$seed bash "$V/run.sh" eval
     summary
   fi
 done
done
