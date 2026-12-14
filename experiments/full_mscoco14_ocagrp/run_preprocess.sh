#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

COCO_ROOT="${COCO_ROOT:-data/coco2014}"
BASE_TRAIN_PTH="${BASE_TRAIN_PTH:-outputs/full_mscoco14_ecsd/work/raw_train.pth}"
BASE_VAL_PTH="${BASE_VAL_PTH:-outputs/full_mscoco14_ecsd/work/raw_val.pth}"
OUT_DIR="${OUT_DIR:-outputs/full_mscoco14_ocagrp}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work}"
DISCOVERY_LIMIT="${DISCOVERY_LIMIT:-4500}"
DISCOVERY_SEED="${DISCOVERY_SEED:-123}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
DISCOVERY_BATCH_SIZE="${DISCOVERY_BATCH_SIZE:-1}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-1}"
CHUNK_IMAGES="${CHUNK_IMAGES:-256}"
DINO_HUB_SOURCE="${DINO_HUB_SOURCE:-github}"
DINO_REPO="${DINO_REPO:-facebookresearch/dinov2}"
DINO_IMAGE_SIZE="${DINO_IMAGE_SIZE:-448}"

[[ -f experiments/object_dino_agrp/core.py && -f experiments/object_dino_agrp/dino_runtime.py ]] || { echo "[ERROR] Install the previous object_dino_agrp package first (object_dino_agrp_talk2dino.zip)." >&2; exit 1; }
for f in "$BASE_TRAIN_PTH" "$BASE_VAL_PTH" "$COCO_ROOT/train2014" "$COCO_ROOT/val2014"; do
  [[ -e "$f" ]] || { echo "[ERROR] Missing required input: $f" >&2; exit 1; }
done
mkdir -p "$WORK_DIR/discovery_parts" "$OUT_DIR/logs" "$OUT_DIR/config_snapshot"

if [[ "${FORCE_ALL:-0}" == "1" ]]; then
  rm -rf "$WORK_DIR/discovery_parts" "$WORK_DIR/discovery" \
    "$WORK_DIR/features_train" "$WORK_DIR/features_val" \
    "$WORK_DIR/hybrid_train.pth" "$WORK_DIR/hybrid_train.meta.json" \
    "$WORK_DIR/hybrid_val.pth" "$WORK_DIR/hybrid_val.meta.json"
fi
if [[ "${FORCE_DISCOVERY:-0}" == "1" ]]; then
  rm -rf "$WORK_DIR/discovery_parts" "$WORK_DIR/discovery"
  FORCE_REGIONS=1
fi
if [[ "${FORCE_REGIONS:-0}" == "1" ]]; then
  rm -rf "$WORK_DIR/features_train" "$WORK_DIR/features_val" \
    "$WORK_DIR/hybrid_train.pth" "$WORK_DIR/hybrid_train.meta.json" \
    "$WORK_DIR/hybrid_val.pth" "$WORK_DIR/hybrid_val.meta.json"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

echo "============================================================"
echo "Full MSCOCO14 Raw Baseline vs OC-AGRP Hybrid preprocessing"
echo "COCO_ROOT       : $COCO_ROOT"
echo "BASE_TRAIN_PTH  : $BASE_TRAIN_PTH"
echo "BASE_VAL_PTH    : $BASE_VAL_PTH"
echo "DISCOVERY_LIMIT : $DISCOVERY_LIMIT (Train2014 only)"
echo "NPROC_PER_NODE  : $NPROC_PER_NODE"
echo "DINO_BATCH_SIZE : $DINO_BATCH_SIZE"
echo "============================================================"

python -m experiments.full_mscoco14_ocagrp.prepare_full validate \
  --train-pth "$BASE_TRAIN_PTH" --val-pth "$BASE_VAL_PTH" \
  --work "$WORK_DIR" --coco-root "$COCO_ROOT" \
  --expected-train-images "${EXPECTED_TRAIN_IMAGES:-82783}" \
  --expected-val-images "${EXPECTED_VAL_IMAGES:-40504}" \
  --captions-per-image 5 --discovery-limit "$DISCOVERY_LIMIT" \
  --discovery-seed "$DISCOVERY_SEED" \
  2>&1 | tee "$OUT_DIR/logs/source_audit.log"

DISCOVERY="$WORK_DIR/discovery/head_discovery.json"
if [[ ! -f "$DISCOVERY" ]]; then
  echo "[DISCOVERY] Running Object-DINO head discovery on sampled Train2014 images..."
  mkdir -p "$WORK_DIR/discovery_parts"
  rm -f "$WORK_DIR/discovery_parts"/rank_*.json
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
    -m experiments.full_mscoco14_ocagrp.extract_discovery_ddp \
    --base "$WORK_DIR/discovery_base.pth" --image-root "$COCO_ROOT" \
    --out-dir "$WORK_DIR/discovery_parts" --image-size "$DINO_IMAGE_SIZE" \
    --batch-size "$DISCOVERY_BATCH_SIZE" --num-clusters 12 --kmeans-seed 42 \
    --n-init 10 --iters 1 --hub-source "$DINO_HUB_SOURCE" --dinov2-repo "$DINO_REPO" \
    2>&1 | tee "$OUT_DIR/logs/discovery_ddp.log"
  python -m experiments.full_mscoco14_ocagrp.merge_discovery \
    --parts "$WORK_DIR/discovery_parts" --out "$DISCOVERY" \
    --expected-images "$DISCOVERY_LIMIT" --top-k 12 --final-top-k 6 \
    2>&1 | tee "$OUT_DIR/logs/discovery_merge.log"
else
  echo "[DISCOVERY] Reusing $DISCOVERY"
fi

for split in train val; do
  if [[ "$split" == "train" ]]; then
    manifest="$WORK_DIR/image_manifest_train.json"
    source="$BASE_TRAIN_PTH"
    expected="${EXPECTED_TRAIN_IMAGES:-82783}"
  else
    manifest="$WORK_DIR/image_manifest_val.json"
    source="$BASE_VAL_PTH"
    expected="${EXPECTED_VAL_IMAGES:-40504}"
  fi
  feature_dir="$WORK_DIR/features_${split}"
  hybrid_pth="$WORK_DIR/hybrid_${split}.pth"
  if [[ ! -f "$hybrid_pth" ]]; then
    echo "[REGION] Extracting $split OC-AGRP Hybrid features for $expected images..."
    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
      -m experiments.full_mscoco14_ocagrp.extract_hybrid_ddp \
      --manifest "$manifest" --image-root "$COCO_ROOT" --discovery "$DISCOVERY" \
      --out-dir "$feature_dir" --split "$split" --image-size "$DINO_IMAGE_SIZE" \
      --batch-size "$DINO_BATCH_SIZE" --chunk-images "$CHUNK_IMAGES" --iters 1 \
      --hub-source "$DINO_HUB_SOURCE" --dinov2-repo "$DINO_REPO" \
      2>&1 | tee "$OUT_DIR/logs/region_${split}_ddp.log"
    python -m experiments.full_mscoco14_ocagrp.prepare_full merge-hybrid \
      --split "$split" --source "$source" --features-dir "$feature_dir" \
      --discovery "$DISCOVERY" --out "$hybrid_pth" \
      2>&1 | tee "$OUT_DIR/logs/merge_${split}.log"
  else
    echo "[REGION] Reusing $hybrid_pth"
  fi
  python -m experiments.full_mscoco14_ocagrp.prepare_full audit-hybrid \
    --split "$split" --source "$source" --hybrid "$hybrid_pth" \
    2>&1 | tee "$OUT_DIR/logs/audit_hybrid_${split}.log"
done

cp configs/vitb_mlp_infonce.yaml "$OUT_DIR/config_snapshot/" 2>/dev/null || true
sha256sum configs/vitb_mlp_infonce.yaml > "$OUT_DIR/config_snapshot/vitb_mlp_infonce.yaml.sha256"
echo "[DONE] Full MSCOCO14 preprocessing completed."
