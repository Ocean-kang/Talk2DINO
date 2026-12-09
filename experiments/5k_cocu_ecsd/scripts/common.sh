#!/usr/bin/env bash
# Source from another script, not directly.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
EXP=experiments/5k_cocu_ecsd
RUN_TAG="${RUN_TAG:-v1}"
[[ "$RUN_TAG" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid RUN_TAG' >&2; exit 2; }
OUT_DIR="${OUT_DIR:-outputs/5k_cocu_ecsd/$RUN_TAG}"
WORK_DIR="$OUT_DIR/work"
WEIGHT_TAG="cocu_ecsd5k_${RUN_TAG}"
ARMS="${ARMS:-raw rich_diversity ecsd cocu_ranked cocu_ecsd}"
SEEDS="${SEEDS:-123}"
BENCHMARKS="${BENCHMARKS:-voc20 context59 coco_stuff ade20k}"
mkdir -p "$WORK_DIR" "$OUT_DIR/logs"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
check_arms() {
  for arm in $ARMS; do
    case "$arm" in raw|rich_diversity|ecsd|cocu_ranked|cocu_ecsd|cocu_aug|cocu_b1|cocu_b2|cocu_b3) ;; *) echo "Unknown arm $arm" >&2; exit 2;; esac
  done
}
check_arms
