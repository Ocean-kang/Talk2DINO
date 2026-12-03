#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
python "$PREP" manifests --out-root "$OUTPUT_ROOT"
# Optional: materialize selected scales now; default is lazy in 05_train.sh.
if [[ "${MATERIALIZE:-0}" == 1 ]]; then
 for scale in $SCALES; do for arm in $ARMS; do
  f="$WORK_DIR/$scale/train_${arm}.pth"
  if [[ "$SKIP_EXISTING" == 1 && -f "$f" ]]; then continue; fi
  python "$PREP" materialize --out-root "$OUTPUT_ROOT" --scale "$scale" --arm "$arm"
 done; done
fi
