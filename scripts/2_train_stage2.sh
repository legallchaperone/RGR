#!/usr/bin/env bash
# Stage II. Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/2_train_stage2.sh
. "$(dirname "$0")/_common.sh"
MANIFEST="${MANIFEST:-$DATA/kubric_cf_v2/e2w_synth/manifest.jsonl}"
HEDIT="${HEDIT:-$DATA/kubric_cf_v2/hedit}"
OUT="${OUT:-$DATA/kubric_cf_v2/stage2a_real/run2}"

cd "$SA2VA"
export PYTHONPATH="$LOC${PYTHONPATH:+:$PYTHONPATH}"
log "precompute frozen-reasoner h_edit -> $HEDIT"
"$PY_TRAIN" "$TRAIN/precompute_hedit_v2.py" --manifest "$MANIFEST" --out "$HEDIT"

log "Stage II -> $OUT"
"$PY_VOID" "$TRAIN/train_2a_real.py" --manifest "$MANIFEST" --hedit-root "$HEDIT" \
  --out-dir "$OUT" --steps 2400
