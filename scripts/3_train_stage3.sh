#!/usr/bin/env bash
# Stage III. Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/3_train_stage3.sh  (WARMSTART=<stage II ckpt> optional)
. "$(dirname "$0")/_common.sh"
ROOT="${ROOT:-$DATA/kubric_cf_v3}"
WARMSTART="${WARMSTART:-}"
OUT="${OUT:-$ROOT/stage2b_e2e/run1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cd "$SA2VA"
log "Stage III -> $OUT (warmstart='${WARMSTART}')"
"$PY_TRAIN" "$TRAIN/train_2b_e2e.py" --manifest "$ROOT/e2w_synth/manifest.jsonl" \
  --warmstart "$WARMSTART" --no-default-exclude \
  --out-dir "$OUT" --steps 3000 --save-every 250
