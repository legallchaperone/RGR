#!/usr/bin/env bash
# Stage I. Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/1_train_stage1.sh
. "$(dirname "$0")/_common.sh"
CFGS="$LOC/e2w_localization/training/configs"
RUNS="$DATA/sa2va_stage1_runs"

cd "$SA2VA"
export PYTHONPATH="$SA2VA:$LOC"
for v in v2_davis:dualfork_v2 v5_fixedmevis:dualfork_v5; do
  cfg="$CFGS/sa2va_qwen7b_stage1_dualfork_${v%%:*}.py"; wd="$RUNS/${v##*:}"
  log "Stage I ${v##*:} -> $wd"
  "$PY_TRAIN" tools/train.py "$cfg" --work-dir "$wd" --deepspeed ""
done
