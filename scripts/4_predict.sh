#!/usr/bin/env bash
# Inference on both benchmark tracks. Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/4_predict.sh <ckpt.pt> <run_name>
. "$(dirname "$0")/_common.sh"
CKPT="${1:?usage: $0 <ckpt.pt> <run_name>}"
RUN="${2:?usage: $0 <ckpt.pt> <run_name>}"
RUNDIR="$EVALS/$RUN"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$RUNDIR"

cd "$SA2VA"
log "real track (32 tasks) -> $RUNDIR/clips"
"$PY_TRAIN" "$TRAIN/bench_predict_2b.py" --ckpt "$CKPT" --bench-root "$BENCH" \
  --scratch "$RUNDIR/clips"

log "sim track (30 tasks) -> $RUNDIR/sim_clips"
"$PY_TRAIN" "$TRAIN/bench_predict_2b_sim.py" --ckpt "$CKPT" \
  --manifest "$BENCH/kubric_bench/manifest.json" --data-root "$KADATA" \
  --scratch "$RUNDIR/sim_clips"
log "done; next: bash scripts/5_eval_bench.sh $RUN"
