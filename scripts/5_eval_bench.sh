#!/usr/bin/env bash
# Score a run on CF-VEdit Bench. Usage: bash scripts/5_eval_bench.sh <run_name> [clips_dir] [sim_clips_dir]
. "$(dirname "$0")/_common.sh"
RUN="${1:?usage: $0 <run_name> [clips_dir] [sim_clips_dir]}"
CLIPS="${2:-$EVALS/$RUN/clips}"
SIM_CLIPS="${3:-$EVALS/$RUN/sim_clips}"
JUDGES="${JUDGES:-qwen/qwen3.7-plus minimax/minimax-m3 moonshotai/kimi-k3}"
R="results/$RUN"

cd "$BENCH"
log "package + validate real track"
python3 tools/make_prediction_run.py --run-name "$RUN" --model-name "$RUN" \
  --model-version "$RUN" --overwrite --cmd "cp $CLIPS/{sample_id}.mp4 {out}"
python3 bench.py validate "$RUN"

if [ -d "$SIM_CLIPS" ]; then
  log "sim track"
  "$PY_TRAIN" evaluate_sim_track.py --run "$RUN" --clips "$SIM_CLIPS" \
    --manifest kubric_bench/manifest.json --data-root "$KADATA" --space dinov2
fi

load_secrets
PASSES=()
for model in $JUDGES; do
  tag="${model##*/}"
  log "VLM judge $model"
  python3 bench.py score "$RUN" --judge vlm --judge-model "$model" --frames 8
  cp "$R/vlm_raw_judge.jsonl" "$R/raw.$tag.jsonl"
  PASSES+=(--pass "$R/raw.$tag.jsonl")
done

log "median merge + report + overall"
python3 tools/merge_judge_passes.py --run "$RUN" "${PASSES[@]}" \
  --output "$R/merged.jsonl" --meta "$R/self_consistency.json"
PROMPT_SHA="$(sha256sum judges/vlm_prompts.jsonl | cut -d" " -f1)"
python3 bench.py score "$RUN" --judge vlm --judge-output "$R/merged.jsonl" \
  --judge-backend openrouter-panel --judge-model "median($JUDGES)" \
  --judge-temperature 0 --judge-prompt-sha256 "$PROMPT_SHA"
python3 bench.py report "$RUN" --judge vlm
if [ -d "$SIM_CLIPS" ]; then python3 bench.py overall "$RUN" --judge vlm; fi
log "done -> $BENCH/$R"
