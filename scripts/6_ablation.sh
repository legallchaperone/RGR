#!/usr/bin/env bash
# Inference-time ablations. Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/6_ablation.sh <ckpt.pt> <a00_run_name>
. "$(dirname "$0")/_common.sh"
CKPT="${1:?usage: $0 <ckpt.pt> <a00_run_name>}"
A00="${2:?usage: $0 <ckpt.pt> <a00_run_name>}"
EXP="${EXP:-$DATA/evals/ablation/$(date -u +%Y%m%dT%H%M%S)}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cd "$SA2VA"
for v in a01 a02 a03 a04 a05 exact; do
  tracks="real sim"; [ "$v" = exact ] && tracks="sim"
  for t in $tracks; do
    log "render $v/$t"
    "$PY_TRAIN" "$TRAIN/ablate_2b.py" --ckpt "$CKPT" --variant "$v" --track "$t" \
      --out-dir "$EXP/renders/$v/$t"
  done
done

for v in a01 a02 a03 a04 a05; do
  bash "$CFV_REPO/scripts/5_eval_bench.sh" "abl_$v" "$EXP/renders/$v/real" "$EXP/renders/$v/sim"
done
log "score exact (sim track only)"
(cd "$BENCH" && "$PY_TRAIN" evaluate_sim_track.py --run abl_exact --clips "$EXP/renders/exact/sim" \
  --manifest kubric_bench/manifest.json --data-root "$KADATA" --space dinov2)

RUNS="a00:real=$A00,a00:sim=$A00"
for v in a01 a02 a03 a04 a05; do RUNS+=",$v:real=abl_$v,$v:sim=abl_$v"; done
RUNS+=",exact:sim=abl_exact"
log "aggregate -> $EXP"
python3 "$TRAIN/aggregate_ablation.py" --exp-root "$EXP" --runs "$RUNS"
