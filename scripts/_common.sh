set -euo pipefail
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
set -a; . "$_HERE/../env/paths.env"; set +a

PY_TRAIN="${PY_TRAIN:-python}"
PY_VOID="${PY_VOID:-python}"
SECRETS="${CFV_SECRETS:-$HOME/.cfvedit_env}"

SA2VA="$CFV_REPO/e2w/packages/localization/third_party/sa2va"
LOC="$CFV_REPO/e2w/packages/localization"
TRAIN="$CFV_REPO/e2w/packages/generation/training"
BENCH="$CFV_REPO/cf_vedit_bench"

DATA="$CFV_DATA/e2w-data"
EVALS="${EVALS:-$DATA/evals/bench}"
export KADATA="${KADATA:-$BENCH/kubric_bench/assets}"

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

ts() { date '+%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*"; }
load_secrets() {
  [ -f "$SECRETS" ] || { echo "missing $SECRETS (needs OPENROUTER_API_KEY)" >&2; exit 1; }
  set -a; . "$SECRETS"; set +a
}
