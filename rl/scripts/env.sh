# Paths and environments shared by the scripts (sourced). Override any of them in the environment.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export BZ_UPSTREAM=${BZ_UPSTREAM:-$(dirname "$ROOT")}                # the main repo: src/, run.py, data/mmerw, results/
export BZ_DEEPEYES=${BZ_DEEPEYES:-$BZ_UPSTREAM/third_party/DeepEyes} # Visual-Agent/DeepEyes + patches/deepeyes.patch
export BZ_DATA=${BZ_DATA:-$ROOT/data}                                # pilot data (scripts/build_pilot_data.py)
export BZ_CKPT=${BZ_CKPT:-$ROOT/ckpt}                                # training checkpoints
BZ_TRAIN_ENV=${BZ_TRAIN_ENV:-$ROOT/envs/deepeyes-rl}                 # training env (scripts/setup_train_env.sh)
# evaluation runs in the main environment (vllm 0.34): activate it, or set PYTHON and VLLM
PY=${PYTHON:-python}
VLLM=${VLLM:-vllm}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

# local snapshot of ChenShawn/DeepEyes-7B (download it once with huggingface-cli), or DEEPEYES_MODEL
deepeyes_model() {
  local m=${DEEPEYES_MODEL:-$(ls -d "$HF_HOME"/hub/models--ChenShawn--DeepEyes-7B/snapshots/*/ 2>/dev/null | head -1)}
  [ -n "$m" ] || { echo "DeepEyes-7B not found: set DEEPEYES_MODEL or download it into HF_HOME" >&2; return 1; }
  echo "${m%/}"
}
