#!/bin/bash
# Turn a training checkpoint into a servable HuggingFace model (CPU only, ~1 min).
#   bash scripts/merge_ckpt.sh ckpt/pilot_A/global_step_50
# This verl version's "hf_model" checkpoint content writes only config and tokenizer into actor/huggingface;
# the weights come from merging the FSDP shards (DeepEyes/scripts/model_merger.py). config.json and
# generation_config.json are then taken from the base DeepEyes-7B snapshot, so the served model differs from the
# base model in its weights only (the merger writes torch_dtype float32 and drops generation_config.json).
set -euo pipefail
STEP_DIR=${1:?checkpoint dir global_step_N}
source "$(dirname "$0")/env.sh"
A=$STEP_DIR/actor
BASE=$(deepeyes_model)
CUDA_VISIBLE_DEVICES="" "$BZ_TRAIN_ENV/bin/python" "$BZ_DEEPEYES/scripts/model_merger.py" \
  --backend fsdp --hf_model_path "$A/huggingface" --local_dir "$A" --target_dir "$A/huggingface"
cp "$BASE/config.json" "$BASE/generation_config.json" "$A/huggingface/"
ls -la "$A/huggingface" | grep -E 'safetensors|config'
