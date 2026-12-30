#!/bin/bash
# RL pilot: continue DeepEyes-7B with GRPO on 600 MME-RealWorld OCR questions (half motion-blurred).
#   bash scripts/train_pilot.sh A    # zoom + image_restore_tool
#   bash scripts/train_pilot.sh C1   # zoom only (control: same data, same steps)
# Settings follow DeepEyes examples/agent/final_merged_v1v8_thinklite.sh, scaled down to 3 GPUs:
#   batch 256 x 16 rollouts -> 24 x 8, max_turns 5, lr 1e-6, no KL, GRPO, params/optimizer offloaded.
#   Unlike upstream, vLLM frees its KV cache during the update (free_cache_engine, which needs enforce_eager):
#   with ~5k-token images the update OOMs next to a resident KV cache on a 140 GB card.
# Overrides: GPUS (default 0,1,2), BATCH (24), EPOCHS (2), STEPS (unset = all), VLLM_UTIL (0.45),
#            SMOKE=1 (2 steps, saves at step 2, no validation, own log and checkpoint dir),
#            VAL_ONLY=1 (only the step-0 validation on val_<variant>.parquet).
set -euo pipefail
VARIANT=${1:?A or C1}
source "$(dirname "$0")/env.sh"
HERE=$ROOT
E=$BZ_TRAIN_ENV
DATA=$BZ_DATA/pilot
CKPT=$BZ_CKPT
MODEL=$(deepeyes_model)
GPUS=${GPUS:-0,1,2}
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
EXP=pilot_${VARIANT}${SMOKE:+_smoke}${VAL_ONLY:+_valonly}
LOG=$HERE/logs/$EXP
mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES=$GPUS
export PYTHONUNBUFFERED=1
export BZ_REWARD_LOG=$LOG/reward.jsonl
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray_bz_$USER}   # Ray needs Unix sockets: keep it on a local disk
export TOKENIZERS_PARALLELISM=false
EXTRA=()
if [ -n "${VAL_ONLY:-}" ]; then      # validation only (step-0 numbers / test the val path), own log dir
  EXTRA+=(trainer.val_before_train=True +trainer.val_only=True)
elif [ -n "${SMOKE:-}" ]; then
  EXTRA+=(trainer.total_training_steps=2 trainer.save_freq=2 trainer.val_before_train=False)   # saves once: tests the checkpoint path
elif [ -n "${STEPS:-}" ]; then
  EXTRA+=(trainer.total_training_steps=$STEPS)
fi
cd "$BZ_DEEPEYES"
"$E/bin/python" -m verl.trainer.main_ppo \
    data.train_files="[$DATA/train_${VARIANT}.parquet]" \
    data.val_files="[$DATA/val_${VARIANT}.parquet]" \
    data.train_batch_size=${BATCH:-24} \
    data.max_prompt_length=6400 \
    data.max_response_length=12288 \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.0 \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${BATCH:-24} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.checkpoint.contents="['model','optimizer','extra','hf_model']" \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${VLLM_UTIL:-0.45} \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.agent.activate_agent=True \
    actor_rollout_ref.rollout.agent.tool_name_key=env_name \
    actor_rollout_ref.rollout.agent.single_response_max_tokens=2048 \
    actor_rollout_ref.rollout.agent.max_turns=5 \
    actor_rollout_ref.rollout.agent.custom_stop="['</tool_call>']" \
    actor_rollout_ref.rollout.agent.concurrent_workers=4 \
    actor_rollout_ref.rollout.agent.show_tqdm=False \
    trainer.critic_warmup=0 \
    ray_init.num_cpus=32 \
    trainer.logger="['console','tensorboard']" \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=$NGPU \
    trainer.nnodes=1 \
    trainer.save_freq=25 \
    trainer.test_freq=10 \
    trainer.project_name=bz_rl_pilot \
    trainer.experiment_name=$EXP \
    trainer.default_local_dir=$CKPT/$EXP \
    +trainer.tensorboard_dir=$LOG/tensorboard \
    trainer.total_epochs=${EPOCHS:-2} \
    "${EXTRA[@]}" 2>&1 | tee "$LOG/train.log"
