# RL: teaching DeepEyes when to restore

GRPO fine-tuning for DeepEyes-7B on MME-RealWorld OCR. Variant `A` supports
zoom and whole-image motion deblurring. Variant `C1` uses zoom only.
Both use the same training and validation images.

The evaluation uses `run.py` and `src/` of the main repository (`--policy prompt_global` is the restore tool of
variant `A`). The training uses [DeepEyes](https://github.com/Visual-Agent/DeepEyes) with `patches/deepeyes.patch`.

## Setup

You need Linux x86-64, NVIDIA GPUs and `uv`. First install the main environment and download the data as the
[main README](../README.md) describes. Use stack A of `requirements.txt`. Activate this environment, or set `PYTHON`
and `VLLM` to its `python` and `vllm`. The scripts here do not read `.env.local`.

Then run every command below from the `rl/` folder:

```bash
cd rl
bash scripts/setup.sh             # DeepEyes into ../third_party/DeepEyes, patched
bash scripts/setup_train_env.sh   # training environment in envs/deepeyes-rl
```

See `scripts/env.sh` for path overrides, including `DEEPEYES_MODEL` for a local model.

## Prepare data

```bash
python scripts/build_pilot_data.py select
RESTORE_DEVICE=cuda python scripts/build_pilot_data.py images
python scripts/build_pilot_data.py parquet
```

The files in `data/pilot/` contain 600 training and 100 validation questions.
The image sets for training, validation and evaluation are disjoint.
The Restormer weights download on first use.

## Train and merge checkpoints

```bash
GPUS=0,1,2 bash scripts/train_pilot.sh A
GPUS=0,1,2 bash scripts/train_pilot.sh C1

for variant in A C1; do
  for step in 25 50; do
    bash scripts/merge_ckpt.sh "ckpt/pilot_${variant}/global_step_${step}"
  done
done
```

Set `SMOKE=1` for a two-step test or `VAL_ONLY=1` for initial validation.
Training logs go to `logs/`.

## Evaluate

The evaluation client runs without a GPU, so restore the evaluation images first:

```bash
RESTORE_DEVICE=cuda python ../scripts/precompute_global.py \
  --job mmerw_ocr:clean:0:deblur_motion --job mmerw_ocr:motion_blur:2:deblur_motion
```

Start a server for one checkpoint.

```bash
bash scripts/serve_eval.sh ckpt/pilot_A/global_step_50/actor/huggingface deepeyes-A50 0 18901
```

When the server is ready, run the evaluation in another terminal.

```bash
bash scripts/eval_pilot.sh 18901 restore
```

Use `restore` for A and `zoom` for C1. Evaluate the base model as
`deepeyes-base` with both prompts. Each run writes clean and motion-blurred
OCR results to `results/rl_eval/` of the main repository.

```bash
python scripts/compare_eval.py
python scripts/analyze_gain.py
```

`compare_eval.py` compares available runs. For `analyze_gain.py`, use the
served names `deepeyes-base`, `deepeyes-C1-50`, `deepeyes-A25` and `deepeyes-A50`.
Set `BZ_FORCED` to select a different whole-image restoration baseline file.
