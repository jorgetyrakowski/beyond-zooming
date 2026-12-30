#!/bin/bash
# Training env: upstream DeepEyes RL training (verl fork at 11d20c6, patched by scripts/setup.sh).
# Pins follow DeepEyes requirements_deepeyes.txt / scripts/install_deepeyes.sh, except:
#   * triton stays at 3.2.0 (what torch 2.6.0 requires; upstream force-installs 3.1.0 afterwards)
#   * flash-attn 2.7.4.post1 (first release with a prebuilt torch 2.6 wheel; upstream froze 2.7.0.post2)
#   * xgrammar 0.1.17: vllm 0.8.2 pins 0.1.16, whose files were deleted from PyPI (only used for guided decoding)
# torch 2.6 / vllm 0.8.2 are CUDA 12.4 builds (they ran on a 550 driver). Needs uv (https://docs.astral.sh/uv/).
set -ex
source "$(dirname "$0")/env.sh"
export UV_LINK_MODE=copy
E=$BZ_TRAIN_ENV
UV=${UV:-uv}
$UV venv --allow-existing --python 3.11 --seed $E
echo "xgrammar==0.1.17" > $E/uv-overrides.txt
$UV pip install --python $E/bin/python --override $E/uv-overrides.txt \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 vllm==0.8.2 transformers==4.51.3 tensordict==0.6.2 \
    "ray[default]==2.46.0" accelerate==1.2.1 codetiming==1.4.0 datasets==3.2.0 dill==0.3.8 hydra-core==1.3.2 \
    omegaconf==2.3.0 numpy==1.26.3 pandas==2.2.3 pyarrow==17.0.0 peft==0.14.0 pylatexenc==2.10 \
    qwen-vl-utils==0.0.11 liger_kernel==0.5.2 wandb==0.19.1 mathruler==0.1.0 math-verify==0.7.0 \
    pynvml openai evaluate torchdata==0.11.0 scipy tensorboard
$UV pip install --python $E/bin/python --no-deps \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
$UV pip install --python $E/bin/python --no-deps -e "$BZ_DEEPEYES"
$E/bin/python -c "import torch, vllm, flash_attn, verl, transformers; print('torch', torch.__version__, torch.version.cuda, 'vllm', vllm.__version__, 'flash_attn', flash_attn.__version__, 'transformers', transformers.__version__)"
