#!/bin/bash
# Clone the upstream DeepEyes code (reference only: prompts and eval loop were ported to src/).
# Pinned to the commit our port is based on. Fixes to upstream code, if any, live in patches/.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p third_party
[ -d third_party/DeepEyes ] || git clone https://github.com/Visual-Agent/DeepEyes.git third_party/DeepEyes
git -C third_party/DeepEyes checkout 11d20c6be32b2cf62c914e0c73a06db2f9a7e3a1
for p in patches/*.patch; do [ -e "$p" ] && git -C third_party/DeepEyes apply "$ROOT/$p"; done
echo "third_party/DeepEyes ready"

# E7 restorers (src/restorers_e7.py): model code pinned to the commits we ran, weights into weights/e7/.
clone() { [ -d "third_party/$1" ] || git clone "$2" "third_party/$1"; git -C "third_party/$1" checkout -q "$3"; }
clone HVI-CIDNet https://github.com/Fediory/HVI-CIDNet.git 1a695d659ddaed807edb80c1bd435055d444b0ac
clone DEA-Net https://github.com/cecret3350/DEA-Net.git 599d4d5533325aec0ceca81e661f3eeb2b0619e8
clone OneRestore https://github.com/gy65896/OneRestore.git 23a2e6af066864dca013aeed7f6c6f5958aa7259
for m in Generalization LOLv1-wperc SICE; do
  hf download Fediory/HVI-CIDNet-$m model.safetensors --local-dir weights/e7/cidnet/HVI-CIDNet-$m > /dev/null
done
hf download gy65896/OneRestore embedder_model.tar onerestore_snow100k.tar --local-dir weights/e7/onerestore > /dev/null
# DEA-Net weights are only on Google Drive: we use OTS/PSNR3659_SSIM9897.pth
[ -f weights/e7/deanet/OTS/PSNR3659_SSIM9897.pth ] || gdown --folder \
  https://drive.google.com/drive/folders/1Rjb8dpyNnvvr0XLvIX9fg8Hdru_MhMCj -O weights/e7/deanet \
  || echo "download DEA-Net OTS/PSNR3659_SSIM9897.pth from the Google Drive link in third_party/DEA-Net/README.md into weights/e7/deanet/"
echo "E7 restorers ready"
