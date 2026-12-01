#!/bin/bash
# Clone the upstream DeepEyes code (reference only: prompts and eval loop were ported to src/).
# Pinned to the commit our port is based on. Fixes to upstream code, if any, live in patches/.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p third_party
[ -d third_party/DeepEyes ] || git clone https://github.com/Visual-Agent/DeepEyes.git third_party/DeepEyes
git -C third_party/DeepEyes checkout 11d20c6be32b2cf62c914e0c73a06db2f9a7e3a1
for p in patches/*.patch; do [ -e "$p" ] && git -C third_party/DeepEyes apply "$ROOT/$p"; done
echo "third_party/DeepEyes ready"
