#!/bin/bash
# Clone DeepEyes (Visual-Agent/DeepEyes @11d20c6, the commit of the main repo's scripts/setup_third_party.sh) into
# third_party/ of the main repo and apply patches/deepeyes.patch: bz_toolbox.py tool envs, bz_ocr.py reward,
# three registration lines.
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ -d "$BZ_DEEPEYES" ] || git clone https://github.com/Visual-Agent/DeepEyes.git "$BZ_DEEPEYES"
git -C "$BZ_DEEPEYES" checkout -q 11d20c6be32b2cf62c914e0c73a06db2f9a7e3a1
if git -C "$BZ_DEEPEYES" apply --check "$ROOT/patches/deepeyes.patch" 2>/dev/null; then
  git -C "$BZ_DEEPEYES" apply "$ROOT/patches/deepeyes.patch"; echo "$BZ_DEEPEYES: patched"
else echo "$BZ_DEEPEYES: patch already applied or does not apply, check 'git -C $BZ_DEEPEYES status'"; fi
