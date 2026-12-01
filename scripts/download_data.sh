#!/bin/bash
# Download the model and benchmarks into data/ (≈ 25 GB + the 16.6 GB model in the HF cache).
# MME-RealWorld OCR images come as split tar parts: cat ocr_cc.tar.gz.part_* | tar xz -C data/mmerw
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set -x
HF="$(dirname "$PY")/hf"; command -v "$HF" >/dev/null || HF=hf
D="$ROOT/data"
"$HF" download ChenShawn/DeepEyes-7B
"$HF" download craigwu/vstar_bench --repo-type dataset --local-dir "$D/vstar_bench"
"$HF" download DreamMr/HR-Bench hr_bench_4k.parquet --repo-type dataset --local-dir "$D/hrbench"
"$HF" download yifanzhang114/MME-RealWorld MME_RealWorld.json README.md --repo-type dataset --local-dir "$D/mmerw"
"$HF" download yifanzhang114/MME-RealWorld --repo-type dataset --include "ocr_cc.tar.gz.part_*" --local-dir "$D/mmerw"
echo DONE
