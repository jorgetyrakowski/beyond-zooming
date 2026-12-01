#!/bin/bash
# E0: reproduce DeepEyes (zoom only, clean images). Paper: V* 90.1, HR-Bench 4K 75.1.
# Results: results/e0_keep (V*, original option order), results/e0 (V* shuffled options; HR-4K).
# Restorer sanity check (PSNR/SSIM grids, no server needed): python explore/e0_check_restorers.py
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
run --bench vstar --keep_order --policy none --tag e0_keep --concurrency 6
run --bench vstar --policy none --tag e0 --concurrency 6
run --bench hr4k --policy none --tag e0 --concurrency 3
