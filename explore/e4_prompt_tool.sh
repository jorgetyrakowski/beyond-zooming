#!/bin/bash
# E4 (point 2): image_restore_tool exposed in the system prompt (zero-shot, like the paper's rotate
# tool, Table 8). generic = model decides when; typed = model also names the degradation;
# placebo = same tool but returns the crop unchanged (isolates the effect of an extra turn).
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
run --bench vstar --policy prompt_typed --restore_impl sr_esrgan --tag e4 --concurrency 6
run --bench vstar --policy placebo --tag e4 --concurrency 6
run --bench vstar --degradation lowres --severity 2 --policy prompt_typed --restore_impl sr_esrgan --tag e4 --concurrency 6
run --bench vstar --degradation lowres --severity 2 --policy prompt_generic --restore_impl sr_esrgan --tag e4 --concurrency 6
run --bench vstar --degradation lowres --severity 2 --policy placebo --tag e4 --concurrency 6
