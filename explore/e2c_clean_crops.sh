#!/bin/bash
# E2c: does crop restoration help on the ORIGINAL task (clean images, as in the DeepEyes paper)?
# DeepEyes does not upscale small zoom crops (only MIN_PIXELS), so a x4 upsample of every crop gives the model
# more visual tokens of the zoomed region. Bicubic is the token-count control for Real-ESRGAN.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
for t in bicubic sr_esrgan; do run --bench vstar --policy forced --tool $t --tag e2c --concurrency 6; done
for t in bicubic sr_esrgan; do run --bench hr4k --policy forced --tool $t --tag e2c --concurrency 6; done
