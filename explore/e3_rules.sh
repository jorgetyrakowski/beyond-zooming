#!/bin/bash
# E3 (point 3): rule-based (no-reference IQA) trigger + degradation classifier.
# 1) calibrate thresholds on a 30% split of V* (no server needed; uses E0/E1 zoom boxes):
#      python explore/e3_calibrate_rules.py --level crop   -> data/rules_crop.json
#      python explore/e3_calibrate_rules.py --level image  -> data/rules_image.json
#      python explore/e3_calibrate_rules.py --sev 1 --level image --rules data/rules_image.json  (generalisation)
# 2) cost of the rules on clean images (false triggers). Mixed-set runs are in e5c_mixed.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
run --bench vstar --policy rule_global --rules_path data/rules_image.json --tag e3 --concurrency 6
run --bench vstar --policy rule --rules_path data/rules_crop.json --tag e3 --concurrency 6
