# Patches to upstream code

Fixes to other people's code are stored here as `.patch` files (`git diff > patches/<name>.patch`
inside the upstream checkout), so that the group can apply them with `scripts/setup_third_party.sh`.

**Current state: no patches here.** The evaluation does not modify `third_party/DeepEyes` (commit `11d20c6`). Only
the RL training does, with `rl/patches/deepeyes.patch` (applied by `rl/scripts/setup.sh`). The upstream
evaluation loop was re-implemented in `src/agent.py`. The upstream issues we work around there are:

| upstream file | issue | our handling |
|---|---|---|
| `eval/eval_vstar.py` | options never shuffled; V* correct answer is always "A" | `src/data.py` shuffles options with a fixed per-sample seed (`--keep_order` reproduces the original) |
| `eval/eval_hrbench.py` | `map_box` is defined but never called, so crops on resized 4K/8K images land in the wrong place | `src/agent.py:parse_bbox` maps model coordinates back to the full-resolution input |
| `eval/eval_*.py` | tool calls parsed with `eval()` on model output | `json.loads` + bbox validation |
| `eval/eval_*.py` | scoring by a Qwen-72B judge | rule-based option matching (`src/scoring.py`), unparsed rate reported |
