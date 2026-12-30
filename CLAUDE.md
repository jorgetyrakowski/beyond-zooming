# CLAUDE.md — beyond-zooming

Guidance for Claude Code in this repo. Read it fully before touching code. The user is a student on
the team and usually writes in Traditional Chinese: **reply to the user in Traditional Chinese**, but
keep everything written into the repo (code, comments, JOURNAL, commit messages) in English.

## 1. Project in one paragraph

Course final project (NTU, MLLM course; report and code due 2026-12-30, CVPR template). We extend
**DeepEyes** (ICLR 2026; Qwen2.5-VL-7B trained with GRPO to call `image_zoom_in_tool`) with image
**restoration** when the input is degraded. Evaluation is mostly on **MME-RealWorld OCR** (`mmerw_ocr`,
n=1000 questions, 5-option multiple choice) with deterministic synthetic degradations. The main
finding so far: *where* you restore matters more than *which* restorer — restoring the whole image
before DeepEyes starts ("global") beats restoring the zoomed crop. Until now, whether to restore the
whole image was never decided by the model (`global` = always, `rule_global` = no-reference rules).
**The current task is Experiment B: let the model decide, in a separate first stage, whether to
restore the whole image.** Section 5 is the spec.

## 2. Repo map (what matters for this task)

| Path | Role |
|---|---|
| `run.py` | Entry point. One run = one (bench, degradation, severity, policy, tool) condition → `results/<tag>/<cond>__deepeyes.jsonl`. Resumable by sample id. `cond_name(a)` builds the file name. Policies in `--policy` choices. `probe` branch = single-turn query without an episode (template for `decide`). |
| `src/agent.py` | `Episode.run()` (the DeepEyes loop; `global` / `rule_global` choose `tool` before the loop, then load from `global_cache_path` or restore). `probe()` = E5a single-turn degradation question (template for the stage-1 query). `_restore()` serialises restorer calls. |
| `src/prompts.py` | DeepEyes prompts **copied verbatim** from the official eval (incl. the `"required":["bbox"]` typo). `PROBE_OPTIONS / PROBE_LABELS / PROBE_QUESTION` = E5a probe. |
| `src/degrade.py` | Degradations (`motion_blur` severity 2 = kernel length 17 at 1024 px, angle seeded by sample id). `FAMILY` maps degradation → family. `clean` with severity 0 = untouched image. |
| `src/restorers.py` | Restorers via spandrel. `deblur_motion` = Restormer motion deblurring (blind). `deblur_dpir` needs the true kernel (oracle). `FAMILY_TOOL["blur"] == "deblur_motion"`. |
| `src/rules.py` | No-reference features + thresholds (`data/rules_image.json`, `data/rules_crop.json`). |
| `src/scoring.py` | `extract_choice`, `bootstrap_ci`, `mcnemar` (exact). |
| `scripts/serve.sh` | vLLM OpenAI server for `ChenShawn/DeepEyes-7B`, port 18900, served name `deepeyes`. |
| `scripts/precompute_global.py` | Fills `data/cache/global/<tool>/<deg><sev>/<id>.png` (`--job bench:deg:sev:tool`, repeatable; skips existing files). Run through `scripts/gpu_window.sh` (stops vLLM first). |
| `scripts/experiment.sh` | `run` / `shell` helpers for `explore/*.sh`; `PRINT=1` turns a script into a queue file. |
| `scripts/queue.sh`, `scripts/launch.sh` | Unattended queue runner (relaunches vLLM if it dies; `!` lines are shell steps). |
| `explore/` | One script per experiment (`o2_ocr_restorers.sh`, `e5a_probe.sh`, `o_analyze.py`, …). |
| `results/JOURNAL.md` | Lab notebook, one section per experiment. `results/REPORT.md` = curated summary. |
| `tests/test_basic.py` | `pytest -q tests` (no GPU / server needed). |

## 3. Conventions (follow strictly)

- English everywhere in the repo. No absolute paths in code or scripts; machine paths live in
  `.env.local` (see `.env.example`), loaded by `scripts/common.sh`.
- One experiment = one script in `explore/`, results in `results/<tag>/`, one section in
  `results/JOURNAL.md` (what, why, exact commands, table, verdict). Tag for this task: **`b1`**.
- Never modify or delete existing files under `results/` (other than appending the JOURNAL entry).
  Never change the behaviour or file names of existing policies: existing `cond_name` outputs must stay
  byte-identical (add a test).
- Do not edit the DeepEyes prompts (`ZOOM_TOOL`, `system_prompt`, `USER_PROMPT_V2`, `build("zoom")`).
  DeepEyes was RL-trained on exactly that prompt; E4 showed that adding anything to it costs 1–4
  points even when the new tool is never called. That is the whole reason for the two-stage design.
- Fixes to third-party code go in `patches/` as `.patch` files.
- Decoding stays greedy (temperature 0) everywhere. vLLM is still ~2% non-deterministic on identical
  inputs; keep that in mind when reading small differences.
- Work on a branch (e.g. `exp-b-self-global`), small commits. Do not push unless the user asks.

## 4. How to run things

```bash
cp .env.example .env.local                      # once; set PYTHON / VLLM to the conda env
bash scripts/serve.sh deepeyes 18900            # foreground server (or via launch.sh mai-vllm)
python run.py --bench mmerw_ocr --degradation motion_blur --severity 2 --policy none --tag tmp --n 10
pytest -q tests

# unattended (preferred for full runs):
PRINT=1 bash explore/b1_self_global.sh > queues/b1.txt
bash scripts/launch.sh mai-queue 7G bash scripts/queue.sh queues/b1.txt
```

The machine has one 24 GB GPU shared by vLLM and the restorers: restorations of whole images must be
precomputed in a GPU window (`!bash scripts/gpu_window.sh scripts/precompute_global.py --job ...`)
so the episodes only read the cache.

## 5. Experiment B: the model decides whether to restore the whole image (spec)

### Question
Can DeepEyes itself decide, per image, whether the whole image should be deblurred before it starts
reasoning — and does that get close to the oracle (restore exactly the degraded images) without
hurting clean images? Scope: **one degradation, motion blur**, restorer fixed to `deblur_motion`.

### Design (two stages, DeepEyes prompt untouched)
1. **Stage 1 — decision.** A separate single-turn query (no system prompt, temperature 0,
   `max_tokens` 64), like `agent.probe()`: the (possibly degraded) whole image at model size + a short
   question → parse the answer → `restore: bool`.
2. **Stage 2 — answer.** The unchanged DeepEyes episode on the restored whole image
   (`global_cache_path(id, deg, sev, "deblur_motion")`) if `restore`, otherwise on the original image.

The test set mixes clean and blurred versions of the same questions so that both mistakes are
measurable: every OCR question once as `clean` and once as `motion_blur` severity 2 (2 × 1000).

### Decision prompt variants (`--decide_prompt`)
Implement all three; each is cheap to run decision-only.

- `yn` — generic: "Is this image too blurry to read its text reliably? Answer with the option's
  letter from the given choices directly." Options: "Yes, it is blurry and should be deblurred
  first" / "No, it is sharp enough to read". Option order shuffled per sample (md5 seed, exactly like
  `probe()`, but with a different salt, e.g. `"decide" + id`).
- `qyn` — question-aware: same as `yn` but prefixed with the question the model will have to answer
  ("You will be asked: <question>. Would deblurring the image first help you answer it?"). Do not
  include the answer options.
- `probe6` — reuse the E5a 6-way probe as is (`PROBE_QUESTION`, `PROBE_OPTIONS`, same shuffling);
  `restore = (predicted label == "blur")`.

Unparsable answer → `restore = False`, and log it (`decide_parsed = False`).

### Code changes

1. `src/prompts.py`: add `DECIDE_*` constants for `yn` and `qyn` (leave existing constants untouched).
2. `src/agent.py`:
   - Factor the shuffling + query into a helper and add
     `async def decide(client, model, sample, cfg, img, work_dir) -> dict` returning
     `{"decide_prompt", "decide_text", "decide_letter", "decide_options", "decide_parsed", "restore",
     "decide_prompt_tokens", "decide_completion_tokens", "decide_time"}`. `img` is the degraded whole
     image *after* `to_model_size` (what DeepEyes would see). Save it inside `work_dir` (must be under
     the repo: vLLM only reads files under `--allowed-local-media-path`).
   - Add a pure function `parse_decision(text, options, labels, variant) -> (restore, parsed)` so it
     can be unit-tested without a server.
   - In `Episode.run()`, new branch next to `global` / `rule_global`:
     `elif cfg.policy == "self_global": d = await decide(...); self.log.update(d); tool = cfg.tool if d["restore"] else None`.
     Everything after (`global_tool`, cache lookup, the loop) is shared, unchanged. Keep the decision
     tokens in their own log fields; do not add them to `prompt_tokens` (so stage-2 cost stays
     comparable with old runs).
3. `run.py`:
   - Add policies `self_global` (episode) and `decide` (decision only, no episode, like `probe`).
   - Add `--decide_prompt {yn,qyn,probe6}` (default `yn`). Require `--tool` for `self_global`.
   - `cond_name`: `self_global` → `self_global-<decide_prompt>-<tool>`; `decide` →
     `decide-<decide_prompt>`. All existing names unchanged.
   - `decide` records: `{id, restore, decide_*, true_degraded: deg != "clean", correct: restore == true_degraded, cond}`
     (here `correct` means "right decision"). Same infra-error handling as `probe`.
4. `tests/test_basic.py`: `parse_decision` for each variant (letters, "A.", "(B)", garbage → not
   parsed); `cond_name` for the new policies; `cond_name` for a few existing policies unchanged.
5. `explore/b1_self_global.sh` (queue script, section 6) and `explore/b_analyze.py` (section 7).

### Not in scope (unless the user asks)
- Design A (an in-loop `image_restore_tool` that replaces the working image): E4 says prompt changes
  hurt; only do it later as an optional comparison.
- Other degradation types, crop-level restoration, training.

## 6. Run plan (`explore/b1_self_global.sh`, tag `b1`)

```bash
#!/bin/bash
# B1: the model decides (stage 1, separate query) whether to deblur the whole image before the
# unchanged DeepEyes episode (stage 2). MME-RealWorld OCR, clean + motion_blur severity 2.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/experiment.sh"
# GPU window: whole-image Restormer on CLEAN images (false-alarm cost). motion_blur2 is cached by O2;
# listed again so a fresh machine also works (existing files are skipped).
shell bash scripts/gpu_window.sh scripts/precompute_global.py \
  --job mmerw_ocr:clean:0:deblur_motion --job mmerw_ocr:motion_blur:2:deblur_motion
C="--bench mmerw_ocr --tag b1 --concurrency 6"
# 1) decision only, all variants (cheap)
for v in yn qyn probe6; do
  run $C --degradation clean --policy decide --decide_prompt $v
  run $C --degradation motion_blur --severity 2 --policy decide --decide_prompt $v
done
# 2) missing baselines
run $C --degradation clean --policy global --tool deblur_motion
run $C --degradation clean --policy rule_global --rules_path data/rules_image.json
run $C --degradation motion_blur --severity 2 --policy rule_global --rules_path data/rules_image.json
# 3) live two-stage runs (main variant; see below)
for v in yn; do
  run $C --degradation clean --policy self_global --decide_prompt $v --tool deblur_motion
  run $C --degradation motion_blur --severity 2 --policy self_global --decide_prompt $v --tool deblur_motion
done
```

Order of work:
1. Implement + `pytest -q tests`.
2. Smoke test with the server up, `--n 10 --tag b1_smoke` for `decide` (each variant) and
   `self_global` on both clean and motion_blur 2. Check the jsonl by eye: decision text, `restore`,
   `global_tool` is `deblur_motion` or `None`, the episode answered. Delete `results/b1_smoke/` after.
3. Full queue. Step 3 uses `yn` as the pre-registered main variant. If after step 1 another variant
   has clearly better balanced decision accuracy (> 2 points), also run the live `self_global` for it
   (add it to the loop; runs are resumable). Report all variants decision-only regardless.

Reused results (do not re-run):

| Condition | File | Acc. |
|---|---|---|
| clean, none | `results/e1/mmerw_ocr__clean__none__deepeyes.jsonl` | 88.7 |
| motion_blur2, none | `results/e1/mmerw_ocr__motion_blur2__none__deepeyes.jsonl` | 59.5 |
| motion_blur2, global deblur_motion | `results/o2/mmerw_ocr__motion_blur2__global-deblur_motion__deepeyes.jsonl` | 78.0 |
| motion_blur2, global deblur_dpir (true kernel) | `results/o2/mmerw_ocr__motion_blur2__global-deblur_dpir__deepeyes.jsonl` | 79.5 |

## 7. Analysis (`explore/b_analyze.py`)

Load by file name (reuse the `load` / `find` pattern of `explore/o_analyze.py`). Pool = the 2000
(id, version) pairs; pair conditions by (id, version) for McNemar.

1. **Decision table** per variant: restore rate on blurred (= 1 − miss rate), restore rate on clean
   (= false-alarm rate), balanced accuracy, unparsed rate. Also `rule_global` (its `rule_family`).
2. **Accuracy table** (clean half / blur half / pooled, bootstrap 95% CI):
   - never restore: e1 none + e1 none
   - always restore: b1 clean global + o2 blur global
   - oracle: e1 clean none + o2 blur global
   - rule_global (b1)
   - **self_global live** (b1), per variant that was run
   - self_global *composed* per variant: decision from `decide` runs, answer taken from the never /
     always files. Live vs composed should differ by ≈ vLLM noise (~2%); flag larger gaps.
3. **McNemar** (exact, pooled and per half): self_global vs never, vs always, vs oracle, vs rule_global.
4. **Split by decision**: blurred images the model did *not* restore (accuracy there vs if restored),
   clean images it *did* restore (accuracy vs the clean none run) — this is the cost of each error.
5. **Cost**: mean stage-1 tokens and time per question vs stage-2 tokens.

`--write` saves the tables to `results/b1/summary.md`. Then add a `### B1: ...` section under the
OCR phase in `results/JOURNAL.md` (same style as O0–O4: what, why, commands, tables, verdict).
Update `results/REPORT.md` only if the user asks.

## 8. Sanity expectations (stop and report if far off)

- E5a (V*, whole image, 6-way): clean → "clean" 99.5%, motion blur → "blur" 100%. So `probe6` should
  decide almost perfectly here; `yn` probably too. If decisions on blurred OCR images are < 90%
  correct, check the image size passed to the query and the option parsing before anything else.
- With near-perfect decisions, self_global ≈ oracle ≈ (88.7 + 78.0) / 2 ≈ 83.4 pooled; never ≈ 74.1.
  The always-restore clean number is new; if it is far below 88.7, false alarms are expensive and
  the decision matters — that is the interesting part of the result.
- If decisions turn out trivially perfect at severity 2, tell the user and propose the follow-up:
  severity 1 (milder, harder to decide, restoring may hurt) with the same five conditions
  (`none`, `global`, `decide`, `self_global`, `rule_global`). Do not start it without asking.

## 9. Done means

- `pytest -q tests` passes; existing `cond_name` outputs unchanged.
- All runs in section 6 complete (n=1000 each, no `status` errors beyond a handful; report the count).
- `python explore/b_analyze.py --write` prints the tables; numbers cross-checked against the raw jsonl.
- JOURNAL entry written; a short summary to the user in Traditional Chinese with the key table and
  the verdict (does self-decision reach the oracle, and what each kind of wrong decision costs).
