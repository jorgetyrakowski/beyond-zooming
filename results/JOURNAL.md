# Experiment journal: Beyond Zooming (DeepEyes + restoration of visual evidence)

Each entry lists the script, the result files, the numbers, and a verdict.
- All accuracies are on V* (191 questions) unless stated otherwise. V* uses shuffled options, our protocol.
- Brackets are 95% bootstrap CIs.
- A table of every condition is regenerated with `python analyze.py --write` into `results/summary.{json,md}`.

## Setup (2026-11-30)
- **Env:** conda `mai_deepeyes` (Python 3.11): vllm 0.34.0, torch 2.14+cu130, transformers 5.22.2, spandrel 0.4.2, spandrel_extra_arches 0.2.0. One RTX 4090 (24 GB).
- **Server:** `bash scripts/serve.sh deepeyes 18900`.
  - Settings: gpu util 0.88, max_model_len 32768, max_num_batched_tokens 16384, video 0.
  - KV cache: 36,864 tokens. At util 0.75 the server OOMs during encoder profiling.
- **Model:** `ChenShawn/DeepEyes-7B`.
  - Decoding: greedy, stop at `</tool_call>`, at most 10 tool calls, 4096 tokens per turn.
  - Prompts are copied verbatim from upstream `eval/eval_vstar.py`.
- **Scoring:** rule-based letter / option-text match, no LLM judge (`src/scoring.py`).
- **Data:**
  - V*: 191 questions (115 direct_attributes, 76 relative_position).
  - HR-Bench 4K: 800 questions.
  - MME-RealWorld "OCR with Complex Context": stratified sample of 1000 out of 5,740 questions (5 categories × 200).
- **Restorers run on CPU** inside the client. vLLM uses almost all of the GPU and any client CUDA allocation can crash it. Whole-image ("global") restorations are precomputed on GPU while vLLM is stopped (`scripts/gpu_window.sh` + `scripts/precompute_global.py`).
- **Infrastructure:** long jobs run in their own systemd user units (`scripts/launch.sh`). Without this, systemd-oomd killed the whole terminal session under memory pressure.

---

## E0: restorer sanity check
- **Script:** `explore/e0_check_restorers.py`. **Results:** `results/check_restorers/psnr.tsv` (PSNR/SSIM on 6 V* target crops; the visual grids are regenerated locally and not versioned because of dataset licences).

| degradation (restorer) | PSNR before → after (dB), severity 1 / 2 / 3 |
|---|---|
| noise (Restormer) | 24.9→33.9 / 19.1→29.8 / 15.1→26.2 |
| jpeg (FBCNN) | +2 dB at every severity |
| motion blur (Restormer-motion) | 20.9→26.8 / 18.8→23.8 / unrecoverable |
| low light, sev 1 (Zero-DCE++) | 9.0→20.4 |
| low light, sev 3 | classical gamma 16.3 beats Zero-DCE++ 11.2 |

- Caveat: Gaussian blur barely improves (+0.3–0.9 dB): Restormer-defocus is trained on real defocus.
- SR models score below bicubic on PSNR, as expected for GAN SR. They give sharper edges but also hallucinate detail.

## E0: reproduction of DeepEyes
- **Script:** `explore/e0_reproduce.sh`. **Results:** `results/e0_keep/`, `results/e0/`.

| benchmark | protocol | ours | paper |
|---|---|---|---|
| V* | original option order (answer always "A") | **89.01** [84.3, 93.2] | 90.1 |
| V* | shuffled options (**our protocol**) | **86.91** [81.7, 91.6] | – |
| HR-Bench 4K | shuffled | **73.25** [70.1, 76.2] (FSP 93.0, FCP 53.5) | 75.1 (91.3 / 59.0) |

- The V* gap is 2 of 191 questions, within the CI. All 21 errors are genuinely wrong, so an LLM judge would not change the score. Likely causes: vLLM 0.34 vs 0.8.2 numerics, PNG transport, and the bbox mapping.
- HR-4K: 6 trajectories exceed 32k tokens and are counted wrong.
- Upstream issues our harness fixes:
  - In V* the correct option is always A.
  - `eval_hrbench.py` defines `map_box` but never calls it.
  - Tool calls are parsed with `eval()`.
- Behaviour: 1.00 zoom calls per question on V* (1.03 on HR-4K). Zoom crops are tiny, 30–130 px per side.

## E1: DeepEyes under whole-image degradation (point 1)
- **Script:** `explore/e1_degradation_baseline.sh`. **Results:** `results/e1/vstar__<deg><sev>__none__deepeyes.jsonl`.
- Clean 86.91; chance ≈ 34.9.

| degradation | sev 1 | sev 2 | sev 3 |
|---|---|---|---|
| lowres (×2 / ×4 / ×8) | 73.30 | 56.54 | 40.31 |
| gauss_blur (σ 1.5 / 3 / 6 at 1024 px) | 70.68 | 62.30 | 48.17 |
| motion_blur (L 9 / 17 / 33 at 1024 px) | 74.35 | 56.54 | 45.03 |
| noise (σ 15 / 30 / 50) | 83.25 | 78.53 | 67.02 |
| lowlight (γ, gain) | 83.25 | 78.01 | 69.63 |
| jpeg (q 20 / 10 / 5) | 79.58 | 73.82 | 62.83 |

- DeepEyes does **not** adapt its tool use to degradation: still exactly 1 zoom per question.
- Low resolution and blur hurt most. Severity 2 is the working level for the remaining experiments.

MME-RealWorld OCR (1000 questions, 200 per subtask: ads/products, book/map/poster, licence plates, phone/address, text recognition; 5 options, chance 20). Clean 88.7.

| degradation | sev 1 | sev 2 | sev 3 |
|---|---|---|---|
| lowres (×2 / ×4 / ×8) | 80.2 | 67.8 | 57.1 |
| gauss_blur | | 63.1 | |
| motion_blur | | 59.5 | |
| noise | | 84.8 | |
| lowlight | | 88.0 | |
| jpeg | | 83.3 | |

- On OCR, blur hurts even more than on V*: motion blur −29, defocus −26, lowres ×4 −21. Noise (−4), JPEG (−5) and low light (−1) barely matter.

HR-Bench 4K (800 questions; clean 73.25):

| lowres ×2 | ×4 | ×8 |
|---|---|---|
| 72.88 | 66.75 | 55.00 |

- The images are 4K, so ×2 (to about 2K) costs almost nothing. The drop starts at ×4, which is still above the native resolution of most V* images.

## E2: does restoring the zoomed crop help? (crop: no; whole image: yes)
- **Script:** `explore/e2_crop_vs_global.sh`. **Results:** `results/e2/`. **Grounding:** `python explore/e2_grounding_iou.py results/e1 results/e2`.
- Policies:
  - `forced` / `oracle`: every zoom crop goes through a restorer (generalist or matched).
  - `bicubic`: control with the same token count.
  - `global`: the whole image is restored before the episode, back to its original size.

**Low resolution:**

| condition | ×2 | ×4 | ×8 |
|---|---|---|---|
| none | 73.30 | 56.54 | 40.31 |
| crop bicubic (token control) | 74.87 | 54.97 | 42.41 |
| crop Real-ESRGAN | 74.87 | 56.02 | 42.41 |
| crop Real-ESRNet | 73.30 | 54.97 | 40.84 |
| global bicubic | **83.77** | **73.30** | **61.26** |
| global Real-ESRGAN | **83.25** | **71.73** | **59.69** |

**Other degradations, severity 2:**

| condition | gauss_blur | motion_blur | noise | lowlight | jpeg |
|---|---|---|---|---|---|
| none | 62.30 | 56.54 | 78.53 | 78.01 | 73.82 |
| crop oracle (matched restorer) | 61.26 | 55.50 | 77.49 | 80.10 | 72.77 |
| crop Real-ESRGAN (generalist) | 59.69 | 55.50 | 78.53 | 81.15 | 74.35 |
| crop bicubic | 62.83 | 57.07 | 78.01 | 80.10 | 74.35 |
| **global oracle** | **64.40** | **77.49** | **81.68** | **82.72** | **77.49** |

Oracle tools by family:
- blur → Restormer motion deblur. For Gaussian blur this is only a family-level match. The exact-match defocus deblurrer (`global --tool deblur_defocus`) gives 63.4, about the same as the motion model (64.4); defocus blur at σ of severity 2 is hard to invert.
- noise → Restormer denoise.
- lowlight → Zero-DCE++.
- jpeg → FBCNN.
- lowres → Real-ESRGAN.

**Why: degradation breaks grounding.** Metrics on the first zoom box against the GT target box: IoU, and hit = the box covers ≥50% of the target.

| condition | IoU | hit | acc on hit | acc on miss |
|---|---|---|---|---|
| clean | 0.457 | 79.1% | 90.1 | 75.0 |
| lowres ×2 / ×4 / ×8 | 0.298 / 0.097 / 0.011 | 71.2 / 49.7 / 25.1% | 84.6 / 72.6 / 56.2 | 45.5 / 40.6 / 35.0 |
| motion_blur 2: none → crop oracle → global oracle | 0.127 → 0.124 → **0.326** | 46.6 → 46.1 → **67.5%** | | |
| noise 2: none → global oracle | 0.334 → **0.423** | 67.5 → **78.5%** | | |
| lowres ×2: none → global bicubic | 0.298 → **0.421** | 71.2 → **78.5%** | | |

**Verdict.**
- Restoring only the zoomed crop is never significantly better than doing nothing: −1.6 to +3 points across all 6 degradations and 3 low-res levels.
- The zoom box is chosen on the degraded image, so a mislocated crop stays mislocated. When the box does hit the target, DeepEyes already answers well (82–86%).
- Restoring the whole image before the episode gains +2 (gauss) to +21 (motion) points, and it does so by repairing grounding.
- Restoration helps where it changes *where the agent looks*, not *how the zoomed pixels look*.
- For low resolution, plain bicubic upsampling of the whole image works as well as SR. The gain comes from giving the vision encoder more tokens of the global view, not from new detail.

**MME-RealWorld OCR, low resolution** (n=1000; clean 88.7):

| condition | lowres ×4 | lowres ×8 |
|---|---|---|
| none | 67.8 | 57.1 |
| crop bicubic | 68.6 | – |
| crop Real-ESRGAN | 67.9 | – |
| global Real-ESRGAN | 67.0 (+85/−93, p=0.60) | 55.3 |
| **global bicubic** (control) | **75.9** (+135/−54, p<1e-8) | **62.8** (+141/−84, p<0.001) |

- Whole-image Real-ESRGAN does not help on OCR, unlike on V* (+15). The visual tokens go back to the clean level (458 → 5987 per episode vs 5960 for clean), and 178 answers flip, but the net effect is zero. Phone/address gets worse (58.5 → 55.0).
- **The bicubic control does help:** plain bicubic upsampling of the whole image gives +8.1 at ×4 and +5.7 at ×8. Against global Real-ESRGAN it wins +133/−44 (×4) and +133/−58 (×8), both p<1e-7. It wins in all 5 subtasks (×4: +7 to +9 points each).
- So the useful part of "restoration" for low-resolution text is the extra visual tokens of the global view. GAN super-resolution adds the tokens but cancels the gain, consistent with it inventing plausible but wrong text strokes. The crop-level variants of both stay flat (68.6 / 67.9), as on V*.
- Same lesson as V* (where global bicubic ≈ global ESRGAN): for low resolution, restore-then-zoom should use a faithful upsampler, not a generative one.

## E2b: ceiling of crop restoration, a perfect restorer (points 1–2) (V*: no headroom; OCR: small headroom)
- **Script:** `explore/e2b_clean_crop_ceiling.sh`. **Results:** `results/e2b/`. **Analysis:** `python explore/e2b_analyze.py`.
- New policy `clean_crop`: the episode runs on the degraded image, but every zoom crop is replaced by the same region of the **clean image at its original resolution**. No restorer can do better: for low resolution this is a perfect 4×/8× super-resolution.
- Question: is crop-level restoration limited by the restorers, or by DeepEyes itself?

| degradation (V*) | none | ceiling | vs none | answers changed | both zooms hit target: n | none | ceiling | vs none |
|---|---|---|---|---|---|---|---|---|
| lowres ×4 | 56.5 | 57.1 | +4/−3 | 4.7% | 92 | 71.7 | 75.0 | +3/−0 |
| lowres ×8 | 40.3 | 39.8 | +6/−7 | 9.9% | 46 | 56.5 | 58.7 | +2/−1 |
| defocus blur | 62.3 | 61.3 | +4/−6 | 6.3% | 94 | 73.4 | 74.5 | +3/−2 |
| motion blur | 56.5 | 58.6 | +10/−6 | 8.9% | 87 | 69.0 | 72.4 | +4/−1 |
| noise | 78.5 | 78.0 | +1/−2 | 2.6% | 126 | 84.1 | 83.3 | +0/−1 |
| low light | 78.0 | 80.1 | +6/−2 | 6.3% | 141 | 83.7 | 87.2 | +6/−1 |
| JPEG | 73.8 | 75.9 | +7/−3 | 5.8% | 120 | 83.3 | 84.2 | +3/−2 |
| mixed (draw 1) | 75.4 | 73.8 | +5/−8 | 7.9% | 119 | 84.9 | 84.9 | +2/−2 |

- **Even a perfect crop barely matters.** Pooled over the six severity-2 degradations: +32/−22 (p=0.22), about +0.9 points.
- With a perfect crop only 3–10% of answers change at all. DeepEyes' answer is mostly fixed by what it saw in the full (degraded) image and by where it chose to zoom.
- When both zooms land on the target, a perfect crop gives a small but significant gain: +19/−7 (p=0.03), about +3 points on that subset.
- 61% of the baseline's errors (225 of 371) happen when the first zoom misses the target. Restoring the crop cannot fix those.

**MME-RealWorld OCR** (n=1000; text is the most detail-dependent task):

| degradation | none | ceiling (clean crop) | vs none | answers changed | real crop SR (Real-ESRGAN) |
|---|---|---|---|---|---|
| lowres ×4 | 67.8 | **70.3** | +50/−25, **p=0.005** | 9.9% | 67.9 |
| lowres ×8 | 57.1 | **61.0** | +75/−36, **p<0.001** | 14.3% | – |

- On text, the crop **does** matter: a perfect crop gives a significant +2.5 / +3.9 points.
- The headroom is still small: it recovers about 2.5 of the 21 points lost at ×4.
- Real-ESRGAN on the crop captures none of it (67.9). On text, the limit is the restorer as well as the localization.

Verdict: no headroom on V* (objects), a small one on OCR (text). On V*, region-level restoration, our original proposal, has almost no headroom with a zero-shot DeepEyes. The limit is not the restorers: a perfect restorer gains ≤1 point. The bottleneck is **localization on the degraded full image**, which only whole-image restoration fixes (E2: up to +21). For region-level restoration to pay off, the model would have to be trained to rely on the restored crop (point 4, RL). On OCR there is a small, real headroom (+2.5 to +4 with a perfect crop), but a generic GAN super-resolver does not reach it. Even there, whole-image bicubic upsampling (+8.1 at ×4, E2) beats the perfect crop (+2.5): fixing the global view is worth more than perfecting the crop.

## E5a: can DeepEyes identify the degradation? (point 5) (no for lowres / jpeg / noise)
- **Script:** `explore/e5a_probe.sh`. **Results:** `results/e5a/`.
- 6-way multiple choice, options shuffled per sample, severity 2.

| true type | correct on whole image | correct on GT target crop | main confusion (whole image) |
|---|---|---|---|
| clean | 99.5 | 47.6 | – (crop: "blur" 31%) |
| gauss_blur | 99.5 | 74.9 | – |
| motion_blur | 100.0 | 94.2 | – |
| lowlight | 90.1 | 56.0 | clean |
| noise | 12.6 | 26.2 | clean, jpeg |
| jpeg | **0.0** | 11.0 | clean |
| lowres | **0.0** | 29.3 | clean |

- DeepEyes sees blur and low light, but low resolution, JPEG and most noise look "clean" to it.
- On small crops everything looks "blurry".

## E3: rule-based trigger / degradation classifier (point 3) (image level: works; crop level: partial)
- **Script:** `explore/e3_calibrate_rules.py` (calibration), `explore/e3_rules.sh` (runs).
- **Results:** `data/rules_image.json`, `data/rules_crop.json`; feature cache in `data/cache/rule_features_sev*.json`.
- Features (`src/rules.py`): short side, Laplacian variance, noise σ (`skimage.estimate_sigma`), mean luminance, JPEG blockiness.
- Fitting:
  - Features are computed on the crop DeepEyes actually zoomed into in E0/E1, or on the whole degraded image.
  - The ordered thresholds are fitted by coordinate ascent on a grid, maximising 6-way macro accuracy.
  - Split by md5(id): 30% calibration, 70% test.
- Fix: blockiness used a fixed 8-px phase, but crops are not aligned to the JPEG grid (jpeg recall on crops 9.5%). It now takes the best of 8 phases (recall 93%).

| rules → held-out macro accuracy (6 families) | crop features | whole-image features |
|---|---|---|
| hand-set defaults | 68.9 | – |
| fitted at sev 2, tested at sev 2 | **87.0** (restores 23% of clean crops) | **99.1** (restores 2.2% of clean images) |
| sev-2 fit tested at sev 1 | 56.7 | 70.7 (lowres ×2 0%, lowlight 50%) |
| sev-2 fit tested at sev 3 | 89.1 | 99.1 |

- **Point 5:** classical no-reference rules identify the degradation far better than the LVLM. Rules: 99% (image) / 87% (crop). DeepEyes probe (E5a): ~57% (image) / ~48% (crop).
- Caveat: the image-level lowres rule (short side < 400 px) works because V* images are ~2K, so it is dataset-specific. It also misses ×2.

Cost on clean V* (n=191; `none` = 86.9; results in `results/e3/vstar__clean__*`):

| policy | acc | vs none | restored |
|---|---|---|---|
| rule_global (image rules) | 85.3 | +1/−4, p=0.38 | 5 images (2.6%): blur 2, jpeg 1, lowlight 1, noise 1 |
| rule (crop rules) | 84.3 | +1/−6, p=0.13 | 44 of 191 crops (23%): lowres 27, jpeg 14 |

- All 5 flips under `rule_global` happen on images the rules left **unchanged**. They are vLLM batching nondeterminism (2.7%), not a cost of the rules. The image rules are practically free on clean images.
- The crop rules fire on 23% of clean crops, mostly as "lowres" because zoom crops are small. This is another reason to classify at the image level.

## E4: restore tool exposed through the prompt (point 2) (does not work zero-shot)
- **Script:** `explore/e4_prompt_tool.sh`. **Results:** `results/e4/` (plus the mixed-set runs in `results/e5c/`).
- `prompt_generic`: `image_restore_tool(bbox_2d)` is added to the system prompt, and the harness applies the restorer.
- `prompt_typed`: the model must also name the degradation (`low_resolution|blur|noise|low_light|jpeg`), and the matching restorer runs.
- `placebo`: the same tool, but it returns the crop unchanged. It isolates the effect of the prompt change and of the extra turn.

Clean V* (n=191; `none` = 86.9):

| policy | acc | vs none | restore calls | acc when called (none on same) | acc when not called (none on same) |
|---|---|---|---|---|---|
| prompt_typed | 85.9 | +4/−6, p=0.75 | 14 (7%) | 71.4 (78.6) | 87.0 (87.6) |
| placebo | 85.9 | +4/−6, p=0.75 | 32 (17%) | 84.4 (81.2) | 86.2 (88.1) |

- On clean images the prompt change costs about 1 point, which is not significant.
- The model still calls the restore tool on 7–17% of clean images. When typed, it names blur 8 times, low_resolution 3 times and low_light 3 times; all of these are false alarms.
- On the mixed set the cost is larger: the placebo loses 4.2 points, and 4.8 on its zoom-only episodes (see E5c).

Low resolution ×4 (V* lowres2, n=191; `none` = 56.5, whole-image Real-ESRGAN = 71.7):

| policy | acc | vs none | restore calls | named type |
|---|---|---|---|---|
| prompt_generic (Real-ESRGAN on the crop) | 55.0 | +3/−6, p=0.51 | 30 (16%) | – |
| prompt_typed | 54.5 | +3/−7, p=0.34 | 18 (9%) | blur 12, low_resolution 5, low_light 1 |
| placebo | 54.5 | +2/−6, p=0.29 | 30 (16%) | – |

- Every image here is 4× downsampled, yet the model asks for restoration on only 9–16% of them.
- When it has to name the problem, it says "low_resolution" on 5 of 18 calls.
- Episodes where it calls the tool score lower than `none` on the same samples, in all three variants. The real restorer does no better than the placebo, which agrees with E2: crop restoration does not help.

Verdict: exposing restoration through the prompt does not work zero-shot. The model rarely asks for it, it cannot name the degradation (except blur), and the prompt change costs 1 point (clean) to 4 points (mixed). Point 2 would need training (point 4, out of scope); a rule-based trigger (E3) is the practical alternative.

## E5c: mixed set, who should decide the restoration? (point 5) (best: rules + whole image)
- **Script:** `explore/e5c_mixed.sh`. **Results:** `results/e5c/`. **Analysis:** `python explore/e5c_analyze_mixed.py results/e5c [mixed,mixedB,mixedC]`.
- Each sample gets its own degradation: clean or one of the 6 types (equiprobable, so ~14% clean), at severity 1–3, via md5 (`src/degrade.py:resolve`).
- Draws: `mixed`, `mixedB`, `mixedC` are independent re-draws over the same 191 images.
- New policy `rule_global`: the image rules pick the family, and the matched restorer is applied to the whole image before the episode.

First draw (n=191). Per-family n: clean 25, lowres 30, blur 52, noise 31, lowlight 29, jpeg 24.

| policy | acc | clean | lowres | blur | noise | lowlight | jpeg | vs none (McNemar) |
|---|---|---|---|---|---|---|---|---|
| none | 75.4 | 84.0 | 66.7 | 67.3 | 80.6 | 86.2 | 75.0 | |
| global oracle | 78.5 | 84.0 | 73.3 | 73.1 | 77.4 | 89.7 | 79.2 | +17/−11, p=0.35 |
| **rule_global (image rules)** | **78.5** | 80.0 | 70.0 | 75.0 | 80.6 | 89.7 | 79.2 | +16/−10, p=0.33 |
| global Real-ESRGAN on everything | 71.2 | 76.0 | 73.3 | 59.6 | 67.7 | 79.3 | 83.3 | +14/−22, p=0.24 |
| crop oracle | 75.4 | 84.0 | 70.0 | 65.4 | 74.2 | 89.7 | 79.2 | +7/−7, p=1.00 |
| crop rule (crop rules) | 72.3 | 80.0 | 66.7 | 63.5 | 74.2 | 86.2 | 70.8 | +4/−10, p=0.18 |
| crop Real-ESRGAN on every zoom | 75.4 | 84.0 | 66.7 | 65.4 | 71.0 | 93.1 | 83.3 | +6/−6, p=1.00 |
| prompt_generic (model calls the tool, oracle restorer) | 74.9 | 84.0 | 66.7 | 71.2 | 71.0 | 89.7 | 70.8 | +10/−11, p=1.00 |
| prompt_typed (model names the degradation) | 71.7 | 84.0 | 66.7 | 63.5 | 71.0 | 89.7 | 62.5 | +11/−18, p=0.27 |
| placebo (tool returns the crop unchanged) | 71.2 | 84.0 | 60.0 | 63.5 | 67.7 | 89.7 | 70.8 | +9/−17, p=0.17 |

Who identifies the degradation:
- **Image rules** (`rule_global`): right family on 85.5% of degraded images, and they restore 0 of 25 clean images. Misses: lowres ×2 (11 called clean) and mild low light (9 called clean). Both are mild cases, so a miss costs little.
- **Crop rules** (`rule`): 74.7% right, but they restore 28% of clean images, mostly as "lowres" (a small crop looks low resolution). Low resolution is the hard case on crops: 12 of 30 are called clean.
- **The model** (`prompt_typed`): it calls the tool on only 62 of 166 degraded images, and on 46 of those 62 the image is blurred. It labels almost everything "blur" (57 of 64 calls say blur). Its 82% "identified" figure is driven by blur; it found the right type on 1 noise, 0 jpeg and 4 lowlight images.
- Restore-call rate by true family (prompt_generic): blur 69%, lowres 27%, lowlight 28%, clean 20%, jpeg 17%, noise 10%. **The model only "sees" blur.** This matches E5a: it calls low resolution, JPEG and noise "clean".

Placebo analysis (why the prompt-exposed tool hurts):
- The placebo tool does nothing, yet accuracy drops 4.2 points (+9/−17).
- Call patterns: 124 episodes zoom-only, 60 call the restore tool.
- On the zoom-only episodes, the placebo still scores 74.2 vs 79.0 for `none` on the same samples. The model never touched the new tool there, so **the drop comes from the changed system prompt itself**, not from the extra turn.
- The first zoom box is not the issue: median box area is the same (0.29% of the image).
- In some trajectories the model calls `image_restore_tool` while writing that the image is "clear enough".
- Takeaway: DeepEyes was RL-trained on one fixed prompt. Unlike the rotation tool in the paper's Table 8, adding a tool zero-shot costs a few points even when it is never used. E4 on clean V* quantifies this.

Noise floor: vLLM batching is not bit-exact. On the 48 samples where `rule_global` left the image unchanged (input identical to `none`), 1 of 48 answers flipped correctness (2%). So differences of one or two samples per family are noise.

Three draws pooled (`mixed`, `mixedB`, `mixedC`; n=573 questions). Per-family n: clean 77, lowres 92, blur 156, noise 82, lowlight 88, jpeg 78.

| policy | acc [95% CI] | clean | lowres | blur | noise | lowlight | jpeg | vs none (McNemar) |
|---|---|---|---|---|---|---|---|---|
| none | 70.7 [67.0, 74.5] | 90.9 | 55.4 | 61.5 | 79.3 | 79.5 | 67.9 | |
| global oracle | 75.6 [72.1, 79.1] | 92.2 | 70.7 | 64.7 | 76.8 | 83.0 | 76.9 | +60/−32, **p=0.005** |
| **rule_global (image rules)** | **75.6** [72.1, 78.9] | 89.6 | 68.5 | 66.0 | 79.3 | 84.1 | 75.6 | +57/−29, **p=0.003** |
| global Real-ESRGAN on everything | 70.5 [66.8, 74.0] | 87.0 | 70.7 | 53.8 | 76.8 | 78.4 | 71.8 | +50/−51, p=1.00 |
| crop oracle (matched restorer on every zoom) | 70.2 [66.3, 74.0] | 90.9 | 58.7 | 57.7 | 75.6 | 80.7 | 70.5 | +11/−14, p=0.69 |
| prompt_typed (model names the degradation) | 68.1 [64.2, 71.7] | 92.2 | 54.3 | 55.8 | 74.4 | 78.4 | 66.7 | +22/−37, p=0.07 |

- With three draws, **rules → whole-image restoration is significantly better than doing nothing (+4.9, p=0.003)**, and exactly as good as the oracle.
- The image rules identify the family on 89.3% of degraded images and restore 2.6% of clean ones. Misses: lowres ×2 (28 called clean) and mild low light (17).
- Restoring the zoom crop with the matched restorer (oracle) does nothing (−0.5, p=0.69). The same restorers applied to the whole image give +4.9.
- The generalist restorer helps low resolution but destroys blur (53.8 vs 61.5); net zero.
- The model-driven typed tool is the worst policy (−2.6, p=0.07). It calls the tool on 89% of blurred images but on only 6–27% of the others. It names blur for lowres, noise and jpeg too (its 86.5% "identified" figure is mostly the blur family).

Verdict (first draw): the best policy is "rules decide, restore the whole image" (+3.1, the same as the oracle). Crop policies and model-decided policies are no better than doing nothing, and the generalist restorer hurts. Caveat: not significant at n=191 alone; see the pooled three-draw table above (significant at n=573).
