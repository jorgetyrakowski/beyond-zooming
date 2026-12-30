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

## E2c: crop restoration on the original task (clean images, as in the paper) (no gain)
- **Script:** `explore/e2c_clean_crops.sh`. **Results:** `results/e2c/`.
- Question: DeepEyes does not upscale small zoom crops (only `MIN_PIXELS`), so does a ×4 upsample of every crop help even without degradation?

| clean images | none | every crop ×4 bicubic | every crop ×4 Real-ESRGAN |
|---|---|---|---|
| V* (n=191) | 86.9 | 85.9 (+2/−4, p=0.69) | 86.4 (+2/−3, p=1.0) |
| HR-Bench 4K (n=800) | 73.3 | 73.4 (+9/−8, p=1.0) | 74.1 (+12/−5, p=0.14; 4 episodes ended in a tool error) |

Verdict: on clean images, giving the model more pixels of the zoomed region changes nothing. The changes are at the vLLM noise level.

## OCR phase (MME-RealWorld OCR)
The teammate who wrote the proposal clarified its focus: **text that is hard to read because of poor image quality**, on the MME-RealWorld OCR subset; other degradations and benchmarks were a later extension. This phase asks, on OCR only: does restoring the zoomed region help, under which conditions, and with which restorer? Plan: O0 (zoom drift), O1 (perfect-crop ceiling under blur), O2 (faithful restorers: SwinIR, DPIR), O3 (crop restoration on top of a restored whole image), O4 (zoom forced to the clean-image box). Analysis of every run: `python explore/o_analyze.py`.

New restorers (`src/restorers.py`):
- `sr_swinir`, `sr_swinir_x8`: SwinIR-M classical, trained on bicubic downsampling, which is exactly our `lowres`. A faithful SR model, unlike the GAN Real-ESRGAN.
- `deblur_dpir`: DPIR, non-blind plug-and-play deblurring (DRUNet prior, 8 HQS iterations) given the **true** blur kernel (`degrade.kernel`). An oracle-kernel upper bound for deblurring; Restormer stays the realistic blind restorer.
- Sanity check on 10 real OCR zoom crops (`python explore/o_check_restorers.py --n 10`), PSNR against the clean region:

  | degradation | none / bicubic | Real-ESRGAN | SwinIR | Restormer (matched) | DPIR (true kernel) |
  |---|---|---|---|---|---|
  | lowres ×4 | 18.7 (bicubic) | 16.3 | 18.8 | – | – |
  | motion blur 2 | 15.5 | – | – | **17.9** | 16.5 |
  | defocus 2 | 16.3 | – | – | 16.7 (defocus model) | **18.1** |

  Real-ESRGAN is 2.4 dB below plain bicubic on text crops (it invents detail), SwinIR is the most faithful. DPIR needs noise=7.65/255 (KAIR default): with 1/255 the mismatch at the borders of these small crops (median ~120×120 px, motion kernels up to 37 px) is amplified and it scored below no restoration. On larger regions (~750 px) DPIR gains +1.5 to +3.6 dB on motion blur, so on whole images it should be stronger than on crops.
- Text-specific SR models (TSRN/TATT/TextDiff/PEAN) were not used: they are trained on single-word crops of 16×64 px (TextZoom), while our zoom crops contain whole signs and posters.

### O0: does the zoom drift on OCR? (yes)
- **Script:** `python explore/o0_ocr_zoom_drift.py` (analysis of existing runs).
- MME-RealWorld has no GT boxes. The pseudo ground truth is the first zoom box of the clean run, where the model answers 88.7% right. "Same place" = the degraded run's first zoom covers ≥ 50% of that box.

| condition | acc | IoU with clean box | same place | acc if same place | acc if moved |
|---|---|---|---|---|---|
| lowres ×2 | 80.2 | 0.40 | 75.6% | 83.1 | 71.3 |
| lowres ×4 | 67.8 | 0.19 | 54.5% | 72.2 | 62.7 |
| lowres ×8 | 57.1 | 0.09 | 41.7% | 61.3 | 54.5 |
| motion blur 2 | 59.5 | 0.32 | 60.0% | 64.8 | 51.5 |
| defocus 2 | 63.1 | 0.33 | 59.4% | 67.5 | 56.7 |
| noise 2 / JPEG 2 / low light 2 | 84.8 / 83.3 / 88.0 | 0.51 / 0.60 / 0.62 | 71–80% | | |
| lowres ×4, global bicubic | 75.9 | **0.51** | **71.5%** | 78.2 | 70.2 |
| lowres ×4, global Real-ESRGAN | 67.0 | 0.47 | 66.8% | 70.5 | 59.9 |

**Where the perfect-crop gains (E2b) come from:**

| | zoom in the same place as clean | zoom moved |
|---|---|---|
| lowres ×4: none → perfect crop | 72.4 → **77.1** (n=537, +36/−11, p<0.001) | 62.4 → 62.4 (n=452, +14/−14) |
| lowres ×8: none → perfect crop | 60.4 → **70.4** (n=402, +52/−12, p<0.001) | 55.0 → 54.6 (n=555) |

- On text too, degradation moves the zoom: at ×4 only about half of the first zooms land where the model looked on the clean image.
- A perfect crop helps clearly **when the zoom is in the right place** (+4.7 at ×4, +10 at ×8) and not at all when it moved. So on OCR crop restoration has real value, but only after localization is fixed.
- Whole-image bicubic restores localization (54.5% → 71.5% same place). Whole-image Real-ESRGAN restores it almost as much (66.8%) but answers worse at the same places (70.5 vs 78.2): it moves the zoom back but makes the text less readable, which supports the hallucinated-strokes hypothesis.
- This motivates O3 (crop restoration on top of a restored whole image) and O4 (zoom forced to the clean box).

### O1: perfect-crop ceiling under blur
- **Script:** `bash explore/o1_ocr_ceiling_blur.sh` (policy `clean_crop` on motion_blur2 and gauss_blur2; the model sees the blurred image, every zoom returns the clean crop). Analysis: `python explore/o_analyze.py`, `python explore/o0_ocr_zoom_drift.py`.

| degradation | none (E1) | perfect crop | diff | +/− | p | clean image |
|---|---|---|---|---|---|---|
| motion blur 2 | 59.5 | **66.7** | +7.2 | +100/−28 | 1e-10 | 88.7 |
| defocus 2 | 63.1 | **66.9** | +3.8 | +68/−30 | 2e-4 | 88.7 |
| (lowres ×4, E2b) | 67.8 | 70.3 | +2.5 | +50/−25 | 0.005 | |
| (lowres ×8, E2b) | 57.1 | 61.0 | +3.9 | +75/−36 | 3e-4 | |

Split by whether the perfect-crop run's first zoom landed where the clean run zoomed:

| | same place as clean | moved |
|---|---|---|
| motion blur 2 | 64.7 → **73.1** (n=603, +69/−18, p<1e-7) | 51.6 → 56.9 (n=397, +31/−10, p=0.001) |
| defocus 2 | 67.7 → **73.3** (n=600, +53/−19, p<1e-4) | 56.1 → 57.1 (n=399, not significant) |

- Blur leaves the most room for crop restoration of all the OCR degradations: a perfect crop recovers +7.2 on motion blur, the largest crop-only gain I have measured on any benchmark.
- It is still far from the clean image (66.7 vs 88.7). About 22 points stay lost even with perfect pixels in the crop, because the zoom goes to a different place in 40% of the samples (same as without the perfect crop: the first zoom is decided on the blurred image) and because the blurred full view still misleads the answer.
- As at low resolution, most of the gain is where the zoom is in the right place. Motion blur is the only case with a gain also when the zoom moved (+5.3), probably because the moved box still overlaps part of the text.
- Verdict: on blurred text, region restoration has a real but bounded ceiling (+4 to +7). Whether a real restorer reaches part of it is O2; whether fixing localization unlocks more is O4.

### O4: zoom forced to the clean-run box (localization fixed)
- **Script:** `bash explore/o4_ocr_fixed_box.sh` (`--box_from results/e1/mmerw_ocr__clean__none__deepeyes.jsonl`: the model's first zoom box is replaced by the box the model chose on the clean image, mapped to the current input size; the model's own box is kept in `model_box`). Analysis: `python explore/o_analyze.py --vs clean_crop`.
- Check: the override is applied on every sample with a clean-run zoom (IoU with the clean box 1.00 for blur, 0.95 for lowres ×4 because of rounding to the 4× smaller image). The model still makes a single zoom per sample.

| degradation | none | right place, degraded crop | perfect crop, model's own place | **right place + perfect crop** | clean image |
|---|---|---|---|---|---|
| lowres ×4 | 67.8 | 68.9 (+1.1, p=0.14) | 70.3 (+2.5) | **74.2** (+6.4, +86/−22, p<1e-9) | 88.7 |
| motion blur 2 | 59.5 | 60.0 (+0.5, p=0.63) | 66.7 (+7.2) | **71.8** (+12.3, +150/−27, p<1e-21) | 88.7 |
| defocus 2 | 63.1 | 63.4 (+0.3, p=0.8) | 66.9 (+3.8) | **72.4** (+9.3, +123/−30, p<1e-13) | 88.7 |

- Fixing localization alone does nothing (+0.3 to +1.1, not significant): the zoom is in the right place but the text in the crop is still unreadable.
- Fixing the crop alone helps (+2.5 to +7.2), fixing both helps much more (+6.4 to +12.3). The effects are more than additive: each fix is useless without the other one. Perfect crop at the right place vs perfect crop at the model's place: +3.9 to +5.5, all p<1e-4.
- Even with both fixed, 14–17 points stay lost against the clean image: the degraded full view still hurts the answer (the model reads the context, e.g. which sign or which line the question is about, from the full view).
- Verdict: on OCR, restoring the zoomed region has a real ceiling of +6 to +12 points, but only if the zoom lands in the right place. With degraded images it does so in only 55–60% of the samples, so a crop restorer alone can reach at most about half of that ceiling (O1). This is the strongest support I have for the proposal's idea, and also its main limit.

### Incident: SwinIR in fp16 produced all-black outputs (fixed, nothing reported was affected)
- The first GPU window (2026-12-02/03) computed SwinIR with fp16 autocast, as the other SR models. SwinIR overflows in fp16: every output was NaN, and `clamp` keeps NaN, so all 990 crops and 2000 whole images were pure black. The CPU sanity check above ran in fp32, so it did not show this.
- Caught when the first O2 run (crop SwinIR) had done 263 samples; that run and both SwinIR caches were deleted. Fix: `sr_swinir`/`sr_swinir_x8` run with `half=False`, and `restorers.to_pil` now raises on NaN/inf instead of writing black pixels. Restormer, DPIR and Real-ESRGAN outputs were scanned: no black outputs beyond regions that are dark in the original image.
- The queue continues in `queues/ocr2.txt` (SwinIR recomputed, then O2, O3 and the HR4K E2c run).

### O2 (part 1): faithful SR (SwinIR) on low-resolution text
- **Script:** `bash explore/o2_ocr_restorers.sh` (first 3 runs; restorations precomputed on GPU in fp32). Analysis: `python explore/o_analyze.py --vs global-bicubic`, `python explore/o0_ocr_zoom_drift.py`.

| lowres | none | crop bicubic | crop Real-ESRGAN | **crop SwinIR** | perfect crop | global bicubic | global Real-ESRGAN | **global SwinIR** |
|---|---|---|---|---|---|---|---|---|
| ×4 | 67.8 | 68.6 | 67.9 | **69.1** (+1.3, p=0.12) | 70.3 | 75.9 | 67.0 | **77.5** (+9.7, +142/−45, p<1e-12) |
| ×8 | 57.1 | – | – | – | 61.0 | 62.8 | 55.3 | **59.6** (+2.5, p=0.11) |

- Crop SwinIR ×4: +1.3, not significant, between crop bicubic (68.6) and the perfect crop (70.3). A faithful SR model does not make crop restoration work; the ceiling itself is small at the model's own zoom place (O1/O4).
- Global SwinIR ×4 is the best result on low-resolution OCR so far: 77.5, +1.6 over global bicubic (+55/−39, p=0.12, not significant). Zoom localization recovers like with bicubic (71.7% same place as clean, vs 54.5% without restoration) and accuracy at the right place is higher (80.8 vs 78.2). Unlike Real-ESRGAN, a faithful SR model does not hurt text.
- Global SwinIR ×8 is worse than global bicubic (59.6 vs 62.8, +73/−105, p=0.02): from 1/8 resolution the ×8 model has to invent most strokes, and when the zoom moved its accuracy drops to 48.5 (bicubic 54.4).
- Crop cache: only 41% of first zooms hit the precomputed crop. The first box of this run equals the reference run's box in 409/989 samples; in the others vLLM moved it by a few pixels (on these small 4×-downscaled images). All 409 equal boxes hit, so the cache logic is right; misses were restored on the CPU, so results are unaffected, only slower.

### O2 (part 2): Restormer on motion-blurred text (crop vs whole image)
- Same script and analysis as part 1. Restormer = `deblur_motion` (blind, the realistic restorer).

| motion blur 2 | acc | vs none (59.5) | vs perfect crop (66.7) | first zoom in the same place as clean | acc if same place |
|---|---|---|---|---|---|
| none | 59.5 | | | 60.0% | 64.8 |
| **crop Restormer** | **65.2** | +5.7 (+84/−27, p<1e-7) | −1.5 (+46/−61, p=0.18) | 60.3% | 72.0 |
| perfect crop (O1) | 66.7 | +7.2 | | 60.3% | 73.1 |
| right place + perfect crop (O4) | 71.8 | +12.3 | | 100% | 71.8 |
| **global Restormer** | **78.0** | **+18.5** (+234/−49, p<1e-29) | +11.3 (p<1e-12) | 68.3% | 82.0 |
| clean image | 88.7 | | | | |

- First clear positive result for crop restoration with a real restorer: on motion-blurred text, Restormer on the zoom crop gives +5.7 (p<1e-7), about 80% of the perfect-crop ceiling and not significantly different from it. On low resolution (Real-ESRGAN, SwinIR) crop restoration never was significant.
- But restoring the whole image is much better: 78.0, +18.5. It beats even the oracle combination of right place + perfect crop (71.8, p<1e-4), because it also restores the full view the model reasons on and moves the zoom back to the right place (68.3% vs 60.0%).
- Verdict so far for blur: crop restoration works and nearly reaches its ceiling, but the ceiling is low; whole-image restoration is the better use of the same restorer.
- DPIR with the true kernel (oracle-kernel upper bound) gives the same picture: crop DPIR 64.3 (+4.8, +82/−34, p<1e-5; Restormer 65.2), global DPIR **79.5** (+20.0, +248/−48, p<1e-32), the best motion-blur result, but not significantly above global Restormer (+95/−80, p=0.29). So knowing the exact kernel adds little over a good blind restorer, and the crop-vs-whole-image gap (about 15 points) does not depend on the restorer.

### O2 (part 3): defocus blur, nothing works
| defocus 2 | acc | vs none (63.1) | first zoom in the same place as clean | acc if same place |
|---|---|---|---|---|
| none | 63.1 | | 59.4% | 67.5 |
| crop Restormer (defocus model) | 63.8 | +0.7 (+29/−22, p=0.40) | 59.6% | 68.7 |
| crop DPIR (true kernel) | 63.2 | +0.1 (+29/−28, p=1) | 58.8% | 68.5 |
| perfect crop (O1) | 66.9 | +3.8 | 60.1% | 73.3 |
| global Restormer | 64.1 | +1.0 (+83/−73, p=0.47) | 64.1% | 67.4 |
| global DPIR (true kernel) | 64.9 | +1.8 (+91/−73, p=0.18) | 62.0% | 70.2 |
| right place + perfect crop (O4) | 72.4 | +9.3 | 100% | 72.4 |

- On defocus no restorer helps, neither on the crop nor on the whole image, not even DPIR with the exact kernel. Both crop restorers are significantly below the perfect crop (p<0.003).
- Unlike motion blur (+18.5 to +20 on the whole image), the Gaussian kernel removes the high frequencies that carry thin strokes almost completely (its spectrum decays exponentially), and 8-bit quantization of the blurred image leaves nothing to recover them from. The PSNR gain of DPIR on crops (+1.8 dB) is not enough to make text readable again.
- Same pattern as V* (E2: defocus +2 with whole-image restoration, the weakest of the six degradations).
- Verdict: for text, restoration pays off when the degradation is invertible (motion blur, bicubic low resolution) and with a faithful restorer; for strong defocus the information is gone and the right place + perfect crop oracle (+9.3) is out of reach for any restorer.

### O3: crop restoration on top of a restored whole image (adds little)
- **Script:** `bash explore/o3_ocr_global_plus_crop.sh` (`--policy global` + `--crop_tool`: the whole image is restored first, then every zoom crop is also restored from the degraded image, or replaced by the clean crop). Analysis: `python explore/o_analyze.py --vs global-bicubic` / `--vs global-deblur_motion`.

| | whole image only | + real restorer on the crop | + perfect crop (oracle) |
|---|---|---|---|
| lowres ×4 (whole image: bicubic) | 75.9 | 75.8 (+ SwinIR crop; +18/−19, p=1) | 77.4 (+37/−22, p=0.07) |
| motion blur 2 (whole image: Restormer) | 78.0 | 78.6 (+ DPIR crop, true kernel; +20/−14, p=0.39) | **80.0** (+33/−13, p=0.005) |

- Once the whole image is restored, the remaining headroom for crop restoration is small: +1.5 to +2.0 points even with a perfect crop, and the real restorers reach none of it (0 and +0.6, not significant).
- Restoring the whole image already moves the zoom back to the right place (about 70% vs 55–60%), so the crop that the model receives is already a restored view of the right region; a second restoration on the crop has little left to fix.
- Crop cache hit rate 39–50% (vLLM moves the first box by a few pixels); misses were restored on the CPU, results unaffected.
- Verdict: region-level restoration does not add to whole-image restoration on text. The best pipeline stays restore-then-zoom.

## R phase: low resolution, restored information or visual-token budget? (2026-12-15)
Context from the team discussion:
- Low resolution ×4 cuts the median visual tokens from 3528 to 226, and whole-image restoration brings them back to about 3550. So part of the "restoration" gain could just be giving the model more tokens.
- 邱冠崴 also pointed out that bicubic and SwinIR-classical may look good only because our synthetic low resolution is itself bicubic.

**Two tests:**
- **r1:** two upsamplers that separate tokens from interpolation and from knowing the original size:
  - `nearest`: pixel replication to the original size;
  - `bicubic_x2`: always ×2, without using the original size.
- **r2:** a camera-like low resolution (`lowres_real`, BSRGAN / Real-ESRGAN first-order style): Gaussian blur σ = 0.5·f, area downsample ×f, Gaussian noise σ = 3, JPEG q = 75. At severity 2 it is ×4, the same size as `lowres2`. Then the same whole-image restorers are applied, plus Real-ESRNet (the PSNR-trained Real-ESRGAN generator).

**Runs:**
- Scripts: `bash explore/r_lowres_tokens.sh`, analysis `python explore/r_analyze.py`.
- MME-RealWorld OCR, n = 1000, policy `global`; every run finished with 0 errors.

| condition | visual tokens (median) | acc | vs none |
|---|---|---|---|
| clean | 3528 | 88.7 | |
| lowres ×2 (native) | 881 | 80.2 | |
| lowres ×4, none | 226 | 67.8 | |
| ×4 + nearest to original size | 3596 | 71.5 | +3.7 (+104/−67, p=0.006) |
| ×4 + bicubic ×2 (size unknown) | 888 | 74.8 | +7.0 (+123/−53, p<1e-6) |
| ×4 + bicubic to original size | 3558 | 75.9 | +8.1 |
| ×4 + SwinIR (bicubic-trained) | 3530 | 77.5 | +9.7 |
| ×4 + Real-ESRGAN | 3560 | 67.0 | −0.8 |
| camera-like ×4, none | 226 | 65.2 | (−2.6 vs bicubic ×4, p=0.03) |
| camera-like ×4 + bicubic | 3637 | **68.3** | +3.1 (+101/−70, p=0.02) |
| camera-like ×4 + SwinIR | 3614 | 64.3 | −0.9 (p=0.56) |
| camera-like ×4 + Real-ESRNet | 3604 | 63.2 | −2.0 (p=0.17) |
| camera-like ×4 + Real-ESRGAN | 3560 | 62.6 | −2.6 (p=0.08) |

**Token budget:**
- More tokens alone help a little: nearest adds +3.7 with the full token count.
- A smooth upsample helps more, even with 4× fewer tokens. Bicubic ×2 at 888 tokens gives 74.8.
- Knowing the original size adds only +1.1 (bicubic to the original size vs bicubic ×2: +66/−55, p=0.36), so the oracle size in the global path is not what drives the gain.
- With the same token count, bicubic ×2 is still 5.4 below native ×2 (p<1e-4). That is the information lost in the ×4 downsample.
- A plausible reading: the vision encoder handles very small images and blocky pixel replication badly. A smooth ×2 puts the text back in a size range it reads well.
  - I have not tested this mechanism directly.

**The bicubic critique holds:**
- On camera-like low resolution, bicubic still helps, but only +3.1 instead of +8.1.
- SwinIR loses its edge entirely: it is −4.0 below bicubic (+52/−92, p=0.001).
- The realistic-trained models (Real-ESRGAN, Real-ESRNet) do not help either: both are about 5 points below bicubic (p<1e-3).
- The +1.6 of SwinIR over bicubic on synthetic ×4 came from the train/test match. It is not a property of learned SR on text.
- Per subtask the pattern is the same. The largest losses with the learned models are on text_recog: SwinIR 64.5, ESRNet 65.0 and ESRGAN 62.5, vs bicubic 71.0.

**Zoom drift** (`o0_ocr_zoom_drift.py`):
- On camera-like ×4, the first zoom lands in the same place as on the clean image 64.4% of the time, more often than on bicubic ×4 (54.5%), yet accuracy is lower. So this degradation hurts reading more than it hurts localization.
- No restorer moves the zoom much: 61–65%, against 71.5% for bicubic on synthetic ×4.

**Verdict:**
- For low-resolution text, the cheap whole-image bicubic upsample is the only restorer that helps on both kinds of low resolution, and it does not need the original size (×2 works).
- The gain is smaller on realistic low resolution (+3) than our synthetic number (+8) suggested, so the synthetic number should be reported as optimistic.
- Learned SR is either neutral or harmful on camera-like inputs.

## D phase: new degradations, overexposure and haze (2026-12-15/16)
The professor asked for more kinds of degradation, and 何義翔 is testing whether DeepEyes can *detect* seven types. Before that matters, we need to know how much each new type *hurts* text.

**Implementation** (`src/degrade.py`; deterministic, severities 1–3):
- `overexposure`: an exposure gain of 1.6 / 2.2 / 3.0 in linear light (gamma 2.2), then clipping.
- `haze`: atmospheric scattering `I = J·t + A(1−t)` with A = 0.9 and a mean transmission of 0.7 / 0.5 / 0.3. A vertical gradient of ±0.15 stands in for depth.

**Classical whole-image restorers** (`src/restorers.py`):
- `expogamma`: a two-sided gamma that maps the mean to 0.45.
- `dehaze_dcp`: the dark channel prior (He et al.) with a guided filter.

**Runs:**
- Script `bash explore/d_new_degradations.sh`. MME-RealWorld OCR, n = 1000, severity 2; every run finished with 0 errors.
- The tables below come from `explore/o_analyze.py` and `explore/o0_ocr_zoom_drift.py`.

| condition | acc | vs clean (88.7) | vs none | first zoom in the same place as clean |
|---|---|---|---|---|
| overexposure 2, none | 82.9 | −5.8 (+26/−84, p<1e-7) | | 73.9% |
| overexposure 2 + global expogamma | 83.6 | −5.1 (p<1e-5) | +0.7 (+40/−33, p=0.48) | 73.1% |
| haze 2, none | 87.3 | −1.4 (+16/−30, p=0.054) | | 83.9% |
| haze 2 + global dehaze_dcp | 88.8 | +0.1 (+20/−19, p=1) | +1.5 (+33/−18, p=0.049) | 87.7% |

- **Haze barely hurts text** (−1.4, borderline), even at a mean transmission of 0.5. Contrast drops, but the strokes stay intact.
  - The dark channel prior brings accuracy back to the clean level (+1.5, p=0.049).
  - This is a small gain on a small loss.
- **Overexposure hurts more** (−5.8, p<1e-7). The clipped text on bright backgrounds is gone, and the zoom drifts a little (74% in the same place).
  - A global gamma cannot bring back clipped pixels: +0.7, not significant.
  - Like defocus, this is a degradation where the information is lost, not just hidden.
- **Verdict:** at severity 2, neither new type is a strong test case for restoration on text.
  - Haze is fixable, but it hardly hurts.
  - Overexposure hurts, but a classical restorer cannot fix it.
  - Severity 3 is queued (d2) to see whether haze ever hurts.
- **For 何義翔's detection test:** among the new types, the ones worth detecting for text are those that both hurt and can be restored. On this evidence, that is none of the two at severity 2.

## A: all-in-one restorers, a short survey (no runs, 2026-12-16)

Question from the group chat: could one all-in-one model replace our per-degradation restorers (and the decision about which one to call)? The table lists what each model was trained on, according to its paper and repository. I have not run any of them; entries marked (not re-checked) are from memory of the paper and should be verified before we cite them.

| model | venue | degradations in training | super-resolution? | public weights |
|---|---|---|---|---|
| AirNet | CVPR 2022 | noise, rain, haze | no | yes, official repo (not re-checked) |
| PromptIR | NeurIPS 2023 | noise, rain, haze (3-task); + motion blur, low light (5-task) | no | yes (github.com/va1shn9v/PromptIR) |
| InstructIR | ECCV 2024 | noise, rain, haze, motion blur, low light, general enhancement; steered by a text instruction | no | yes (github.com/mv-lab/InstructIR) |
| DA-CLIP | ICLR 2024 | 10 types incl. motion blur, haze, JPEG, low light, noise, raindrop, rain, shadow, snow, inpainting (not re-checked) | no | yes (not re-checked); diffusion-based, so slow |
| AdaIR | ICLR 2025 | noise, rain, haze, motion blur, low light | no | yes (github.com/c-yn/AdaIR) |
| AutoDIR | 2024 (venue not re-checked) | several types incl. super-resolution; a CLIP-based quality module picks the degradation | yes | code listed; not checked |

What this means for us:
- None of the usual all-in-one models handles low resolution. For text, low resolution is the degradation that hurts most (88.7 → 67.8 at ×4). So an all-in-one model would still need a separate super-resolution step, or an image-size rule as in Experiment B.
- Their training sets are natural photos: Rain100L, SOTS, BSD/WED for noise, GoPro, LOL. Like Real-ESRGAN, they may not preserve small text. We saw Real-ESRGAN invent letters (67.0 vs 75.9 for bicubic).
- Several of them choose the restoration internally (prompt learning or a CLIP degradation embedding). That is the "who decides" question from Experiment B, answered inside the restorer instead of by DeepEyes. A fair test would compare one all-in-one model against our hybrid on the E5c / B3 mixed set.
- Integration cost: none of them is in spandrel 0.4.2. Each one needs its repository code plus weights, in its own environment.

Sources: the all-in-one survey (arXiv 2410.15067) and its list github.com/Harbinzzy/All-in-One-Image-Restoration-Survey; the PromptIR paper (arXiv 2306.13090); InstructIR (arXiv 2401.16468); AdaIR (arXiv 2403.14614); AutoDIR (arXiv 2310.10123).

## R3 / D2: follow-ups on camera-like low resolution and on severity 3 (2026-12-16)
- Script: `bash explore/r3_camera_like_followup.sh`. Analysis: `python explore/r_analyze.py`.
- MME-RealWorld OCR, n = 1000; every run finished with 0 errors.
- The bicubic caches were filled on the CPU, so vLLM kept serving.

| condition | visual tokens | acc | paired test |
|---|---|---|---|
| camera-like ×4, none | 226 | 65.2 | |
| camera-like ×4 + bicubic ×2 (size unknown) | 889 | 67.0 | +1.8 vs none (+92/−74, p=0.19) |
| camera-like ×4 + bicubic to original size | 3637 | 68.3 | +1.3 vs bicubic ×2 (p=0.32) |
| camera-like ×2, none | 882 | 77.6 | −2.6 vs synthetic ×2 (80.2, p=0.015) |
| camera-like ×2 + bicubic to original size | 3530 | **81.9** | **+4.3** vs none (+91/−48, p=3e-4) |
| overexposure 3 (gain 3.0), none | | 79.1 | −9.6 vs clean (+34/−130, p<1e-13) |
| haze 3 (transmission 0.3), none | | 87.4 | −1.3 vs clean (+21/−34, p=0.10) |

- **Camera-like ×4:**
  - The ×2 bicubic without the original size is not significant on its own (+1.8).
  - It is also not significantly below the full-size bicubic (+3.1).
  - On realistic ×4 input, every upsampler gives only 2 to 3 points.
- **Camera-like ×2, the milder and more realistic case:** whole-image bicubic gives a clear +4.3. It even ends above native synthetic ×2 (81.9 vs 80.2).
  - So a cheap upsample of a mildly low-resolution image is the most reliable restoration we found for low-resolution text.
- **Haze does not hurt text even at transmission 0.3** (−1.3, n.s.).
- **Overexposure keeps getting worse with severity:** −5.8 at severity 2, −9.6 at severity 3. It is the strongest of the new degradations, and it is not restorable by a global mapping (D).
- **Verdict:**
  - For low resolution, the realistic recommendation is a whole-image bicubic upsample: about +3 to +4 on camera-like input.
  - Learned super-resolution is not recommended.
  - Among the new types, overexposure is the one that matters for text. It needs either a better restorer (local tone mapping, or an exposure-correction network) or to be reported as not restorable.

## E6: can DeepEyes detect more degradation types? (mostly yes; mild haze, mild underwater and mild overexposure no) (2026-12-14/15)
- Plan: `reports/e6/PLAN_E6_degradation_detection.md` (Traditional Chinese). Reports: `reports/e6/`. Scripts: `explore/e6_run.sh`, `explore/e6_probe.py`, `explore/e6_trackb.py`, `explore/e6_rules.py`, `explore/e6_analyze.py`. Results: `results/e6/summary_{deepeyes,qwen}.md`, `results/e6b/`, `results/e6h/`, `results/figures/e6_harm_vs_detect_{deepeyes,qwen}.png`.
- New degradations in `src/degrade.py` (`LEVELS_E6`): `overexposure_ev`, `defocus_blur`, `haze_veil`, `rain`, `snow`, `underwater` (3 severities each), plus low light.
- `overexposure_ev` and `haze_veil` are not the D phase's `overexposure` and `haze`: `overexposure_ev` adds +1 / +2 / +3 EV (D: gain 1.6 / 2.2 / 3.0 on the gamma-2.2 image, about +1.5 / +2.5 / +3.5 EV), and `haze_veil` has a uniform transmission with airlight 0.85 to 0.95 (D: a vertical gradient, airlight 0.9). In the tables below, "overexposure" and "haze" mean the E6 variants.
- Data: V* (191) and an OCR subset (300), 27 conditions.
- Shared images (not versioned, dataset licences): `explore/e6_export.py` writes every degraded image to `data/e6_degraded`, and `explore/e6_hard_set.py` collects the 10 hardest samples per benchmark and type in `data/e6_hard` (questions and answers in separate files).
- F2 probe: a yes/no question per type. The score is p(yes) from the first token. TPR is the detection rate at a 5% false-alarm rate on the same images without degradation. Pass: TPR at least 80%.
- Real data (Track B, 76 to 100 pairs each): LOL, NH-HAZE2, RealRain-H, Snow100K (synthetic snow), DPDD (defocus), UIEB (underwater). No real overexposure set was used.

F2 TPR at 5% false alarms, DeepEyes (%). Harm is the V* accuracy loss in points (clean 85.9) with no restoration.

| type | V* sev 1 / 2 / 3 | OCR sev 1 / 2 / 3 | V* harm sev 1 / 2 / 3 | real data |
|---|---|---|---|---|
| low light | 100 / 100 / 100 | 97 / 100 / 100 | 3.1 / 5.8 / 16.8 | 100 |
| overexposure | 67 / 100 / 100 | 50 / 87 / 96 | 2.6 / 9.9 / 18.3 | none |
| defocus blur | 99 / 100 / 100 | 73 / 98 / 100 | 14.7 / 28.8 / 42.4 | 42 |
| haze | 20 / 79 / 99 | 22 / 77 / 97 | 0.5 / −0.5 / 4.2 | 94 |
| rain | 100 / 100 / 100 | 100 / 100 / 100 | 1.6 / 6.8 / 9.9 | 72 |
| snow | 100 / 100 / 100 | 100 / 100 / 100 | 1.0 / 2.6 / 4.7 | 98 |
| underwater | 16 / 100 / 100 | 20 / 94 / 95 | 3.7 / 6.8 / 12.0 | 30 |
| low resolution (E5a type) | – / 33 / – | – / 13 / – | | |
| JPEG (E5a type) | – / 21 / – | – / 10 / – | | |

- All 7 types pass at severity 3 on both benchmarks. Rain, snow and low light pass at every severity. Low resolution and JPEG stay undetected, as in E5a.
- The failures are mild global changes: haze at severity 1 and 2, underwater at severity 1, and overexposure at severity 1. Their harm is also small (0.5 to 3.7 points, not significant).
- Real data agrees for low light, haze and snow. Real rain gives 72%, because 27% of the clean RealRain images also get "rain". DPDD defocus gives 42%, because only part of each photo is out of focus.
- The real underwater result (30%) does not show a detection failure. The UIEB reference images are also underwater photos, and DeepEyes says "underwater" for 100% of them.
- Cross-talk at severity 2: haze and blur get confused (blur images give p(haze) about 0.47), and haze images give p(overexposure) about 0.5. Rain images give p(snow) about 0.25.
- No-reference rules (one fixed statistic per type) do as well as the model for global changes. They fail for rain and snow (AUROC 0.3 to 0.9), where the model reaches 100%. On real data the rules also drop for defocus (0.76) and underwater (0.74).

Hypotheses:
- H1 (global changes detected at severity 2 and 3): supported, but haze at severity 2 is just under the bar (77 to 79%).
- H2 (defocus missed at severity 1): only on OCR (73%). On V*, severity 1 is detected (99%).
- H3 (the generic "degraded" question misses rain and snow): partly. Mean p(degraded) is 0.16 for rain and 0.09 for snow, against 0.98 for blur. On V* the TPR stays high because clean images give p(degraded) near 0. On OCR (rain 41%, snow 15% at severity 1) and on real rain (AUROC 0.25) the generic question fails. Ask about each type by name.
- H4 (detectable and harmful do not overlap): supported. Snow is detected 100% but costs at most 4.7 points (p = 0.06 or more). Haze at severity 2 costs nothing.
- H5 (RL did not change perception): supported. Qwen2.5-VL-7B-Instruct gives the same results. Every AUROC is within 0.011 and every TPR within 4.4 points of DeepEyes.

- Step 9 (detect, then restore) was not run. Restorers exist only for low light and defocus, and E2 and O2 already measured them (defocus restoration gives no gain).
- Verdict: the backbone can name most weather and color degradations when asked about each type. The types it misses are the mild global changes that also do little harm. A restore tool can use the model's own yes/no answer as the trigger for rain, snow, low light, blur, and severity 2 or more of the others.

## E7: a restorer for each E6 type, triggered by the E6 probes or by DeepEyes itself (probe trigger works, self-calling does not) (2026-12-17/20)
- Plan: `reports/e7/PLAN_E7_typed_restorers.md` (Traditional Chinese). Reports: `reports/e7/`. Restorers: `src/restorers_e7.py` (setup: `scripts/setup_third_party.sh`). Scripts: `explore/e7_pipeline.sh` (whole run), `e7_run.sh`, `e7_decide.py`, `e7_precompute.py`, `e7_analyze.py` (every number of the report), `e7_figures.py`, `e7_check_restorers.py`. Results: `results/e7/`.
- Restorers, picked by PSNR on 30 V* images at severity 2: low light HVI-CIDNet (LOLv1), overexposure HVI-CIDNet (SICE), defocus Restormer (DPDD), haze DEA-Net (OTS), rain Restormer, snow OneRestore (Snow100K), underwater red compensation + gray world.
- Policies (`src/agent.py`): oracle = `global` with the true type's restorer; design A = `probe_global` (the 7 E6 yes/no probes, cutoffs that pass at most 5% of clean images, whole-image restoration before DeepEyes answers; decisions in `results/e7/decisions_*.json`); B1 = `prompt_typed7` (typed restore tool on the box); B2 = `prompt_typed7_global` (typed tool, boxes and later zooms cut from the restored whole image); placebo = `placebo7` (B1 tool that returns the box unchanged). Baseline `none` = `results/e6h`.
- Data: V* (191) and OCR (all 1000) at severity 2, all policies. V* severity 3: oracle and design A only.

Change in accuracy against none (points), 7 types pooled. * = McNemar p < 0.05.

| | oracle | design A | B1 | B2 | placebo |
|---|---|---|---|---|---|
| V* sev 2 (none 77.3) | +3.0* | +2.5* | −0.4 | +0.3 | −0.4 |
| OCR sev 2 (none 83.4) | +1.7* | +1.5* | +0.1 | −0.0 | −0.1 |
| V* sev 3 (none 70.4) | +6.5* | +6.5* | | | |

- Design A is not significantly below the oracle (pooled p = 0.29 on V*, 0.49 on OCR). On clean images it restores 4% (V*) and 6% (OCR) with no loss.
- The gain follows the loss: defocus +10 on both benchmarks at severity 2 (+18 on V* at severity 3), severe low light +13. Types that cost little gain nothing (haze at severity 2, most OCR types). Overexposure is the exception: it costs 10 to 18 points on V*, and the oracle gains at most 0.5 (clipped highlights are lost).
- Defocus: unlike E2/O2 (Gaussian kernel, at most +2), the E6 disk kernel is restorable by Restormer trained on real defocus. This corrects the E6 note "defocus restoration gives no gain".
- Design A errors: haze often goes to overexposure (V*), and on OCR overexposed, hazy and underwater images often get no restoration, because the OCR cutoffs are higher.
- Why B fails: (1) DeepEyes calls the tool for only 11 to 51% of the degraded images (defocus 67 to 89%), and almost never names underwater (at most 0.5% of calls). (2) Even a call with the true type gains 0 to 1.4 points, while the oracle gains 3 to 4 on the same questions. Likely reason: in B1 and B2 the first image of the conversation stays degraded.
- Verdict: use design A as the trigger. Self-calling would need more calls and a restored first image.
