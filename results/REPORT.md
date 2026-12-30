# Beyond Zooming: progress report

MAI final project, team 11. Last updated 2026-12-16 (added Parts C and D: experiments B1–B3, D1, Q1). Every number below links back to an entry in [`JOURNAL.md`](JOURNAL.md) (scripts, result files, verdicts) and to [`summary.md`](summary.md) (every condition of the E experiments).

## Question
[DeepEyes](https://github.com/Visual-Agent/DeepEyes) (Qwen2.5-VL-7B trained with RL to call an `image_zoom_in_tool`) "thinks with images" by zooming into the region that answers the question. Our proposal is to go **beyond zooming**: when the image is degraded, restore the zoomed region (super-resolution, deblurring, ...) before the model looks at it.

**Main focus: text (Part A).** The core use case of the proposal is OCR: helping the model read text that is hard to read because of poor image quality. We test it on the OCR subset of MME-RealWorld (1000-question stratified sample), with the degradations that hurt text most: low resolution, motion blur and defocus blur. The question is: does restoring the zoomed region help, under which conditions, and with which restorer?

**Extension (Part B).** We also ran the broader experiment plan on six degradation types and on V* and HR-Bench 4K: points 1 (baseline under degradation), 2 (restore tool through the prompt), 3 (rule-based trigger) and 5 (mixed degradations, and who identifies them). Point 4 (RL fine-tuning) is out of scope.

## Setup
- **Model:** `ChenShawn/DeepEyes-7B` served with vLLM. The prompts, tool format and crop handling are copied verbatim from the official evaluation code, decoding is greedy, and there is no LLM judge (answers are parsed directly).
- **Benchmarks:**
  - MME-RealWorld OCR (1000-question stratified sample over its 5 subtasks; the main benchmark);
  - V* (191 questions) and HR-Bench 4K (800), for the extension.
- **Fixes to the official protocol:** answer options are shuffled per question. In the original V* files the correct answer is always "A".
- **Degradations:** synthetic, deterministic per image. Text: low resolution (bicubic ×4 / ×8), motion blur and defocus blur, at severity 2. Extension: also noise, low light and JPEG, at 3 severities.
- **Restorers:** pretrained models loaded with spandrel:
  - super-resolution: SwinIR-M classical ×4/×8 (faithful, trained on bicubic downsampling), Real-ESRGAN (generative), and bicubic upsampling as a control;
  - deblurring: Restormer (blind, the realistic restorer) and DPIR with the true blur kernel (an upper bound for deblurring);
  - extension only: Restormer for noise, FBCNN for JPEG, Zero-DCE++ for low light.
- **Oracles:** a *perfect crop* (every zoom crop is replaced by the same region of the clean image) and the *right place* (the first zoom box is replaced by the box the model chooses on the clean image; MME-RealWorld has no ground-truth boxes).
- **Statistics:** 95% bootstrap CIs and an exact McNemar test on paired questions. vLLM is not bit-exact under batching: identical inputs flip about 2% of answers, so differences of 1–2 points need a test.

Reproduction check (E0):

| benchmark | ours | paper |
|---|---|---|
| V*, original option order | 89.0 | 90.1 |
| V*, shuffled options | 86.9 | – |
| HR-Bench 4K | 73.3 | 75.1 |

## Part A. Text: when does restoring the zoomed region help? (MME-RealWorld OCR)

![OCR summary](figures/o_ocr_summary.png)

### A1. What degradation does to text (E1, O0)
- Clean images: 88.7. Low resolution ×2 / ×4 / ×8: 80.2 / 67.8 / 57.1. Motion blur: 59.5. Defocus: 63.1. JPEG (83.3), noise (84.8) and low light (88.0) barely matter, so the text experiments use low resolution and blur.
- The model makes exactly one zoom per question, whatever the image quality.
- What a zoom crop looks like under each degradation, before and after restoration (a synthetic sign, not a benchmark image): [`figures/text_illustration.png`](figures/text_illustration.png).
- **The zoom drifts.** On the clean image the model zooms to the text it needs and answers 88.7% right. With low resolution ×4 or blur, only 55–60% of the first zooms land in that same place (×8: 42%). When the zoom moved, accuracy is 9–13 points lower.

<details><summary>E1 on MME-RealWorld OCR, all degradations</summary>

![E1 OCR](figures/e1_severity_mmerw_ocr.png)
</details>

### A2. How much could restoring the zoomed region help? Two oracles (E2b, O1, O4)

| | low res ×4 | motion blur | defocus |
|---|---|---|---|
| no restoration | 67.8 | 59.5 | 63.1 |
| perfect crop | 70.3 (+2.5) | 66.7 (+7.2) | 66.9 (+3.8) |
| right place, degraded crop | 68.9 (+1.1, n.s.) | 60.0 (+0.5, n.s.) | 63.4 (+0.3, n.s.) |
| **right place + perfect crop** | **74.2** (+6.4) | **71.8** (+12.3) | **72.4** (+9.3) |
| clean image | 88.7 | 88.7 | 88.7 |

- A perfect crop helps (+2.5 to +7.2, all p<0.01), and almost all of the gain is in the questions where the zoom is in the right place.
- Fixing only the place does nothing: the zoom is right but the text in the crop is still unreadable.
- Fixing both gives +6 to +12. Each fix is useless without the other. This is the real ceiling of crop restoration on text. A crop restorer alone can reach at most the "perfect crop" row, because it cannot move the zoom.
- Even with both, 14–17 points stay lost against the clean image: the model also reads the degraded full view.

### A3. Real restorers: on the crop or on the whole image? (E2, O2)

| | low res ×4 | motion blur | defocus |
|---|---|---|---|
| no restoration | 67.8 | 59.5 | 63.1 |
| crop, Real-ESRGAN / bicubic | 67.9 / 68.6 | – | – |
| crop, faithful restorer | 69.1 (SwinIR, n.s.) | **65.2** (Restormer, +84/−27, p<1e-7); 64.3 (DPIR) | 63.8 (Restormer); 63.2 (DPIR); n.s. |
| crop, perfect (oracle) | 70.3 | 66.7 | 66.9 |
| whole image, Real-ESRGAN | 67.0 | – | – |
| whole image, bicubic | 75.9 | – | – |
| **whole image, faithful restorer** | **77.5** (SwinIR, +142/−45, p<1e-12) | **78.0** (Restormer); **79.5** (DPIR, +248/−48, p<1e-32) | 64.1 (Restormer); 64.9 (DPIR); n.s. |

- **On the crop, a real restorer helps only on motion-blurred text:** Restormer gives +5.7, about 80% of the perfect-crop ceiling and not significantly below it. It is the only case in the project where crop restoration with a real restorer helps significantly. On low resolution it does not (SwinIR +1.3, Real-ESRGAN +0.1).
- **The same restorer on the whole image is much better:** +9.7 (low res ×4) and +18.5 to +20.0 (motion blur). This even beats the oracle "right place + perfect crop", because it also repairs the full view and moves the zoom back to the right place (about 70% instead of 55–60%).
- **The restorer must be faithful.** On the whole image SwinIR beats Real-ESRGAN by 10 points: GAN super-resolution adds pixels but invents wrong strokes. At ×8, where even SwinIR has to invent most strokes, it falls below bicubic (59.6 vs 62.8, p=0.02). Knowing the exact blur kernel (DPIR) adds little over blind Restormer (79.5 vs 78.0, p=0.29).
- **Strong defocus cannot be undone,** on the crop or on the whole image, not even with the exact kernel (+1.8, p=0.18). A strong Gaussian blur removes the high frequencies that carry thin strokes, and after 8-bit quantization there is nothing left to recover.

<details><summary>Low resolution ×4 and ×8: Real-ESRGAN vs bicubic (E2)</summary>

![E2 OCR](figures/e2_ocr_lowres.png)
</details>

### A4. Does restoring the crop add anything once the whole image is restored? (O3)

| | whole image only | + real restorer on the crop | + perfect crop (oracle) |
|---|---|---|---|
| low res ×4 (whole image: bicubic) | 75.9 | 75.8 (SwinIR) | 77.4 (p=0.07) |
| motion blur (whole image: Restormer) | 78.0 | 78.6 (DPIR, p=0.39) | 80.0 (p=0.005) |

- Very little: +1.5 to +2.0 even with a perfect crop, and nothing with a real restorer. The restored whole image already sends the zoom to the right place and gives a readable crop.

### A5. Low resolution: restored information or token budget? Camera-like low resolution (R)
Low resolution ×4 shrinks the input from about 3528 visual tokens (median) to 226. Whole-image restoration brings that number back up. Our synthetic low resolution is also bicubic, which is the exact degradation SwinIR-classical is trained on. To separate these effects, we ran two extra upsamplers and a camera-like low resolution (BSRGAN / Real-ESRGAN first order: Gaussian blur, area downsample, noise σ = 3, JPEG q = 75).

| whole image | visual tokens | synthetic ×4 | camera-like ×4 |
|---|---|---|---|
| no restoration | 226 | 67.8 | 65.2 |
| nearest to the original size | ~3600 | 71.5 (+3.7) | |
| bicubic ×2, original size unknown | ~890 | 74.8 (+7.0) | 67.0 (+1.8, n.s.) |
| bicubic to the original size | ~3600 | 75.9 (+8.1) | **68.3** (+3.1, p=0.02) |
| SwinIR (bicubic-trained) | ~3600 | **77.5** (+9.7) | 64.3 (−0.9) |
| Real-ESRGAN / Real-ESRNet | ~3600 | 67.0 / – | 62.6 / 63.2 |
| *camera-like ×2: none → bicubic* | 882 → 3530 | | *77.6 → **81.9** (+4.3, p<1e-3)* |

- **Token count alone explains about half of the bicubic gain.** Smooth interpolation matters more: ×2 with a quarter of the tokens gets almost all of it. Knowing the original size adds +1.1 (n.s.).
- **On camera-like low resolution, bicubic is the only restorer that helps, and only +3.1.**
  - SwinIR is 4.0 below bicubic (p=0.001).
  - The realistic-trained GAN / PSNR models are about 5 below.
  - The +8 to +10 measured on synthetic low resolution is therefore optimistic.
- **At the milder camera-like ×2, bicubic gives +4.3 (p<1e-3).** This is the most reliable low-resolution gain we found.

### A6. Two more degradations: overexposure and haze (D)
| severity 2 | none | whole image, classical restorer |
|---|---|---|
| overexposure (gain 2.2, clipping) | 82.9 (−5.8 vs clean, p<1e-7) | 83.6 (two-sided gamma, n.s.) |
| haze (transmission 0.5) | 87.3 (−1.4, p=0.054) | 88.8 (dark channel prior, +1.5, p=0.049) |

- Haze barely hurts text, and the dark channel prior removes the small loss.
- Overexposure hurts, but the clipped strokes cannot be recovered by any global mapping, the same situation as strong defocus.
- At severity 3, haze still does not hurt (87.4, n.s.), while overexposure drops to 79.1 (−9.6).

### Answer for text
Restoring the zoomed region helps only for motion-blurred text (+5.7, about 80% of its ceiling), and its ceiling is bounded by localization: +6 to +12 even with a perfect crop at the right place. Restoring the whole image with the same faithful restorer gives +10 (low resolution) and +18 to +20 (motion blur), and after that the crop has almost nothing left to gain. Strong defocus cannot be undone by any restorer we tried.

## Part B. Extension: other degradations, V*, and the experiment plan

### B1. Degradation hurts, and DeepEyes does not react to it (E1, point 1)
![E1](figures/e1_severity_vstar.png)

- On clean V* DeepEyes scores 86.9. At severity 2: low resolution ×4 gives 56.5, motion blur 56.5, defocus 62.3, JPEG 73.8, noise 78.5, low light 78.0.
- **HR-Bench 4K** (clean 73.3, low resolution only): 72.9 / 66.8 / 55.0. Its 4K images survive ×2 almost untouched.

<details><summary>E1 on HR-Bench 4K</summary>

![E1 HR4K](figures/e1_severity_hr4k.png)
</details>

### B2. On objects (V*) restoring the crop does not help either; the whole image does (E2, E2b, E2c)
![E2](figures/e2_crop_vs_global.png)

- Restoring every zoom crop with the matched restorer changes accuracy by −2 to +2 points. A bicubic upsample (same number of visual tokens) does as well as Real-ESRGAN.
- **Ceiling (E2b):** with a perfect crop, pooled over six degradations, the gain is only about +0.9 points (p=0.22), and only 3–10% of answers change at all.
- **Why:** 61% of the errors happen because the first zoom misses the target (V* has ground-truth boxes). When the zoom does hit the target, a perfect crop helps a little: +19/−7 (p=0.03).
- **Restoring the whole image before the episode works:**

  | | low res ×4 | motion blur | low light | JPEG | noise | defocus |
  |---|---|---|---|---|---|---|
  | gain (points) | +15 | +21 | +5 | +4 | +3 | +2 |

  It works because it repairs grounding. For motion blur, the IoU of the first zoom box with the target goes from 0.13 to 0.33. For low resolution, whole-image bicubic upsampling (73.3 at ×4) does as well as Real-ESRGAN (71.7).
- **Clean images, the paper's setting (E2c):** upsampling every zoom crop ×4 (bicubic or Real-ESRGAN) changes nothing on V* (85.9 / 86.4 vs 86.9) or HR-Bench 4K (73.4 / 74.1 vs 73.3, p≥0.14).

### B3. The model cannot tell what degradation it is looking at; simple rules can (E5a, E3, points 3 and 5)
- **Probe (E5a):** we asked DeepEyes to name the degradation, 6-way multiple choice.
  - Blur: 100% right. Low light: 90%.
  - Noise: 13%. JPEG: 0%. Low resolution: 0%. All three look "clean" to it.
  - On zoom crops, everything looks "blurry".
- **No-reference rules (E3):** short side, Laplacian variance, estimated noise σ, mean luminance and JPEG blockiness, with thresholds fitted on a calibration split.
  - Whole image: 99% right on held-out images.
  - Zoom crops: 87%, but they also fire on 23% of clean crops.
  - On clean V* the image rules restore only 2.6% of images and cost nothing.

### B4. Offering a restore tool in the prompt does not work zero-shot (E4, point 2)
- We added `image_restore_tool` to the system prompt in three versions: generic, typed (the model must name the degradation), and a placebo that returns the crop unchanged.
- **The model rarely asks:** on low-resolution ×4 images it calls the tool on 9–16% of questions, and names "low_resolution" in 5 of 18 calls. It calls the tool on 89% of blurred images and on 6–27% of all the others.
- **The prompt change itself costs accuracy:** −1 point on clean images and −4 on the mixed set, including episodes where the new tool is never called. DeepEyes was RL-trained on a single prompt; unlike the rotation tool in the paper (Table 8), a new tool does not transfer zero-shot here.

### B5. Mixed degradations: rules should decide, and restore the whole image (E5c, point 5)
![E5c](figures/e5c_policies.png)

- **Setup:** each question gets a random degradation type (or none) at a random severity. Three independent draws give n=573.
- **Rules pick the restorer, applied to the whole image:** 70.7 → **75.6** (+4.9, p=0.003). This equals the oracle that knows the true degradation (75.6).
- **Real-ESRGAN on every image:** 70.5. It helps low resolution but ruins blur.
- **The model names the degradation through the prompt:** 68.1, the worst option.
- **The same matched restorers applied only to the zoom crop:** 70.2 (−0.5, p=0.69). Where the restoration is applied matters more than which restorer is used.

## Part C. Who decides whether to restore the whole image? (Experiments B1–B3, D1)
Whole-image restoration works (Part A), but until now it was either always on or chosen by hand-made rules. These experiments let the model itself decide, **without touching the DeepEyes prompt** (E4: any prompt change costs 1–4 points):
1. **Stage 1, decision.** A separate single-turn query on the whole image, as the model would see it: "Is this image too blurry to read its text reliably?" (yes / no, options shuffled per question, greedy).
2. **Stage 2, answer.** The unchanged DeepEyes episode, on the restored image if stage 1 said yes, otherwise on the original.

Every OCR question is scored as clean and as degraded, so both kinds of mistake count: false alarms (restoring a clean image) and misses (not restoring a degraded one). Policy accuracies are composed from full runs of every (version, restorer) cell; live two-stage runs matched the composed numbers within vLLM noise (B1: 82.7 live; B3: 80.6 live vs 80.3 composed).

### C1. Motion blur alone (B1, severity 2, n=2000)
- The model restores **92.3%** of blurred images and **1.2%** of clean ones.
- Self-decision: 82.7, vs oracle 83.4 (p=0.11) and never restore 74.1.
- Always deblurring is just as accurate (82.9): Restormer barely hurts clean images (88.7 → 87.8, n.s.). Deciding saves GPU time, not accuracy.
- Balanced decision accuracy: 95.5%.

### C2. Low resolution alone (B2, ×4)
- The model cannot see it: it asks to restore only 1–5% of low-resolution images, at chance. Qwen2.5-VL reads the image at its native size, so a downscaled image is small but sharp.
- A question-aware prompt follows question difficulty, not resolution.
- A free size rule (short side < 800 px → bicubic) does the job with no model call.
- At ×8, with the stage-1 image enlarged to 2048 px, the model does notice (49%), but by then restoration no longer helps.

### C3. Mixed text set (B3: clean + low resolution + motion blur, n=3000 per severity)

| policy | severity 2 (low res ×4, blur 2) | GPU-h | severity 1 (low res ×2, blur 1) | GPU-h |
|---|---|---|---|---|
| never restore | 72.0 | 0 | 79.9 | 0 |
| always bicubic | 74.3 | 0.2 | 81.6 | 0.2 |
| size rule only | 74.7 | 0 | 81.2 | 0 |
| image rules (E3) → bicubic / deblur | 78.1 | 2.6 | 83.0 | 2.0 |
| model only (yes → deblur) | 77.7 | 2.7 | 83.4 | 1.6 |
| **hybrid: size rule → bicubic, else the model decides** | **80.3** (live 80.6) | 2.7 | 84.8 | 1.6 |
| always deblur (Restormer) | 80.6 | 5.8 | **86.3** | 6.3 |
| oracle | 80.9 | 2.9 | 86.7 | 2.9 |

![Who decides, two severities](figures/b3_severity.png)

- **Severity 2:** the hybrid reaches the oracle (live 80.6 vs 80.9, p=0.54) with half the GPU time of always deblurring. It beats the model alone by 3.0 and the E3 rules by 2.5.
- **Severity 1:** the model flags only 53% of the blur-1 images, and the ones it misses are still worth +10 when deblurred (77 → 87). The hybrid falls 1.5 points below always deblur (p=3e-4); always deblur ties the oracle.

### C4. Mild defocus (D1, σ 1.5)
- Recoverable, but only partly: Restormer gives 78.1 → 81.2 (+3.1, p=0.003; clean 88.7). The motion-blur Restormer is as good as the defocus one.
- DPIR with the true kernel gives 78.0 despite the best PSNR (+3.1 dB): pixel fidelity is not readability.
- The model flags 44% of the defocused images. The ones it misses gain nothing from restoration, so here its decision ties always deblur (84.5 vs 84.4 on clean + defocus 1) while restoring only 23% of the images.

### Answer for who decides
The model judges whether a defect is **visible**, not whether restoring it **pays off**.
- That is good enough for strong motion blur and for mild defocus.
- It is not good enough for mild motion blur (the misses are still fixable) or for low resolution (invisible to it), where a free size rule fills in.
- When restoration is cheap and faithful, restoring every image is the safe default. The hybrid buys back about half the GPU time when degradations are strong.

## Part D. Is any of this specific to DeepEyes? The base model without zooming (Q1)
DeepEyes' base model, Qwen2.5-VL-7B-Instruct (before RL), answers each question in one greedy turn: no system prompt, no tools, no zoom. It sees exactly the same degraded and restored images. Every run has n=1000, 0 errors, and answers are always parseable.

| OCR condition / whole-image restorer | base model, no zoom | DeepEyes, zooms | DeepEyes − base (McNemar) |
|---|---|---|---|
| clean | 88.4 | 88.7 | +0.3 (p=0.78) |
| clean, deblurred anyway | 88.1 | 87.8 | −0.3 (p=0.79) |
| low res ×4 | 61.4 | 67.8 | **+6.4** (p=1e-6) |
| low res ×4, bicubic | 71.7 | 75.9 | +4.2 (p=4e-4) |
| low res ×4, SwinIR | 74.0 | 77.5 | +3.5 (p=0.001) |
| motion blur 2 | 45.5 | 59.5 | **+14.0** (p=5e-19) |
| motion blur 2, Restormer | 75.1 | 78.0 | +2.9 (p=0.007) |

Gain from whole-image restoration for each model. "Difference" is the paired bootstrap 95% CI of the base-model gain minus the DeepEyes gain:

| degradation, restorer | base-model gain | DeepEyes gain | difference |
|---|---|---|---|
| low res ×4, SwinIR | +12.6 | +9.7 | +2.9 [+0.1, +5.8] |
| motion blur 2, Restormer | **+29.6** | +18.5 | **+11.1** [+7.9, +14.5] |
| clean, Restormer (false alarm) | −0.3 | −0.9 | +0.6 [−0.6, +1.8] |

- **On clean OCR, zooming adds nothing.** The base model ties DeepEyes with less than half the prompt tokens (5.9k vs 12.8k).
- **Zooming partly compensates for degradation:** +6.4 on low resolution, +14.0 on motion blur.
- **Whole-image restoration is the bigger lever, and it is not tied to the agent.** The base model with restoration beats DeepEyes without it by 6.2 (low resolution) and 15.6 (motion blur).
- **The two overlap, mostly on blur.** Deblurring helps the base model 11 points more than DeepEyes, so zooming already recovers much of what deblurring recovers.
- **They remain complementary.** DeepEyes with restoration is the best cell under every degradation.
- **Low resolution is mostly about pixels.** Plain bicubic upsampling gives the base model +10.3 of SwinIR's +12.6 (539 → 5943 prompt tokens).

## Conclusions
1. **Text (main focus).** Restoring the zoomed region helps only when the degradation can be inverted and the zoom lands in the right place. With a real restorer it works on motion-blurred text (+5.7, close to its ceiling), not on low resolution or defocus. Its ceiling, even with a perfect crop at the right place, is +6 to +12.
2. **Restore-then-zoom is what works.** Restoring the whole image with the same restorer gives +10 (low resolution) and +20 (motion blur) on text, +2 to +21 on V*, and +4.9 on mixed degradations when rules pick the restorer (oracle level, no cost on clean images). Once the whole image is restored, restoring the crop adds nothing.
3. **Degradation hurts mainly through grounding:** DeepEyes zooms into the wrong place (V*: 61% of errors; text: 40–45% of first zooms move). A restored crop arrives too late to fix that.
4. **The restorer must be faithful, not generative.** On text, whole-image SwinIR gives +9.7 and bicubic +8.1, while Real-ESRGAN gives nothing because it invents strokes.
   - Strong defocus and clipped overexposure cannot be undone, even with the exact kernel.
   - On a camera-like low resolution, only bicubic still helps (+3.1 at ×4, +4.3 at ×2). Learned super-resolution, including models trained for realistic degradations, does not help, so the synthetic low-resolution gains are optimistic.
5. **Who identifies the degradation** (the point the professor was most interested in): the LVLM cannot identify most degradations (only blur and low light). Rules identify them at 89–99%.
6. **The model can decide, if asked separately (Part C).** A separate yes/no query, outside the DeepEyes prompt, spots strong motion blur (92%, 1% false alarms) but not low resolution. Paired with a free size rule (the hybrid), it reaches the oracle on a mixed text set at half the GPU time of always restoring. At mild severity its threshold is too strict, and restoring every image is better. Making the model decide *inside* its episode (points 2 and 5) would still need training (point 4, RL).
7. **Restoration is not DeepEyes-specific (Part D).** The base model without zooming gains even more from whole-image restoration (+29.6 on motion blur vs +18.5 for DeepEyes): zooming and restoration overlap. They are still complementary, since zoom plus restoration is the best combination everywhere. On clean OCR, zooming itself gives nothing.

## Limitations
- Degradations are synthetic, and on text mostly a single severity (2) was tested. The camera-like low resolution (A5) is closer to real images, and it shrinks the gain from +8 to +3. Real text images mix several degradations at milder levels.
- Only DeepEyes-7B was tested, zero-shot. Points 2 and 5 with a trained policy (point 4, RL) remain open.
- Degradations are synthetic. Text was tested at severity 2 everywhere, and at severity 1 for whole-image restoration (B3, D1). Real text images mix several degradations.
- DeepEyes-7B was tested zero-shot; the only other model is its own base model (Q1), queried with a different, single-turn prompt. The Q1 difference therefore mixes zooming, RL training and the prompt. Points 2 and 5 with a trained policy (point 4, RL) remain open.
- Experiment B uses one restorer per degradation (Restormer for blur, bicubic for low resolution) and policies composed from full runs; the live two-stage runs we did were within vLLM noise of the composed numbers.
- On MME-RealWorld OCR the "right place" is a pseudo ground truth (where the model zooms on the clean image), since the benchmark has no boxes.
- Text-specific super-resolution models (TSRN, TATT, TextDiff, PEAN) were not tried: they are trained on single-word crops of 16×64 px (TextZoom), while our zoom crops contain whole signs and documents.
- The E3–E5 policy comparisons were run on V* only (191 questions; E5c pooled over 3 draws, n=573).
- vLLM is not bit-exact under batching (about 2% of answers flip on identical inputs), so we report McNemar tests on paired questions.

## Reproduce
See [`README.md`](../README.md): environment setup, data download, `bash scripts/serve.sh`, and one script per experiment in `explore/`.
