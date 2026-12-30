# Beyond Zooming: restoring visual evidence for multimodal reasoning

MAI final project, team 11. Progress page for the team.

[DeepEyes](https://github.com/Visual-Agent/DeepEyes) (ICLR 2026) is Qwen2.5-VL-7B trained with RL to "think with images": it calls an `image_zoom_in_tool` to look closer at the region that answers the question. **Our proposal is to go beyond zooming.** When the image is degraded, zooming in cannot recover lost detail, so we restore the zoomed region (super-resolution, deblurring) before the model looks at it.

**Main focus: text.** The proposal's core use case is helping the model read text that is hard to read because of poor image quality. We test it on the OCR subset of MME-RealWorld (1000 questions) under low resolution, motion blur and defocus blur.

## TL;DR
1. **Restoring the zoomed region helps on text only for motion blur.** Restormer on the zoom crop gives +5.7 points (59.5 → 65.2, p<1e-7). On low resolution (SwinIR, Real-ESRGAN) and on defocus blur it gives nothing significant.
2. **The reason is where the model zooms.** Under degradation, only 55–60% of the zooms land on the text the model reads in the clean image. Even a perfect crop at the right place gives at most +6 to +12.
3. **Restoring the whole image before the episode works much better:** +9.7 for low resolution and +20 for motion blur, with the same restorers. Once the whole image is restored, restoring the crop adds almost nothing.
4. **The low-resolution gain is optimistic.**
   - Our synthetic low resolution is bicubic. On a camera-like low resolution (blur, area downsample, noise, JPEG), whole-image bicubic gives +3.1 at ×4 and +4.3 at ×2.
   - Learned super-resolution (SwinIR, Real-ESRGAN, Real-ESRNet) gives nothing or makes it worse. See [R](#low-resolution-restored-information-or-token-budget-r).
5. **Who decides whether to restore the whole image? (B1–B3, D1)** In a separate first query, DeepEyes itself spots strong motion blur (92% of blurred images, 1% false alarms), but not low resolution (2%); a free image-size rule covers that. Together (the *hybrid*) they reach the oracle on a mixed text set (80.6 vs 80.9) with half the GPU time of always restoring. At a milder severity the model misses half of the blurred images, and restoring every image becomes the best policy.
6. **It is not specific to DeepEyes (Q1).** Its base model Qwen2.5-VL-7B, answering in one turn without zooming, ties DeepEyes on clean OCR (88.4 vs 88.7) and gains even more from whole-image restoration (motion blur 45.5 → 75.1, +29.6, vs +18.5 for DeepEyes). Zooming and restoration overlap, mostly on blur, but zoom + restoration is still the best combination.

## Status

| | status |
|---|---|
| Reproduce DeepEyes | done: V* 89.0 (paper 90.1), HR-Bench 4K 73.3 (paper 75.1) |
| **Text, the main focus** (MME-RealWorld OCR) | done for low resolution, motion blur and defocus at one severity: oracles, three restorer families, crop vs whole image (O0–O4) |
| Plan point 1: baseline under degradation | done: 6 degradation types × 3 severities, on V*, HR-Bench 4K and OCR |
| Plan point 2: restore tool offered through the prompt | done, zero-shot: it does not work |
| Plan point 3: rule-based trigger | done: 99% correct on whole images |
| Plan point 5: mixed degradations, and who identifies them | done: rules plus whole-image restoration +4.9; the model cannot identify most degradations |
| Plan point 4: RL fine-tuning | not on our GPU; a team RL pilot exists, see [Work elsewhere in the team](#work-elsewhere-in-the-team) |
| Low resolution: token budget vs restoration, camera-like low resolution (R) | done |
| Two more degradations on text: overexposure and haze (D) | done at severity 2 |
| **Experiment B: the model decides whether to restore the whole image** | done: motion blur (B1), low resolution (B2), mixed text set (B3), at two severities |
| Base model without zooming (Q1) | done: clean, low resolution ×4 and motion blur 2, with and without whole-image restoration |
| Text at a milder severity, closer to "hard to read" (O5) | done for whole-image restoration: low resolution ×2 and motion blur 1 (B3 at severity 1), defocus 1 (D1) |
| Real low-quality text images instead of synthetic degradations | not done; a camera-like synthetic low resolution is the closest we have |

## The pipeline and what we vary

![Pipeline](results/figures/pipeline.png)

- **Crop restoration** is the proposal: each zoom crop is restored before it goes back to the model.
- **Whole-image restoration** ("restore-then-zoom") is the comparison: restore once, then let DeepEyes zoom as usual.
- **Two oracles** give the ceilings:
  - a *perfect crop* replaces the crop with the same region of the clean image;
  - the *right place* forces the first zoom to the box the model picks on the clean image. MME-RealWorld has no ground-truth boxes.

## What the zoom crop looks like
![Synthetic text illustration](results/figures/text_illustration.png)

This is a made-up sign, not a benchmark image (dataset licences do not allow redistributing those). The whole image is degraded exactly as in the runs, then cropped where the zoom would land. Even on this example:
- Restormer makes motion-blurred text readable again.
- SwinIR sharpens low-resolution text but invents some digits ("33б", "7:00").
- Nothing recovers defocused text.

Script: `explore/make_text_illustration.py`.

## Results on text (MME-RealWorld OCR, n=1000, accuracy %)

| | low resolution ×4 | motion blur | defocus blur |
|---|---|---|---|
| no restoration | 67.8 | 59.5 | 63.1 |
| crop, real restorer | 69.1 (SwinIR, n.s.) | **65.2** (Restormer, +5.7, p<1e-7) | 63.8 (Restormer, n.s.) |
| crop, perfect (oracle) | 70.3 (+2.5) | 66.7 (+7.2) | 66.9 (+3.8) |
| right place only (oracle) | 68.9 (n.s.) | 60.0 (n.s.) | 63.4 (n.s.) |
| right place + perfect crop (oracle) | 74.2 (+6.4) | 71.8 (+12.3) | 72.4 (+9.3) |
| **whole image, real restorer** | **77.5** (SwinIR, +9.7) | **78.0** (Restormer, +18.5); 79.5 (DPIR, +20.0) | 64.9 (DPIR, n.s.) |
| clean image | 88.7 | 88.7 | 88.7 |

Gains are against "no restoration" on the same 1000 questions (exact McNemar test). n.s. = not significant. vLLM itself flips about 2% of answers, so differences under 2 points need a test.

![OCR summary](results/figures/o_ocr_summary.png)

**What the table says:**
- **Crop restoration with a real restorer works only on motion blur.** There, Restormer reaches about 80% of the perfect-crop ceiling. It is the only significant crop-restoration gain in the whole project.
- **A perfect crop alone is a small ceiling** (+2.5 to +7.2), and so is the right place alone (about 0). Only both together give +6 to +12: each fix needs the other.
- **The whole image restored with the same restorer beats every crop oracle.** It repairs the full view, and the model then zooms to the right place again (about 70% instead of 55–60%).
- **The restorer must be faithful.**
  - On the whole image, SwinIR gives +9.7 and plain bicubic +8.1, but Real-ESRGAN gives −0.8: GAN super-resolution invents wrong strokes.
  - On a camera-like low resolution, SwinIR's edge disappears (R below).
  - At ×8 even SwinIR falls below bicubic (59.6 vs 62.8).
  - Strong defocus cannot be undone, not even with the exact blur kernel (DPIR).
- **Restoring the crop on top of a restored whole image (O3)** adds 0 to +0.6 with a real restorer, and only +1.5 to +2.0 with a perfect crop.

## Why: degradation moves the zoom (O0)
On the clean image the model zooms to the text it needs and answers 88.7% right. On the degraded image the first zoom often goes elsewhere:

| | first zoom in the same place as on the clean image | accuracy if same place | accuracy if moved |
|---|---|---|---|
| low resolution ×4 | 54.5% | 72.2 | 62.7 |
| low resolution ×8 | 41.7% | 61.3 | 54.5 |
| motion blur | 60.0% | 64.8 | 51.5 |
| defocus blur | 59.4% | 67.5 | 56.7 |
| low resolution ×4, whole image restored (bicubic) | **71.5%** | 78.2 | 70.2 |

The perfect-crop gain is almost entirely in the questions where the zoom is in the right place: at ×4, +4.7 there and 0.0 where it moved. A restored crop arrives after the model has already chosen where to look. A restored whole image fixes the choice itself.

## Low resolution: restored information or token budget? (R)
Low resolution ×4 shrinks the image the model sees from about 3528 visual tokens to 226. Whole-image restoration brings that number back up. Two worries came up in the team discussion:
- the gain may be just the token budget;
- bicubic and SwinIR may look good only because our synthetic low resolution is itself bicubic.

To test both, the R runs add:
- two upsamplers that separate the token count from interpolation and from knowing the original size;
- a **camera-like** low resolution, as in BSRGAN / Real-ESRGAN: Gaussian blur, area downsample ×4, noise σ = 3, JPEG q = 75.

| | visual tokens | synthetic (bicubic) ×4 | camera-like ×4 |
|---|---|---|---|
| no restoration | 226 | 67.8 | 65.2 |
| nearest (pixel replication) to the original size | ~3600 | 71.5 (+3.7) | |
| bicubic ×2, original size unknown | ~890 | 74.8 (+7.0) | 67.0 (+1.8, n.s.) |
| bicubic to the original size | ~3600 | 75.9 (+8.1) | **68.3 (+3.1, p=0.02)** |
| SwinIR (trained on bicubic) | ~3600 | **77.5 (+9.7)** | 64.3 (−0.9, n.s.) |
| Real-ESRGAN | ~3600 | 67.0 (−0.8) | 62.6 (−2.6, n.s.) |
| Real-ESRNet | ~3600 | | 63.2 (−2.0, n.s.) |
| native low resolution ×2 (for reference) | 881 | 80.2 | 77.6 |
| low resolution ×2 + bicubic to the original size | ~3530 | | **81.9 (+4.3, p<1e-3)** |

![R: token budget and camera-like low resolution](results/figures/r_lowres_tokens.png)

- **The gain is not just the token count.**
  - With the same tokens as bicubic, pixel replication gives only half the gain.
  - Bicubic ×2, with 4× fewer tokens, gives almost all of it.
- **Knowing the original size does not matter.** Bicubic ×2 vs bicubic to the original size: +1.1, p=0.36.
- **The bicubic critique holds.**
  - On camera-like low resolution, bicubic still helps, but only +3.1.
  - SwinIR's edge disappears: it is 4.0 below bicubic, p=0.001.
  - Real-ESRGAN / Real-ESRNet, trained for realistic degradations, are about 5 below bicubic.
- **At the milder camera-like ×2, whole-image bicubic gives a clear +4.3.** It ends above native synthetic ×2.
- For text, a cheap bicubic upsample of the whole image is the only low-resolution restorer that helped in every setting we tried. On camera-like input it gives +3 to +4.

Scripts: `explore/r_lowres_tokens.sh`, `explore/r3_camera_like_followup.sh` and `explore/r_analyze.py`.

## Two more degradations on text: overexposure and haze (D)
| severity 2 | no restoration | whole image, classical restorer |
|---|---|---|
| overexposure (exposure gain 2.2, clipping) | 82.9 (−5.8 vs clean, p<1e-7) | 83.6 (two-sided gamma, n.s.) |
| haze (mean transmission 0.5) | 87.3 (−1.4, p=0.054) | 88.8 (dark channel prior, +1.5, p=0.049) |

- **Haze barely hurts text.** The strokes survive the loss of contrast, and the dark channel prior removes the small loss.
- **Overexposure hurts.** The clipped strokes are gone, and no global mapping brings them back, the same as strong defocus.
- **At severity 3:**
  - haze still does not hurt (87.4, n.s.);
  - overexposure gets worse (79.1, −9.6, p<1e-13).
- Neither is a strong case for restoration on text: haze is harmless, and overexposure needs more than a global mapping.
- Scripts: `explore/d_new_degradations.sh` and `explore/r3_camera_like_followup.sh`.

## Who decides whether to restore the whole image? (B1–B3, D1)
Whole-image restoration works, but it was always on (or chosen by hand-made rules). Experiment B lets the model decide, without touching the DeepEyes prompt (E4 showed that any prompt change costs 1–4 points):
1. **Stage 1, decision:** a separate single-turn query on the whole image: "Is this image too blurry to read its text reliably?" (yes / no, options shuffled).
2. **Stage 2, answer:** the unchanged DeepEyes episode, on the restored image if stage 1 said yes, otherwise on the original.

Policies are scored on every OCR question as clean, low resolution and motion blur (3000 pairs per severity). Their accuracy is composed from full runs of every (version, restorer) cell; live two-stage runs matched the composed numbers within vLLM noise (B1, B3).

| policy (mixed text set, n=3000) | severity 2: lowres ×4, blur 2 | GPU-h | severity 1: lowres ×2, blur 1 | GPU-h |
|---|---|---|---|---|
| never restore | 72.0 | 0 | 79.9 | 0 |
| always bicubic | 74.3 | 0.2 | 81.6 | 0.2 |
| size rule only (short side < 800 px → bicubic) | 74.7 | 0 | 81.2 | 0 |
| image rules (E3) → bicubic / deblur | 78.1 | 2.6 | 83.0 | 2.0 |
| model only (yes → Restormer deblur) | 77.7 | 2.7 | 83.4 | 1.6 |
| **hybrid: size rule → bicubic, else the model decides** | **80.3** (live 80.6) | 2.7 | 84.8 | 1.6 |
| always deblur (Restormer) | 80.6 | 5.8 | **86.3** | 6.3 |
| oracle (bicubic for low res, deblur for blur) | 80.9 | 2.9 | 86.7 | 2.9 |

![Who decides, two severities](results/figures/b3_severity.png)

| id | question | result |
|---|---|---|
| B1 | Can the model decide to deblur (motion blur 2)? | yes: restores 92.3% of blurred and 1.2% of clean images; 82.7 vs oracle 83.4 (p=0.11). Always deblur is as accurate (82.9): Restormer barely hurts clean images (−0.9), so deciding saves GPU time, not accuracy. |
| B2 | The same for low resolution (×4)? | no: the model asks to restore 1–5% of low-resolution images, at chance. Qwen2.5-VL sees the image at its native size, so a downscaled image is small but sharp. A question-aware prompt follows question difficulty, not resolution. A size rule works with no model call. At ×8 (stage-1 image enlarged to 2048 px) the model sees it (49%), but restoration no longer helps. |
| B3 | Mixed text set: who decides? | the hybrid: size rule for what the model cannot see, the model for what it can. Live 80.6 vs oracle 80.9 (p=0.54); +3.0 over the model alone, +2.5 over the E3 rules. |
| B3 sev. 1 | The same at a milder severity | the model flags only 53% of blur-1 images, and the ones it misses are still worth +10 when deblurred (77 → 87). The hybrid falls 1.5 below always deblur (p=3e-4); always deblur ties the oracle. |
| D1 | Mild defocus (σ 1.5): recoverable? | only partly: Restormer 78.1 → 81.2 (+3.1, p=0.003; clean 88.7). DPIR with the true kernel gives 78.0 despite the best PSNR (+3.1 dB). The model flags 44%, but the images it misses gain nothing from restoration, so here its decision ties always deblur (84.5 vs 84.4 on clean + defocus 1) while restoring 23% of the images. |

**Takeaway:** the model judges whether a defect is *visible*, not whether restoring it *pays off*. That is good enough for strong blur and for mild defocus, but not for mild motion blur (misses still fixable) or low resolution (invisible). When restoration is cheap and faithful, restoring every image is the safe default; the hybrid buys back about half the GPU time when degradations are strong.

## Is it specific to DeepEyes? The base model without zooming (Q1)
Qwen2.5-VL-7B-Instruct (DeepEyes before RL) answers in one greedy turn with no tools (`--agent plain`), on exactly the same images and restorations.

| OCR condition | base model, no zoom | DeepEyes | DeepEyes − base |
|---|---|---|---|
| clean | 88.4 | 88.7 | +0.3 (p=0.78) |
| clean, deblurred anyway | 88.1 | 87.8 | −0.3 |
| low res ×4 | 61.4 | 67.8 | +6.4 (p=1e-6) |
| low res ×4, whole-image SwinIR | 74.0 | 77.5 | +3.5 (p=0.001) |
| motion blur 2 | 45.5 | 59.5 | +14.0 (p=5e-19) |
| motion blur 2, whole-image Restormer | 75.1 | 78.0 | +2.9 (p=0.007) |

Whole-image restoration helps the base model more than DeepEyes: +12.6 vs +9.7 on low resolution, and +29.6 vs +18.5 on motion blur (difference +11.1, 95% CI [+7.9, +14.5]). So zooming already recovers part of what restoration recovers, especially on blur. Restoration alone (base model) still beats zooming alone (DeepEyes) by 6 to 16 points, and the two together give the best result.

## Extension: other degradations, V*, and the experiment plan
The same picture holds on objects (V*, 191 questions, ground-truth boxes) and on six degradation types.

| finding | numbers |
|---|---|
| Degradation hurts (point 1) | V* clean 86.9 → low res ×4 56.5, motion 56.5, defocus 62.3, JPEG 73.8, low light 78.0, noise 78.5 |
| Restoring the crop does not help on V* | −2 to +2 points; perfect crop pooled over 6 degradations +0.9 (n.s.) |
| Why | 61% of errors under degradation come from the first zoom missing the target |
| Restoring the whole image works | +15 (low res), +21 (motion), +5 (low light), +4 (JPEG), +3 (noise), +2 (defocus) |
| Crop upsampling on clean images, the paper's setting | no gain on V* or HR-Bench 4K |
| Can DeepEyes name the degradation? (point 5) | blur 100%, low light 90%, noise 13%, JPEG 0%, low resolution 0% |
| No-reference rules (point 3) | whole image 99% correct; zoom crops 87%, but they also fire on 23% of clean crops |
| Restore tool in the prompt (point 2) | rarely called (9–16% on low res), and the prompt change alone costs 1–4 points |
| Mixed degradations, who decides (point 5) | rules + whole image 70.7 → **75.6** (p=0.003), equal to an oracle; the model deciding through the prompt 68.1; the same restorers on the crop 70.2 |

<details><summary>Figures for the extension</summary>

![E1 V*](results/figures/e1_severity_vstar.png)
![E2](results/figures/e2_crop_vs_global.png)
![E5c](results/figures/e5c_policies.png)
![E1 OCR](results/figures/e1_severity_mmerw_ocr.png)
![E1 HR4K](results/figures/e1_severity_hr4k.png)
![E2 OCR](results/figures/e2_ocr_lowres.png)
</details>

## Work elsewhere in the team
- **RL pilot** ([Brian90709/beyond-zooming-rl](https://github.com/Brian90709/beyond-zooming-rl)): GRPO training of DeepEyes with a whole-image restore tool, on motion blur.
  - It learns to call the tool reliably, but it does not learn to restore selectively.
  - It stays below the fixed restore-then-zoom pipeline; see its report for the numbers.
- **Experiment B** (shared in the group chat, not in this repository): can DeepEyes itself decide when to restore the whole image?
  - The model's own yes/no question works for motion blur.
  - For low resolution, an image-size rule works better.
- **Degradation detection over seven types** (low light, overexposure, defocus, haze, rain, snow, underwater): in progress.

## What this suggests (open for discussion)
Our reading of the results so far, to discuss with the team:
- **For text, restore-then-zoom looks like the practical design:** pick a faithful restorer with the no-reference rules, restore the whole image, then let the model zoom. On mixed degradations this reached oracle level at no cost on clean images.
- **Who decides (Experiment B):** a free size rule for low resolution plus the model's own yes/no for blur reaches the oracle at strong degradation with half the GPU time. At mild severity, restoring by default is better; the model's threshold for "too blurry" is too strict.
- **Crop restoration as proposed has a real but narrow window.** It works when the degradation is invertible (motion blur) and the zoom is already on the text. Making the model call a restorer itself (points 2 and 5) would likely need training (point 4), since zero-shot it does not use the tool well.
- **Report the low-resolution gain with care.** On camera-like low resolution, only a cheap bicubic upsample helped (+3), not the learned super-resolution models (R). The +8 to +10 on synthetic low resolution should be read as an upper bound.
- **New degradation types should be chosen by harm and invertibility.** Haze is invertible but harmless; overexposure is harmful but not invertible (D).
- **Possible next steps:**
  - defocus at severity 2: how often the model asks to restore an image that cannot be recovered (wasted GPU time);
  - defocus in the mixed text set, and other degradations (low light) for the two-stage decision;
  - real low-quality text images instead of synthetic degradations;
  - other models besides DeepEyes-7B and its base model (Q1).

## Repository guide
Reading order:
1. this README;
2. [`results/REPORT.md`](results/REPORT.md), the short report with every table (as PDF: [`results/report.pdf`](results/report.pdf), [中文](results/report_zh.pdf));
3. [`results/JOURNAL.md`](results/JOURNAL.md), every experiment with its script, result files and verdict;
4. [`results/summary.md`](results/summary.md), every E condition with its 95% CI;
5. [`results/b2/report.pdf`](results/b2/report.pdf) ([中文](results/b2/report_zh.pdf)), the Experiment B report (B1–B3, both severities, plus the base-model baseline Q1).

**Text experiments (main focus, MME-RealWorld OCR, n=1000):**

| id | question | script | verdict |
|---|---|---|---|
| E1, E2, E2b | baseline, low-resolution crop vs whole image, perfect crop (OCR part) | see the extension table | low res ×4 −21, blur −26 to −29; whole-image bicubic +8 (synthetic low res; +3 on camera-like, see R); perfect crop +2.5 |
| O0 | Does the zoom drift under degradation? | `o0_ocr_zoom_drift.py` | yes: 55–60% of first zooms in the right place |
| O1 | Perfect-crop ceiling under blur | `o1_ocr_ceiling_blur.sh` | +3.8 (defocus), +7.2 (motion) |
| O2 | Faithful restorers (SwinIR, Restormer, DPIR) on the crop vs the whole image | `o2_ocr_restorers.sh`, `o_check_restorers.py` | crop: +5.7 on motion blur only; whole image: +10 (low res), +20 (motion), ~0 (defocus) |
| O3 | Crop restoration on top of a restored whole image | `o3_ocr_global_plus_crop.sh` | adds 0 to +0.6 (perfect crop: +1.5 to +2) |
| O4 | Zoom forced to the right place | `o4_ocr_fixed_box.sh` | alone 0; with a perfect crop +6 to +12 |
| R | Low resolution: token budget, original size, camera-like low resolution | `r_lowres_tokens.sh`, `r_analyze.py` | bicubic ×2 is enough; on camera-like low res bicubic +3 (×4) / +4 (×2), learned SR ≤ 0 |
| D | Overexposure and haze on text, with classical restorers | `d_new_degradations.sh` | overexposure −5.8 (sev. 3: −9.6), not restorable; haze −1.4, restored |
| B1 | Can the model decide to deblur the whole image? (motion blur) | `run.py --policy self_global` / `decide` | yes, reaches the oracle (82.7 vs 83.4) |
| B2 | The same for low resolution | `b2_lowres_decide.sh`, `b2_restore_cost.py` | no: resolution is invisible to the model; a size rule works |
| B3 | Mixed text set: model, rules, or a hybrid? | `b3_mixed.sh`, `b3_mixed.py` | hybrid = oracle (80.6 vs 80.9) at half the GPU time of always deblur |
| B3 sev. 1 | The same at a milder severity | `b3s1_mild.sh`, `b3_mixed.py --sev 1` | always deblur best (86.3); the hybrid −1.5 |
| D1 | Mild defocus: recoverable, and who decides? | `d1_defocus.sh`, `d1_analyze.py` | +3.1 with Restormer; the model's decision ties always deblur |
| Q1 | The base model (Qwen2.5-VL-7B) without zooming | `q1_base_model.sh`, `q1_analyze.py` | ties DeepEyes on clean; gains more from restoration (overlap with zooming, mostly on blur) |

Analysis of every OCR condition: `python explore/o_analyze.py`. Experiment B: `python explore/b3_mixed.py [--sev 1]`, `python explore/d1_analyze.py`, `python explore/q1_analyze.py`, figure `python explore/make_b_figure.py`.

**Extension experiments (V*, HR-Bench 4K, experiment plan):**

| id | question | script | verdict |
|---|---|---|---|
| E0 | Do our restorers work? Can we reproduce DeepEyes? | `e0_check_restorers.py`, `e0_reproduce.sh` | reproduced: V* 89.0 (paper 90.1), HR-4K 73.3 (75.1) |
| E1 | How much does each degradation hurt? (point 1) | `e1_degradation_baseline.sh` | up to −47 points; one zoom per question regardless |
| E2 | Restore the zoomed crop or the whole image? | `e2_crop_vs_global.sh`, `e2_grounding_iou.py` | crop: no gain; whole image: +2 to +21 |
| E2b | Ceiling of crop restoration (perfect crop) | `e2b_clean_crop_ceiling.sh`, `e2b_analyze.py` | small: V* +1 (n.s.), OCR +2.5 to +4 |
| E2c | Crop upsampling on clean images (the paper's setting) | `e2c_clean_crops.sh` | no gain on V* or HR-4K |
| E3 | Rule-based trigger and degradation classifier (point 3) | `e3_calibrate_rules.py`, `e3_rules.sh` | works on the whole image (99%), weaker on crops |
| E4 | Restore tool offered through the prompt (point 2) | `e4_prompt_tool.sh` | does not work zero-shot |
| E5a | Can DeepEyes name the degradation? (point 5) | `e5a_probe.sh` | only blur and low light |
| E5c | Mixed degradations: who decides? (point 5) | `e5c_mixed.sh`, `e5c_analyze_mixed.py` | rules + whole image: +4.9 |

Benchmarks: MME-RealWorld OCR (stratified 1000-question sample over its 5 subtasks), V* (191 questions), HR-Bench 4K (800). Answer options are shuffled per question; in the original V* files the correct answer is always "A".

<details><summary>Layout</summary>

```
src/            reusable package
  agent.py        DeepEyes multi-turn tool loop against a vLLM OpenAI server + restoration policies
  data.py         V*, HR-Bench 4K/8K, MME-RealWorld OCR loaders (options shuffled per sample)
  degrade.py      deterministic synthetic degradations (6 types x 3 severities, "mixed" sets)
  restorers.py    restoration models (SwinIR, Real-ESRGAN, Restormer, DPIR, SCUNet, FBCNN, Zero-DCE++) via spandrel
  rules.py        no-reference quality features + rule-based degradation classifier
  prompts.py      DeepEyes prompts (verbatim) + restore-tool variants + probe prompt
  scoring.py      option extraction, bootstrap CI, exact McNemar
run.py          one condition = one call: python run.py --bench vstar --degradation lowres --severity 2 --policy global --tool bicubic --tag e2
analyze.py      tables over result files; --write regenerates results/summary.{json,md}
explore/        one script per experiment (o0 ... o4 and b1 ... d1 for text, e0 ... e5c) + analysis and figure scripts
scripts/        infrastructure: serve, queue runner, systemd launcher, GPU window, restoration precompute, data download
results/        <tag>/<bench>__<degradation>__<policy>__<model>.jsonl (one record per question) + JOURNAL.md
patches/        fixes to upstream code as .patch files (currently none, see patches/README.md)
tests/          pytest unit tests
```
</details>

<details><summary>Setup</summary>

```bash
conda create -n mai_deepeyes python=3.11 -y && conda activate mai_deepeyes
pip install -r requirements.txt
cp .env.example .env.local            # set PYTHON / VLLM to this env's binaries
bash scripts/download_data.sh         # model (16.6 GB) + V*, HR-Bench 4K, MME-RealWorld OCR into data/
bash scripts/setup_third_party.sh     # optional: upstream DeepEyes code, for reference
pytest -q tests
```
Restoration weights download into `weights/` on first use (URLs in `src/restorers.py`).
</details>

<details><summary>Running experiments</summary>

The scripts assume one 24 GB GPU.
```bash
bash scripts/serve.sh deepeyes 18900                         # vLLM server (keep running)
python run.py --bench vstar --policy none --tag e0           # one condition, resumable
bash explore/e1_degradation_baseline.sh                      # a whole experiment, sequentially
```

For long unattended runs:
1. Turn an experiment into a queue file: `PRINT=1 bash explore/e1_degradation_baseline.sh > queues/e1.txt`.
2. Start the queue: `bash scripts/launch.sh mai-queue 7G bash scripts/queue.sh queues/e1.txt`.

The queue runner retries failed runs and restarts the vLLM server if it dies. Lines starting with `!` are shell steps, for example the GPU window that precomputes whole-image restorations (`scripts/precompute_global.py`) and first-zoom crop restorations (`scripts/precompute_crops.py`) while vLLM is stopped.

After the runs:
```bash
python analyze.py --write                    # results/summary.{json,md}: accuracy, 95% CI, zooms per question, ...
python explore/make_figures.py               # results/figures/*.png
python explore/make_text_illustration.py     # results/figures/text_illustration.png (synthetic, CPU)
python explore/make_pipeline_diagram.py      # results/figures/pipeline.png
python explore/o_analyze.py                  # McNemar tests for every OCR condition (other explore/*_analyze*.py likewise)
```

Each result file has one JSON record per question: the full multi-turn transcript, every tool call with its arguments and the restorer applied, the parsed answer, correctness, and visual-token counts. Runs are resumable: rerunning a condition only fills in missing questions.
</details>

<details><summary>Restoration policies (<code>run.py --policy</code>)</summary>

| policy | what happens |
|---|---|
| `none` | DeepEyes as released (zoom only) |
| `forced --tool T` | every zoom crop is restored with T (`bicubic` = token-count control) |
| `oracle` | every zoom crop is restored with the tool matched to the true degradation |
| `rule` | crop classified by `src/rules.py`, matched tool applied |
| `global --tool T\|oracle` | whole image restored before the episode (resized back to its original size) |
| `rule_global` | whole image classified by the rules, matched restorer applied before the episode |
| `prompt_generic` / `prompt_typed` | `image_restore_tool` offered in the system prompt (typed: the model names the degradation) |
| `placebo` | the same tool, but it returns the crop unchanged |
| `clean_crop` | every zoom crop is replaced by the same region of the clean image (perfect restorer, E2b) |
| `probe` | asks the model which degradation the image has (E5a) |
| `self_global --tool T` | stage 1 asks the model whether the whole image should be restored; if yes, T is applied globally before the unchanged episode (B1) |
| `decide` | stage 1 only, no episode: records the decision (B1, B2) |
| `hybrid_global --rules_path F --sr_tool T1 --tool T2` | short side below `short_side_max` in F → T1 (e.g. bicubic); otherwise the stage-1 query decides on T2 (B3) |
| `--agent plain` | instead of the DeepEyes episode, one single-turn answer with no system prompt and no tools (the whole-image policy still runs first); serve the base model with `bash scripts/serve.sh qwen` (Q1) |
| `--decide_prompt V` | stage-1 wording: `yn` (blur, default), `qyn` (question-aware), `probe6` (E5a probe), `*_lr` (low-resolution wording), `*_c2048` (image resized to long side 2048 first) |
| `--crop_tool T\|clean` | (with any policy) also restore every zoom crop from the degraded image with T, or replace it by the clean crop (O3) |
| `--box_from FILE` | (with any policy) the first zoom box is replaced by the first zoom box in FILE, e.g. the clean run (O4) |
</details>

## Conventions
- Everything written (code, comments, docs, commits, figures) is in English.
- No absolute paths: scripts resolve the repo root themselves, and machine-specific paths go in `.env.local`.
- Each experiment gets a script in `explore/`, result files in `results/<tag>/`, and an entry in `results/JOURNAL.md`.
- Fixes to other people's code are stored as `.patch` files in `patches/`.

## Acknowledgements and licences
- The model, prompts and tool format come from [DeepEyes](https://github.com/Visual-Agent/DeepEyes) (`ChenShawn/DeepEyes-7B`).
- Restoration models are loaded with [spandrel](https://github.com/chaiNNer-org/spandrel):
  - [SwinIR](https://github.com/JingyunLiang/SwinIR), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), [Restormer](https://github.com/swz30/Restormer);
  - DPIR / DRUNet and SCUNet from [KAIR](https://github.com/cszn/KAIR), [FBCNN](https://github.com/jiaxi-jiang/FBCNN), [Zero-DCE++](https://github.com/Li-Chongyi/Zero-DCE_extension).
  - The DPIR deblurring loop is adapted from KAIR (MIT).
  - Weights are downloaded from the authors' releases and not redistributed here.
- Benchmark images (V*, HR-Bench, MME-RealWorld) are downloaded by `scripts/download_data.sh`. The repository contains our result records and figures, and `report/` shows a few benchmark images as examples for academic use. The copyright of these images belongs to their owners.
