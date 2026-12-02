# Beyond Zooming: progress report

MAI final project, team 11. Every number below links back to an entry in [`JOURNAL.md`](JOURNAL.md) (scripts, result files, verdicts) and to [`summary.md`](summary.md) (every condition).

## Question
[DeepEyes](https://github.com/Visual-Agent/DeepEyes) (Qwen2.5-VL-7B trained with RL to call an `image_zoom_in_tool`) "thinks with images" by zooming into the region that answers the question. Our proposal was to go **beyond zooming**: when the image is degraded, restore the zoomed region (super-resolution, deblurring, denoising, ...) before the model looks at it.

We covered experiment-plan points 1, 2, 3 and 5:
1. How much does degradation hurt DeepEyes?
2. Can the model decide by itself, through the prompt, when and how to restore?
3. Can simple rules make that decision instead?
5. With several degradation types mixed together, who identifies the degradation and picks the right restorer?

Point 4 (RL fine-tuning) is out of scope.

## Setup
- **Model:** `ChenShawn/DeepEyes-7B` served with vLLM. The prompts, tool format and crop handling are copied verbatim from the official evaluation code, decoding is greedy, and there is no LLM judge (answers are parsed directly).
- **Benchmarks:**
  - V* (191 questions; the main benchmark);
  - HR-Bench 4K (800);
  - MME-RealWorld OCR (1000-question sample).
- **Fixes to the official protocol:** answer options are shuffled per question. In the original V* files the correct answer is always "A".
- **Degradations:** 6 synthetic types at 3 severities, deterministic per image: low resolution (×2/×4/×8), defocus blur, motion blur, noise, low light and JPEG.
- **Restorers:** pretrained models loaded with spandrel:
  - Real-ESRGAN for super-resolution;
  - Restormer for deblurring and denoising;
  - FBCNN for JPEG;
  - Zero-DCE++ for low light.
- **Statistics:** 95% bootstrap CIs and an exact McNemar test on paired questions. vLLM is not bit-exact under batching: identical inputs flip about 2% of answers, so a difference of 1–2 questions is noise.

Reproduction check (E0):

| benchmark | ours | paper |
|---|---|---|
| V*, original option order | 89.0 | 90.1 |
| V*, shuffled options | 86.9 | – |
| HR-Bench 4K | 73.3 | 75.1 |

## Findings

### 1. Degradation hurts, and DeepEyes does not react to it (E1)
![E1](figures/e1_severity_vstar.png)

- On clean V* DeepEyes scores 86.9. At severity 2: low resolution ×4 gives 56.5, motion blur 56.5, defocus 62.3, JPEG 73.8, noise 78.5, low light 78.0.
- **MME-RealWorld OCR** (clean 88.7): low resolution ×2/×4/×8 gives 80.2 / 67.8 / 57.1, motion blur 59.5, defocus 63.1, JPEG 83.3, noise 84.8, low light 88.0. Text suffers most from blur and low resolution; noise, JPEG and low light barely matter.
- **HR-Bench 4K** (clean 73.3, low resolution only): 72.9 / 66.8 / 55.0. Its 4K images survive ×2 almost untouched.
- The model makes exactly one zoom per question whatever the image quality.

<details><summary>E1 on MME-RealWorld OCR and HR-Bench 4K</summary>

![E1 OCR](figures/e1_severity_mmerw_ocr.png)
![E1 HR4K](figures/e1_severity_hr4k.png)
</details>

### 2. Restoring the zoomed crop does not help, even with a perfect restorer (E2, E2b)
![E2](figures/e2_crop_vs_global.png)

- Restoring every zoom crop with the matched restorer changes accuracy by −2 to +2 points. A bicubic upsample (same number of visual tokens) does as well as Real-ESRGAN.
- **Ceiling (E2b):** we replaced every zoom crop with the same region of the **clean original image**, a perfect restorer. Pooled over six degradations this gains only about +0.9 points (p=0.22), and only 3–10% of answers change at all.
- **Why:**
  - 61% of the errors happen because the first zoom misses the target. Degradation breaks *localization* on the full image, and a restored crop arrives too late to fix that.
  - When the zoom does hit the target, a perfect crop helps a little: +19/−7 (p=0.03), about +3 points on that subset.
- **Restoring the whole image before the episode works:**

  | | low res ×4 | motion blur | low light | JPEG | noise | defocus |
  |---|---|---|---|---|---|---|
  | gain (points) | +15 | +21 | +5 | +4 | +3 | +2 |

  It works because it repairs grounding. For motion blur, the IoU of the first zoom box with the target goes from 0.13 to 0.33.

- **Low resolution: a faithful upsampler is enough.** On V*, bicubic upsampling of the whole image (73.3 at ×4) does as well as Real-ESRGAN (71.7). The gain comes from giving the vision encoder more tokens of the global view.

**Text (MME-RealWorld OCR, low resolution, n=1000):**

![E2 OCR](figures/e2_ocr_lowres.png)

| | ×4 | ×8 |
|---|---|---|
| no restoration | 67.8 | 57.1 |
| Real-ESRGAN on the zoomed crop | 67.9 | – |
| perfect crop (clean original) | 70.3 (+50/−25, p=0.005) | 61.0 (+75/−36, p<0.001) |
| Real-ESRGAN on the whole image | 67.0 (p=0.60) | 55.3 |
| **bicubic upsample of the whole image** | **75.9** (+135/−54, p<1e-8) | **62.8** (+141/−84, p<0.001) |

- On text there *is* a small, significant headroom for crop restoration (+2.5 / +3.9 with a perfect crop), but Real-ESRGAN captures none of it.
- Whole-image Real-ESRGAN does not help either, while plain bicubic upsampling gives +8 / +6 and wins in all 5 subtasks. GAN super-resolution adds the visual tokens but invents wrong text strokes, which cancels the gain.
- Again, fixing the global view (+8) is worth more than a perfect crop (+2.5).

**Consequence for our proposal:** with a zero-shot DeepEyes, region-level restoration has little headroom: about +1 point on objects (V*), +2.5 to +4 on text, and only with a perfect restorer. The bottleneck is localization and the global view, not detail inside the crop.

### 3. The model cannot tell what degradation it is looking at; simple rules can (E5a, E3)
- **Probe (E5a):** we asked DeepEyes to name the degradation, 6-way multiple choice.
  - Blur: 100% right. Low light: 90%.
  - Noise: 13%. JPEG: 0%. Low resolution: 0%. All three look "clean" to it.
  - On zoom crops, everything looks "blurry".
- **No-reference rules (E3):** short side, Laplacian variance, estimated noise σ, mean luminance and JPEG blockiness, with thresholds fitted on a calibration split.
  - Whole image: 99% right on held-out images.
  - Zoom crops: 87%, but they also fire on 23% of clean crops.
  - On clean V* the image rules restore only 2.6% of images and cost nothing.

### 4. Offering a restore tool in the prompt does not work zero-shot (E4)
- We added `image_restore_tool` to the system prompt in three versions: generic, typed (the model must name the degradation), and a placebo that returns the crop unchanged.
- **The model rarely asks:** on low-resolution ×4 images it calls the tool on 9–16% of questions, and names "low_resolution" in 5 of 18 calls. It calls the tool on 89% of blurred images and on 6–27% of all the others.
- **The prompt change itself costs accuracy:** −1 point on clean images and −4 on the mixed set, including episodes where the new tool is never called. DeepEyes was RL-trained on a single prompt; unlike the rotation tool in the paper (Table 8), a new tool does not transfer zero-shot here.

### 5. Mixed degradations: rules should decide, and restore the whole image (E5c)
![E5c](figures/e5c_policies.png)

- **Setup:** each question gets a random degradation type (or none) at a random severity. Three independent draws give n=573.
- **Rules pick the restorer, applied to the whole image:** 70.7 → **75.6** (+4.9, p=0.003). This equals the oracle that knows the true degradation (75.6).
- **Real-ESRGAN on every image:** 70.5. It helps low resolution but ruins blur.
- **The model names the degradation through the prompt:** 68.1, the worst option.
- **The same matched restorers applied only to the zoom crop:** 70.2 (−0.5, p=0.69). Where the restoration is applied matters more than which restorer is used.

## Conclusions
1. Degradation hurts DeepEyes mainly through **grounding**: it zooms into the wrong place. It does not do so mainly through the detail inside the zoomed region.
2. Our original idea, restoring the zoomed region, has little room zero-shot: a perfect restorer adds about 1 point on V* and 2.5–4 points on OCR, and the real restorers reach none of it.
3. What works is **restore-then-zoom**: cheap no-reference rules detect the degradation, the matched restorer cleans the whole image, and DeepEyes zooms as usual. This gives +4.9 on mixed degradations (oracle level), up to +21 on a single degradation, and costs nothing on clean images.
4. For low resolution the "restorer" should be faithful, not generative: whole-image bicubic upsampling matches Real-ESRGAN on V* and beats it by 9 points on OCR text, where GAN super-resolution gives nothing.
5. On who identifies the degradation (the point the professor was most interested in): the LVLM cannot identify most degradations (only blur and low light). Rules identify them at 89–99%.
6. Making the model itself decide (points 2 and 5) would need training (point 4, RL), so that the agent learns to trust restored evidence.

## Limitations
- Degradations are synthetic. The image-level low-resolution rule depends on V*'s ~2K images.
- Only DeepEyes-7B was tested, zero-shot. Points 2 and 5 with a trained policy (point 4, RL) remain open.
- The E3–E5 policy comparisons were run on V* only (191 questions; E5c pooled over 3 draws, n=573). On MME-RealWorld OCR and HR-Bench 4K we ran E1 and the low-resolution part of E2.
- vLLM is not bit-exact under batching (about 2% of answers flip on identical inputs), so differences of 1–2 points on V* are within noise; we report McNemar tests on paired questions.
- A text-faithful restorer (e.g. a text-aware super-resolution model) was not tried; it is the obvious candidate for the OCR headroom.

## Reproduce
See [`README.md`](../README.md): environment setup, data download, `bash scripts/serve.sh`, and one script per experiment in `explore/`.
