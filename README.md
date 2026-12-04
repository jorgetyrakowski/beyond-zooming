# Beyond Zooming: restoring visual evidence for multimodal reasoning

MAI final project, team 11. We study [DeepEyes](https://github.com/Visual-Agent/DeepEyes) (ICLR 2026), a Qwen2.5-VL-7B agent trained with RL to call an `image_zoom_in_tool`, on degraded images, and we ask whether restoring the zoomed region helps it.

**Main focus: text.** The proposal's core use case is helping the model read text that is hard to read because of poor image quality. We test it on the OCR subset of MME-RealWorld (1000 questions) under low resolution, motion blur and defocus blur.

**Extension:** six degradation types on V* and HR-Bench 4K, and experiment-plan points 1 (baseline under degradation), 2 (restore tool through the prompt), 3 (rule-based trigger) and 5 (mixed degradations, and who identifies them; the point the professor was most interested in). Point 4 (RL fine-tuning) is out of scope.

**Short report (start here):** [`results/REPORT.md`](results/REPORT.md). **Results and verdicts:** [`results/JOURNAL.md`](results/JOURNAL.md). Every E condition: [`results/summary.md`](results/summary.md). Figures: [`results/figures/`](results/figures/) (`python explore/make_figures.py` after `python analyze.py --write`).

![OCR summary](results/figures/o_ocr_summary.png)

## Main findings
**Text (MME-RealWorld OCR):**
- **Restoring the zoomed region helps only on motion-blurred text.** Restormer on the zoom crop gives +5.7 (59.5 → 65.2, p<1e-7), about 80% of what a perfect crop gives. On low resolution (SwinIR, Real-ESRGAN) and defocus it gives nothing significant.
- **Its ceiling is bounded by localization.** Under degradation only 55–60% of the zooms land where the model looks on the clean image. A perfect crop gives +2.5 to +7.2; a perfect crop at the right place gives +6 to +12; the right place alone gives nothing.
- **Restoring the whole image with the same restorer is much better:** +9.7 for low resolution ×4 (SwinIR) and +18.5 to +20.0 for motion blur (Restormer, DPIR). After that, restoring the crop adds nothing.
- **Use a faithful restorer.** On the whole image SwinIR gives +9.7 and bicubic +8.1, while Real-ESRGAN gives −0.8 because it invents strokes. Strong defocus cannot be undone, even with the exact kernel.

**Extension (V*, HR-Bench 4K, experiment plan):**
- **Degradation breaks grounding, not just detail.** On V*, 61% of DeepEyes' errors under degradation come from the first zoom missing the target. Restoring only the crop changes accuracy by ±2 points, even with a perfect restorer about +1.
- **Restore-then-zoom works.** Restoring the whole image recovers +2 to +21 points on V*. With no-reference rules choosing the restorer, mixed degradations go from 70.7 to 75.6 (p=0.003), as good as an oracle, at no cost on clean images.
- **Who identifies the degradation?** DeepEyes cannot: low resolution, JPEG and noise look "clean" to it. Simple rules can (99% on whole images). A restore tool offered through the prompt is rarely called and costs accuracy, because the model is not trained for it.

## Experiments
**Text (main focus, MME-RealWorld OCR, n=1000):**

| id | question | script | verdict |
|---|---|---|---|
| E1, E2, E2b | baseline, low-resolution crop vs whole image, perfect crop (OCR part) | see the extension table | low res ×4 −21, blur −26 to −29; whole-image bicubic +8; perfect crop +2.5 |
| O0 | Does the zoom drift under degradation? | `o0_ocr_zoom_drift.py` | yes: 55–60% of first zooms in the right place |
| O1 | Perfect-crop ceiling under blur | `o1_ocr_ceiling_blur.sh` | +3.8 (defocus), +7.2 (motion) |
| O2 | Faithful restorers (SwinIR, Restormer, DPIR) on the crop vs the whole image | `o2_ocr_restorers.sh` | crop: +5.7 on motion blur only; whole image: +10 (low res), +20 (motion), ~0 (defocus) |
| O3 | Crop restoration on top of a restored whole image | `o3_ocr_global_plus_crop.sh` | adds 0 to +0.6 (perfect crop: +1.5 to +2) |
| O4 | Zoom forced to the right place | `o4_ocr_fixed_box.sh` | alone 0; with a perfect crop +6 to +12 |

Analysis of every OCR condition: `python explore/o_analyze.py`.

**Extension (V*, HR-Bench 4K, experiment plan):**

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

Benchmarks: MME-RealWorld OCR (stratified 1000-question sample), V* (191 questions), HR-Bench 4K (800).

## Layout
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
explore/        one script per experiment (o0 ... o4 for text, e0 ... e5c) + its analysis scripts
scripts/        infrastructure: serve, queue runner, systemd launcher, GPU window, restoration precompute, data download
results/        <tag>/<bench>__<degradation>__<policy>__<model>.jsonl (one record per question) + JOURNAL.md
patches/        fixes to upstream code as .patch files (currently none, see patches/README.md)
tests/          pytest unit tests
```

## Setup
```bash
conda create -n mai_deepeyes python=3.11 -y && conda activate mai_deepeyes
pip install -r requirements.txt
cp .env.example .env.local            # set PYTHON / VLLM to this env's binaries
bash scripts/download_data.sh         # model (16.6 GB) + V*, HR-Bench 4K, MME-RealWorld OCR into data/
bash scripts/setup_third_party.sh     # optional: upstream DeepEyes code, for reference
pytest -q tests
```
Restoration weights download into `weights/` on first use (URLs in `src/restorers.py`).

## Running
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
python analyze.py --write              # results/summary.{json,md}: accuracy, 95% CI, zooms per question, ...
python explore/make_figures.py         # results/figures/*.png
python explore/e2b_analyze.py          # McNemar tests and grounding subsets (other explore/*_analyze*.py likewise)
```

Each result file has one JSON record per question: the full multi-turn transcript, every tool call with its arguments and the restorer applied, the parsed answer, correctness, and visual-token counts. Runs are resumable: rerunning a condition only fills in missing questions.

Restoration policies (`--policy`):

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
| `--crop_tool T\|clean` | (with any policy) also restore every zoom crop from the degraded image with T, or replace it by the clean crop (O3) |
| `--box_from FILE` | (with any policy) the first zoom box is replaced by the first zoom box in FILE, e.g. the clean run (O4) |

## Conventions
- Everything written (code, comments, docs, commits, figures) is in English.
- No absolute paths: scripts resolve the repo root themselves, and machine-specific paths go in `.env.local`.
- Each experiment gets a script in `explore/`, result files in `results/<tag>/`, and an entry in `results/JOURNAL.md`.
- Fixes to other people's code are stored as `.patch` files in `patches/`.
