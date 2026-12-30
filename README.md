# Beyond Zooming: Restoring Visual Evidence for Models That Think with Images

Code and result records for our MLLM course final project (team 11). The report is submitted separately as a PDF.

[DeepEyes](https://github.com/Visual-Agent/DeepEyes) (Qwen2.5-VL-7B trained with RL to call a zoom tool) gathers
visual evidence by zooming, but zooming into a degraded image only enlarges the damage. We study where, when and with
which restorer to restore the image, and whether the model can learn to do it by itself. The experiments in this
repository run DeepEyes-7B zero-shot with greedy decoding, served by vLLM, on one 24 GB GPU. Only the RL training in
`rl/` changes the model, and it needs three larger GPUs.

## Repository layout
```
run.py            one condition = one call, e.g.
                  python run.py --bench vstar --degradation lowres --severity 2 --policy global --tool bicubic --tag e2
analyze.py        tables over the E-phase result files (--write regenerates results/summary.{json,md})
src/
  agent.py        the DeepEyes episode loop, the restoration policies and the stage-1 decision queries
  data.py         loaders for V*, HR-Bench 4K/8K and MME-RealWorld OCR (options shuffled per sample)
  degrade.py      deterministic synthetic degradations, seeded by the sample id
  restorers.py    restorers loaded with spandrel (SwinIR, Real-ESRGAN, Restormer, DPIR, SCUNet, FBCNN, Zero-DCE++)
  restorers_e7.py one restorer per E6 type (HVI-CIDNet, DEA-Net, Restormer deraining, OneRestore, colour correction)
  rules.py        no-reference image features and the rule-based degradation classifier
  prompts.py      DeepEyes prompts copied verbatim from the official evaluation, plus our probe and decision prompts
  scoring.py      answer extraction, bootstrap CI, exact McNemar test
explore/          one script per experiment (*.sh runs it, *_analyze.py computes its tables) and figure scripts
scripts/          infrastructure: data download, vLLM server, queue runner, GPU window, restoration precompute
results/          <tag>/<bench>__<degradation><severity>__<policy>__<model>.jsonl, one record per question,
                  per-experiment summaries, and JOURNAL.md (lab notebook: commands, tables and verdict per experiment)
data/             rule thresholds (rules_*.json); the benchmarks are downloaded here and not versioned
patches/          fixes to third-party code as .patch files
rl/               GRPO training of DeepEyes with a whole-image restore tool, with its own README and environment
tests/            unit tests (no GPU or server needed)
```

## Installation
```bash
conda create -n mai_deepeyes python=3.11 -y && conda activate mai_deepeyes
pip install -r requirements.txt       # stack A (CUDA 13) by default; see the file for stack B (CUDA 12)
cp .env.example .env.local            # set PYTHON / VLLM to this env; machine-specific paths go here only
bash scripts/download_data.sh         # DeepEyes-7B (16.6 GB) + V*, HR-Bench 4K, MME-RealWorld OCR into data/
bash scripts/setup_third_party.sh     # upstream DeepEyes (reference) and the code and weights of the E7 restorers
pytest -q tests
```
- The spandrel restorers download their weights into `weights/` on first use (URLs in `src/restorers.py`).
- Optional, E6R only: FoundIR runs in its own conda env. Its setup is at the end of `requirements.txt`; then set
  `FOUNDIR_DIR` and `FOUNDIR_PY` in `.env.local`.
- Optional, E6 real photos: `explore/e6_trackb.py` reads real degraded photos and their clean references from
  `data/trackb/` (the script names the datasets).

## Running experiments
```bash
bash scripts/serve.sh deepeyes 18900                  # vLLM server (keep it running)
python run.py --bench vstar --policy none --tag e0    # one condition; resumable, a rerun fills in missing questions
bash explore/e1_degradation_baseline.sh               # a whole experiment, sequentially
```
For long unattended runs, turn an experiment script into a queue file and start the queue runner. It retries failed
runs and restarts vLLM if it dies:
```bash
PRINT=1 bash explore/e1_degradation_baseline.sh > queues/e1.txt
bash scripts/launch.sh mai-queue 7G bash scripts/queue.sh queues/e1.txt
```
vLLM and the restorers share the GPU, so whole-image restorations are precomputed while vLLM is stopped
(`bash scripts/gpu_window.sh scripts/precompute_global.py --job bench:degradation:severity:tool`). In a queue file,
such steps are the lines that start with `!`.

Each result record holds the full multi-turn transcript, every tool call with its arguments and the restorer applied,
the parsed answer, whether it is correct, and the visual-token counts.

## Experiments and the report
Benchmarks: V* (191 questions), MME-RealWorld OCR (1,000 questions) and HR-Bench 4K. Scripts are in `explore/`,
results in `results/<folder>/`, and every experiment has a section in `results/JOURNAL.md`.

| Report section | Experiment | Scripts (`explore/`) | Results |
|---|---|---|---|
| Setup: reproduction, degradation baseline | E0, E1 | `e0_reproduce.sh`, `e0_check_restorers.py`, `e1_degradation_baseline.sh` | `e0`, `e1` |
| What to restore: the crop or the image? (V*) | E2, E2b, E2c | `e2_crop_vs_global.sh`, `e2b_clean_crop_ceiling.sh`, `e2c_clean_crops.sh`, `e2_grounding_iou.py`, `e2b_analyze.py` | `e2`, `e2b`, `e2c` |
| What to restore: the crop or the image? (OCR) | O0–O4 | `o0_ocr_zoom_drift.py`, `o1_ocr_ceiling_blur.sh`, `o2_ocr_restorers.sh`, `o3_ocr_global_plus_crop.sh`, `o4_ocr_fixed_box.sh`, `o_analyze.py` | `o1`–`o4` |
| When to restore: recognition | E5a, E6 | `e5a_probe.sh`, `e6_run.sh`, `e6_probe.py`, `e6_trackb.py`, `e6_analyze.py`, `report_recognition.py` | `e5a`, `e6`, `e6b`, `e6h`; listed question: `e6l`, `e6lb` |
| When to restore: triggers | E3, E4, E5c, E7 | `e3_rules.sh`, `e4_prompt_tool.sh`, `e5c_mixed.sh`, `e7_run.sh`, `e7_pipeline.sh`, `e7_analyze.py` | `e3`, `e4`, `e5c`, `e7` |
| When to restore: the model decides in a separate first query | B1–B3, D1 | `b2_lowres_decide.sh`, `b3_mixed.sh`, `b3s1_mild.sh`, `d1_defocus.sh`, `b3_mixed.py`, `d1_analyze.py` | `b1`, `b2`, `b3`, `b3s1`, `d1` |
| Which restorer: one per type or all-in-one? | E7 (typed), E6R (FoundIR) | `e7_run.sh`, `e7_analyze.py`, `e7_figures.py`, `e6r.sh`, `e6r_analyze.py`, `report_main.py` (and `scripts/foundir_restore.py`) | `e7`, `e6r` |
| Low resolution; overexposure and haze (appendix) | R, D | `r_lowres_tokens.sh`, `r3_camera_like_followup.sh`, `r_analyze.py`, `d_new_degradations.sh` | `r1`–`r3`, `d1`, `d2` |
| Base model without zooming | Q1 | `q1_base_model.sh`, `q1_analyze.py` | `q1` |
| Real MME-RealWorld images (limitations) | E8 | `e8_scan.sh`, `e8_scan.py`, `e8_count.py`, `e8_gallery.py`, `e8_infer.sh` | `e8` |
| Can the model learn to use a restoration tool? (RL) | GRPO training | [`rl/`](rl/README.md) | in the report only |
| How does a stronger model work? (GPT-6.3) | case study | not in this repository | in the report only |

**Not included.** The evaluation records of the RL training and the material of the GPT-6.3 case study are not in this
repository. The report gives their results.

The tables can be recomputed from the saved results without a GPU or a server, for example:
```bash
python analyze.py results/e1          # any E0-E5 folder: accuracy, 95% CI, zooms per question
python explore/o_analyze.py           # OCR phase, with McNemar tests
python explore/e6_analyze.py          # E6 recognition and harm
python explore/report_recognition.py  # the report table of recognition per question format
python explore/report_main.py         # the report table of typed restorers and FoundIR (--full: haze on all OCR)
python explore/e7_analyze.py          # E7 typed restorers and triggers
python explore/e8_count.py            # E8: real images flagged per type (needs data/mmerw/MME_RealWorld.json)
python explore/e6r_analyze.py         # E6R: FoundIR with the 5-question decision (= results/e6r/summary.md)
python explore/b3_mixed.py [--sev 1]  # Experiment B
```

## Restoration policies (`run.py --policy`)
| Policy | What happens |
|---|---|
| `none` | DeepEyes as released (zoom only) |
| `forced --tool T` | every zoom crop is restored with T |
| `oracle` | every zoom crop is restored with the tool matched to the true degradation |
| `rule` | the crop is classified by `src/rules.py` and the matched tool is applied |
| `clean_crop` | every zoom crop is replaced by the same region of the clean image (perfect restorer) |
| `global --tool T` | the whole image is restored before the episode |
| `rule_global` | the whole image is classified by the rules and the matched restorer is applied before the episode |
| `prompt_generic` / `prompt_typed` | a restore tool is offered in the system prompt (typed: the model names the degradation) |
| `placebo` | the same tool, but it returns the crop unchanged |
| `prompt_global --restore_impl T` | RL (`rl/`): a restore tool without arguments, whose call replaces the whole image with its T-restored version |
| `probe` | asks the model which degradation the image has; no episode |
| `probe_global --decisions F` | E7 design A: the yes/no answers in F select a typed restorer for the whole image |
| `prompt_typed7` / `prompt_typed7_global` / `placebo7` | E7: the model calls a typed restore tool on its zoom box / on the whole image; placebo control |
| `self_global --tool T` | a first query asks the model whether to restore the whole image; if yes, T is applied before the unchanged episode |
| `decide` | the first query only, no episode: records the decision |
| `hybrid_global` | a size rule sends low resolution to `--sr_tool`; otherwise the first query decides on `--tool` |

Further options:
- `--decide_prompt` selects the wording of the first query: `yn`, `qyn`, `probe6`, `*_lr`, `*_c2048`, and for E6R
  `e6any4` / `e6gen` (p(yes) from the first token's logprobs, compared with `--decide_threshold`).
- `--agent plain` gives one single-turn answer with no tools, for the base model.
- `--crop_tool` and `--box_from` restore or replace the zoom crops on top of any policy.
- `--image_root` reads pre-made degraded images instead of synthesising them.
- `--ids` and `--ids_file` run a subset of the questions.

## Notes on reproducibility
- Decoding is greedy everywhere. vLLM is still about 2% non-deterministic on identical inputs, so we compare
  conditions on the same questions with the exact McNemar test.
- The DeepEyes prompts are used unchanged. DeepEyes was RL-trained on exactly that prompt, and E4 showed that adding to
  it costs accuracy, so every decision query is a separate request.
- Degradations are seeded by the sample id, so every run sees the same degraded images.

## Acknowledgements and licences
- The model, prompts and tool format come from [DeepEyes](https://github.com/Visual-Agent/DeepEyes) (`ChenShawn/DeepEyes-7B`).
- Restorers:
  - loaded with [spandrel](https://github.com/chaiNNer-org/spandrel): [SwinIR](https://github.com/JingyunLiang/SwinIR),
    [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), [Restormer](https://github.com/swz30/Restormer),
    DPIR / DRUNet and SCUNet from [KAIR](https://github.com/cszn/KAIR), [FBCNN](https://github.com/jiaxi-jiang/FBCNN)
    and [Zero-DCE++](https://github.com/Li-Chongyi/Zero-DCE_extension); the DPIR deblurring loop is adapted from KAIR (MIT);
  - E7: [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet), [DEA-Net](https://github.com/cecret3350/DEA-Net) and
    [OneRestore](https://github.com/gy65896/OneRestore);
  - E6R: [FoundIR](https://github.com/House-Leo/FoundIR);
  - weights are downloaded from the authors' releases and are not redistributed here.
- The benchmark images (V*, HR-Bench, MME-RealWorld) and the real-photo datasets are downloaded by the scripts and are
  not redistributed. The repository contains only our result records.
