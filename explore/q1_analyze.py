"""Q1: the base model (Qwen2.5-VL-7B-Instruct, plain single-turn answer, no zoom) vs DeepEyes on the same
degraded / restored MME-RealWorld OCR images. Are zooming and whole-image restoration complementary
or do they overlap? (If restoration helps the base model more than DeepEyes, zooming already recovers
part of what restoration recovers.)

    python explore/q1_analyze.py [--write]     # tables (-> results/q1/summary.md with --write)
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

# condition -> (base-model file, DeepEyes file), relative to results/
CONDS = {
    "clean / none": ("q1/mmerw_ocr__clean__none+plain__qwen", "e1/mmerw_ocr__clean__none__deepeyes"),
    "clean / deblur_motion": ("q1/mmerw_ocr__clean__global-deblur_motion+plain__qwen",
                              "b1/mmerw_ocr__clean__global-deblur_motion__deepeyes"),
    "lowres2 / none": ("q1/mmerw_ocr__lowres2__none+plain__qwen", "e1/mmerw_ocr__lowres2__none__deepeyes"),
    "lowres2 / bicubic": ("q1/mmerw_ocr__lowres2__global-bicubic+plain__qwen",
                          "e2/mmerw_ocr__lowres2__global-bicubic__deepeyes"),
    "lowres2 / sr_swinir": ("q1/mmerw_ocr__lowres2__global-sr_swinir+plain__qwen",
                            "o2/mmerw_ocr__lowres2__global-sr_swinir__deepeyes"),
    "motion_blur2 / none": ("q1/mmerw_ocr__motion_blur2__none+plain__qwen",
                            "e1/mmerw_ocr__motion_blur2__none__deepeyes"),
    "motion_blur2 / deblur_motion": ("q1/mmerw_ocr__motion_blur2__global-deblur_motion+plain__qwen",
                                     "o2/mmerw_ocr__motion_blur2__global-deblur_motion__deepeyes"),
}
# restoration gains: (degraded / none, restored)
GAINS = [("lowres2 / none", "lowres2 / bicubic"), ("lowres2 / none", "lowres2 / sr_swinir"),
         ("motion_blur2 / none", "motion_blur2 / deblur_motion"), ("clean / none", "clean / deblur_motion")]
MODELS = ("base", "DeepEyes")


def load(rel):
    p = os.path.join(ROOT, "results", rel + ".jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def ci(c):
    m, lo, hi = scoring.bootstrap_ci(c)
    return f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def mc(base, new):
    """'+fixed/-broken, p' of new vs base (paired)."""
    n01, n10, p = scoring.mcnemar(base, new)
    return f"+{n01}/-{n10}, p={p:.2g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    R = {c: dict(zip(MODELS, map(load, files))) for c, files in CONDS.items()}
    ids = sorted(R["clean / none"]["DeepEyes"])
    have = {c for c, m in R.items() if all(v is not None and set(v) >= set(ids) for v in m.values())}
    for c in CONDS:
        if c not in have:
            print(f"[skip] {c}: base-model run missing or incomplete")
    acc = {(c, m): np.array([bool(R[c][m][i]["correct"]) for i in ids]) for c in have for m in MODELS}
    out = []
    P = out.append

    P("## 1. Accuracy per condition (n=1000, paired by question)\n")
    P("| degradation / whole-image restorer | base, no zoom [95% CI] | DeepEyes [95% CI] | DeepEyes − base "
      "| DeepEyes vs base (McNemar) | base errors |\n|---|---|---|---|---|---|")
    for c in CONDS:
        if c not in have:
            continue
        b, d = acc[(c, "base")], acc[(c, "DeepEyes")]
        nerr = sum(r.get("status") != "success" for r in R[c]["base"].values())
        P(f"| {c} | {ci(b)} | {ci(d)} | {100 * (d.mean() - b.mean()):+.1f} | {mc(b, d)} | {nerr} |")

    P("\n## 2. Gain from whole-image restoration, per model\n")
    P("| degradation | restorer | base gain (McNemar) | DeepEyes gain (McNemar) | gain difference "
      "(base − DeepEyes) [95% CI] |\n|---|---|---|---|---|")
    rng = np.random.default_rng(0)
    for c0, c1 in GAINS:
        if c0 not in have or c1 not in have:
            continue
        gb = acc[(c1, "base")].astype(int) - acc[(c0, "base")]
        gd = acc[(c1, "DeepEyes")].astype(int) - acc[(c0, "DeepEyes")]
        diff = gb - gd
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        P(f"| {c0.split(' / ')[0]} | {c1.split(' / ')[1]} | {100 * gb.mean():+.1f} "
          f"({mc(acc[(c0, 'base')], acc[(c1, 'base')])}) | {100 * gd.mean():+.1f} "
          f"({mc(acc[(c0, 'DeepEyes')], acc[(c1, 'DeepEyes')])}) | "
          f"{100 * diff.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    P("\nGain difference > 0: restoration helps the base model more, i.e. zooming already recovers part of "
      "what restoration recovers (overlap). The CI is a paired bootstrap over questions (2000 resamples).")

    P("\n## 3. Zoom vs restore as alternatives (degraded images)\n")
    P("| degradation | base, no zoom, no restore | DeepEyes zoom only | base restore only | "
      "DeepEyes zoom + restore |\n|---|---|---|---|---|")
    for c0, c1 in GAINS[:3]:
        if c0 not in have or c1 not in have:
            continue
        P(f"| {c0.split(' / ')[0]} ({c1.split(' / ')[1]}) | {100 * acc[(c0, 'base')].mean():.1f} | "
          f"{100 * acc[(c0, 'DeepEyes')].mean():.1f} | {100 * acc[(c1, 'base')].mean():.1f} | "
          f"{100 * acc[(c1, 'DeepEyes')].mean():.1f} |")

    P("\n## 4. Cost (mean per question)\n")
    P("| condition | base prompt tokens | base completion tokens | DeepEyes prompt tokens | DeepEyes zoom calls |"
      "\n|---|---|---|---|---|")
    for c in CONDS:
        if c not in have:
            continue
        rb, rd = R[c]["base"], R[c]["DeepEyes"]
        m = lambda rr, k: np.mean([rr[i].get(k) or 0 for i in ids])  # noqa: E731
        P(f"| {c} | {m(rb, 'prompt_tokens'):.0f} | {m(rb, 'completion_tokens'):.1f} | {m(rd, 'prompt_tokens'):.0f} | "
          f"{np.mean([len(rd[i].get('tool_calls') or []) for i in ids]):.2f} |")

    text = "\n".join(out)
    print(text)
    if args.write:
        with open(os.path.join(ROOT, "results", "q1", "summary.md"), "w") as f:
            f.write("# Q1: base model (Qwen2.5-VL-7B-Instruct, no zoom) vs DeepEyes, MME-RealWorld OCR\n\n"
                    "Generated by `python explore/q1_analyze.py --write`.\n\n" + text + "\n")


if __name__ == "__main__":
    main()
