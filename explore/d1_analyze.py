"""D1: mild defocus (gauss_blur severity 1) on MME-RealWorld OCR. Is it recoverable, and what does the
model's own yn decision (stage 1, B1 wording) give on clean + defocus-1 (2000 (id, version) pairs)?
Policy accuracies are COMPOSED from the full runs (B1 showed composed == live).

    python explore/d1_analyze.py [--write]     # tables (-> results/d1/summary.md with --write)
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

BL = "gauss_blur1"
RUNS = {  # (version, tool) -> result file (relative to results/)
    ("clean", "none"): "e1/mmerw_ocr__clean__none",
    ("clean", "deblur_motion"): "b1/mmerw_ocr__clean__global-deblur_motion",
    (BL, "none"): f"d1/mmerw_ocr__{BL}__none",
    (BL, "deblur_defocus"): f"d1/mmerw_ocr__{BL}__global-deblur_defocus",
    (BL, "deblur_motion"): f"d1/mmerw_ocr__{BL}__global-deblur_motion",
    (BL, "deblur_dpir"): f"d1/mmerw_ocr__{BL}__global-deblur_dpir",
}
DECISIONS = {"clean": "b1/mmerw_ocr__clean__self_global-yn-deblur_motion", BL: f"d1/mmerw_ocr__{BL}__decide-yn"}
# reference: same restorers at severity 2 (O2) and motion blur 1 (B3s1)
REF = {
    "gauss_blur2": {"none": "e1/mmerw_ocr__gauss_blur2__none",
                    "deblur_defocus": "o2/mmerw_ocr__gauss_blur2__global-deblur_defocus",
                    "deblur_dpir": "o2/mmerw_ocr__gauss_blur2__global-deblur_dpir"},
    "motion_blur1": {"none": "b3s1/mmerw_ocr__motion_blur1__none",
                     "deblur_motion": "b3s1/mmerw_ocr__motion_blur1__global-deblur_motion"},
}


def load(rel):
    p = os.path.join(ROOT, "results", rel + "__deepeyes.jsonl")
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
    R = {k: load(v) for k, v in RUNS.items()}
    D = {k: load(v) for k, v in DECISIONS.items()}
    ids = sorted(R[(BL, "none")])
    for k, v in list(R.items()) + list(D.items()):
        assert v is not None and set(v) >= set(ids), k
    acc = lambda ver, tool: np.array([bool(R[(ver, tool)][i]["correct"]) for i in ids])  # noqa: E731
    out = []
    P = out.append

    # 1) recoverability
    P("## 1. Is mild defocus recoverable? (defocus-1 half, n=1000, whole-image restore)\n")
    P("| restorer | acc [95% CI] | vs none (McNemar) |\n|---|---|---|")
    base = acc(BL, "none")
    P(f"| none | {ci(base)} | |")
    for t in ("deblur_defocus", "deblur_motion", "deblur_dpir"):
        P(f"| {t} | {ci(acc(BL, t))} | {mc(base, acc(BL, t))} |")
    P(f"\ndeblur_motion vs deblur_defocus: {mc(acc(BL, 'deblur_defocus'), acc(BL, 'deblur_motion'))}. "
      f"clean none = {100 * acc('clean', 'none').mean():.1f}.\n")
    P("Reference (same restorers, other severities):\n")
    P("| version | none | restored | McNemar |\n|---|---|---|---|")
    for ver, cells in REF.items():
        rr = {t: load(v) for t, v in cells.items()}
        if any(v is None for v in rr.values()):
            continue
        rid = sorted(rr["none"])
        nb = np.array([bool(rr["none"][i]["correct"]) for i in rid])
        for t in [t for t in cells if t != "none"]:
            rb = np.array([bool(rr[t][i]["correct"]) for i in rid])
            P(f"| {ver} | {100 * nb.mean():.1f} | {t} {100 * rb.mean():.1f} | {mc(nb, rb)} |")

    # 2) who the model flags
    dec = {v: np.array([bool(D[v][i]["restore"]) for i in ids]) for v in D}
    P("\n## 2. Stage-1 yn decision\n")
    P(f"restore rate: clean {100 * dec['clean'].mean():.1f}%, defocus-1 {100 * dec[BL].mean():.1f}%.\n")
    P("| defocus-1 split | n | clean none | none | deblur_defocus | deblur_motion | deblur_dpir |\n"
      "|---|---|---|---|---|---|---|")
    for name, m in (("yn: restore", dec[BL]), ("yn: keep", ~dec[BL])):
        cells = [f"{100 * acc(v, t)[m].mean():.1f}" for v, t in
                 (("clean", "none"), (BL, "none"), (BL, "deblur_defocus"), (BL, "deblur_motion"), (BL, "deblur_dpir"))]
        P(f"| {name} | {int(m.sum())} | " + " | ".join(cells) + " |")
    P(f"\ndeblur_motion vs none on the yn-keep images (cost of misses): "
      f"{mc(base[~dec[BL]], acc(BL, 'deblur_motion')[~dec[BL]])}; on yn-restore: "
      f"{mc(base[dec[BL]], acc(BL, 'deblur_motion')[dec[BL]])}.")

    # 3) policies on clean + defocus-1 (restorer = deblur_motion, the pipeline tool; clean deblur_defocus not run)
    T = "deblur_motion"
    pick = {
        "never": {v: np.zeros(len(ids), bool) for v in ("clean", BL)},
        "always deblur": {v: np.ones(len(ids), bool) for v in ("clean", BL)},
        "model only (yn)": dec,
        "oracle": {"clean": np.zeros(len(ids), bool), BL: np.ones(len(ids), bool)},
    }
    pol = {}
    for name, d in pick.items():
        pol[name] = {v: np.where(d[v], acc(v, T), acc(v, "none")) for v in ("clean", BL)}
        pol[name]["pooled"] = np.concatenate([pol[name]["clean"], pol[name][BL]])
    P(f"\n## 3. Policies on clean + defocus-1 (2000 pairs, restorer {T}, composed)\n")
    P("| policy | restored | clean | defocus-1 | pooled [95% CI] | vs always deblur | vs oracle |\n"
      "|---|---|---|---|---|---|---|")
    for name in pick:
        r = pol[name]
        frac = np.concatenate([pick[name]["clean"], pick[name][BL]]).mean()
        P(f"| {name} | {100 * frac:.1f}% | {100 * r['clean'].mean():.1f} | {100 * r[BL].mean():.1f} | "
          f"{ci(r['pooled'])} | {mc(pol['always deblur']['pooled'], r['pooled']) if name != 'always deblur' else ''} | "
          f"{mc(pol['oracle']['pooled'], r['pooled']) if name != 'oracle' else ''} |")

    text = "\n".join(out)
    print(text)
    if args.write:
        with open(os.path.join(ROOT, "results", "d1", "summary.md"), "w") as f:
            f.write("# D1: mild defocus (gauss_blur 1), MME-RealWorld OCR\n\n"
                    "Generated by `python explore/d1_analyze.py --write`.\n\n" + text + "\n")


if __name__ == "__main__":
    main()
