"""Report main table: DeepEyes alone, with one restorer per type (E7 design A), and with FoundIR for every type (E6R).

  python explore/report_main.py [--full]
Both pipelines probe the image first and restore the whole image only when the probe fires:
  typed (E7 design A): 7 yes/no probes, per-type cutoffs, one restorer per type;
  all-in-one (E6R): 4 yes/no probes, restore if any p(yes) > 0.5, FoundIR for every type.
When the probe does not fire, the model input is the same as DeepEyes alone, so such a question keeps the DeepEyes
answer (results/e6h). This removes the run-to-run noise of vLLM from the comparison.
The report uses the 300-question subset for haze on OCR. --full: all 1,000 questions, run later.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

E6R = os.path.join(ROOT, "results", "e6r")
SHARED = ["defocus_blur", "haze_veil", "lowlight", "rain"]
TYPED_ONLY = ["overexposure_ev", "snow", "underwater"]
NAME = {"defocus_blur": "Blur", "haze_veil": "Haze", "lowlight": "Low light", "rain": "Rain",
        "overexposure_ev": "Overexposure", "snow": "Snow", "underwater": "Underwater", "clean": "Clean"}
BENCH = {"vstar": "V*", "mmerw_ocr": "MME-RW OCR"}
METHODS = ["DeepEyes", "+ typed restorers", "+ all-in-one (FoundIR)"]


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


def typed(bench, cond, base):
    """{id: correct} for E7 design A: its run where it restored, else the DeepEyes answer."""
    dec = json.load(open(os.path.join(ROOT, "results", "e7", f"decisions_{bench}.json")))
    run = load(os.path.join(ROOT, "results", "e7", f"{bench}__{cond}__probe_global__deepeyes.jsonl"))
    return {i: run[i]["correct"] if dec.get(f"{i}|{cond}") else base[i]["correct"] for i in base if i in run}, \
        {i for i in base if dec.get(f"{i}|{cond}")}


def allinone(bench, cond, base):
    """{id: correct} for E6R: the FoundIR run where the any-of-4 probe fired, else the DeepEyes answer.
    OCR runs come in two id groups (ocr300, ocr700); a group is kept only if FoundIR ran on all its fired questions."""
    dec, run = {}, {}
    for s in ("", "+ids-ocr300", "+ids-ocr700"):
        p = os.path.join(E6R, f"{bench}__{cond}__decide-e6any4{s}__deepeyes.jsonl")
        dec.update(load(p) if os.path.exists(p) else {})
        g = f"+ids-flagged_clean_{bench}" if cond == "clean" and not s else s
        p = os.path.join(E6R, f"{bench}__{cond}__global-foundir{g}__deepeyes.jsonl")
        run.update(load(p) if os.path.exists(p) else {})
    groups = [set(base)] if bench == "vstar" else \
        [set(open(os.path.join(ROOT, "results", "e7", f"mmerw_{g}_ids.txt")).read().split()) for g in ("ocr300", "ocr700")]
    fired = {i for i in base if i in dec and dec[i]["restore"]}
    keep = set().union(*(g for g in groups if fired & g <= set(run)))
    return {i: run[i]["correct"] if i in fired else base[i]["correct"] for i in base if i in dec and i in keep}, fired


def cell(a, b):
    """(accuracy, change vs DeepEyes, McNemar p) on the shared questions."""
    ids = sorted(set(a) & set(b))
    x, y = [a[i] for i in ids], [b[i] for i in ids]
    return np.mean(y) * 100, (np.mean(y) - np.mean(x)) * 100, scoring.mcnemar(x, y)[2], len(ids)


def main(full):
    ocr300 = set(open(os.path.join(ROOT, "results", "e7", "mmerw_ocr300_ids.txt")).read().split())
    rows, pooled = [], {}
    sets = [("vstar", 2), ("vstar", 3), ("mmerw_ocr", 2)]
    for bench, sev in sets:
        types = SHARED + (TYPED_ONLY if sev == 2 else [])
        for t in ["clean"] + types:
            cond = "clean" if t == "clean" else f"{t}{sev}"
            if t == "clean" and sev == 3:
                continue
            base_rec = load(os.path.join(ROOT, "results", "e6h", f"{bench}__{cond}__none__deepeyes.jsonl"))
            base = {i: r["correct"] for i, r in base_rec.items()}
            ty, ty_f = typed(bench, cond, base_rec)
            ai, ai_f = (None, None) if t in TYPED_ONLY else allinone(bench, cond, base_rec)
            ids = sorted(set(base) & set(ty) & (set(ai) if ai else set(base)))
            if (bench, t) == ("mmerw_ocr", "haze_veil") and not full:
                ids = [i for i in ids if i in ocr300]
            b = {i: base[i] for i in ids}
            r = {"set": f"{BENCH[bench]} sev {sev}" if t != "clean" else f"{BENCH[bench]}", "type": NAME[t],
                 "n": len(ids), "base": np.mean(list(b.values())) * 100,
                 "typed": cell(b, {i: ty[i] for i in ids}), "typed_fire": len(ty_f & set(ids)) / len(ids) * 100,
                 "ai": cell(b, {i: ai[i] for i in ids}) if ai else None,
                 "ai_fire": len(ai_f & set(ids)) / len(ids) * 100 if ai else None}
            rows.append(r)
            if t in SHARED:
                key = f"{BENCH[bench]} sev {sev}"
                p = pooled.setdefault(key, ([], [], []))
                p[0].extend(b[i] for i in ids)
                p[1].extend(ty[i] for i in ids)
                p[2].extend(ai[i] for i in ids)
    for key, (x, y, z) in pooled.items():
        rows.append({"set": key, "type": "all 4 types", "n": len(x), "base": np.mean(x) * 100,
                     "typed": cell(dict(enumerate(x)), dict(enumerate(y))),
                     "ai": cell(dict(enumerate(x)), dict(enumerate(z))), "typed_fire": None, "ai_fire": None})
    write(rows)


def fmt(c, fire=None):
    if c is None:
        return "-"
    acc, d, p, _ = c
    return f"{acc:.1f} ({d:+.1f}){'*' if p < 0.05 else ''}" + (f" [fires {fire:.0f}%]" if fire is not None else "")


def write(rows):
    L = ["# Accuracy (%) of DeepEyes-7B with and without restoration", "",
         "Change vs DeepEyes in parentheses, * = McNemar p < 0.05 on the same questions. [fires x%] = share of "
         "questions where the probe triggered a restore. '-' = the all-in-one pipeline was not run on this type.", "",
         "| set | type | n | " + " | ".join(METHODS) + " |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['set']} | {r['type']} | {r['n']} | {r['base']:.1f} | {fmt(r['typed'], r['typed_fire'])} | "
                 f"{fmt(r['ai'], r['ai_fire'])} |")
    print("\n".join(L))


if __name__ == "__main__":
    main("--full" in sys.argv)
