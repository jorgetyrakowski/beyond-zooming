"""E7 design A: turn the E6 yes/no probe scores into one restoration decision per image.

  python explore/e7_decide.py [--probes results/e6/vstar__probe__deepeyes.jsonl ...] [--out results/e7]
Thresholds: the same percentile q of clean p(yes) for every type, with q the lowest value at which at most 5% of
the clean images of the benchmark pass any threshold (per-type 5% thresholds would restore ~28% of clean V*).
Decision = among the types above their threshold, the one with the highest p(yes); null when none passes.
Writes <out>/decisions_<bench>.json: {"<id>|<cond>": family or null}, with cond = clean or e.g. rain2.
--calib: probe files whose clean images set the thresholds (default: the --probes themselves).
--merge: decisions already used in runs; their keys are kept unchanged.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["lowlight", "overexposure", "blur", "haze", "rain", "snow", "underwater"]


def thresholds(clean, fpr=0.05):
    for q in np.arange(95.0, 100.01, 0.1):
        thr = {t: float(np.percentile([r["yn"][t]["p_yes"] for r in clean], q)) for t in TYPES}
        if np.mean([any(r["yn"][t]["p_yes"] > thr[t] for t in TYPES) for r in clean]) <= fpr:
            return thr, q
    return thr, q


def decide(recs, calib):
    thr, q = thresholds([r for r in calib if r["cond"] == "clean"])
    out = {}
    for r in recs:
        above = {t: r["yn"][t]["p_yes"] for t in TYPES if r["yn"][t]["p_yes"] > thr[t]}
        out[f"{r['id']}|{r['cond']}"] = max(above, key=above.get) if above else None
    return out, thr, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", default=[os.path.join(ROOT, "results", "e6", f"{b}__probe__deepeyes.jsonl")
                                                    for b in ("vstar", "mmerw_ocr")])
    ap.add_argument("--calib", nargs="*", default=None)
    ap.add_argument("--merge", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e7"))
    a = ap.parse_args()
    by_bench, calib = defaultdict(list), defaultdict(list)
    for p in a.probes:
        for r in map(json.loads, open(p)):
            by_bench[r["bench"]].append(r)
    for p in a.calib or a.probes:
        for r in map(json.loads, open(p)):
            calib[r["bench"]].append(r)
    for bench, recs in by_bench.items():
        out, thr, q = decide(recs, calib[bench])
        if a.merge:
            out.update(json.load(open(a.merge)))
        path = os.path.join(a.out, f"decisions_{bench}.json")
        json.dump(out, open(path, "w"), indent=0)
        print(bench, f"q={q:.1f}", {t: round(v, 3) for t, v in thr.items()}, f"{len(out)} decisions -> {path}")


if __name__ == "__main__":
    main()
