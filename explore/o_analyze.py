"""Analysis of the OCR phase (O1-O4) on MME-RealWorld OCR: every condition against no restoration (E1, same
degradation) with exact McNemar, % of answers changed and per-subtask accuracy; optional second reference.

    python explore/o_analyze.py                       # all OCR conditions of E1/E2/E2b/O1-O4/R/D
    python explore/o_analyze.py --vs global-bicubic   # also compare against this E2/O2 policy, same degradation
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

TAGS = ["e2", "e2b", "o1", "o2", "o3", "o4", "r1", "r2", "r3", "d1", "d2"]


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def find(deg, pol):
    for tag in ["e1"] + TAGS:
        p = os.path.join(ROOT, "results", tag, f"mmerw_ocr__{deg}__{pol}__deepeyes.jsonl")
        if os.path.exists(p):
            return p
    return None


def compare(a, b):
    ids = sorted(set(a) & set(b))
    x, y = [a[i]["correct"] for i in ids], [b[i]["correct"] for i in ids]
    n01, n10, p = scoring.mcnemar(x, y)
    return len(ids), 100 * sum(x) / len(ids), 100 * sum(y) / len(ids), n01, n10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vs", default=None, help="second reference policy (same degradation), e.g. global-bicubic")
    a = ap.parse_args()
    files = sorted(f for t in TAGS for f in glob.glob(os.path.join(ROOT, "results", t, "mmerw_ocr__*.jsonl")))
    print(f"{'condition':62s} {'n':>5s} {'none':>5s} {'acc':>5s} {'diff':>6s} {'+/-':>9s} {'p':>8s} {'chg%':>5s}"
          + (f"  vs {a.vs}" if a.vs else ""))
    for f in files:
        _, deg, pol, _ = os.path.basename(f).split("__")
        ref = find(deg, "none")
        if ref is None:
            continue
        r, base = load(f), load(ref)
        n, acc0, acc1, n01, n10, p = compare(base, r)
        line = (f"{f.split(os.sep)[-2] + '/' + deg + '__' + pol:62s} {n:5d} {acc0:5.1f} {acc1:5.1f} {acc1 - acc0:+6.1f} "
                f"{f'+{n01}/-{n10}':>9s} {p:8.2g} {100 * (n01 + n10) / n:5.1f}")
        if a.vs and (pv := find(deg, a.vs)) and pv != f:
            _, accv, _, m01, m10, pp = compare(load(pv), r)
            line += f"  {accv:5.1f} -> {acc1:5.1f} (+{m01}/-{m10}, p={pp:.2g})"
        print(line)
    # per subtask for the O-phase files
    print("\nper subtask (accuracy %):")
    for f in files:
        if f.split(os.sep)[-2] not in ("o1", "o2", "o3", "o4", "r1", "r2", "r3", "d1", "d2"):
            continue
        cat = defaultdict(list)
        for r in load(f).values():
            cat[r.get("category", "?")].append(r["correct"])
        name = f.split(os.sep)[-2] + "/" + os.path.basename(f).replace("mmerw_ocr__", "").replace("__deepeyes.jsonl", "")
        print(f"  {name:58s} " + "  ".join(f"{c[:12]}={100 * sum(v) / len(v):.1f}" for c, v in sorted(cat.items())))


if __name__ == "__main__":
    main()
