"""E7 analysis: every number of reports/e7.

  python explore/e7_analyze.py [results/e7]
1. Accuracy per condition x policy against `none` (results/e6h) on the same questions, McNemar p, pooled over the 7
   types, and the oracle against design A.
2. Tool-calling policies: how often DeepEyes calls the restore tool and how often it names the true type.
3. Tool-calling policies: accuracy split by the first restore call (true type, other type, no call), with the oracle
   on the same questions.
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import degrade, restorers, scoring  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["overexposure_ev", "defocus_blur", "haze_veil", "rain", "snow", "underwater", "lowlight"]
CONDS = ["clean"] + [f"{t}2" for t in TYPES]
POLICIES = ["oracle", "probe_global", "prompt_typed7", "prompt_typed7_global", "placebo7"]
TYPED = ["prompt_typed7", "prompt_typed7_global", "placebo7"]
ARG_FAMILY = restorers.restorers_e7.TYPED7_ARG_FAMILY


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


def family(cond):
    return None if cond == "clean" else degrade.FAMILY[cond[:-1]]


def restore_args(rec):
    return [t.get("typed_arg") for t in rec["tool_calls"] if t["name"] == "image_restore_tool"]


def change(a, b, pooled_p=False):
    """'acc (+change)*' of b against a, * = McNemar p < 0.05."""
    pv = scoring.mcnemar(a, b)[2]
    cell = f"{np.mean(b) * 100:6.1f} ({(np.mean(b) - np.mean(a)) * 100:+5.1f}){'*' if pv < 0.05 else ' '}"
    return cell + (f" p={pv:.2g}" if pooled_p else "     ")


def accuracy_table(bench, sev, conds, res):
    print(f"\n== {bench}, severity {sev}: accuracy (change vs none, * p<0.05)")
    print(f"{'cond':18s} {'n':>4s} {'none':>6s} " + " ".join(f"{p:>21s}" for p in POLICIES))
    pooled = defaultdict(lambda: ([], []))
    for cond in conds:
        base = load(os.path.join(ROOT, "results", "e6h", f"{bench}__{cond}__none__deepeyes.jsonl"))
        have = [res[cond][p] for p in POLICIES if p in res[cond]]
        ids = sorted(set(base).intersection(*have)) if have else []
        if not ids:
            continue
        a = [base[i]["correct"] for i in ids]
        cells = []
        for p in POLICIES:
            if p not in res[cond]:
                cells.append(f"{'-':>21s}")
                continue
            b = [res[cond][p][i]["correct"] for i in ids]
            cells.append(change(a, b))
            if cond != "clean":
                pooled[p][0].extend(a)
                pooled[p][1].extend(b)
        print(f"{cond:18s} {len(ids):4d} {np.mean(a) * 100:6.1f} " + " ".join(cells))
    print(f"{'7 types pooled':18s} {'':4s} {'':6s} "
          + " ".join(change(*pooled[p], pooled_p=True) if pooled[p][0] else f"{'-':>21s}" for p in POLICIES))
    o, d = pooled["oracle"][1], pooled["probe_global"][1]
    if o and len(o) == len(d):
        print(f"oracle vs design A (pooled, same questions): McNemar p={scoring.mcnemar(o, d)[2]:.2g}")


def tool_calls(bench, res):
    print(f"\n-- {bench}: restore rate (% of images), right type (% of calls), types named")
    for p in TYPED:
        for cond in CONDS:
            recs = list(res[cond].get(p, {}).values())
            if not recs:
                continue
            args = [x for r in recs for x in restore_args(r)]
            called = np.mean([bool(restore_args(r)) for r in recs])
            right = np.mean([ARG_FAMILY.get(x) == family(cond) for x in args]) if args else float("nan")
            print(f"{p:22s} {cond:18s} n={len(recs):4d} restore={called * 100:5.1f}% right={right * 100:5.1f}% "
                  f"{dict(Counter(args).most_common(4))}")


def by_first_call(bench, res):
    print(f"\n-- {bench}: accuracy by the first restore call, 7 types pooled (change vs none, * p<0.05)")
    for p in TYPED:
        groups = defaultdict(lambda: ([], [], []))  # group -> none, policy, oracle
        for cond in CONDS[1:]:
            base = load(os.path.join(ROOT, "results", "e6h", f"{bench}__{cond}__none__deepeyes.jsonl"))
            for i, r in res[cond].get(p, {}).items():
                args = restore_args(r)
                g = "no call" if not args else "right type" if ARG_FAMILY.get(args[0]) == family(cond) else "wrong type"
                for lst, v in zip(groups[g], (base[i]["correct"], r["correct"], res[cond]["oracle"][i]["correct"])):
                    lst.append(v)
        for g in ("right type", "wrong type", "no call"):
            a, b, o = groups[g]
            if a:
                print(f"{p:22s} {g:11s} n={len(a):5d} none={np.mean(a) * 100:5.1f}  policy {change(a, b)}  "
                      f"oracle {change(a, o)}")


def main(d):
    for bench in ("vstar", "mmerw_ocr"):
        res = defaultdict(dict)  # cond -> policy -> {id: rec}
        for f in glob.glob(os.path.join(d, f"{bench}__*__deepeyes.jsonl")):
            cond, pol = os.path.basename(f).split("__")[1:3]
            res[cond]["oracle" if pol.startswith("global-") else pol] = load(f)
        if not res:
            continue
        for sev, conds in ((2, CONDS), (3, [f"{t}3" for t in TYPES])):
            if any(res[c] for c in conds):
                accuracy_table(bench, sev, conds, res)
        tool_calls(bench, res)
        by_first_call(bench, res)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "e7"))
