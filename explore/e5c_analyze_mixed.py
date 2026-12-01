"""E5c analysis: accuracy per true degradation family x policy on the mixed set, plus how well each
policy identified the degradation (rule_global: image rules; rule: crop rules; prompt_typed: the
model's `degradation` argument) and how often it chose to restore.
Usage: python explore/e5c_analyze_mixed.py [results/e5c]"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import degrade, restorers, scoring  # noqa: E402

FAMS = ["clean", "lowres", "blur", "noise", "lowlight", "jpeg"]


def main(d):
    files = sorted(glob.glob(os.path.join(d, "vstar__mixed*__*.jsonl")))
    base = None
    draws = sys.argv[2].split(",") if len(sys.argv) > 2 else None  # e.g. mixed,mixedB,mixedC
    print(f"{'policy':38s} {'n':>4s} {'acc':>6s} {'CI':>13s} " + " ".join(f"{f[:7]:>7s}" for f in FAMS)
          + f" {'McN p vs none':>14s}")
    data_by = {}
    if not draws:  # default: only the first draw, so every policy is compared on the same samples
        draws = ["mixed"]
    for f in files:
        draw, pol = os.path.basename(f).split("__")[1:3]
        if draws and draw not in draws:
            continue
        recs = {(draw, json.loads(l)["id"]): json.loads(l) for l in open(f)}
        data_by.setdefault(pol, {}).update(recs)
    if draws:  # keep only policies that have every requested draw complete
        data_by = {p: r for p, r in data_by.items() if {k[0] for k in r} == set(draws)}
    base = data_by.get("none")
    for pol, recs in data_by.items():
        rs = list(recs.values())
        if not rs:
            continue
        acc, lo, hi = scoring.bootstrap_ci([r["correct"] for r in rs])
        per = []
        for fam in FAMS:
            c = [r["correct"] for r in rs if degrade.FAMILY[r["deg"]] == fam]
            per.append(f"{100 * np.mean(c):7.1f}" if c else f"{'-':>7s}")
        p = ""
        if base and pol != "none":
            ids = sorted(set(base) & set(recs))
            n01, n10, pv = scoring.mcnemar([base[i]["correct"] for i in ids], [recs[i]["correct"] for i in ids])
            p = f"+{n01}/-{n10} p={pv:.3f}"
        print(f"{pol:38s} {len(rs):4d} {100 * acc:6.1f} [{100 * lo:5.1f},{100 * hi:5.1f}] " + " ".join(per)
              + f" {p:>14s}")
    print("\nper-family n:", {fam: sum(degrade.FAMILY[r["deg"]] == fam for r in base.values()) for fam in FAMS}
          if base else "")

    # identification quality
    for pol, recs in data_by.items():
        rows = []  # (true family, predicted family or None if no restore decision)
        called = []
        for r in recs.values():
            t = degrade.FAMILY[r["deg"]]
            if pol.startswith("rule_global"):
                rows.append((t, r.get("rule_family")))
            elif pol.startswith("rule"):
                fams = [c.get("rule_family") for c in r["tool_calls"] if c.get("rule_family")]
                if fams:
                    rows.append((t, fams[0]))
            elif pol.startswith("prompt_typed"):
                calls = [c for c in r["tool_calls"] if c["name"] == "image_restore_tool"]
                called.append((t, bool(calls)))
                if calls:
                    rows.append((t, restorers.TYPED_ARG_FAMILY.get(calls[0].get("typed_arg"), "invalid")))
            elif pol.startswith(("prompt_generic", "placebo")):
                called.append((t, any(c["name"] == "image_restore_tool" for c in r["tool_calls"])))
        if called:
            print(f"\n[{pol}] restore-call rate by true family: " + ", ".join(
                f"{fam} {100 * np.mean([c for t, c in called if t == fam]):.0f}%" for fam in FAMS
                if any(t == fam for t, _ in called)))
        if rows:
            ok = [t == p for t, p in rows if t != "clean"]
            fp = [p != "clean" for t, p in rows if t == "clean"]
            print(f"[{pol}] type identified on degraded: {100 * np.mean(ok) if ok else float('nan'):.1f}% "
                  f"(n={len(ok)}), restores clean: {100 * np.mean(fp) if fp else float('nan'):.1f}% (n={len(fp)})")
            for fam in FAMS:
                ps = [p for t, p in rows if t == fam]
                if ps:
                    vals, cnt = np.unique([str(p) for p in ps], return_counts=True)
                    print(f"    {fam:9s} -> " + ", ".join(f"{v}:{c}" for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1])))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/e5c")
