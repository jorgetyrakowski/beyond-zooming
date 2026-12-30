"""E6R: are our images the teammate's E6 images? Compare our stage-1 p(yes) with the teammate's E6 probe
(results/e6/<bench>__probe__deepeyes.jsonl on their branch; same four yes/no questions, same model and server
settings). Identical images give near-identical p(yes) (defocus, downloaded zip: median |dp| <= 0.002 and
>= 98% same decision per question); a different image would not.

  python explore/e6r_check_probe.py --type rain --sets vstar:3     # exit 0 only if every set agrees
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS = ["lowlight", "blur", "haze", "rain"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True)
    ap.add_argument("--sets", nargs="+", required=True, help="bench:severity, e.g. vstar:3")
    ap.add_argument("--ref", default="origin/e6-degradation-detection")
    ap.add_argument("--max_median", type=float, default=0.01)
    ap.add_argument("--min_agree", type=float, default=0.95)
    a = ap.parse_args()
    ok = True
    for bs in a.sets:
        bench, sev = bs.split(":")[0], int(bs.split(":")[1])
        txt = subprocess.run(["git", "-C", ROOT, "show", f"{a.ref}:results/e6/{bench}__probe__deepeyes.jsonl"],
                             check=True, capture_output=True, text=True).stdout
        theirs = {r["id"]: r for r in map(json.loads, txt.splitlines())
                  if r.get("deg") == a.type and r.get("sev") == sev and "yn" in r}
        p = os.path.join(ROOT, "results", "e6r", f"{bench}__{a.type}{sev}__decide-e6any4__deepeyes.jsonl")
        if not os.path.exists(p):  # a run restricted with run.py --ids_file
            p = (glob.glob(p.replace("__deepeyes.jsonl", "+ids-*__deepeyes.jsonl")) or [p])[0]
        ours = {r["id"]: r for r in map(json.loads, open(p))}
        ids = [i for i in ours if i in theirs]
        for q in QUESTIONS:
            x = np.array([ours[i]["decide_p_yes"][q] or 0.0 for i in ids])
            y = np.array([theirs[i]["yn"][q]["p_yes"] for i in ids])
            med = float(np.median(np.abs(x - y))) if len(ids) else float("nan")
            agree = float(np.mean((x > 0.5) == (y > 0.5))) if len(ids) else float("nan")
            good = len(ids) > 0 and med <= a.max_median and agree >= a.min_agree
            ok &= good
            print(f"[probe] {bench} {a.type}{sev} {q}: n={len(ids)} median|dp|={med:.4f} same decision={agree:.3f} "
                  f"{'OK' if good else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
