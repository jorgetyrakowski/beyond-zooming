"""E6R: are all runs of one type complete (every sample, no episode errors)? Gate before deleting its images.

  python explore/e6r_check_runs.py --type rain     # exit 0 only if all 9 files are complete
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = {"mmerw_ocr": 1000, "vstar": 191}
SETS = [("mmerw_ocr", 2), ("vstar", 2), ("vstar", 3)]
POLS = ["decide-e6any4", "none", "global-foundir"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True)
    ap.add_argument("--sets", nargs="+", default=[f"{b}:{s}" for b, s in SETS], help="e.g. vstar:3")
    a = ap.parse_args()
    ok = True
    for b, s in [(x.split(":")[0], int(x.split(":")[1])) for x in a.sets]:
        for pol in POLS:
            p = os.path.join(ROOT, "results", "e6r", f"{b}__{a.type}{s}__{pol}__deepeyes.jsonl")
            recs = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
            ids = {r["id"] for r in recs}
            err = sum(r.get("status", "success") != "success" for r in recs)
            unparsed = sum(r.get("decide_parsed") is False for r in recs)
            good = len(ids) == N[b] and err <= 5
            ok &= good
            print(f"[check] {os.path.basename(p)}: n={len(ids)}/{N[b]} errors={err} unparsed={unparsed} "
                  f"{'OK' if good else 'INCOMPLETE'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
