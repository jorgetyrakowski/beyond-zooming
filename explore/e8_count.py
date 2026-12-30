"""E8: how many MME-RealWorld images and questions the E6 yes/no probes flag as degraded, per subtask and type.

Two rules: p(yes) > 0.5, and the E7 design A cutoffs (calibrated on the OCR clean probes, at most 5% false alarms).
  python explore/e8_count.py [--write]
--write: design A's decisions for every question on a flagged image outside SKIP_WRITE (results/e8/decisions_mmerw_all.json, keyed
"<id>|clean" as in E7) and their ids (results/e8/ids.txt), for run.py --bench mmerw_all --policy probe_global.
"""
import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "explore"))
sys.path.insert(0, ROOT)
from e7_decide import TYPES, thresholds  # noqa: E402
from src import data  # noqa: E402

D = os.path.join(ROOT, "data", "mmerw")
# OCR images are the cutoffs' calibration source, and a visual check found its flags to be content (comics, posters).
SKIP_WRITE = {"OCR with Complex Context"}


def flagged(rec, thr):
    """Type with the highest p(yes) above its cutoff, else None."""
    above = {t: rec["yn"][t]["p_yes"] for t in TYPES if rec["yn"][t]["p_yes"] > thr[t]}
    return max(above, key=above.get) if above else None


def main(args):
    scan = [json.loads(l) for l in open(os.path.join(ROOT, "results", "e8", "mmerw_scan__deepeyes.jsonl"))]
    calib = [r for r in map(json.loads, open(os.path.join(ROOT, "results", "e6", "mmerw_ocr__probe__deepeyes.jsonl")))
             if r["cond"] == "clean"]  # the same calibration set as E7 design A on OCR
    thr_e7, q = thresholds(calib)
    rules = {"p(yes) > 0.5": {t: 0.5 for t in TYPES}, f"E7 cutoffs (q={q:.1f})": thr_e7}
    print("E7 cutoffs:", {t: round(v, 3) for t, v in thr_e7.items()})
    n_q = Counter(it["Image"] for it in json.load(open(os.path.join(D, "MME_RealWorld.json"))))
    subtasks = sorted({r["subtask"] for r in scan})
    for name, thr in rules.items():
        print(f"\n== {name}: flagged images (questions on them)")
        print(f"{'type':14s}" + "".join(f"{s[:24]:>28s}" for s in subtasks))
        dec = {r["image"]: flagged(r, thr) for r in scan}
        for t in TYPES + [None]:
            cells = []
            for s in subtasks:
                imgs = [r["image"] for r in scan if r["subtask"] == s and dec[r["image"]] == t]
                cells.append(f"{len(imgs):>14d} ({sum(n_q[i] for i in imgs):5d} q)")
            print(f"{t or 'none':14s}" + "".join(f"{c:>28s}" for c in cells))
        print(f"{'images':14s}" + "".join(f"{sum(r['subtask'] == s for r in scan):>28d}" for s in subtasks))
    if args.write:
        dec = {r["image"]: flagged(r, thr_e7) for r in scan if r["subtask"] not in SKIP_WRITE}
        samples = [x for x in data.load("mmerw_all") if dec.get(os.path.relpath(x.image_path, D))]
        out = os.path.join(ROOT, "results", "e8")
        json.dump({f"{x.id}|clean": dec[os.path.relpath(x.image_path, D)] for x in samples},
                  open(os.path.join(out, "decisions_mmerw_all.json"), "w"), indent=0)
        open(os.path.join(out, "ids.txt"), "w").write("".join(x.id + "\n" for x in samples))
        print(f"\nwrote decisions for {len(samples)} questions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    main(ap.parse_args())
