"""E8: symlink the images that design A flags into data/e8_flagged/<subtask>/<type>/, for a visual check.

File names start with the flagged type's p(yes), so a sorted listing shows the most confident flags first.
Folder "none" holds a random sample of unflagged images as a reference.
  python explore/e8_gallery.py [--n_none 60]
"""
import argparse
import json
import os
import random
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "explore"))
from e7_decide import thresholds  # noqa: E402
from e8_count import D, flagged  # noqa: E402

OUT = os.path.join(ROOT, "data", "e8_flagged")


def main(args):
    scan = [json.loads(l) for l in open(os.path.join(ROOT, "results", "e8", "mmerw_scan__deepeyes.jsonl"))]
    calib = [r for r in map(json.loads, open(os.path.join(ROOT, "results", "e6", "mmerw_ocr__probe__deepeyes.jsonl")))
             if r["cond"] == "clean"]
    thr, _ = thresholds(calib)
    shutil.rmtree(OUT, ignore_errors=True)
    unflagged = []
    for r in scan:
        t = flagged(r, thr)
        if t is None:
            unflagged.append(r)
            continue
        link(r, t, r["yn"][t]["p_yes"])
    for r in random.Random(0).sample(unflagged, min(args.n_none, len(unflagged))):
        link(r, "none", max(v["p_yes"] for k, v in r["yn"].items() if k in thr))
    for s in sorted(os.listdir(OUT)):
        print(s, {t: len(os.listdir(os.path.join(OUT, s, t))) for t in sorted(os.listdir(os.path.join(OUT, s)))})
    print("->", OUT)


def link(rec, t, p):
    d = os.path.join(OUT, rec["subtask"].replace(" ", "_"), t)
    os.makedirs(d, exist_ok=True)
    os.symlink(os.path.join(D, rec["image"]), os.path.join(d, f"{p:.3f}_{os.path.basename(rec['image'])}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_none", type=int, default=60)
    main(ap.parse_args())
