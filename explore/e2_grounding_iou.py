"""Grounding quality of DeepEyes' zoom on V*: IoU / containment of each zoom box (mapped back to
original-image pixels) vs the GT target bbox. Usage: python explore/e2_grounding_iou.py results/e1 results/e2 ..."""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data  # noqa: E402

S = {s.id: s for s in data.load("vstar")}
SIZE = {}


def orig_size(s):
    if s.id not in SIZE:
        SIZE[s.id] = Image.open(s.image_path).size
    return SIZE[s.id]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0, inter / max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


def main(dirs):
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "vstar__*.jsonl")) if "probe" not in f)
    print(f"{'condition':55s} {'n':>4s} {'acc':>6s} {'IoU':>6s} {'cover':>6s} {'hit@0.5cov':>10s} {'acc|hit':>8s} {'acc|miss':>8s}")
    for f in files:
        recs = [json.loads(l) for l in open(f)]
        rows = []
        for r in recs:
            s = S.get(r["id"])
            zs = [c for c in r["tool_calls"] if c.get("box")]
            if not s or not zs or not s.meta.get("bbox"):
                continue
            W0, H0 = orig_size(s)
            W, H = r["input_size"]
            fx, fy = W0 / W, H0 / H
            gts = [[x, y, x + w, y + h] for x, y, w, h in s.meta["bbox"]]
            b = zs[0]["box"]
            b = [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]
            best = max((iou(b, g) for g in gts), key=lambda t: t[1])
            rows.append((best[0], best[1], r["correct"]))
        if not rows:
            continue
        a = np.array(rows, dtype=float)
        hit = a[:, 1] >= 0.5
        name = os.path.basename(f).replace("__deepeyes.jsonl", "")
        print(f"{name:55s} {len(a):4d} {100 * np.mean([r['correct'] for r in recs]):6.1f} {a[:, 0].mean():6.3f} "
              f"{a[:, 1].mean():6.3f} {100 * hit.mean():10.1f} {100 * a[hit, 2].mean() if hit.any() else float('nan'):8.1f} "
              f"{100 * a[~hit, 2].mean() if (~hit).any() else float('nan'):8.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
