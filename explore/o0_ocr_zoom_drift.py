"""O0: does DeepEyes' zoom drift on MME-RealWorld OCR under degradation?

MME-RealWorld has no ground-truth boxes, so the pseudo ground truth is the first zoom box of the CLEAN run
(where the model looks when it can read the image; it answers 88.7% right there). For every other condition the
first zoom box is mapped back to clean-image pixels and compared with it.

    python explore/o0_ocr_zoom_drift.py            # all mmerw_ocr result files under results/
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

CLEAN = os.path.join(ROOT, "results", "e1", "mmerw_ocr__clean__none__deepeyes.jsonl")


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def first_box(r, ref_size):
    """First zoom box of record r in the pixel frame of an image of size ref_size."""
    zs = [c for c in r.get("tool_calls", []) if c.get("box")]
    if not zs:
        return None
    b = zs[0]["box"]
    fx, fy = ref_size[0] / r["input_size"][0], ref_size[1] / r["input_size"][1]
    return [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]


def overlap(a, b):
    """(IoU, fraction of box b covered by box a)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda z: max(1e-9, (z[2] - z[0]) * (z[3] - z[1]))  # noqa: E731
    return inter / (area(a) + area(b) - inter), inter / area(b)


def rows(recs, clean):
    out = []
    for sid, r in recs.items():
        c = clean.get(sid)
        if not c:
            continue
        bc = first_box(c, c["input_size"])
        br = first_box(r, c["input_size"])
        if bc is None or br is None:
            continue
        iou, cov = overlap(br, bc)
        out.append((sid, iou, cov, bool(r["correct"]), bool(c["correct"])))
    return out


def main():
    clean = load(CLEAN)
    files = sorted(f for f in glob.glob(os.path.join(ROOT, "results", "*", "mmerw_ocr__*.jsonl"))
                   if os.path.abspath(f) != os.path.abspath(CLEAN) and f.split(os.sep)[-2] != "smoke")
    print("pseudo-GT = first zoom box of the clean run; 'same place' = the box covers >= 50% of the clean box")
    print(f"{'condition':58s} {'n':>5s} {'acc':>5s} {'IoU':>5s} {'same':>6s} {'acc|same':>8s} {'acc|moved':>9s}")
    for f in files:
        recs = load(f)
        rs = rows(recs, clean)
        if not rs:
            continue
        a = np.array([(x[1], x[2], x[3]) for x in rs], dtype=float)
        same = a[:, 1] >= 0.5
        name = f.split(os.sep)[-2] + "/" + os.path.basename(f).replace("mmerw_ocr__", "").replace("__deepeyes.jsonl", "")
        acc = 100 * np.mean([r["correct"] for r in recs.values()])
        print(f"{name:58s} {len(a):5d} {acc:5.1f} {a[:, 0].mean():5.2f} {100 * same.mean():5.1f}% "
              f"{100 * a[same, 2].mean() if same.any() else float('nan'):8.1f} "
              f"{100 * a[~same, 2].mean() if (~same).any() else float('nan'):9.1f}")
    # where do the perfect-crop gains come from? (E2b/O1 vs E1, split by whether the degraded zoom stayed in place)
    pairs = [(f"lowres{sev}", "e2b") for sev in (2, 3)] + [("motion_blur2", "o1"), ("gauss_blur2", "o1")]
    for deg, tag in pairs:
        p_none = os.path.join(ROOT, "results", "e1", f"mmerw_ocr__{deg}__none__deepeyes.jsonl")
        p_cc = os.path.join(ROOT, "results", tag, f"mmerw_ocr__{deg}__clean_crop__deepeyes.jsonl")
        if not (os.path.exists(p_none) and os.path.exists(p_cc)):
            continue
        none, cc = load(p_none), load(p_cc)
        place = {x[0]: x[2] >= 0.5 for x in rows(cc, clean)}
        print(f"\n{deg}: perfect crop vs none, split by the perfect-crop run's first zoom")
        for label, want in (("same place as clean", True), ("moved", False)):
            ids = [i for i in place if place[i] == want and i in none]
            n01, n10, p = scoring.mcnemar([none[i]["correct"] for i in ids], [cc[i]["correct"] for i in ids])
            print(f"  {label:22s} n={len(ids):4d}  none {100 * np.mean([none[i]['correct'] for i in ids]):5.1f}  "
                  f"perfect crop {100 * np.mean([cc[i]['correct'] for i in ids]):5.1f}  (+{n01}/-{n10}, p={p:.3g})")

if __name__ == "__main__":
    main()
