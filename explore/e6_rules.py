"""E6 step 6: no-reference image statistics as a free baseline detector, one feature per type.

Each feature has a fixed sign chosen before looking at the data (higher = more likely degraded), so no
fitting is needed and it is scored exactly like the model's p(yes): AUROC and TPR at 5% FPR vs the same images clean.
  python explore/e6_rules.py            -> results/e6/rules_features.jsonl
  python explore/e6_rules.py --trackb   -> results/e6b/rules_features.jsonl (real pairs)
"""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "explore"))
from src import data, degrade  # noqa: E402
from e6_probe import parse_cond  # noqa: E402

# type -> feature used as its detector score (sign: higher = degraded)
RULE_FOR = {"lowlight": "darkness", "overexposure": "clipped", "blur": "blurriness", "haze": "dark_channel",
            "rain": "streakiness", "snow": "bright_specks", "underwater": "red_deficit"}


def features(img):
    """Whole-image statistics at short side 1024 (the scale the degradations are defined at)."""
    w, h = img.size
    f = 1024.0 / min(w, h)
    a = np.asarray(img.resize((round(w * f), round(h * f)), Image.BILINEAR)).astype(np.float32) / 255.0
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    dark = cv2.erode(a.min(2), np.ones((15, 15), np.uint8))                    # dark channel prior (He et al.)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.0)                                  # thin structures
    gx, gy = cv2.Sobel(hp, cv2.CV_32F, 1, 0), cv2.Sobel(hp, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-8)  # 1 = one dominant orientation
    tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return {"darkness": float(1 - g.mean()),
            "clipped": float((a.min(2) > 0.97).mean()),
            "blurriness": float(-np.log(cv2.Laplacian(g, cv2.CV_32F).var() + 1e-8)),
            "dark_channel": float(dark.mean()),
            "streakiness": float(coherence),
            "bright_specks": float((tophat > 0.25).mean()),
            "red_deficit": float((a[..., 1].mean() + a[..., 2].mean()) / 2 - a[..., 0].mean())}


def one(job):
    bench, sid, path, cond = job
    deg, sev = parse_cond(cond)
    img = degrade.apply(Image.open(path).convert("RGB"), deg, sev, key=sid)
    return {"id": sid, "bench": bench, "cond": cond, "family": degrade.FAMILY[deg], **features(img)}


def main():
    conds = ["clean"] + [f"{d}{s}" for d in degrade.DEGRADATIONS_E6 + ["lowlight"] for s in (1, 2, 3)] + \
        ["gauss_blur2", "motion_blur2", "lowres2", "noise2", "jpeg2"]
    out = os.path.join(ROOT, "results", "e6", "rules_features.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = {(r["id"], r["cond"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    jobs = [(b, s.id, s.image_path, c) for b, ss in (("vstar", data.load("vstar")), ("mmerw_ocr", data.load_mmerw_ocr(n=300)))
            for s in ss for c in conds if (s.id, c) not in done]
    print(f"[rules] {len(done)} done, {len(jobs)} to go", flush=True)
    with open(out, "a") as fout, ProcessPoolExecutor(int(os.environ.get("WORKERS", 10))) as pool:
        for i, r in enumerate(pool.map(one, jobs, chunksize=4)):
            fout.write(json.dumps(r) + "\n")
            if i % 1000 == 0:
                print(f"[rules] {i}/{len(jobs)}", flush=True)


def one_real(job):
    pid, path, cond, fam = job
    return {"id": pid, "bench": "trackb", "cond": cond, "family": fam if cond == "real" else "clean",
            "dataset_family": fam, **features(Image.open(path).convert("RGB"))}


def main_trackb(n=100):
    """Same features on the Track B real pairs (explore/e6_trackb.py) -> results/e6b/rules_features.jsonl."""
    from e6_trackb import datasets, pick
    out = os.path.join(ROOT, "results", "e6b", "rules_features.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jobs = [(pid, p, cond, fam) for fam, pairs in datasets().items() for pid, dp, cp in pick(pairs, n)
            for cond, p in (("real", dp), ("clean", cp))]
    with open(out, "w") as fout, ProcessPoolExecutor(int(os.environ.get("WORKERS", 10))) as pool:
        for r in pool.map(one_real, jobs, chunksize=4):
            fout.write(json.dumps(r) + "\n")
    print("wrote", out, len(jobs))


if __name__ == "__main__":
    main_trackb() if "--trackb" in sys.argv else main()
