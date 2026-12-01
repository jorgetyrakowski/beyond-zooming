"""E3: calibrate the no-reference rules (src/rules.py) on a 30% split of V*, evaluate on the other 70%.

For every sample and degradation (clean + 6 types, given severity) we take the crop DeepEyes actually
zoomed into in the E1 run (first zoom box, in degraded-image coordinates), compute the rule features on
that crop and on the whole degraded image, and grid-search the thresholds of the ordered rule list to
maximise macro accuracy of the family prediction on the calibration split.

Outputs: data/rules_<level>.json (fitted thresholds) and a confusion matrix on the held-out split.
Usage: python explore/e3_calibrate_rules.py [--sev 2] [--level crop|image]"""
import argparse
import hashlib
import itertools
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data, degrade, rules  # noqa: E402

DEGS = ["clean", "lowres", "gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]
FAMS = ["clean", "lowres", "blur", "noise", "lowlight", "jpeg"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def split(sid):
    return "calib" if int(hashlib.md5(("calib" + sid).encode()).hexdigest(), 16) % 10 < 3 else "test"


def run_file(deg, sev):
    if deg == "clean":
        return os.path.join(ROOT, "results/e0/vstar__clean__none__deepeyes.jsonl")
    return os.path.join(ROOT, f"results/e1/vstar__{deg}{sev}__none__deepeyes.jsonl")


def collect(sev, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    S = {s.id: s for s in data.load("vstar")}
    rows = []
    for deg in DEGS:
        recs = {r["id"]: r for r in map(json.loads, open(run_file(deg, sev)))}
        for sid, s in S.items():
            r = recs.get(sid)
            zs = [c for c in (r or {}).get("tool_calls", []) if c.get("box")]
            clean = Image.open(s.image_path).convert("RGB")
            img = clean if deg == "clean" else degrade.apply(clean, deg, sev, key=sid)
            row = {"id": sid, "deg": deg, "family": degrade.FAMILY[deg], "split": split(sid),
                   "image": rules.features(img)}
            if zs:
                row["crop"] = rules.features(img.crop(tuple(zs[0]["box"])))
            rows.append(row)
        print(f"[calib] features {deg}: {sum(r['deg'] == deg for r in rows)}", flush=True)
    json.dump(rows, open(cache, "w"))
    return rows


GRID = {
    "luminance_max": [0.0, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25],
    "noise_sigma_min": [3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 1e9],
    "blockiness_min": [1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 1e9],
    "short_side_max": [0, 32, 48, 64, 80, 112, 160, 240, 400, 600, 800],
    "lap_var_max": [0, 5, 10, 20, 30, 50, 80, 120, 200, 400],
}


def macro_acc(feats, labels, r):
    pred = [rules.classify(f, r) for f in feats]
    accs = [np.mean([p == l for p, l in zip(pred, labels) if l == fam]) for fam in FAMS if fam in labels]
    return float(np.mean(accs)), pred


def fit(feats, labels):
    """Coordinate ascent over the threshold grid (3 sweeps), starting from the defaults."""
    best = dict(rules.DEFAULT_RULES)
    score, _ = macro_acc(feats, labels, best)
    for _ in range(3):
        for k, vals in GRID.items():
            for v in vals:
                cand = {**best, k: v}
                s, _ = macro_acc(feats, labels, cand)
                if s > score + 1e-9:
                    best, score = cand, s
    return best, score


def confusion(labels, pred):
    m = np.zeros((len(FAMS), len(FAMS)), int)
    for l, p in zip(labels, pred):
        m[FAMS.index(l), FAMS.index(p)] += 1
    out = ["true\\pred " + " ".join(f"{f:>8s}" for f in FAMS) + "   recall"]
    for i, f in enumerate(FAMS):
        out.append(f"{f:10s}" + " ".join(f"{x:8d}" for x in m[i]) + f"   {100 * m[i, i] / max(1, m[i].sum()):6.1f}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sev", type=int, default=2)
    ap.add_argument("--level", default="crop", choices=["crop", "image"])
    ap.add_argument("--rules", default=None, help="evaluate these fitted rules on ALL samples (no fitting)")
    a = ap.parse_args()
    rows = collect(a.sev, os.path.join(ROOT, f"data/cache/rule_features_sev{a.sev}.json"))
    rows = [r for r in rows if a.level in r]
    if a.rules:
        rr = rules.load_rules(a.rules)
        s, pred = macro_acc([r[a.level] for r in rows], [r["family"] for r in rows], rr)
        print(f"== {a.rules} on sev{a.sev} (all samples): macro-acc {100 * s:.1f}")
        print(confusion([r["family"] for r in rows], pred))
        return
    cal = [r for r in rows if r["split"] == "calib"]
    test = [r for r in rows if r["split"] == "test"]
    print(f"[calib] level={a.level} calib={len(cal)} test={len(test)}")
    for name, rr in [("default", rules.DEFAULT_RULES), ("fitted", None)]:
        if rr is None:
            rr, s = fit([r[a.level] for r in cal], [r["family"] for r in cal])
            json.dump(rr, open(os.path.join(ROOT, f"data/rules_{a.level}.json"), "w"), indent=1)
            print(f"[calib] fitted thresholds (calib macro-acc {100 * s:.1f}): {rr}")
        s, pred = macro_acc([r[a.level] for r in test], [r["family"] for r in test], rr)
        print(f"\n== {name} rules, held-out 70%: macro-acc {100 * s:.1f}, "
              f"trigger rate on clean {100 * np.mean([p != 'clean' for p, r in zip(pred, test) if r['family'] == 'clean']):.1f}%")
        print(confusion([r["family"] for r in test], pred))


if __name__ == "__main__":
    main()
